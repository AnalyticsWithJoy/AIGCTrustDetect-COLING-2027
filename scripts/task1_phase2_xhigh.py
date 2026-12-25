"""Classify every Task 1 test passage with explicit Astra xhigh and a frozen APO prompt."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time

from openai import AsyncOpenAI
from api_client import ROOT, BASE_URL, MODEL, DEFAULT_KEY, atomic_json, parse_label, read_key, redact, sha

EFFORT = 'xhigh'
EXPECTED = 1000


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def request_for(text, prompt):
    return {'model': MODEL, 'messages': [
        {'role': 'system', 'content': prompt}, {'role': 'user', 'content': text}],
        'reasoning_effort': EFFORT}


def freeze(run):
    source = ROOT / 'runs/task1-apo/frozen.json'
    original = json.loads(source.read_text())
    optimization = json.loads((source.parent / 'optimization-result.json').read_text())
    pilot_config = ROOT / 'runs/task1-reasoning-pilot/run.json'
    pilot = json.loads(pilot_config.read_text())
    pilot_result = ROOT / 'runs/task1-reasoning-pilot/result.json'
    evaluated = json.loads(pilot_result.read_text())
    if (fingerprint(original['prompt']) != original['prompt_sha256'] or
            optimization['prompt_sha256'] != original['prompt_sha256'] or
            pilot['prompt_sha256'] != original['prompt_sha256']):
        raise ValueError('Frozen prompt provenance mismatch')
    if not BASE_URL:
        raise ValueError('Set OPENAI_BASE_URL before inference')
    if original['model'] != MODEL or original.get('base_url') not in (None, BASE_URL):
        raise ValueError('Frozen model or service differs from the authorized service')
    if pilot['effort'] != EFFORT or evaluated['reasoning_effort'] != EFFORT or evaluated['records'] != len(pilot['indices']):
        raise ValueError('A completed explicit-xhigh development evaluation is required')
    if sha(ROOT / 'data/task1/train.json') != original['training_sha256']:
        raise ValueError('Official training data changed since APO')
    config = {'task': 1, 'model': MODEL, 'base_url': BASE_URL, 'reasoning_effort': EFFORT,
        'prompt': original['prompt'], 'prompt_sha256': original['prompt_sha256'],
        'apo_frozen_source': str(source), 'apo_frozen_source_sha256': sha(source),
        'training_sha256': original['training_sha256'], 'pilot_config': str(pilot_config),
        'pilot_config_sha256': sha(pilot_config), 'pilot_report': str(pilot_result),
        'pilot_report_sha256': sha(pilot_result), 'all_api': True,
        'confidence_routing': False, 'classifier_fallback': False,
        'timeout_seconds': 180, 'sdk_max_retries': 0,
        'other_generation_settings': 'Provider defaults; exact parameters retained per request'}
    path = run / 'inference-frozen.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if {k: v for k, v in previous.items() if k != 'frozen_at_utc'} != config:
            raise ValueError('Frozen configuration changed; use a new run directory')
        return previous
    config['frozen_at_utc'] = datetime.now(timezone.utc).isoformat()
    atomic_json(path, config)
    return config


from api_xhigh import collect, load_cache


def predictions_for(records, responses):
    if len(records) != EXPECTED or len({r['id'] for r in records}) != EXPECTED:
        raise ValueError('Expected exactly 1,000 unique test records')
    if set(responses) != {r['id'] for r in records}:
        raise ValueError('Incomplete API coverage; no classifier fallback is permitted')
    for item in responses.values():
        if type(item['label']) is not int or item['label'] not in (0, 1, 2):
            raise ValueError('Invalid API label')
    return [{'id': r['id'], 'label': responses[r['id']]['label']} for r in records]


async def main(args):
    run = args.run.resolve()
    frozen = freeze(run)  # Complete this before opening the test file.
    manifest_path = ROOT / 'data/task1/phase2-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['records'] != EXPECTED or manifest['sha256'] != sha(args.test) or args.test.resolve() != (ROOT / manifest['path']).resolve():
        raise ValueError('Phase 2 dataset does not match the official download manifest')
    records = json.loads(args.test.read_text())
    if (not isinstance(records, list) or len(records) != EXPECTED or
            len({r['id'] for r in records}) != EXPECTED or
            any(set(r) != {'id', 'text'} or not isinstance(r.get('id'), str) or not isinstance(r.get('text'), str) for r in records)):
        raise ValueError('Expected the official 1,000-passage Task 1 test set')
    output = run / 'all-test'
    output.mkdir(exist_ok=True)
    config = {'frozen_sha256': sha(run / 'inference-frozen.json'),
        'phase': 2, 'manifest_sha256': sha(manifest_path),
        'test_file': str(args.test.resolve()), 'test_sha256': sha(args.test),
        'model': MODEL, 'reasoning_effort': EFFORT, 'expected_records': EXPECTED,
        'prompt_sha256': frozen['prompt_sha256'], 'classifier_fallback': False,
        'confidence_routing': False}
    if (output / 'run.json').exists() and json.loads((output / 'run.json').read_text()) != config:
        raise ValueError('Test data or frozen inference configuration changed')
    atomic_json(output / 'run.json', config)
    with (output / 'invocations.jsonl').open('a') as stream:
        stream.write(json.dumps({'time_utc': datetime.now(timezone.utc).isoformat(),
            'workers': args.workers, 'timeout_seconds': 180, 'sdk_max_retries': 0}) + '\n')
    atomic_json(run / 'status.json', {'state': 'running', 'records': EXPECTED,
        'reasoning_effort': EFFORT, 'workers': args.workers})
    key = read_key(args.key_file)
    async with AsyncOpenAI(api_key=key, base_url=BASE_URL, timeout=180, max_retries=0) as client:
        responses, failures = await collect(client, records, output, key, args.workers, frozen['prompt'])
    if len(responses) != EXPECTED:
        atomic_json(output / 'incomplete.json', {'completed': len(responses), 'expected': EXPECTED,
            'failures': failures, 'note': 'Resume missing xhigh calls; never substitute cached default-effort labels.'})
        raise RuntimeError('Incomplete xhigh inference; successful calls are checkpointed')
    predictions = predictions_for(records, responses)
    path = output / 'prediction.json'
    path.write_text(json.dumps(predictions, ensure_ascii=False))
    usage = {k: 0 for k in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'reasoning_tokens')}
    for item in responses.values():
        u = item['response'].get('usage') or {}
        for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            usage[k] += u.get(k, 0) or 0
        usage['reasoning_tokens'] += (u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0) or 0
    provenance = {'phase': 2, 'test_sha256': sha(args.test), 'experiment': 'All 1,000 Task 1 Phase 2 passages with Astra xhigh and frozen APO prompt',
        'requested_separate_run': True, 'source_run': str(run), 'model': MODEL,
        'reasoning_effort': EFFORT, 'prompt_sha256': frozen['prompt_sha256'],
        'successful_api_records': EXPECTED, 'classifier_fallback_records': 0, 'confidence_routing': False}
    result = {**provenance, 'successful_response_usage': usage, 'official_test_score': None}
    if (output / 'result.json').exists():
        result['submission'] = json.loads((output / 'result.json').read_text())['submission']
    else:
        result['submission'] = {'prediction_file': str(path), 'zip': None, 'records': EXPECTED,
            'note': 'Phase 2 also requires technical_report.pdf and a public GitHub URL; package after materials are ready.'}
    atomic_json(output / 'result.json', result)
    atomic_json(run / 'status.json', {'state': 'inference_complete_pending_verification', **result})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/task1-phase2-xhigh')
    parser.add_argument('--test', type=Path, default=ROOT / 'data/task1/testp2.json')
    parser.add_argument('--key-file', type=Path, default=DEFAULT_KEY)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args()
    if not args.run.resolve().is_relative_to(ROOT) or not 1 <= args.workers <= 32:
        parser.error('Use a project-local run directory and 1–32 workers')
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / 'process.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another process is already running this experiment')
        try:
            asyncio.run(main(args))
        except Exception as error:
            atomic_json(args.run / 'failure.json', {'error_type': type(error).__name__,
                'time_utc': datetime.now(timezone.utc).isoformat(), 'note': 'Inspect stage logs; successful requests are resumable.'})
            atomic_json(args.run / 'status.json', {'state': 'failed', 'error_type': type(error).__name__})
            raise SystemExit(f'Xhigh run failed ({type(error).__name__}); inspect {args.run}') from None
