"""Verify all 1,000 labels against exact audited xhigh requests and responses."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import zipfile

from api_client import ROOT, MODEL, DEFAULT_KEY, atomic_json, parse_label, read_key, sha
from task1_phase2_xhigh import EFFORT, EXPECTED, fingerprint, request_for


def verify(run):
    frozen = json.loads((run / 'inference-frozen.json').read_text())
    config = json.loads((run / 'all-test/run.json').read_text())
    result = json.loads((run / 'all-test/result.json').read_text())
    assert frozen['model'] == MODEL and frozen['reasoning_effort'] == EFFORT
    assert fingerprint(frozen['prompt']) == frozen['prompt_sha256'] == config['prompt_sha256']
    assert sha(run / 'inference-frozen.json') == config['frozen_sha256']
    assert sha(Path(frozen['apo_frozen_source'])) == frozen['apo_frozen_source_sha256']
    original = json.loads(Path(frozen['apo_frozen_source']).read_text())
    assert original['prompt'] == frozen['prompt']
    assert sha(ROOT / 'data/task1/train.json') == original['training_sha256'] == frozen['training_sha256']
    for prefix in ('pilot_config', 'pilot_report'):
        assert sha(Path(frozen[prefix])) == frozen[prefix + '_sha256']
    test = Path(config['test_file'])
    assert sha(test) == config['test_sha256']
    inputs = json.loads(test.read_text())
    expected = {r['id']: r['text'] for r in inputs}
    assert len(inputs) == len(expected) == EXPECTED
    requests, responses, counts = set(), {}, Counter()
    last_sequence = 0
    frozen_at = datetime.fromisoformat(frozen['frozen_at_utc'])
    usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, reasoning_tokens=0)
    with (run / 'all-test/api.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            assert event['sequence'] > last_sequence
            last_sequence = event['sequence']
            assert datetime.fromisoformat(event['time_utc']) >= frozen_at
            record_id = event['record_id']
            assert record_id in expected
            counts[event['event']] += 1
            if event['event'] == 'request':
                assert event['request'] == request_for(expected[record_id], frozen['prompt'])
                requests.add(record_id)
            elif event['event'] == 'response':
                assert record_id in requests
                assert event['response']['model'] == MODEL
                label = parse_label(event['response']['choices'][0]['message']['content'])
                assert label == event['label'] and type(event['label']) is int
                responses[record_id] = event
    assert requests == set(responses) == set(expected)
    for event in responses.values():
        u = event['response'].get('usage') or {}
        for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            usage[k] += u.get(k, 0) or 0
        usage['reasoning_tokens'] += (u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0) or 0
    assert usage == result['successful_response_usage']
    path = run / 'all-test/prediction.json'
    predictions = json.loads(path.read_text())
    assert len(predictions) == EXPECTED
    assert [r['id'] for r in predictions] == [r['id'] for r in inputs]
    assert all(set(r) == {'id', 'label'} and type(r['label']) is int and
               r['label'] == responses[r['id']]['label'] for r in predictions)
    assert result['reasoning_effort'] == EFFORT and result['successful_api_records'] == EXPECTED
    assert result['classifier_fallback_records'] == 0 and result['confidence_routing'] is False
    manifest = ROOT / 'data/task1/phase2-manifest.json'
    assert config['phase'] == 2 and config['manifest_sha256'] == sha(manifest)
    assert json.loads(manifest.read_text())['sha256'] == config['test_sha256']
    secret = read_key(DEFAULT_KEY)
    for item in run.rglob('*'):
        if item.is_file() and item.suffix in ('.json', '.jsonl', '.txt', '.log'):
            assert secret not in item.read_text(), 'Credential found in artifact'
    report = {'verified': True, 'test_records': EXPECTED, 'unique_xhigh_response_ids': len(responses),
        'request_events': counts['request'], 'successful_response_events': counts['response'],
        'failed_attempts': counts['error'] + counts['invalid_response'],
        'all_requests_explicit_xhigh': True, 'one_passage_per_request': True,
        'all_predictions_match_raw_api_responses': True, 'prompt_frozen_before_test': True,
        'classifier_fallback_records': 0, 'confidence_routing': False,
        'credential_scan_passed': True, 'reported_reasoning_tokens': usage['reasoning_tokens'],
        'zip': result['submission']['zip']}
    atomic_json(run / 'verification.json', report)
    atomic_json(run / 'status.json', {'state': 'inference_verified_pending_submission_materials', **result, 'verification': report})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT / 'runs/task1-phase2-xhigh')
    verify(p.parse_args().run.resolve())
