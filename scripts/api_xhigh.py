"""Audited independent xhigh requests for arbitrary single-passage classification tasks."""
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import time
from api_client import MODEL, atomic_json, parse_label, redact
EFFORT = 'xhigh'

def request_for(text, prompt):
    return {'model': MODEL, 'messages': [
        {'role': 'system', 'content': prompt}, {'role': 'user', 'content': text}],
        'reasoning_effort': EFFORT}

def load_cache(output, records, prompt, allowed_labels=(0, 1, 2)):
    """Only reuse successful calls whose exact single-passage xhigh request is audited."""
    expected = {r['id']: r['text'] for r in records}
    prior, attempts, pending = {}, Counter(), set()
    sequence = 0
    path = output / 'api.jsonl'
    if path.exists():
        # File iteration preserves Unicode paragraph/line separators inside JSON strings.
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event['sequence'] <= sequence:
                    raise ValueError('Audit sequence is not increasing')
                sequence = event['sequence']
                record_id = event['record_id']
                if record_id not in expected:
                    raise ValueError('Audit record does not belong to this test file')
                if event['event'] == 'request':
                    if event['request'] != request_for(expected[record_id], prompt):
                        raise ValueError('Cached request is not the exact frozen xhigh request')
                    attempts[record_id] += 1
                    pending.add(record_id)
                elif event['event'] == 'response':
                    body = event['response']
                    label = parse_label(body['choices'][0]['message']['content'])
                    if label not in allowed_labels:
                        raise ValueError('Cached label is outside the task label set')
                    if record_id not in pending or body['model'] != MODEL or label != event['label']:
                        raise ValueError('Cached response provenance mismatch')
                    prior[record_id] = {'label': label, 'response': body}
    return prior, attempts, sequence

async def collect(client, records, output, key, workers, prompt, allowed_labels=(0, 1, 2)):
    responses, attempts, sequence = load_cache(output, records, prompt, allowed_labels)
    queue = asyncio.Queue()
    for row in records:
        if row['id'] not in responses:
            queue.put_nowait(row)
    failures = []
    started = time.monotonic()

    def log(event):
        nonlocal sequence
        sequence += 1
        event.update(sequence=sequence, time_utc=datetime.now(timezone.utc).isoformat())
        with (output / 'api.jsonl').open('a') as stream:
            stream.write(json.dumps(redact(event, key), ensure_ascii=False) + '\n')
            stream.flush()

    async def worker():
        while not queue.empty():
            try:
                row = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            record_id = row['id']
            attempts[record_id] += 1
            request = request_for(row['text'], prompt)
            log({'event': 'request', 'record_id': record_id, 'attempt': attempts[record_id],
                 'concurrency': workers, 'request': request})
            began = time.monotonic()
            try:
                response = await client.chat.completions.create(**request)
                body = response.model_dump(mode='json')
                try:
                    label = parse_label(response.choices[0].message.content if response.choices else None)
                    if label not in allowed_labels:
                        raise ValueError('Returned label is outside the task label set')
                    if body.get('model') != MODEL:
                        raise ValueError('Returned model differs from requested model')
                except ValueError:
                    log({'event': 'invalid_response', 'record_id': record_id, 'response': body,
                         'elapsed_seconds': time.monotonic() - began})
                    failures.append({'id': record_id, 'type': 'invalid_response'})
                else:
                    log({'event': 'response', 'record_id': record_id, 'label': label,
                         'response': body, 'request_id': getattr(response, '_request_id', None),
                         'elapsed_seconds': time.monotonic() - began})
                    responses[record_id] = {'label': label, 'response': body}
            except Exception as error:
                status = getattr(error, 'status_code', None)
                response = getattr(error, 'response', None)
                body = None
                if response is not None:
                    try:
                        body = response.json()
                    except Exception:
                        body = response.text
                log({'event': 'error', 'record_id': record_id, 'error_type': type(error).__name__,
                     'status_code': status, 'response': body, 'message': str(error),
                     'elapsed_seconds': time.monotonic() - began})
                failures.append({'id': record_id, 'type': type(error).__name__, 'status_code': status})
                if status in (400, 401, 403, 404):
                    while not queue.empty():
                        try:
                            queue.get_nowait()
                            queue.task_done()
                        except asyncio.QueueEmpty:
                            break
            finally:
                queue.task_done()
            atomic_json(output / 'progress.json', {'completed': len(responses), 'total': len(records),
                'failures_this_invocation': len(failures), 'workers': workers,
                'elapsed_seconds': time.monotonic() - started})
            if (len(responses) + len(failures)) % 100 == 0:
                print(f'Completed {len(responses)}/{len(records)}; failures {len(failures)}', flush=True)
    await asyncio.gather(*(worker() for _ in range(workers)))
    return responses, failures

async def classify(client, records, output, key, workers, prior, prompt, allowed_labels=(0, 1, 2)):
    # The audit log, not an unchecked caller-supplied cache, is authoritative.
    validated, _, _ = load_cache(output, records, prompt, allowed_labels)
    if {k: v['label'] for k, v in prior.items()} != {k: v['label'] for k, v in validated.items()}:
        raise ValueError('Supplied checkpoint does not match the audited xhigh responses')
    return await collect(client, records, output, key, workers, prompt, allowed_labels)
