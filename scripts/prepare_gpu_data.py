"""Freeze training-only records and the existing grouped splits for GPU runs."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from baseline import ROOT, training_data


def prepare(task):
    texts, y, groups, languages, inspection = training_data(task)
    outer_train, outer_test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
        random_state=42).split(y, y, groups))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=43).split(
        y[outer_train], y[outer_train], groups[outer_train]))
    splits = {'inner_train': outer_train[a].tolist(), 'inner_dev': outer_train[b].tolist(),
              'outer_train': outer_train.tolist(), 'outer_test': outer_test.tolist()}
    for left, right in [('inner_train', 'inner_dev'), ('outer_train', 'outer_test')]:
        assert set(groups[splits[left]]).isdisjoint(groups[splits[right]])
    out = ROOT / f'data/gpu/task{task}'
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / 'records.tmp.jsonl'
    with temporary.open('w') as stream:
        for i, (text, label, group, language) in enumerate(zip(texts, y, groups, languages)):
            stream.write(json.dumps({'index': i, 'text': text, 'label': int(label),
                'group': int(group), 'language': str(language)}, ensure_ascii=False) + '\n')
    temporary.replace(out / 'records.jsonl')
    manifest = {'task': task, 'source': f'data/task{task}/train.json',
        'training_sha256': inspection['training_sha256'], 'count': len(y), 'splits': splits,
        'records_sha256': hashlib.sha256((out / 'records.jsonl').read_bytes()).hexdigest(),
        'inspection': inspection, 'seed': 42, 'inner_seed': 43}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'task': task, 'counts': {k: len(v) for k, v in splits.items()},
                      'total': len(y), 'output': str(out)}), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=[1, 2], type=int, required=True)
    prepare(parser.parse_args().task)
