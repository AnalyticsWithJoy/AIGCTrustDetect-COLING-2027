"""Official-data-only baselines; test inference is strictly one text at a time."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata
import zipfile

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from scipy.sparse import save_npz, load_npz
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(text):
    return hashlib.sha256(' '.join(unicodedata.normalize('NFC', text).split()).encode()).hexdigest()


def training_data(task):
    records = json.loads((ROOT / f'data/task{task}/train.json').read_text())
    if task == 1 and len({row['group_id'] for row in records}) != len(records):
        raise ValueError('Expected unique Task 1 source group IDs')
    fields = ['human_written_text', 'llm_generated_text', 'llm_refined_text'] if task == 1 else ['HWT', 'LGT']
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Link source groups sharing any normalized passage, including repeated HWTs.
    owners = {}
    for i, row in enumerate(records):
        for field in fields:
            text = row[field]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'Empty or invalid training text: row {i}, {field}')
            key = fingerprint(text)
            if key in owners:
                parent[find(i)] = find(owners[key])
            else:
                owners[key] = i
    texts, labels, groups, languages = [], [], [], []
    seen = set()
    for i, row in enumerate(records):
        for label, field in enumerate(fields):
            key = (fingerprint(row[field]), label)
            if key in seen:
                continue
            seen.add(key)
            texts.append(row[field])
            labels.append(label)
            groups.append(find(i))
            languages.append(row.get('language', 'not provided'))
    by_text = {}
    for text, label in zip(texts, labels):
        by_text.setdefault(fingerprint(text), set()).add(label)
    inspection = {
        'raw_records': len(records), 'raw_text_fields': len(records) * len(fields),
        'unique_text_label_examples': len(texts), 'source_components': len(set(groups)),
        'removed_same_label_duplicates': len(records) * len(fields) - len(texts),
        'conflicting_label_texts': sum(len(v) > 1 for v in by_text.values()),
        'labels': dict(Counter(labels)), 'languages': dict(Counter(languages)),
        'character_lengths': {str(label): {
            'min': int(min(lens)), 'median': float(np.median(lens)), 'max': int(max(lens))
        } for label in range(len(fields))
            for lens in [[len(t) for t, y in zip(texts, labels) if y == label]]},
        'training_sha256': hashlib.sha256((ROOT / f'data/task{task}/train.json').read_bytes()).hexdigest()
    }
    return texts, np.array(labels), np.array(groups), np.array(languages), inspection


def train(task):
    texts, y, groups, languages, inspection = training_data(task)
    print(json.dumps(inspection, indent=2), flush=True)
    vectorizer = HashingVectorizer(analyzer='char', ngram_range=(2, 4),
        n_features=2**20, alternate_sign=False, lowercase=False, dtype=np.float32)
    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(texts, y, groups))
    assert set(groups[train_idx]).isdisjoint(groups[val_idx])
    assert {fingerprint(texts[i]) for i in train_idx}.isdisjoint({fingerprint(texts[i]) for i in val_idx})
    clf = SGDClassifier(loss='log_loss', alpha=1e-5, class_weight='balanced',
                        max_iter=50, tol=1e-4, random_state=42, n_jobs=1)
    cache = None
    if task == 1:
        # Bounded-memory caching avoids building the large modern-language matrix at once.
        cache = ROOT / 'models/task1-features'
        cache.mkdir(exist_ok=True)
        signature = {'training_sha256': inspection['training_sha256'], 'version': 1,
                     'features': 2**20, 'ngrams': [2, 4], 'epochs': 8, 'seed': 42}
        metadata = cache / 'metadata.json'
        if metadata.exists() and json.loads(metadata.read_text()) != signature:
            raise ValueError('Stale feature/checkpoint cache; remove models/task1-features and retrain')
        metadata.write_text(json.dumps(signature, indent=2))
        blocks = []
        for start in range(0, len(texts), 512):
            end = min(start + 512, len(texts))
            path = cache / f'{start}.npz'
            if not path.exists():
                temporary = cache / f'{start}.tmp.npz'
                save_npz(temporary, vectorizer.transform(texts[start:end]), compressed=False)
                temporary.replace(path)
            blocks.append((start, end, path))
            if start % 5120 == 0:
                print(f'Cached {end}/{len(texts)} training examples', flush=True)
        clf.set_params(class_weight=None)
        def fit(indices):
            fresh = SGDClassifier(loss='log_loss', alpha=1e-5, random_state=42, n_jobs=1)
            stage = 'full' if len(indices) == len(y) else 'holdout'
            checkpoint = cache / f'{stage}.joblib'
            first_epoch = 0
            if checkpoint.exists():
                state = joblib.load(checkpoint)
                fresh, first_epoch = state['classifier'], state['next_epoch']
            selected = np.zeros(len(texts), dtype=bool)
            selected[indices] = True
            classes, counts = np.unique(y[indices], return_counts=True)
            weights = len(indices) / (len(classes) * counts)
            for epoch in range(first_epoch, 8):
                rng = np.random.RandomState(42 + epoch)
                for b in rng.permutation(len(blocks)):
                    start, end, path = blocks[b]
                    local = np.flatnonzero(selected[start:end])
                    if not len(local):
                        continue
                    rng.shuffle(local)
                    labels = y[start:end][local]
                    fresh.partial_fit(load_npz(path)[local], labels, classes=classes,
                                      sample_weight=weights[labels].astype(np.float32))
                print(f'Incremental fit epoch {epoch + 1}/8', flush=True)
                temporary = cache / f'{stage}.tmp.joblib'
                joblib.dump({'classifier': fresh, 'next_epoch': epoch + 1}, temporary)
                temporary.replace(checkpoint)
            return fresh
        def validation_predictions(model):
            positions = np.full(len(texts), -1, dtype=int)
            positions[val_idx] = np.arange(len(val_idx))
            predictions = np.empty(len(val_idx), dtype=int)
            for start, end, path in blocks:
                local = np.flatnonzero(positions[start:end] >= 0)
                if len(local):
                    predictions[positions[start:end][local]] = model.predict(load_npz(path)[local])
            return predictions
    else:
        print('Vectorizing training data only', flush=True)
        X = vectorizer.transform(texts)
        def fit(indices):
            return clf.fit(X[indices], y[indices])
        def validation_predictions(model):
            return model.predict(X[val_idx])
    print('Fitting grouped holdout baseline', flush=True)
    clf = fit(train_idx)
    pred = validation_predictions(clf)
    report = {'inspection': inspection, 'validation_examples': len(val_idx),
        'training_examples': len(train_idx), 'seed': 42,
        'macro_f1': f1_score(y[val_idx], pred, average='macro'),
        'classification_report': classification_report(y[val_idx], pred, output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(y[val_idx], pred).tolist(),
        'per_language_macro_f1': {lang: f1_score(y[val_idx][languages[val_idx] == lang],
            pred[languages[val_idx] == lang], average='macro') for lang in sorted(set(languages[val_idx]))},
        'validation_source_components': sorted(set(int(g) for g in groups[val_idx])),
        'method': 'Character 2–4-gram hashing (2^20 dimensions), balanced SGD logistic regression; no external data',
        'optimization': '8 incremental epochs, blocks of 512' if task == 1 else 'SGD fit, max_iter=50, tol=1e-4',
        'limitations': 'Single grouped training holdout, not official test performance or an out-of-distribution estimate.'}
    (ROOT / f'reports/task{task}.json').write_text(json.dumps(report, indent=2))
    print(f'Validation macro-F1: {report["macro_f1"]:.4f}. Refitting all official training examples.', flush=True)
    clf = fit(np.arange(len(y)))
    joblib.dump({'vectorizer': vectorizer, 'classifier': clf, 'task': task}, ROOT / f'models/task{task}.joblib')


def predict(task, test_path, output_dir, model_path=None):
    model_path = model_path or ROOT / f'models/task{task}.joblib'
    model = joblib.load(model_path)
    assert model['task'] == task
    records = json.loads(test_path.read_text())
    ids = [row['id'] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate test IDs')
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / 'inference-checkpoint.json'
    signature = {'test_sha256': hashlib.sha256(test_path.read_bytes()).hexdigest(),
                 'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest()}
    predictions = []
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state['signature'] != signature:
            raise ValueError('Prediction checkpoint does not match model/test file')
        predictions = state['predictions']
        if [row['id'] for row in predictions] != ids[:len(predictions)]:
            raise ValueError('Invalid checkpoint IDs')
    for row in records[len(predictions):]:
        if not isinstance(row['text'], str):
            raise ValueError('Invalid text')
        # No other passage, ID, language, or test-set statistic enters the detector.
        features = model['vectorizer'].transform([row['text']])
        if 'idf' in model:
            features.data *= model['idf'][features.indices]
            features = normalize(features, copy=False)
        label = int(model['classifier'].predict(features)[0])
        assert label in range(3 if task == 1 else 2)
        predictions.append({'id': row['id'], 'label': label})
        if len(predictions) % 100 == 0:
            temporary = checkpoint.with_suffix('.tmp.json')
            temporary.write_text(json.dumps({'signature': signature, 'predictions': predictions}))
            temporary.replace(checkpoint)
        if len(predictions) % 500 == 0:
            print(f'Predicted {len(predictions)}/{len(records)} passages', flush=True)
    path = output_dir / 'prediction.json'
    path.write_text(json.dumps(predictions, ensure_ascii=False))
    with zipfile.ZipFile(output_dir / 'submission.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(path, 'prediction.json')
    with zipfile.ZipFile(output_dir / 'submission.zip') as archive:
        assert archive.namelist() == ['prediction.json']
        saved = json.loads(archive.read('prediction.json'))
        assert [row['id'] for row in saved] == ids
        assert all(set(row) == {'id', 'label'} and type(row['label']) is int for row in saved)
    print(f'Validated {len(predictions)} independent predictions: {output_dir / "submission.zip"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'predict'])
    parser.add_argument('--task', type=int, choices=[1, 2], required=True)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model', type=Path, help='Optional improved model bundle')
    args = parser.parse_args()
    if args.mode == 'train':
        train(args.task)
    else:
        if args.test is None or args.output is None:
            parser.error('predict requires --test and --output')
        predict(args.task, args.test, args.output, args.model)
