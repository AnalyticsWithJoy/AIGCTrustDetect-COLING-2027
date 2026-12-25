"""Create submission/taskN_DDmonHH_MM/prediction.json and a sibling matching ZIP (UTC)."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(task, source, provenance=None):
    predictions = json.loads(source.read_text())
    if not isinstance(predictions, list) or not predictions:
        raise ValueError('Expected a nonempty prediction array')
    for row in predictions:
        if set(row) != {'id', 'label'} or type(row['label']) is not int or row['label'] not in range(3 if task == 1 else 2):
            raise ValueError('Invalid prediction record')
    if len({row['id'] for row in predictions}) != len(predictions):
        raise ValueError('Duplicate prediction IDs')
    now = datetime.now(timezone.utc)
    stamp = f'task{task}_' + now.strftime('%d%b%H_%M').lower()
    parent = ROOT / 'submission'
    parent.mkdir(parents=True, exist_ok=True)
    base = stamp
    counter = 1
    while (parent / stamp).exists() or (parent / f'{stamp}.zip').exists():
        stamp = f'{base}_{counter:02d}'
        counter += 1
    folder = parent / stamp
    folder.mkdir()
    target = folder / 'prediction.json'
    shutil.copyfile(source, target)
    if provenance is not None:
        (folder / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    archive_path = parent / f'{stamp}.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(target, 'prediction.json')
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.namelist() == ['prediction.json']
        assert archive.read('prediction.json') == target.read_bytes()
    result = {'folder': str(folder), 'zip': str(archive_path),
        'records': len(predictions), 'timestamp_utc': now.isoformat()}
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=int, choices=[1, 2], required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    package(args.task, args.source)
