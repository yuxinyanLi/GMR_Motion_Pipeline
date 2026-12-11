"""Resolve indexed CMU candidates to external storage without copying motions."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path,
                   help='Defaults to datasets.local.json when present, otherwise the example')
    p.add_argument('--category')
    p.add_argument('--limit', type=int, default=5, help='0 lists all matches')
    p.add_argument('--verify', action='store_true', help='Require files and check their SHA-256')
    a = p.parse_args()
    config_path = a.config or (Path('configs/datasets.local.json')
                              if Path('configs/datasets.local.json').is_file()
                              else Path('configs/datasets.example.json'))
    config = json.loads(config_path.read_text(encoding='utf-8'))['cmu']
    root = Path(os.environ.get('CMU_DATA_ROOT', config['root'])).resolve()
    with Path(config['catalog']).open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if not a.category or a.category in r['candidate_categories'].split(';')]
    if a.category and not rows:
        p.error(f'No candidates found for category: {a.category}')
    for row in rows[:a.limit or None]:
        path = root.joinpath(*row['relative_path'].split('/')).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Indexed path escapes data root')
        row['absolute_path'] = str(path)
        row['available'] = path.is_file()
        if a.verify:
            with path.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            if digest != row['sha256']:
                raise ValueError(f'Hash mismatch: {path}')
            row['hash_verified'] = True
        print(json.dumps(row, ensure_ascii=False))


if __name__ == '__main__':
    main()
