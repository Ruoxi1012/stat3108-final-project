"""Fetch a small, source-disjoint ESC-50 bank for the frozen augmentation study."""
import argparse
import csv
import io
import json
from pathlib import Path

from retrieve_data import checksum, get, verified_write

REVISION = '33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
FILES = {
    'train': ('1-29532-A-16.wav', '1-17367-A-10.wav', '1-18527-A-44.wav'),
    'validation': ('2-104952-A-16.wav', '2-101676-A-10.wav', '2-106014-A-44.wav'),
    'test': ('5-117773-A-16.wav', '5-181766-A-10.wav', '5-209992-A-44.wav'),
}
CATEGORIES = ('wind', 'rain', 'engine')


def validate_bank(bank):
    entries = bank['files']
    if len(entries) != 9:
        raise ValueError('bank must have exactly three recordings for each role')
    for role, names in FILES.items():
        selected = [row for row in entries if row['role'] == role]
        if {r['filename'] for r in selected} != set(names) or {r['category'] for r in selected} != set(CATEGORIES):
            raise ValueError('noise role does not match the frozen protocol')
    for key in ('filename', 'src_file', 'sha256'):
        if len({row[key] for row in entries}) != len(entries):
            raise ValueError(f'noise recordings share {key} across roles')
    if bank['revision'] != REVISION:
        raise ValueError('noise repository revision differs from the protocol')
    return entries


def prepare(directory, output):
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise ValueError('noise manifest already exists; preserve it or choose a new path')
    base = f'https://raw.githubusercontent.com/karolpiczak/ESC-50/{REVISION}'
    metadata = get(base + '/meta/esc50.csv')
    rows = {r['filename']: r for r in csv.DictReader(io.StringIO(metadata.decode()))}
    entries = []
    for role, filenames in FILES.items():
        for filename in filenames:
            row = rows[filename]
            data = get(base + '/audio/' + filename)
            digest = checksum(data)
            verified_write(directory / filename, data, digest)
            entries.append({'filename': filename, 'role': role, 'category': row['category'],
                            'fold': int(row['fold']), 'src_file': row['src_file'],
                            'sha256': digest, 'url': base + '/audio/' + filename})
    bank = {'revision': REVISION, 'metadata_sha256': checksum(metadata), 'files': entries,
            'license': 'ESC-50 CC BY-NC 3.0; source attribution fields from the pinned ESC-50 metadata',
            'provenance': 'https://github.com/karolpiczak/ESC-50; filenames retain original Freesound source IDs'}
    validate_bank(bank)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'esc50.csv').write_bytes(metadata)
    (directory / 'LICENSE').write_bytes(get(base + '/LICENSE'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bank, indent=2) + '\n')
    print(f'Prepared nine source-disjoint noise files; manifest: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', default='data/external/cici-noise-bank')
    parser.add_argument('--output', default='results/local/noise-bank.json')
    args = parser.parse_args()
    prepare(args.directory, args.output)
