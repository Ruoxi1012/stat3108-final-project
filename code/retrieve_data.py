"""Retrieve the fixed public EmotionalCanines release without requiring Git LFS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import time
import urllib.request
import zipfile

REVISION = '6b73c5fce55fc132e97db6a76899f8594a955f59'
REPO = 'tmdang1101/EmotionalCanines'
NOISE_NAME = '1-137296-A-16.wav'
NOISE_SHA256 = '73e2dd5e66dda29f76a54b53c3c8e33441d105fc35c1d231bfbd8f7a18442969'


def get(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'BarkBeyondIdentity-course-research'})
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def verified_write(path, data, expected):
    if checksum(data) != expected:
        raise ValueError(f'checksum mismatch: {path.name}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_bytes(data)
    temporary.replace(path)


def audio_spec(relative, data):
    """Only allow official audio paths; LFS object hashes validate decoded downloads."""
    if not re.fullmatch(r'(husky|shiba)/(train|test)/(husky|shiba)_(train|test)_\d{5}\.wav', relative):
        raise ValueError('unexpected audio path in pinned archive')
    breed, split, filename = PurePosixPath(relative).parts
    if not filename.startswith(f'{breed}_{split}_'):
        raise ValueError('audio filename does not match its breed/split')
    if data.startswith(b'version https://git-lfs.github.com/spec/v1'):
        match = re.search(rb'oid sha256:([a-f0-9]{64})\nsize (\d+)', data)
        if not match:
            raise ValueError('malformed Git LFS pointer')
        return match.group(1).decode(), int(match.group(2)), None
    if data[:4] not in (b'RIFF', b'RIFX'):
        raise ValueError('archive entry is neither WAV nor LFS pointer')
    return checksum(data), len(data), data


def retrieve(root, workers=8, noise_dir=None):
    if not 1 <= workers <= 16:
        raise ValueError('workers must be between 1 and 16')
    root = Path(root)
    archive_url = f'https://codeload.github.com/{REPO}/zip/{REVISION}'
    archive_data = get(archive_url)
    jobs, labels = [], {}
    with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
        for info in archive.infolist():
            relative = '/'.join(PurePosixPath(info.filename).parts[1:])
            if relative in ('husky_train_labels.csv', 'husky_test_labels.csv',
                            'shiba_train_labels.csv', 'shiba_test_labels.csv', 'LICENSE', 'README.md'):
                data = archive.read(info)
                verified_write(root / relative, data, checksum(data))
                labels[relative] = checksum(data)
            elif relative.endswith('.wav'):
                digest, size, inline = audio_spec(relative, archive.read(info))
                jobs.append((relative, digest, size, inline))
    if len(jobs) != 1400 or len({job[0] for job in jobs}) != 1400:
        raise ValueError('pinned archive must have exactly 1400 unique audio entries')

    def download(job):
        relative, expected, size, inline = job
        destination = root / relative
        if destination.is_file() and destination.stat().st_size == size and checksum(destination.read_bytes()) == expected:
            return
        data = inline if inline is not None else get(f'https://media.githubusercontent.com/media/{REPO}/{REVISION}/{relative}')
        if len(data) != size:
            raise ValueError(f'file size mismatch: {relative}')
        verified_write(destination, data, expected)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for count, _ in enumerate(executor.map(download, jobs), 1):
            if count % 100 == 0:
                print(f'Verified {count}/1400 WAVs', flush=True)
    record = {'repository': f'https://github.com/{REPO}', 'revision': REVISION,
              'archive_sha256': checksum(archive_data), 'label_sha256': labels,
              'audio_count': len(jobs), 'audio_verification': 'size and Git LFS SHA-256 per object',
              'license': 'CC BY-NC-SA 4.0; see LICENSE in the local release'}
    (root / 'retrieval.json').write_text(json.dumps(record, indent=2) + '\n')
    if noise_dir is not None:
        directory = Path(noise_dir)
        destination = directory / NOISE_NAME
        if not destination.exists() or checksum(destination.read_bytes()) != NOISE_SHA256:
            data = get(f'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{NOISE_NAME}')
            verified_write(destination, data, NOISE_SHA256)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'PROVENANCE.json').write_text(json.dumps({
            'file': NOISE_NAME, 'sha256': NOISE_SHA256,
            'source': f'https://github.com/karolpiczak/ESC-50/blob/master/audio/{NOISE_NAME}',
            'attribution': 'Rain And Wind On Glass by Freesound user Benboncan, CC BY; ESC-50 CC BY-NC 3.0',
            'note': 'Content hash fixed by the prior Week 2 audit; not an arbitrary changing noise file.'}, indent=2) + '\n')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/raw/EmotionalCanines')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--noise-dir', help='also retrieve the hash-verified Week 2 wind noise')
    args = parser.parse_args()
    retrieve(args.root, args.workers, args.noise_dir)
