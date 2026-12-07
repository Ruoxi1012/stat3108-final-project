"""Offline demo preflight; does not import ML frameworks or deserialize models."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SOURCE = (
    'code/web_demo.py', 'code/final_model.py', 'code/baselines.py',
    'code/bioacoustic_baselines.py', 'code/pretrained_baselines.py',
    'code/improved_baselines.py', 'code/confidence.py',
    'code/dog_audio_gate.py', 'code/fetch_dog_gate.py', 'requirements-gate.txt',
    'web_demo/dog-audio-gate.js', 'web_demo/dog-gate-model.json', 'web_demo/dog-gate-policy.json',
    'web_demo/index.html', 'web_demo/app.js', 'web_demo/styles.css',
    'results/final_model/model_card.json', 'results/week6_aves_bio/run.json',
    'results/week6_improved_models/run.json',
    'poster/bark_beyond_identity_final_presentation.pdf',
    'report/zhao_zeng_bark_beyond_identity_2page_report.pdf',
)


def file_problem(path):
    try:
        with path.open('rb') as handle:
            prefix = handle.read(64)
        if not prefix:
            return 'empty file'
        if prefix.startswith(b'version https://git-lfs.github.com/spec/v1'):
            return 'Git LFS pointer; download actual file'
    except OSError as error:
        return str(error)
    return None


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def check(root=ROOT, profile='demo', bundle=None, model=None, config=None, dog_gate_dir=None):
    if profile not in ('source', 'demo'):
        raise ValueError('profile must be source or demo')
    root = Path(root)
    checks = []

    def record(name, problem=None):
        checks.append({'check': name, 'ok': problem is None, 'detail': problem or 'present'})

    for relative in REQUIRED_SOURCE:
        record(relative, file_problem(root / relative))
    if profile == 'demo':
        requirement_file = root / 'requirements.txt'
        try:
            for line in requirement_file.read_text().splitlines():
                if not line.strip() or line.startswith('#'):
                    continue
                name, version = line.split('==')
                try:
                    found = metadata.version(name)
                    problem = None if found == version else f'expected {version}; installed {found}'
                except metadata.PackageNotFoundError:
                    problem = f'not installed; run python -m pip install -r {requirement_file}'
                record(f'dependency:{name}', problem)
        except (OSError, ValueError) as error:
            record('pinned dependencies', str(error))
        local = root / 'results/local'
        bundle = Path(bundle) if bundle is not None else local / 'final_model.joblib'
        model = Path(model) if model is not None else local / 'models/aves/aves-base-bio.torchaudio.pt'
        config = Path(config) if config is not None else local / 'models/aves/aves-base-bio.torchaudio.model_config.json'
        record(f'bundle:{bundle}', file_problem(bundle))
        expected = {}
        try:
            expected = json.loads((root / 'results/week6_aves_bio/run.json').read_text())
        except (OSError, ValueError) as error:
            record('AVES provenance record', str(error))
        for name, path in (('model', model), ('config', config)):
            problem = file_problem(path)
            if problem is None:
                try:
                    reference = expected.get(f'{name}_sha256')
                    if not reference or digest(path) != reference:
                        problem = 'SHA-256 does not match the recorded AVES experiment'
                except OSError as error:
                    problem = str(error)
            record(f'AVES {name}:{path}', problem)
        directory = Path(dog_gate_dir) if dog_gate_dir else local / 'yamnet'
        try:
            spec = json.loads((root / 'web_demo/dog-gate-model.json').read_text())
            policy = json.loads((root / 'web_demo/dog-gate-policy.json').read_text())
            record('sound-detector policy/model identity', None if policy['model_id'] == spec['model_id'] else 'model mismatch')
            for name, expected_hash in spec['files'].items():
                path = directory / name
                problem = file_problem(path)
                if problem is None and digest(path) != expected_hash:
                    problem = 'SHA-256 does not match pinned sound detector'
                record(f'sound detector:{path}', problem)
            requirement = root / 'requirements-gate.txt'
            for line in requirement.read_text().splitlines():
                if not line.strip() or line.startswith('#'):
                    continue
                name, version = line.split('==')
                try:
                    found = metadata.version(name)
                    problem = None if found == version else f'expected {version}; installed {found}'
                except metadata.PackageNotFoundError:
                    problem = f'not installed; run python -m pip install -r {requirement}'
                record(f'dependency:{name}', problem)
        except (OSError, ValueError, KeyError) as error:
            record('sound-detector setup', str(error))
    return {'profile': profile, 'ok': all(item['ok'] for item in checks), 'checks': checks,
            'limitations': 'Offline file/dependency checks only. Does not load the model bundle, run inference, '
                           'verify a live tunnel, or reproduce scientific results. Start the server and try a WAV next.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('source', 'demo'), default='demo')
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--dog-gate-dir', type=Path)
    args = parser.parse_args()
    report = check(profile=args.profile, bundle=args.bundle, model=args.model, config=args.config,
                   dog_gate_dir=args.dog_gate_dir)
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
