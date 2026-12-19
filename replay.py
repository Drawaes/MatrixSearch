import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def check_scheme(scheme):
    side = scheme['Side']
    dimension = side * side
    actual = [Fraction(0)] * dimension ** 3
    for term in scheme['Terms']:
        for left, left_value in enumerate(term['U']):
            if not left_value:
                continue
            for right, right_value in enumerate(term['V']):
                if not right_value:
                    continue
                for output, output_value in enumerate(term['W']):
                    if output_value:
                        actual[(left * dimension + right) * dimension + output] += Fraction(left_value) * Fraction(right_value) * Fraction(output_value)
    for left in range(dimension):
        for right in range(dimension):
            for output in range(dimension):
                expected = int(left % side == right // side and right % side == output // side and output % side == left // side)
                if actual[(left * dimension + right) * dimension + output] != expected:
                    raise ValueError(f'Tensor coefficient mismatch at {left}, {right}, {output}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-improvements', action='store_true')
    args = parser.parse_args()
    started = time.perf_counter()
    subprocess.run([sys.executable, '-I', '-B', 'experiments/shifted_chain_certificates.py', '--check'], cwd=ROOT / 'upstream/finite-extraction/supplement-shifted-chains', check=True)
    subprocess.run([sys.executable, '-I', '-B', str(ROOT / 'verify.py'), '--baseline', '--output', str(ROOT / 'results/replayed-baselines.json')], check=True)
    subprocess.run([sys.executable, '-I', '-B', str(ROOT / 'verify.py'), str(ROOT / 'results/best-specs.json'), '--output', str(ROOT / 'results/replayed-family.json')], check=True)
    files = ['rank-seven.json', 'imported-schemes.json', 'executable-winners.json', 'schedule-winners.json']
    checked = 0
    for name in files:
        path = ROOT / 'results' / name
        if path.exists():
            for scheme in json.loads(path.read_text()):
                check_scheme(scheme)
                checked += 1
    if args.all_improvements:
        for path in sorted(list((ROOT / 'results').glob('flip-improvement-*.json')) + list((ROOT / 'results').glob('flip-schedule-improvement-*.json'))):
            check_scheme(json.loads(path.read_text())['candidate'])
            checked += 1
    sample = json.loads((ROOT / 'results/rank-seven.json').read_text())[0]
    sample['Terms'][0]['U'] = [-value for value in sample['Terms'][0]['U']]
    try:
        check_scheme(sample)
    except ValueError:
        pass
    else:
        raise ValueError('Corrupted sign passed independent verification')
    sources = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for extension in ['*.cs', '*.cu', '*.py', '*.csproj', '*.cmd'] for path in ROOT.glob(extension)}
    for directory in ['src', 'native']:
        for path in (ROOT / directory).glob('*'):
            if path.is_file():
                sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {'verified': True, 'schemes': checked, 'corrupted_sign_rejected': True, 'seconds': time.perf_counter()-started, 'source_sha256': sources}
    (ROOT / 'results/independent-replay.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
