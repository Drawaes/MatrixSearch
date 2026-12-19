import argparse
import hashlib
import json
from pathlib import Path
import runpy
import time

ROOT = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(ROOT / 'replay.py'))['check_scheme']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    started = time.perf_counter()
    seeds_bytes = (directory / 'seeds.json').read_bytes()
    seeds_text = seeds_bytes.decode('utf-8')
    checkpoint = json.loads((directory / 'checkpoint.json').read_text())
    if hashlib.sha256(seeds_bytes).hexdigest().upper() != checkpoint['BankHash']:
        raise ValueError('Seed bank hash mismatch')
    seeds = json.loads(seeds_text)
    counts = {}
    for name, schemes in [
        ('seeds', [seed['Scheme'] for seed in seeds]),
        ('local_best', checkpoint['LocalBest']),
        ('raw_best', checkpoint['RawBest']),
        ('schedule_best', checkpoint['ScheduleBest']),
    ]:
        for scheme in schemes:
            CHECK(scheme)
        counts[name] = len(schemes)
    improvements = sorted(directory.glob('improvement-*.json'))
    for path in improvements:
        event = json.loads(path.read_text())
        CHECK(event['initial'])
        CHECK(event['candidate'])
    counts['improvements'] = len(improvements)
    sample = json.loads(json.dumps(seeds[0]['Scheme']))
    sample['Terms'].pop()
    try:
        CHECK(sample)
    except ValueError:
        pass
    else:
        raise ValueError('Deleted product passed verification')
    result = {'verified': True, 'counts': counts, 'corrupted_product_rejected': True,
              'seconds': time.perf_counter() - started,
              'scope': 'Every required and zero tensor coefficient over Fraction; finite formulas only',
              'seed_sha256': checkpoint['BankHash'],
              'checkpoint_sha256': hashlib.sha256((directory / 'checkpoint.json').read_bytes()).hexdigest()}
    temporary = directory / 'independent-verification.tmp'
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(directory / 'independent-verification.json')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
