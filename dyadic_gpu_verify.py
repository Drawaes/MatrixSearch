import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy
import time


ROOT = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(ROOT / 'replay.py'))['check_scheme']
LEGS = ('U', 'V', 'W')


def check(terms):
    if not terms or any(len(term[leg]) != 16 for term in terms for leg in LEGS):
        raise ValueError('Invalid 4x4 formula shape')
    CHECK({'Side': 4, 'Terms': terms})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    hashes = {}
    checked = 0
    for path in sorted(args.directory.glob('*.json')):
        if path.name not in ('initial.json', 'best.json', 'audit.json', 'best-witness.json', 'seed-witness.json') and not path.name.startswith('improvement-'):
            continue
        data = path.read_bytes()
        document = json.loads(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
        if 'Grid' in document:
            if document['Grid'] != 512:
                raise ValueError('Unsupported witness grid')
            bounds = document['Bounds']
            for field in ('Initial', 'Candidate'):
                terms = [{leg: [Fraction(value, 512) for value in term[leg]] for leg in LEGS} for term in document[field]]
                if len(terms) > bounds['MaximumTerms'] or any(abs(value) > bounds['MaximumMagnitude'] or bounds['MaximumDenominator'] % value.denominator for term in terms for leg in LEGS for value in term[leg]):
                    raise ValueError('Witness endpoint violates bounds')
                check(terms)
                checked += 1
        else:
            if document['Side'] != 4:
                raise ValueError('Unsupported side')
            terms = [{leg: [Fraction(value) for value in term[leg]] for leg in LEGS} for term in document['Terms']]
            check(terms)
            checked += 1
    if not checked:
        raise ValueError('No formulas to verify')
    corrupted = [{leg: list(term[leg]) for leg in LEGS} for term in terms]
    chosen = next(term for term in corrupted if all(any(term[leg]) for leg in LEGS))
    coordinate = next(index for index, value in enumerate(chosen['U']) if value)
    chosen['U'][coordinate] += 1
    try:
        check(corrupted)
    except ValueError:
        pass
    else:
        raise ValueError('Corruption was not rejected')
    result = {'verified': True, 'formulasChecked': checked, 'corruptionRejected': True, 'sha256': hashes,
              'seconds': time.perf_counter() - started,
              'scope': 'Independent Fraction endpoint identities and witness endpoint bounds; deterministic path replay uses dyadic-gpu-replay'}
    target = args.directory / 'independent-verification.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)
    print(f'Independent Fraction verification passed: {checked} formulas; corrupted coefficient rejected')


if __name__ == '__main__':
    main()
