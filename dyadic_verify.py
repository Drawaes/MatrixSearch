import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy
import time


ROOT = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(ROOT / 'replay.py'))['check_scheme']
LEGS = ('U', 'V', 'W')


def key(term):
    return tuple(value for leg in LEGS for value in term[leg])


def is_zero(term):
    return any(not any(term[leg]) for leg in LEGS)


def tensor_delta(before, after):
    delta = {}
    for sign, terms in ((-1, before), (1, after)):
        for term in terms:
            left = [(index, value) for index, value in enumerate(term['U']) if value]
            right = [(index, value) for index, value in enumerate(term['V']) if value]
            output = [(index, value) for index, value in enumerate(term['W']) if value]
            for left_index, left_value in left:
                for right_index, right_value in right:
                    product = sign * left_value * right_value
                    for output_index, output_value in output:
                        coordinate = (left_index * 16 + right_index) * 16 + output_index
                        delta[coordinate] = delta.get(coordinate, 0) + product * output_value
    if any(delta.values()):
        raise ValueError('Move changes tensor coefficients')


def validate_rule(move):
    before, after = move['Before'], move['After']
    kind, leg = move['Kind'], move['Leg']
    if leg not in range(3):
        raise ValueError('Invalid factor index')
    if kind == 'merge':
        before, after = after, before
        kind = 'split'
    if kind == 'split':
        if len(before) != 1 or len(after) != 2:
            raise ValueError('Invalid split arity')
        for index, name in enumerate(LEGS):
            if index == leg:
                if before[0][name] != [left + right for left, right in zip(after[0][name], after[1][name])]:
                    raise ValueError('Split sum mismatch')
            elif before[0][name] != after[0][name] or before[0][name] != after[1][name]:
                raise ValueError('Split shared-factor mismatch')
    elif kind == 'scale':
        other = move['OtherLeg']
        numerator, denominator = move['Numerator'], move['Denominator']
        if len(before) != 1 or len(after) != 1 or other not in range(3) or other == leg or not numerator or not denominator:
            raise ValueError('Invalid scale')
        for index, name in enumerate(LEGS):
            for original, changed in zip(before[0][name], after[0][name]):
                if index == leg:
                    valid = changed * denominator == original * numerator
                elif index == other:
                    valid = changed * numerator == original * denominator
                else:
                    valid = changed == original
                if not valid:
                    raise ValueError('Scale ratio mismatch')
    elif kind == 'flip':
        numerator, denominator = move['Numerator'], move['Denominator']
        if len(before) != 2 or len(after) != 2 or not denominator:
            raise ValueError('Invalid flip arity or parameter')
        shared, input_leg, output_leg = LEGS[leg], LEGS[(leg + 1) % 3], LEGS[(leg + 2) % 3]
        if not (before[0][shared] == before[1][shared] == after[0][shared] == after[1][shared]):
            raise ValueError('Flip shared-factor mismatch')
        if before[0][output_leg] != after[0][output_leg] or before[1][input_leg] != after[1][input_leg]:
            raise ValueError('Flip changed a fixed factor')
        for coordinate in range(16):
            if (after[0][input_leg][coordinate] - before[0][input_leg][coordinate]) * denominator != numerator * before[1][input_leg][coordinate]:
                raise ValueError('Flip input mismatch')
            if (before[1][output_leg][coordinate] - after[1][output_leg][coordinate]) * denominator != numerator * before[0][output_leg][coordinate]:
                raise ValueError('Flip output mismatch')
    elif kind in ('drop-zero', 'insert-zero'):
        removed, added = (before, after) if kind == 'drop-zero' else (after, before)
        if len(removed) != 1 or added or not is_zero(removed[0]):
            raise ValueError('Invalid zero-term move')
    else:
        raise ValueError('Unknown move')


def verify(certificate):
    if certificate['Version'] != 1 or certificate['Side'] != 4 or certificate['Grid'] != 512:
        raise ValueError('Unsupported certificate')
    grid = certificate['Grid']
    capacity = certificate['Bounds']['MaximumTerms']
    magnitude = certificate['Bounds']['MaximumMagnitude']
    denominator_bound = certificate['Bounds']['MaximumDenominator']
    if not 1 <= capacity <= 8192 or not 1 <= magnitude <= 64 or denominator_bound not in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        raise ValueError('Unsupported bounds')
    peak_units = 0
    peak_denominator = 1

    def inspect(terms):
        nonlocal peak_units, peak_denominator
        for term in terms:
            for name in LEGS:
                if len(term[name]) != 16:
                    raise ValueError('Factor shape mismatch')
                for value in term[name]:
                    if type(value) is not int or abs(value) > grid * magnitude:
                        raise ValueError('Coefficient outside bound')
                    peak_units = max(peak_units, abs(value))
                    denominator = Fraction(value, grid).denominator
                    if denominator > denominator_bound:
                        raise ValueError('Coefficient denominator outside bound')
                    peak_denominator = max(peak_denominator, denominator)

    def check_endpoint(terms):
        inspect(terms)
        CHECK({'Side': 4, 'Terms': [{name: [Fraction(value, grid) for value in term[name]] for name in LEGS} for term in terms]})

    check_endpoint(certificate['Initial'])
    current = Counter(key(term) for term in certificate['Initial'])
    count = peak_terms = len(certificate['Initial'])
    if count > capacity:
        raise ValueError('Initial term bound exceeded')
    for move in certificate['Moves']:
        before, after = move['Before'], move['After']
        inspect(before + after)
        validate_rule(move)
        tensor_delta(before, after)
        removed = Counter(key(term) for term in before)
        if any(current[term] < amount for term, amount in removed.items()):
            raise ValueError('Move consumes missing terms')
        current.subtract(removed)
        current.update(key(term) for term in after)
        count += len(after) - len(before)
        if count > capacity:
            raise ValueError('Temporary term bound exceeded')
        peak_terms = max(peak_terms, count)
    if +current != Counter(key(term) for term in certificate['Target']):
        raise ValueError('Endpoint multiset mismatch')
    check_endpoint(certificate['Target'])
    return {'verified': True, 'moves': len(certificate['Moves']), 'peak_terms': peak_terms,
            'maximum_absolute_coefficient': str(Fraction(peak_units, grid)), 'maximum_denominator': peak_denominator}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    path = args.directory / 'certificate.json'
    data = path.read_bytes()
    certificate = json.loads(data)
    started = time.perf_counter()
    report = verify(certificate)
    best_path = args.directory / 'best.json'
    if best_path.exists():
        CHECK(json.loads(best_path.read_text()))
    if certificate['Moves']:
        corrupt = json.loads(json.dumps(certificate['Moves'][0]))
        changed = (corrupt['After'] or corrupt['Before'])[0]
        for name in LEGS:
            changed[name][0] += 1
        try:
            validate_rule(corrupt)
            tensor_delta(corrupt['Before'], corrupt['After'])
        except ValueError:
            pass
        else:
            raise ValueError('Corrupted move accepted')
    report.update({'corrupted_move_rejected': bool(certificate['Moves']), 'seconds': time.perf_counter() - started,
                   'certificate_sha256': hashlib.sha256(data).hexdigest(),
                   'scope': 'Exact integer tensor deltas for every move; Fraction checks for both complete endpoints; bounds and legal move rules checked'})
    temporary = args.directory / 'independent-verification.tmp'
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(args.directory / 'independent-verification.json')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
