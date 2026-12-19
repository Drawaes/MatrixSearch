import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'upstream/finite-extraction/supplement-shifted-chains/experiments/shifted_chain_certificates.py'
module_spec = importlib.util.spec_from_file_location('independent_upstream', SOURCE)
checker = importlib.util.module_from_spec(module_spec)
sys.modules[module_spec.name] = checker
module_spec.loader.exec_module(checker)


def certify(spec):
    result = checker.certificate(spec)
    stages = checker.backward_chain((1, spec['t']), checker.arity_list(spec))
    rows = checker.stage_data(stages, spec['N'], spec['k'])
    source, _ = checker.chain_ends(stages)
    factors_r = [(sum(source) - 1, 6 * spec['N'] * spec['k'])]
    factors_m = []
    for row in rows:
        factors_r.extend([(row['copies'], 6 * spec['k'] * row['stages']), (row['E'], row['stages'])])
        factors_m.append((row['M'], 6 * spec['k'] * row['stages']))
    result['decimal_digits_rStar'] = checker.decimal_digits(factors_r)
    result['decimal_digits_mStar'] = checker.decimal_digits(factors_m)
    result['B'] = f"{spec['t']}^(2*N*k) * product M(d,N)^(2*k*multiplicity)"
    result['factored_counts'] = {'rStar': 's^(6*N*k) * product (2*M-1)^(6*k*multiplicity) * (1+6*k*(M-1))^multiplicity', 'mStar': 'product M^(6*k*multiplicity)'}
    side_factors = checker.side_factors(spec['t'], rows, spec['N'], spec['k'])
    def logarithm(factors):
        value = checker.Interval.exact(0)
        for base, power in factors:
            value += checker.log_integer(base).times(power)
        return value
    log_a = logarithm(side_factors['A'])
    log_b = logarithm(side_factors['B'])
    log_r = logarithm(factors_r)
    log_m = logarithm(factors_m)
    bounds = checker.exponents(checker.log_counts(sum(source)-1, spec['t'], rows, spec['N'], spec['k']))
    result['natural_log_intervals'] = {name: value.decimal_strings() for name, value in [('A', log_a), ('B', log_b), ('rStar', log_r), ('mStar', log_m)]}
    if (log_b-log_a).lo >= checker.log_integer(2).hi:
        log_xi_upper = (log_r.times(2)+log_m+log_a.times(3)+checker.log_integer(54)).hi
        allowance = checker.Fraction(spec['target'])-bounds['p'].hi
        binary_exponent = (log_xi_upper / (allowance*checker.log_integer(2).lo)).__ceil__()+1
        result['seed_side_bound'] = {'form': '2^binary_exponent', 'binary_exponent': binary_exponent, 'justification': 'Pooled unrolling: Xi <= 54*rStar^2*mStar*A^3; Xi*n^p < n^target at this side. This is a conservative bound, not a materialized executable formula.'}
    result['spec'] = spec
    return result


def baseline():
    expected = [
        ('paper', [[4, 1244]], 11, 1118, '2.259999981185', 220050241735, 188482954057),
        ('improved-fixture', [[4, 1210], [9, 1], [3, 1], [5, 1]], 7, 1120, '2.259999816224', 212892550047, 182100513077),
    ]
    results = []
    for name, runs, ramp, power, phi, digits_r, digits_m in expected:
        spec = dict(name=name, target='2.26', t=1, runs=runs, ramp_R=ramp, N=28336, k=power)
        result = certify(spec)
        if (result['Phi']['upper'], result['decimal_digits_rStar'], result['decimal_digits_mStar']) != (phi, digits_r, digits_m):
            raise ValueError('baseline mismatch')
        broken = dict(spec, k=power-1)
        try:
            checker.certificate(broken)
        except checker.CertificateError:
            result['corrupted_power_rejected'] = True
        else:
            raise ValueError('corruption accepted')
        results.append(result)
    stages = checker.backward_chain((1, 1), [3, 2])
    counts = checker.exact_counts(stages, 3, 1)
    rows = checker.stage_data(stages, 3, 1)
    by_arity = {row['arity']: row for row in rows}
    if counts['A'] != 46656 or counts['B'] != 82944 or sum(stages[0][:2])-1 != 3:
        raise ValueError('two-stage fixture mismatch')
    if [by_arity[d]['M'] for d in [3, 2]] != [24, 12] or [by_arity[d]['E'] for d in [3, 2]] != [139, 67]:
        raise ValueError('sector fixture mismatch')
    bad_stage = list(stages[0])
    bad_stage[3] += 1
    try:
        checker.check_stage(*bad_stage)
    except checker.CertificateError:
        pass
    else:
        raise ValueError('corrupted stage accepted')
    return {'baselines': results, 'small_fixture': counts, 'corrupted_stage_rejected': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', nargs='?')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    started = time.perf_counter()
    if args.baseline:
        result = baseline()
    else:
        specs = json.loads(Path(args.input).read_text(encoding='utf-8-sig'))
        if isinstance(specs, dict) and 'spec' in specs:
            specs = specs['spec']
        result = [certify(spec) for spec in specs] if isinstance(specs, list) else certify(specs)
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp')
        temporary.write_text(text, encoding='utf-8')
        temporary.replace(target)
    print(json.dumps({'verified': True, 'seconds': time.perf_counter()-started, 'output': args.output}))


if __name__ == '__main__':
    main()
