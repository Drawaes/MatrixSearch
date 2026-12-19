from fractions import Fraction
from math import comb, gcd
from pathlib import Path
import json


def multiply(left, right):
    result = [Fraction(0)] * (len(left)+len(right)-1)
    for first, coefficient in enumerate(left):
        for second, other in enumerate(right):
            result[first+second] += coefficient*other
    return result


def lagrange_at_shift(width, selected, center):
    polynomial = [Fraction(1)]
    for node in range(1, width+1):
        if node != selected:
            polynomial = multiply(polynomial, [Fraction(center-node, selected-node), Fraction(1, selected-node)])
    return polynomial


def main():
    supports = {}
    for width in [12, 24]:
        support = set()
        for center in range(1, width+1):
            polynomials = [lagrange_at_shift(width, selected, center) for selected in range(1, width+1)]
            for selected, polynomial in enumerate(polynomials, 1):
                if polynomial[0] != int(selected == center):
                    raise ValueError('Separator constant term failed')
                for exponent, coefficient in enumerate(polynomial):
                    if coefficient:
                        support.add(exponent)
            for exponent in range(width):
                if sum(polynomial[exponent] for polynomial in polynomials) != int(exponent == 0):
                    raise ValueError('Partition of unity failed')
        supports[width] = sorted(support)
    first_degree, second_degree = 138, 66
    support_enclosure = [(0, exponent) for exponent in range(second_degree+1)]
    support_enclosure += [(first, second) for first in range(1, first_degree+1) for second in range(-second_degree, second_degree+1)]
    survivors = []
    collisions = 0
    for first_weight in range(1, 161):
        for second_weight in range(1, 161):
            if gcd(first_weight, second_weight) != 1:
                continue
            if second_weight <= first_degree and first_weight <= second_degree:
                collisions += 1
                continue
            projected = {first_weight*first+second_weight*second for first, second in support_enclosure}
            if 0 in {first_weight*first+second_weight*second for first, second in support_enclosure if (first, second) != (0, 0)}:
                raise ValueError('Projection collision test disagreed')
            survivors.append((len(projected), first_weight, second_weight, min(projected), max(projected)))
    for degree in range(1, 25):
        weights = [(-1)**(node-1)*comb(degree+1, node) for node in range(1, degree+2)]
        for exponent in range(degree+1):
            if sum(weight*node**exponent for node, weight in enumerate(weights, 1)) != int(exponent == 0):
                raise ValueError('Rational finite-difference extraction failed')
    result = {'one_orientation_separator_support': supports, 'first_stage_degree': first_degree, 'second_stage_degree': second_degree,
              'separate_evaluations': 139*67, 'composition_support': 'enclosure only: a=0,b=0..66; a=1..138,b=-66..66',
              'enclosure_reason': 'Second-stage Laurent maps on each global leg have exponents -22..22. Applying three maps to an arbitrary first-stage error gives -66..66; its constant first-stage coefficient has the second-stage polynomial support 0..66.',
              'projection_weight_range': 'coprime p,q in 1..160', 'rejected_weight_pairs': collisions,
              'best_enclosure_projection': min(survivors), 'rational_extraction_tests': 'all monomials through degree 24, exact integer binomial weights',
              'new_construction_verified': False, 'remaining_proof_obligation': 'Derive the actual composed two-stage bivariate support including all coordinate maps and auxiliary copies; the enclosure cannot certify a saving. No modified costs enter family search.'}
    Path('results/interpolation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
