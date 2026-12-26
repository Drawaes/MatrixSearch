"""Exact local deformation checks on unions of dependent rank-48 triples."""

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from exact import Elimination, check, columns


SOURCE = Path(__file__).resolve().parents[3]/"results"/"orbit-rank48"/"best.json"


def rank(rows):
    basis = Elimination()
    for row in rows:
        basis.insert(row)
    return len(basis.pivots)


def jacobian(rows, p=101):
    # A full modular minor certifies the same lower bound over Q. Each
    # nonzero triple has two independent rescaling directions, so its
    # contribution to differential rank is at most 3*16-2.
    terms = [{i: {(): v.numerator*pow(v.denominator, -1, p) % p} for i, v in row.items()} for row in rows]
    pivots = {}
    for _, col in columns(terms):
        while col:
            h = min(col)
            v = col[h] % p
            if not v:
                del col[h]
            elif h not in pivots:
                inv = pow(v, -1, p)
                pivots[h] = {i: c*inv % p for i, c in col.items() if c % p}
                break
            else:
                for i, c in pivots[h].items():
                    col[i] = (col.get(i, 0)-v*c) % p
    return len(pivots)


def main():
    terms = json.loads(SOURCE.read_bytes())["Terms"]
    legs = [[{i: Fraction(v) for i, v in enumerate(term[key]) if Fraction(v)}
             for term in terms] for key in "UVW"]
    for a, leg in enumerate(legs):
        check(all(rank(pair) == 2 for pair in combinations(leg, 2)), "Dependent pair")
        triples = [ids for ids in combinations(range(48), 3) if rank([leg[i] for i in ids]) == 2]
        if a == 0:
            blocks = triples
            check(len(blocks) == 16 and len(set(sum(blocks, ()))) == 48, "Unexpected U triples")
        else:
            check(not triples, "Extra dependent triples")
    counts = Counter()
    for count in (2, 3):
        for group in combinations(blocks, count):
            ids = sum(group, ())
            u, v, w = [rank([leg[i] for i in ids]) for leg in legs]
            check(u == 2*count, "Leading planes intersect")
            if max(v, w) == len(ids):
                counts[count, "full leg"] += 1
            else:
                rows = [leg[i] for i in ids for leg in legs]
                dim = 46*len(ids)-jacobian(rows)
                counts[count, "excess nullity mod 101", dim] += 1
    check(counts == Counter({(2, "full leg"): 120, (3, "full leg"): 224,
                             (3, "excess nullity mod 101", 0): 336}), "Unexpected union ranks")
    print(dict(counts))


if __name__ == "__main__":
    main()
