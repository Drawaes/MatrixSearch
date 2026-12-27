"""Exact projective incidence tests for the exported rank-48 curves."""

from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import lcm
from pathlib import Path

from intrinsic import elim


def trim(a):
    v = list(a)
    while v and not v[-1]:
        v.pop()
    return tuple(v)


def divide(a, b):
    rem = list(a)
    out = [0] * max(0, len(a) + 1 - len(b))
    while len(rem) >= len(b):
        pos = len(rem) - len(b)
        x = Fraction(rem[-1], b[-1])
        out[pos] = x
        for j, y in enumerate(b):
            rem[pos + j] -= x * y
        while rem and not rem[-1]:
            rem.pop()
    return trim(out), tuple(rem)


def common(polys):
    g = ()
    for x in polys:
        while x:
            g, x = x, divide(g, x)[1]
        if len(g) == 1:
            return (1,)
    return tuple(Fraction(x, g[-1]) for x in g)


def primitive(v):
    """Cancel scalar factors to keep the map to projective space regular."""
    g = common(v.values())
    assert g
    if g == (1,):
        return v
    u = {}
    for i, a in v.items():
        q, r = divide(a, g)
        assert not r
        u[i] = q
    s = lcm(*(x.denominator for a in u.values() for x in a))
    return {i: tuple(int(x * s) for x in a) for i, a in u.items()}


def wedge(u, v):
    result = {}
    for i, a in u.items():
        for j, b in v.items():
            if any(k in i for k in j):
                continue
            sign = (-1) ** sum(x > y for x in i for y in j)
            row = result.setdefault(tuple(sorted(i + j)), [])
            row.extend([0] * (len(a) + len(b) - 1 - len(row)))
            for k, x in enumerate(a):
                if x:
                    for h, y in enumerate(b):
                        row[k + h] += sign * x * y
    return {key: trim(row) for key, row in result.items() if any(row)}


def degree(v):
    return max(map(len, v.values())) - 1


def away_from_denominator(g, den):
    while len(g) > 1:
        overlap = common([g, den])
        if len(overlap) == 1:
            break
        g, r = divide(g, overlap)
        assert not r
    return g


def mul(x, y):
    row = [0] * (len(x) + len(y) - 1)
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            row[i + j] += a * b
    return trim(row)


def poles(path):
    # For each simple tensor the gcd of all numerator entries is the
    # product of the gcds of its two moving legs. Cancel only common
    # factors across every term in the same decomposition.
    den = trim(path["Den"])
    square = mul(den, den)
    numerators = []
    orders = []
    for t in range(48):
        legs = [[trim(v) for v in zip(*(m[a][t] for m in path["Num"]))] for a in (0, 1)]
        numerators.append(mul(*(common(leg) for leg in legs)))
        orders.append(sum(max(map(len, leg)) - 1 for leg in legs) - 2 * (len(den) - 1))
    divisor = common([square, *numerators])
    pole, rem = divide(square, divisor)
    assert not rem
    for numerator in numerators:
        extra, rem = divide(numerator, divisor)
        assert not rem and len(away_from_denominator(extra, pole)) == 1, "regular zero product"
    assert max(orders) > 0 or min(orders) == 0
    return pole, max(orders)


def main():
    data = json.loads(Path("src/RankAffine.json").read_bytes())
    ref = [{i: x for i, x in enumerate(row) if x} for row in data["Base"][0]]
    blocks = [b for b in combinations(range(48), 3) if len(elim([dict(ref[i]) for i in b])) == 2]
    assert len(blocks) == 16 and len(set(sum(blocks, ()))) == 48
    counts = Counter()
    assert len(data["MovingCurves"]) == 12
    for path in data["MovingCurves"]:
        den, inf = poles(path)
        lines = [
            primitive({(j,): trim(v) for j, v in enumerate(zip(*(m[0][t] for m in path["Num"]))) if any(v)})
            for t in range(48)
        ]
        planes = []
        lower = 0
        for i, j, k in blocks:
            u, v, w = lines[i], lines[j], lines[k]
            uv = wedge(u, v)
            assert uv and not wedge(uv, w)
            planes.append(primitive(uv))
            pairs = [(u, v), (u, w), (v, w)]
            minors = [wedge(x, y) for x, y in pairs]
            g = common(poly for m in minors for poly in m.values())
            lower += len(away_from_denominator(g, den)) > 1

        finite = away = infinity = 0

        for u, v in combinations(planes, 2):
            minors = wedge(u, v)
            assert minors
            g = common(minors.values())
            if len(g) > 1:
                finite += 1
                away += len(away_from_denominator(g, den)) > 1

            infinity += degree(minors) < degree(u) + degree(v)
        print(
            "fixed",
            "UVW"[path["Fixed"]],
            "index",
            path["Index"],
            "pair incidences finite",
            finite,
            "regular",
            away,
            "infinity",
            infinity,
            "pole order at infinity",
            inf,
        )
        counts.update(dict(finite=finite, infinity=infinity, regular=away, triples=lower))
        assert inf > 0 and lower == 0 and away == 0
    print("paths", len(data["MovingCurves"]), "block pairs", 120 * len(data["MovingCurves"]), dict(counts))


if __name__ == "__main__":
    main()
