"""Sparse integer/rational arithmetic for the Rank47 correction equations."""

import json
from fractions import Fraction
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
TARGET = [(4*i+j, 4*j+k, 4*k+i) for i, j, k in product(range(4), repeat=3)]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def add(dest, key, value):
    value += dest.get(key, 0)
    if value:
        dest[key] = value
    else:
        dest.pop(key, None)


def accumulate(dest, scale, source):
    for key, value in source.items():
        add(dest, key, scale * value)


class Elimination:
    """Track column operations. A zero reduced column gives a kernel vector."""

    def __init__(self):
        self.pivots = {}

    def reduce(self, column, combination=None):
        work = column.copy()
        coeff = {} if combination is None else combination.copy()
        remainder = {}
        while work:
            h = min(work)
            if h not in self.pivots:
                remainder[h] = work.pop(h)
                continue
            pivot, weights = self.pivots[h]
            scale = -work[h]
            accumulate(work, scale, pivot)
            accumulate(coeff, scale, weights)
        return remainder, coeff

    def insert(self, column, combination=None):
        reduced, coeff = self.reduce(column, combination)
        if not reduced:
            return coeff
        h = min(reduced)
        x = reduced[h]
        # A symbolic pivot must supply its own exact inverse. In particular,
        # circuit.py only permits Laurent units, never a generic division.
        if isinstance(x, (int, Fraction)):
            scale = x if abs(x) == 1 else Fraction(1, x)
        else:
            scale = x.inverse()
        self.pivots[h] = ({k: v*scale for k, v in reduced.items()},
                          {k: v*scale for k, v in coeff.items()})
        return None


def rotate(t, n):
    return t[n:] + t[:n]


def orbit(t):
    return (t, rotate(t, 2), rotate(t, 1))


def reps(rows):
    return [row for i, row in enumerate(rows) if i % 9 < 3]


def repeat_orbits(rows):
    return [row for i in range(0, len(rows), 3)
            for term in orbit(rows[i:i+3]) for row in term]


# A row maps a coordinate to a polynomial. Each monomial is a sorted
# tuple of parameter indices. The empty tuple is the constant monomial.
def read(path=HERE.parent / "ExactBorder" / "border47.json", *, cyclic=True):
    doc = json.loads(path.read_bytes())
    model = {}
    for name, count in zip("XYWMDS", (99, 99, 99, 27, 27, 15)):
        rows = doc[name]
        check(len(rows) == count and all(len(r) == 16 and all(type(v) is int for v in r)
                                         for r in rows), f"Invalid {name}")
        model[name] = [{i: {(): v} for i, v in enumerate(row) if v} for row in rows]
        if cyclic and name != "S":
            check(repeat_orbits(reps(model[name])) == model[name], f"Noncyclic {name}")
    return model


def constant(p):
    check(not p or p.keys() == {()}, "Expected a constant")
    return p.get((), 0)


def columns(rows, cyclic=False):
    """Derivative of the sum of products, one column per scalar leg entry."""
    for r in range(len(rows)):
        base, leg = divmod(r, 3)
        b = rows[3*base + (leg+1) % 3]
        c = rows[3*base + (leg+2) % 3]
        for i in range(16):
            col = {}
            for j, k in product(b, c):
                key = rotate((i, j, k), -leg)
                for pos in orbit(key) if cyclic else (key,):
                    add(col, pos, constant(b[j]) * constant(c[k]))
            yield (r, i), col


def system(rows, cyclic=False):
    matrix, kernel = Elimination(), []
    for key, col in columns(rows, cyclic):
        dep = matrix.insert(col, {key: 1})
        if dep is not None:
            kernel.append(dep)
    return matrix, kernel


def vary(rows, kernel, offset=0):
    result = [{i: p.copy() for i, p in r.items()} for r in rows]
    for n, direction in enumerate(kernel, start=offset):
        for (r, i), c in direction.items():
            add(result[r].setdefault(i, {}), (n,), c)
    return result


def corrections(model, cyclic):
    def select(rows):
        return reps(rows) if cyclic else rows

    matrix, kernel = system(select(model["X"] + model["M"]), cyclic)
    adjusted = vary(select(model["W"] + model["D"]), kernel)
    if cyclic:
        adjusted = repeat_orbits(adjusted)
    return dict(model, W=adjusted[:99], D=adjusted[99:]), matrix, kernel


def multiply_into(dest, a, b, c):
    for (u, x), (v, y), (w, z) in product(a.items(), b.items(), c.items()):
        add(dest, tuple(sorted(u+v+w)), x*y*z)


def residual(model, degrees=range(7), groups=("XYW", "MD", "S"), positions=None):
    """Expand P(t) - t^2 T. An omitted position or monomial has coefficient zero."""
    result = {d: {} for d in degrees}
    for offset, names in enumerate(groups):
        blocks = [model[name] for name in names]
        for a, b, c in product(range(len(names)), repeat=3):
            d = offset + a + b + c
            if d not in result:
                continue
            dest = result[d]
            for r in range(0, len(blocks[0]), 3):
                u, v, w = blocks[a][r], blocks[b][r+1], blocks[c][r+2]
                if positions is None:
                    keys = product(u, v, w)
                else:
                    keys = ((i, j, k) for i, j, k in positions if i in u and j in v and k in w)
                for i, j, k in keys:
                    multiply_into(dest.setdefault((i, j, k), {}), u[i], v[j], w[k])
    if 2 in result:
        for key in TARGET:
            if positions is None or key in positions:
                add(result[2].setdefault(key, {}), (), -1)
    return {d: {k: p for k, p in t.items() if p} for d, t in result.items()}


def difference(tensor, a, b):
    delta = tensor.get(a, {}).copy()
    accumulate(delta, -1, tensor.get(b, {}))
    return delta


def transpose(tensor):
    by_monomial = {}
    for key, poly in tensor.items():
        for m, x in poly.items():
            by_monomial.setdefault(m, {})[key] = x
    return by_monomial
