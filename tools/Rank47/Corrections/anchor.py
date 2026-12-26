"""Keep the low orders of the series exact during field specialization."""

from exact import (Elimination, accumulate, add, check, columns, constant, residual)
from lift import changes


GROUPS = ("XYWZ", "MDE", "SU")


def cubic_system(model):
    # Z, E, U and the first-order action of arbitrary simultaneous frames
    # on the degree-two coefficient T. Retain a spanning column basis.
    matrix = Elimination()
    for key, col in columns(model["X"] + model["M"] + model["S"]):
        matrix.insert(col, {key: 1})
    for key, col in changes():
        matrix.insert(col, {key: 1})
    return matrix


def residue(c, p):
    return int(c.numerator)*pow(int(c.denominator), -1, p) % p


def anchor(model, matrix, p):
    cubic = {k: constant(v) for k, v in residual(model, [3])[3].items()}
    remainder, solution = matrix.reduce(cubic)
    frame = [{} for _ in range(3)]
    top = [{} for _ in range(141)]
    for key, c in solution.items():
        if len(key) == 2:
            r, i = key
            top[r][i] = {(): residue(c, p)}
        else:
            a, i, j = key
            frame[a][i, j] = residue(c, p)
    base = dict(model, Z=top[:99], E=top[99:126], U=top[126:])
    updated = {}
    for group in GROUPS:
        for degree, name in enumerate(group):
            rows = []
            for r, row in enumerate(base[name]):
                new = {i: v.copy() for i, v in row.items()}
                if degree:
                    prev = base[group[degree-1]][r]
                    for (i, j), c in frame[r % 3].items():
                        if j in prev:
                            accumulate(new.setdefault(i, {}), c, prev[j])
                rows.append(new)
            updated[name] = rows
    replay = residual(updated, range(4), GROUPS)
    difference = {h: constant(v) for h, v in replay[3].items()}
    accumulate(difference, -1, remainder)
    check(not any(residue(c, p) for c in difference.values()), "Cubic projection mismatch")
    check(all(not residue(constant(v), p) for d in range(3) for v in replay[d].values()),
          "Frame changed a lower order")
    return updated, sum(bool(residue(c, p)) for c in remainder.values())


def specialize_top(base, f, p, t):
    """Represent the finite point by changing only Z,E,U at the given t."""
    result = dict(base)
    offset = 0
    for m, group in enumerate(GROUPS):
        top = []
        for r in range(len(base[group[0]])):
            scale = pow(t, 2-m if r % 3 == 0 else 0, p)
            row = {i: scale*int(v) for i, v in enumerate(f[offset+r//3, r % 3]) if v}
            for d, name in enumerate(group[:-1]):
                for i, v in base[name][r].items():
                    add(row, i, -pow(t, d, p)*residue(constant(v), p))
            top.append({i: {(): v*pow(t, 1-len(group), p) % p} for i, v in row.items() if v % p})
        result[group[-1]] = top
        offset += len(top)//3
    low = residual(result, range(3), GROUPS)
    check(all(not residue(constant(v), p) for rows in low.values() for v in rows.values()),
          "Reconstructed series lost low orders")
    return result
