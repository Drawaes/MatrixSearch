"""A compatible set of first-order coordinates for finite specialization."""

from exact import (Elimination, accumulate, add, check, read, residual, system, transpose,
                   vary)
from lift import normalize_first_order


# Each pair occurs in an unsolved quadratic. Dropping its first endpoint
# covers every such monomial. Disjointness certifies a minimum cover.
MATCHING = ((8, 19), (71, 25), (74, 26), (101, 32), (97, 39), (99, 40),
            (77, 65), (72, 47), (33, 48), (75, 53), (35, 84), (69, 90),
            (14, 55), (41, 92), (13, 46))


def bilinear(model, matrix):
    """Eliminate W,D. Index each surviving monomial by its two endpoints."""
    extra = normalize_first_order(model)
    trial = dict(model, Y=vary(model["Y"], extra))
    errors = {}
    for monomial, col in transpose(residual(trial, [2])[2]).items():
        rem, _ = matrix.reduce(col)
        for pos, coeff in rem.items():
            add(errors.setdefault(pos, {}), monomial, coeff)
    basis = Elimination()
    for poly in errors.values():
        basis.insert(poly)
    edges = {m for poly in errors.values() for m in poly}
    check((len(errors), len(basis.pivots), len(edges)) == (36, 24, 110),
          "Unexpected order-two consistency equations")
    omit = {i for i, _ in MATCHING}
    check(len(set(sum(MATCHING, ()))) == 30 and
          all(tuple(sorted(pair)) in edges for pair in MATCHING), "Invalid matching")
    check(all(len(m) == 2 and not omit.isdisjoint(m) for m in edges), "Uncovered monomial")
    keep = sorted(set(range(len(extra))) - omit)
    omit = sorted(omit)
    rows = []
    for poly, _ in basis.pivots.values():
        row = []
        for (a, b), c in poly.items():
            if a in keep:
                a, b = b, a
            row.append((omit.index(a), keep.index(b), c))
        rows.append(row)
    return extra, omit, keep, rows


def common_kernel(rows, omit):
    # A row with only one independent v form is always a multiple of
    # that form. Bound their combined rank and count the other rows.
    forms = Elimination()
    witness = Elimination()
    u = [-1, -3, 1, 2, 1, 2, -1, -1, 2, 1, 1, 2, -3, 1, 3]
    other = 0
    for row in rows:
        parts, sample = {}, {}
        for a, b, c in row:
            add(parts.setdefault(a, {}), b, c)
            add(sample, b, u[a]*c)
        witness.insert(sample)
        span = Elimination()
        for part in parts.values():
            span.insert(part)
        if len(span.pivots) == 1:
            forms.insert(next(iter(parts.values())))
        else:
            other += 1
    check(other + len(forms.pivots) == len(witness.pivots) == 15, "Unexpected generic rank")
    basis, directions = Elimination(), []
    for i, index in enumerate(omit):
        col = {(r, b): c for r, row in enumerate(rows) for a, b, c in row if a == i}
        dep = basis.insert(col, {index: 1})
        if dep is not None:
            directions.append(dep)
    check(len(directions) == 3, "Unexpected common kernel")
    return directions


def compatible(model, matrix, kernel, expanded=False):
    """Return Y directions and the induced linear/quadratic changes to W,D."""
    extra, omit, keep, equations = bilinear(model, matrix)
    active = [extra[i] for i in keep]
    check(len(active) == 99 and len(kernel) == 786, "Unexpected number of parameters")

    if expanded:
        for dep in common_kernel(equations, omit):
            direction = {}
            for k, c in dep.items():
                accumulate(direction, c, extra[k])
            active.append(direction)
        span = Elimination()
        for v in active:
            span.insert(v)
        check(len(span.pivots) == 102, "Dependent first-order directions")

    # Certify all parameters at once, including every mixed monomial.
    rows = vary(model["W"] + model["D"], kernel, offset=len(active))
    trial = dict(model, Y=vary(model["Y"], active), W=rows[:99], D=rows[99:])
    changes = {}
    for m, col in transpose(residual(trial, [2])[2]).items():
        rem, correction = matrix.reduce(col)
        check(not rem and 1 <= len(m) <= 2 and max(m) < len(active), "Inconsistent order two")
        changes[m] = correction
        for (r, i), coeff in correction.items():
            add(rows[r].setdefault(i, {}), m, coeff)
    check(not any(residual(trial, range(3)).values()), "Invalid compatible family")
    return active, changes


if __name__ == "__main__":
    model = read()
    matrices = system(model["X"] + model["M"])
    compatible(model, *matrices)
    compatible(model, *matrices, expanded=True)
    print("36 coordinates, 24 independent quadratics, 110 monomials.")
    print("Generic rank 15. Both 99 + 786 and 102 + 786 parameters preserve orders 0..2.")
