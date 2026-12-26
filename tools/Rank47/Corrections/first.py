"""A compatible set of first-order coordinates for finite specialization."""

from exact import (Elimination, add, check, read, residual, system, transpose,
                   vary)
from lift import normalize_first_order


# Each pair occurs in an unsolved quadratic. Dropping its first endpoint
# covers every such monomial. Disjointness certifies a minimum cover.
MATCHING = ((8, 19), (71, 25), (74, 26), (101, 32), (97, 39), (99, 40),
            (77, 65), (72, 47), (33, 48), (75, 53), (35, 84), (69, 90),
            (14, 55), (41, 92), (13, 46))


def compatible(model, matrix, kernel):
    """Return Y directions and the induced linear/quadratic changes to W,D."""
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
    active = [v for i, v in enumerate(extra) if i not in omit]
    check(len(active) == 99 and len(kernel) == 786, "Unexpected number of parameters")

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
    check(not any(residual(trial, range(3)).values()), "Invalid 885-parameter family")
    return active, changes


if __name__ == "__main__":
    model = read()
    compatible(model, *system(model["X"] + model["M"]))
    print("36 coordinates, 24 independent quadratics, 110 monomials.")
    print("15 disjoint pairs, 15 omitted coordinates. All 99 + 786 parameters preserve orders 0..2.")
