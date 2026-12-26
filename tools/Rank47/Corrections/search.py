"""Check the full correction spaces and search for a low-degree integer formula."""

import argparse
import json
from collections import Counter, defaultdict

from exact import (HERE, accumulate, check, constant, corrections, difference,
                   orbit, read, repeat_orbits, reps, residual)


OUTPUT = HERE / "reduced.json"
PAIR = ((4, 14, 5), (0, 14, 4))
FIXED = {k: {(): sign} for seed, sign in [
    ((2, 11, 4), 1), ((4, 11, 13), 1), ((6, 10, 11), 1), ((7, 10, 11), 1),
    ((6, 10, 15), -1), ((7, 10, 15), -1), ((10, 15, 12), -1)
] for k in orbit(seed)}


def verify_space(model, cyclic):
    varied, matrix, kernel = corrections(model, cyclic)
    size = (len(matrix.pivots), len(kernel))
    check(size == ((410, 262) if cyclic else (1230, 786)), "Unexpected linear system")
    low = residual(varied, range(4))
    check(not any(low[d] for d in range(3)), "Free directions changed the limit")
    cubic = low[3]
    check({k: p for k, p in cubic.items() if p.keys() == {()}} == FIXED,
          "Unexpected fixed cubic terms")
    for a, b, c in zip(orbit((4, 3, 15)), orbit((6, 11, 15)), orbit((7, 11, 15))):
        check(cubic[b] == cubic[c] and difference(cubic, a, b) == {(): 1},
              "Cubic support bound failed")
    tail = residual(varied, range(3, 7), positions=PAIR)
    delta = [difference(tail[d], *PAIR) for d in range(3, 7)]
    check(delta[:3] == [{}, {(): -1}, {}] and delta[3], "Finite test failed")
    print(f"{'Cyclic' if cyclic else 'Independent'}: {size[0]} pivots, {size[1]} free. "
          f"{len(FIXED)} fixed cubic entries, support >= 24. "
          f"Degree 6 difference has {len(delta[3])} monomials.")
    return varied


def constrain(pivots, equations):
    """Append affine equations. Pivot on the last variable, keeping constants free."""
    result = pivots.copy()
    for equation in equations:
        row = equation.copy()
        while row:
            h = max(row)
            if not h:
                return None
            check(len(h) == 1, "Expected linear constraints")
            if h not in result:
                check(abs(row[h]) == 1, "Expected a unit pivot")
                result[h] = {m: x*row[h] for m, x in row.items()}
                break
            accumulate(row, -row[h], result[h])
    return result


def patterns(w, y, pivots, r=0):
    # An unchanged leg per product prevents all contributions of degrees 5 and 6.
    if 3*r == len(w):
        yield pivots
        return
    for row in range(3*r, 3*r+3):
        if y[row]:
            continue
        branch = constrain(pivots, w[row].values())
        if branch is not None:
            yield from patterns(w, y, branch, r+1)


def substitute(rows, pivots):
    result = []
    for row in rows:
        out = {}
        for i, poly in row.items():
            p = poly.copy()
            while common := p.keys() & pivots.keys():
                h = max(common)
                accumulate(p, -p[h], pivots[h])
            if p:
                out[i] = p
        result.append(out)
    return result


def support_bound(quartic):
    # Entries with identical nonconstant parts and different constants
    # cannot vanish together, even over C.
    groups = defaultdict(Counter)
    for p in quartic.values():
        part = tuple(sorted((m, c) for m, c in p.items() if m))
        if part:
            groups[part][p.get((), 0)] += 1
    return len(quartic) - sum(max(group.values()) for group in groups.values())


def samples(quartic):
    yield {(): 1}
    # Try a single free coordinate that cancels an affine entry.
    roots = set()
    for p in quartic.values():
        if () in p and all(len(m) <= 1 for m in p):
            for m, c in p.items():
                if m and abs(c) == 1:
                    roots.add((m, -p[()] * c))
    for m, x in sorted(roots):
        yield {(): 1, m: x}


def evaluate(rows, values):
    result = []
    for row in rows:
        out = {}
        for i, poly in row.items():
            v = sum(c * values.get(m, 0) for m, c in poly.items())
            if v:
                out[i] = {(): v}
        result.append(out)
    return result


def search(model, varied):
    # Start from the supplied D, changing just the last representative's middle leg.
    d = reps(model["D"])
    d[7] = d[7].copy()
    d[7][10] = {(): -1}
    equations = []
    for row, target in zip(reps(varied["D"]), d):
        for i in sorted(row.keys() | target.keys()):
            eq = row.get(i, {}).copy()
            accumulate(eq, -1, target.get(i, {}))
            equations.append(eq)
    cubic = residual(dict(varied, D=repeat_orbits(d)), [3])[3]
    desired = {**FIXED, **{k: {(): 1} for k in orbit((4, 3, 15))}}
    for k in sorted(cubic.keys() | desired.keys()):
        eq = cubic.get(k, {}).copy()
        accumulate(eq, -1, desired.get(k, {}))
        equations.append(eq)
    pivots = constrain({}, equations)
    check(pivots is not None, "Cubic constraints inconsistent")
    best, score, bounds = None, None, []
    w = reps(varied["W"])
    for branch in patterns(w, reps(model["Y"]), pivots):
        family = dict(model, W=repeat_orbits(substitute(w, branch)), D=repeat_orbits(d))
        quartic = residual(family, [4])[4]
        bounds.append(support_bound(quartic))
        if score is not None and bounds[-1] >= score:
            continue
        for values in samples(quartic):
            candidate = dict(family, W=evaluate(family["W"], values))
            objective = len(residual(candidate, [4])[4])
            if score is None or objective < score:
                best, score = candidate, objective
    check(len(bounds) == 32, "Unexpected number of feasible patterns")
    check(best is not None and score == min(bounds), "Quartic bound not attained")
    check(residual(best, [3])[3] == desired, "Unexpected cubic support")
    print(f"{len(bounds)} feasible leg patterns. Minimum degree 4 support in this search: {score}.")
    return best


def encode(model):
    rows = {k: [[constant(r.get(i, {})) for i in range(16)] for r in block]
            for k, block in model.items()}
    check(all(x in (-1, 0, 1) for block in rows.values() for r in block for x in r),
          "Expected ternary factors")
    return json.dumps(rows, separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate reduced.json")
    args = parser.parse_args()
    model = read()
    cyclic = verify_space(model, True)
    verify_space(model, False)
    best = search(model, cyclic)
    result = residual(best)
    counts = [len(t) for t in result.values()]
    check(counts == [0, 0, 0, 24, 96, 0, 0], "Unexpected residual counts")
    check([difference(result[d], *PAIR) for d in range(3, 7)] == [{}, {(): -1}, {}, {}],
          "Unexpected finite difference")
    print(f"Reduced: {counts}. No exact specialization at nonzero t.")
    text = encode(best)
    if args.write:
        OUTPUT.write_text(text, encoding="ascii", newline="\n")
    check(OUTPUT.read_text(encoding="ascii") == text, "Stored formula differs from search")


if __name__ == "__main__":
    main()
