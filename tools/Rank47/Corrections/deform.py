"""Exact leading-space scan by pulling T back through elementary shears."""

import argparse
from collections import Counter
from itertools import product

from exact import (Elimination, TARGET, accumulate, add, check, columns, constant,
                   read, residual, system)
from lift import changes
from search import OUTPUT


def quotient(rows):
    span = Elimination()
    for row in rows:
        span.insert({i: constant(v) for i, v in row.items()})
    check(len(span.pivots) == 11, "Unexpected leading subspace")
    return [span.reduce({i: 1})[0] for i in range(16)]


def projected_ranks(target, maps):
    # Project two legs to kill every derivative of X. Each of 14
    # remaining products contributes at most one to this matrix rank.
    ranks = []
    for free in range(3):
        left, right = (free+1) % 3, (free+2) % 3
        cols = [{} for _ in range(16)]
        for pos, c in target.items():
            a, b = maps[left][pos[left]], maps[right][pos[right]]
            for i, j in product(a, b):
                add(cols[pos[free]], (i, j), c*a[i]*b[j])
        span = Elimination()
        for col in cols:
            span.insert(col)
        ranks.append(len(span.pivots))
    return tuple(ranks)


def shear(rows, mode, dest, src):
    result = []
    for r, row in enumerate(rows):
        new = {i: p.copy() for i, p in row.items()}
        if r % 3 == mode and src in row:
            accumulate(new.setdefault(dest, {}), 1, row[src])
        result.append({i: p for i, p in new.items() if p})
    return result


def adjust(rows, correction):
    result = [{i: p.copy() for i, p in row.items()} for row in rows]
    for (r, i), c in correction.items():
        add(result[r].setdefault(i, {}), (), c)
    return result


def combined(matrix, mode, x, maps):
    # For H = I-L on one mode, H.T is linear in L. Solve directly
    # for L.T + J(X,W) + J(M,D) + J(S,U) = 0 and apply H^-1.
    basis = Elimination()
    basis.pivots.update(matrix.pivots)
    for key, col in changes():
        if key[0] != mode:
            continue
        relation = basis.insert(col, {key: 1})
        if relation is None:
            continue
        change = {k: v for k, v in relation.items() if len(k) == 3}
        moved = False
        for row in x[mode::3]:
            image = {}
            for (_, i, j), c in change.items():
                if j in row:
                    accumulate(image, c*constant(row[j]), maps[mode][i])
            moved |= bool(image)
        if not moved:
            continue
        for sign in (1, -1):
            inverse = Elimination()
            for j in range(16):
                column = {j: 1}
                for (_, a, b), c in change.items():
                    if b == j:
                        add(column, a, -sign*c)
                inverse.insert(column, {j: -1})
            if len(inverse.pivots) != 16:
                continue
            solution = {k: sign*c for k, c in relation.items() if len(k) == 2}
            yield key, sign, inverse, solution


def transform(rows, mode, inverse):
    result = []
    for r, row in enumerate(rows):
        if r % 3 != mode:
            result.append(row)
        else:
            _, vector = inverse.reduce({i: constant(p) for i, p in row.items()})
            result.append({i: {(): c} for i, c in vector.items()})
    return result


def scan(model):
    x = model["X"]
    maps = [quotient(x[a::3]) for a in range(3)]
    # Count the actual stabilizer action on X, including any kernel.
    tangent, stabilizer, orbit = Elimination(), Elimination(), Elimination()
    deformations = []
    for key, col in changes():
        mode, dest, src = key
        action = {(r, dest): constant(row[src]) for r, row in enumerate(x)
                  if r % 3 == mode and src in row}
        orbit.insert(action)
        dep = tangent.insert(col, action)
        if dep is not None:
            stabilizer.insert(dep)
        if dest != src and maps[mode][dest] and action:
            deformations.append((key, col))
    print("GL action ranks on T, X and Stab(T) on X",
          len(tangent.pivots), len(orbit.pivots), len(stabilizer.pivots))
    target = dict.fromkeys(TARGET, 1)
    print("Original two-quotient ranks", projected_ranks(target, maps))
    first, _ = system(x)
    second, _ = system(x + model["M"])
    # Release one leg on every tail product. These changes are exactly
    # linear, including at finite amplitude. The other two legs stay fixed.
    def release(base, rows, offset):
        result = []
        for axis in range(3):
            trial = Elimination()
            trial.pivots.update(base.pivots)
            for (r, i), col in columns(rows):
                if r % 3 == axis:
                    trial.insert(col, {(offset+r, i): 1})
            result.append(trial)
        return result

    short = release(first, model["M"] + model["S"], 99)
    long = release(second, model["S"], 126)
    tail = {k: constant(v) for k, v in
            residual(model, [0], groups=("M",))[0].items()}
    for k, v in residual(model, [0], groups=("S",))[0].items():
        add(tail, k, constant(v))
    accumulate(tail, -1, target)
    counts = Counter()
    for key, col in deformations:
        # G = I + e_dest e_src^T, so G^-1 T = T - col.
        pulled = target.copy()
        accumulate(pulled, -1, col)
        counts["changed"] += 1
        if max(projected_ranks(pulled, maps)) <= 14:
            counts["order1_rank_pass"] += 1
            defect = tail.copy()
            accumulate(defect, 1, col)
            for axis, matrix in enumerate(short):
                rem, solution = matrix.reduce(defect)
                if rem:
                    continue
                counts["order1_solved"] += 1
                terms = adjust(x + model["M"] + model["S"], solution)
                yield "order1", (key, axis), shear(terms, *key)
        for axis, matrix in enumerate(long):
            rem, solution = matrix.reduce(col)
            if rem:
                continue
            wd = adjust(model["W"] + model["D"] + model["S"], solution)
            candidate = dict(model, W=wd[:99], D=wd[99:126], S=wd[126:])
            candidate = {k: shear(rows, *key) for k, rows in candidate.items()}
            check(not any(residual(candidate, range(3)).values()), "Failed pullback")
            counts["order2_solved"] += 1
            yield "order2", (key, axis), candidate
    for mode, axis in product(range(3), repeat=2):
        for key, sign, inv, solution in combined(long[axis], mode, x, maps):
            wd = adjust(model["W"] + model["D"] + model["S"], solution)
            candidate = dict(model, W=wd[:99], D=wd[99:126], S=wd[126:])
            candidate = {k: transform(rows, mode, inv) for k, rows in candidate.items()}
            check(not any(residual(candidate, range(3)).values()), "Invalid inverse transform")
            counts["combined"] += 1
            yield "order2", (key, sign, axis), candidate
    print("Changed subspaces and solved systems", dict(counts))


def specialize(model, t):
    factors = []
    for offset, group in enumerate(("XYW", "MD", "S")):
        for r, row in enumerate(model[group[0]]):
            values = {}
            for d, name in enumerate(group):
                for i, v in model[name][r].items():
                    add(values, i, constant(v)*t**(d+(offset if r % 3 == 0 else 0)))
            factors.append({i: {(): v} for i, v in values.items()})
    return factors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--coupled", type=int, metavar="TRIALS")
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    best = 4097
    model = read() if args.original else read(OUTPUT)
    if args.coupled is not None:
        from coupled import coupled
        check(args.coupled > 0, "Invalid trial count")
        maps = [quotient(model["X"][a::3]) for a in range(3)]
        candidates = coupled(model, maps, args.coupled, args.seed)
    else:
        candidates = scan(model)
    for kind, key, candidate in candidates:
        for t in ((1, -1) if kind == "order2" else (1,)):
            rows = specialize(candidate, t) if kind == "order2" else candidate
            value = residual({"A": rows}, [0], groups=("A",))[0]
            error = {k: constant(v) for k, v in value.items()}
            accumulate(error, -1, dict.fromkeys(TARGET, 1))
            if len(error) < best:
                best = len(error)
                print(kind, key, "t", t, "errors", best)
            if not error:
                print("Exact rational factors", rows)
                return


if __name__ == "__main__":
    main()
