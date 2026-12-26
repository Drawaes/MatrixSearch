"""Sample the bilinear correction variety and search finite specializations."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from exact import (TARGET, add, check, constant, read, residual,
                   system)
from first import bilinear
from search import OUTPUT


T = np.zeros((16, 16, 16), dtype=np.int64)
T[tuple(zip(*TARGET))] = 1


def value(c, p):
    return int(c.numerator) * pow(int(c.denominator), -1, p) % p


def tensor(f, p):
    return np.einsum("ri,rj,rk->ijk", *f.transpose(1, 0, 2), optimize=True) % p


def defect(f, p):
    return (T - tensor(f, p)) % p


def pivots(a, width, p):
    """In-place elimination, including any augmented right hand sides."""
    cols = []
    for j in range(width):
        n = len(cols)
        live = np.flatnonzero(a[n:, j])
        if not live.size:
            continue
        i = n + live[0]
        a[[i, n]] = a[[n, i]]
        a[n] = a[n]*pow(int(a[n, j]), -1, p) % p
        rows = np.flatnonzero(a[:, j])
        rows = rows[rows != n]
        a[rows] = (a[rows] - a[rows, j, None]*a[n]) % p
        cols.append(j)
    return cols


def sample(model, matrix, data, p, rng):
    extra, omit, keep, equations = data
    u = rng.integers(p, size=len(omit))
    a = np.zeros((len(equations), len(keep)), dtype=np.int64)
    for r, row in enumerate(equations):
        for i, j, c in row:
            a[r, j] += value(c, p)*u[i]
    a %= p
    original = a.copy()
    cols = pivots(a, len(keep), p)
    v = rng.integers(p, size=len(keep))
    v[cols] = 0
    v[cols] = (-a[:len(cols)] @ v) % p
    check(not np.any(original @ v % p), "Inconsistent bilinear sample")
    weights = np.zeros(len(extra), dtype=np.int64)
    weights[omit], weights[keep] = u, v
    y = [{i: poly.copy() for i, poly in row.items()} for row in model["Y"]]
    for w, direction in zip(weights, extra):
        for (r, i), c in direction.items():
            add(y[r].setdefault(i, {}), (), int(w)*value(c, p))
    trial = dict(model, Y=y)
    err = {k: constant(poly) for k, poly in residual(trial, [2])[2].items()}
    rem, delta = matrix.reduce(err)
    check(not any(value(c, p) for c in rem.values()), "Order two obstruction")
    wd = [{i: poly.copy() for i, poly in row.items()} for row in model["W"] + model["D"]]
    for (r, i), c in delta.items():
        add(wd[r].setdefault(i, {}), (), value(c, p))
    trial.update(W=wd[:99], D=wd[99:])
    check(all(value(constant(poly), p) == 0 for d in residual(trial, range(3)).values()
              for poly in d.values()), "Low-order replay failed")
    return trial, len(cols)


def evaluate(model, p, t):
    factors = []
    for offset, group in enumerate(("XYW", "MD", "S")):
        part = np.zeros((len(model[group[0]]), 16), dtype=np.int64)
        for degree, name in enumerate(group):
            for r, row in enumerate(model[name]):
                for i, poly in row.items():
                    part[r, i] += pow(t, degree, p)*value(constant(poly), p)
        part[::3] *= pow(t, offset-2, p)
        factors.append(part.reshape(-1, 3, 16))
    return np.concatenate(factors) % p


def solve_mode(f, p, axis, rng):
    # The exact mode problem has 16 RHSs and 47 columns. When inconsistent,
    # use a random maximal independent subsystem, then accept by full replay.
    b, c = [f[:, a] for a in range(3) if a != axis]
    pairs = (b[:, :, None]*c[:, None, :]).reshape(len(f), 256).T % p
    rhs = np.moveaxis(defect(f, p), axis, -1).reshape(256, 16)
    order = rng.permutation(256)
    augmented = np.column_stack((pairs, rhs))[order]
    cols = pivots(augmented, len(f), p)
    delta = augmented[:len(cols), len(f):]
    candidate = f.copy()
    candidate[cols, axis] = (candidate[cols, axis]+delta) % p
    if not np.any(augmented[len(cols):, len(f):]):
        # Apply a consistent solve atomically. A partial update may
        # temporarily clear a leg even when the final leg is nonzero.
        empty = ~candidate.any(axis=2).all(axis=1)
        if empty.any():
            # A shorter sum can be padded by splitting a surviving term.
            i = np.flatnonzero(~empty)[0]
            for j in np.flatnonzero(empty):
                candidate[i, axis] = candidate[i, axis]*pow(2, -1, p) % p
                candidate[j] = candidate[i]
        check(not defect(candidate, p).any(), "Inconsistent mode replay")
        f[:] = candidate
        return True
    # Each RHS affects disjoint entries, so accept gains fibre by fibre.
    after = (rhs - pairs[:, cols] @ delta) % p
    better = np.count_nonzero(after, axis=0) < np.count_nonzero(rhs, axis=0)
    for h in np.flatnonzero(better):
        saved = f[:, axis, h].copy()
        f[:, axis, h] = candidate[:, axis, h]
        if not np.all(f[:, axis].any(axis=1)):
            f[:, axis, h] = saved
    return False


def check_modes(p):
    # Each flattened pair in school multiplication has its own pivot.
    # Damage one full mode, recover it, then verify all 4096 coefficients.
    rng = np.random.default_rng(47)
    school = np.eye(16, dtype=np.int64)[np.array(TARGET)]
    for axis in range(3):
        f = school.copy()
        f[:, axis] = rng.integers(p, size=f[:, axis].shape)
        check(solve_mode(f, p, axis, rng) and np.array_equal(f, school), "Failed planted mode")


def sweep(f, p, rng):
    # All 16 entries of one leg can vote independently. Keep nonzero
    # factors even when the best unconstrained update would drop a term.
    error = defect(f, p)
    inv = np.array([0] + [pow(i, -1, p) for i in range(1, p)])
    for axis in rng.permutation(3):
        view = np.moveaxis(error, axis, 0)
        for r in rng.permutation(len(f)):
            b, c = [f[r, a] for a in range(3) if a != axis]
            pair = np.outer(b, c) % p
            live = pair != 0
            votes = view[:, live]*inv[pair[live]] % p
            counts = np.bincount((votes + p*np.arange(16)[:, None]).ravel(),
                                 minlength=16*p).reshape(16, p)
            delta = counts.argmax(axis=1)
            new = (f[r, axis]+delta) % p
            if not new.any():
                choices = np.flatnonzero(f[r, axis])
                gains = counts.max(axis=1)-counts[:, 0]
                i = choices[gains[choices].argmin()]
                delta[i] = 0
                new[i] = f[r, axis, i]
            f[r, axis] = new
            view[:] = (view - delta[:, None, None]*pair) % p
    check(np.array_equal(error, defect(f, p)), "Sweep replay failed")


def record(f, p, path):
    # Replay independently with Python integers in the trace convention.
    check(f.shape == (47, 3, 16) and np.all(f.any(axis=2)), "Malformed field sum")
    total = dict.fromkeys(TARGET, -1)
    for term in f.tolist():
        a, b, c = [{i: v for i, v in enumerate(row) if v} for row in term]
        for i, j, k in product(a, b, c):
            add(total, (i, j, k), a[i]*b[j]*c[k])
    errors = sum(v % p != 0 for v in total.values())
    check(errors == np.count_nonzero(defect(f, p)), "Field score mismatch")
    if path:
        path.mkdir(parents=True, exist_ok=True)
        (path / f"p{p}.json").write_text(json.dumps(dict(
            prime=p, errors=errors, factors=f.ravel().tolist())) + "\n")
    return errors


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--prime", nargs="+", type=int, choices=(7, 11, 13), default=[7, 11, 13])
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--save", type=Path)
    return parser


def main():
    args = options(__doc__).parse_args()
    check(args.trials > 0 and args.sweeps >= 0, "Invalid budget")
    model = read(OUTPUT)
    matrix, _ = system(model["X"] + model["M"])
    data = bilinear(model, matrix)
    for p in args.prime:
        check_modes(p)
        rng = np.random.default_rng([args.seed, p])
        best, ranks, starts, solved = None, [], 0, 0
        for trial in range(args.trials):
            base, rank = sample(model, matrix, data, p, rng)
            ranks.append(rank)
            for t in range(1, p):
                f = evaluate(base, p, t)
                if not np.all(f.any(axis=2)):
                    continue
                starts += 1
                # The original target stays fixed. Explore changes of
                # coordinates on alternating trials, then release all legs.
                if trial % 2:
                    for axis in range(3):
                        i, j = rng.choice(16, 2, replace=False)
                        f[:, axis, i] = (f[:, axis, i]+rng.integers(1, p)*f[:, axis, j]) % p
                for step in range(args.sweeps+1):
                    if step:
                        for axis in rng.permutation(3):
                            solved += solve_mode(f, p, axis, rng)
                        sweep(f, p, rng)
                    score = np.count_nonzero(defect(f, p))
                    if best is None or score < best[0]:
                        best = (score, f.copy(), trial, t)
                    if score == 0:
                        break
        check(best is not None, "No full starts")
        score, f, trial, t = best
        check(record(f, p, args.save) == score, "Invalid best")
        print(f"p={p} ranks={ranks} starts={starts} consistent={solved} "
              f"best={score} trial={trial} t={t}", flush=True)


if __name__ == "__main__":
    main()
