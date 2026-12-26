"""Sample the bilinear correction variety and search finite specializations."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from exact import (TARGET, add, check, constant, read, residual,
                   system)
from anchor import GROUPS, anchor, cubic_system, residue as value, specialize_top
from first import COMMON, PAIRS, bilinear, family, verify_families
from search import OUTPUT


T = np.zeros((16, 16, 16), dtype=np.int64)
T[tuple(zip(*TARGET))] = 1


def tensor(f, p):
    return np.einsum("ri,rj,rk->ijk", *f.transpose(1, 0, 2), optimize=True) % p


def defect(f, p):
    return (T - tensor(f, p)) % p


def pivots(a, width, p):
    """In-place elimination, including any augmented right hand sides."""
    cols = []
    for j in range(width):
        n = len(cols)
        if n == len(a):
            break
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


def sample(model, matrix, data, p, rng, mask=63, sparse=False):
    extra, omit, keep, equations = data
    u = np.zeros(len(omit), dtype=np.int64)
    for a, b in COMMON.items():
        u[omit.index(a)] = u[omit.index(b)] = 0 if sparse else rng.integers(p)
    for bit, (a, b) in enumerate(PAIRS):
        if mask & (1 << bit):
            i, j = divmod(int(rng.integers(1, p*p)), p)
            if sparse:
                i, j = (1, 0) if rng.integers(2) else (0, 1)
            u[omit.index(a)] = (u[omit.index(a)]+i) % p
            u[omit.index(b)] = j
    a = np.zeros((len(equations), len(keep)), dtype=np.int64)
    for r, row in enumerate(equations):
        for i, j, c in row:
            a[r, j] += value(c, p)*u[i]
    a %= p
    original = a.copy()
    cols = pivots(a, len(keep), p)
    check(len(cols) == family(mask)[1], "Unexpected pair stratum rank")
    v = rng.integers(p, size=len(keep))
    if sparse:
        v.fill(0)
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
    for offset, group in enumerate(GROUPS if "Z" in model else ("XYW", "MD", "S")):
        part = np.zeros((len(model[group[0]]), 16), dtype=np.int64)
        for degree, name in enumerate(group):
            for r, row in enumerate(model[name]):
                for i, poly in row.items():
                    part[r, i] += pow(t, degree, p)*value(constant(poly), p)
        part[::3] *= pow(t, offset-2, p)
        factors.append(part.reshape(-1, 3, 16))
    return np.concatenate(factors) % p


def profile(f, p):
    spans, paired = [], []
    for a in range(3):
        spans.append(len(pivots(f[:, a].copy(), 16, p)))
        b, c = f[:, (a+1) % 3], f[:, (a+2) % 3]
        pairs = (b[:, :, None]*c[:, None, :]).reshape(len(f), 256).T % p
        paired.append(len(pivots(pairs, len(f), p)))
    return spans, paired


def independent(f, p):
    return profile(f, p) == ([16]*3, [len(f)]*3)


def restore(f, p, rng):
    """Repair a scratch candidate. Exact identities bypass the heuristic."""
    if not defect(f, p).any():
        return True
    for _ in range(4):
        for a in range(3):
            cols = pivots(f[:, a].copy(), 16, p)
            if len(cols) == 16:
                continue
            # Keep a basis of expensive rows intact. Missing coordinate
            # directions form a complement to the current row space.
            cost = np.prod(np.count_nonzero(np.delete(f, a, axis=1), axis=2), axis=1)
            order = np.argsort(-cost, kind="stable")
            rows = pivots(f[order, a].T.copy(), len(f), p)
            free = [i for k, i in enumerate(order) if k not in rows]
            for h, i in zip(sorted(set(range(16))-set(cols)), reversed(free)):
                f[i, a, h] = (f[i, a, h]+1) % p
        repaired = False
        for a in range(3):
            b, c = (a+1) % 3, (a+2) % 3
            pair = (f[:, b, :, None]*f[:, c, None, :]).reshape(len(f), 256).T % p
            cols = pivots(pair, len(f), p)
            # Only edit redundant products. Recheck all three matrices,
            # since a single edit can affect two of them.
            for i in sorted(set(range(len(f)))-set(cols)):
                axis = b if rng.integers(2) else c
                empty = np.flatnonzero(f[i, axis] == 0)
                if empty.size == 0:
                    return False
                f[i, axis, rng.choice(empty)] = 1
                repaired = True
        if not repaired:
            return True
    return independent(f, p)


def diagnostics(f, p):
    error = defect(f, p)
    misses = int(np.count_nonzero(error[T == 1]))
    ranks = [len(pivots(np.moveaxis(error, a, 0).reshape(16, 256).copy(), 256, p)) for a in range(3)]
    spans, paired = profile(f, p)
    return dict(missed=misses, extra=int(np.count_nonzero(error))-misses,
                spans=spans, paired=paired, residualRanks=ranks)


def solve_mode(f, p, axis, rng, batch=0):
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
    if batch:
        from batch import shortlist
        for point, score in shortlist(pairs, rhs, p, batch, rng):
            if score >= np.count_nonzero(rhs):
                break
            new = (f[:, axis]+point) % p
            if new.any(axis=1).all():
                proposal = f.copy()
                proposal[:, axis] = new
                check(np.count_nonzero(defect(proposal, p)) == score, "CUDA fibre replay")
                if independent(proposal, p):
                    f[:] = proposal
                    return False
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
    check(not errors or independent(f, p), "Deficient nonexact leader")
    if path:
        path.mkdir(parents=True, exist_ok=True)
        (path / f"p{p}.json").write_text(json.dumps(dict(
            prime=p, errors=errors, factors=f.ravel().tolist(), **diagnostics(f, p))) + "\n")
    return errors


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--prime", nargs="+", type=int, choices=(7, 11, 13), default=[7, 11, 13])
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--gpu", type=int, default=0, metavar="RESTARTS",
                        help="CUDA proposals per inconsistent mode (0 disables)")
    return parser


def main():
    parser = options(__doc__)
    parser.add_argument("--sparse", action="store_true", help="one active coordinate per pair, v zero")
    parser.add_argument("--families", nargs="+", type=int, default=range(64), metavar="MASK")
    args = parser.parse_args()
    check(0 <= args.gpu <= 131072 and args.trials > 0 and args.sweeps >= 0, "Invalid budget")
    model = read(OUTPUT)
    matrix, _ = system(model["X"] + model["M"])
    cubic = cubic_system(model)
    data = bilinear(model, matrix)
    verify_families(data)
    for p in args.prime:
        check_modes(p)
        check(anchor(model, cubic, p)[1] == 0, "Failed cubic control")
        best, starts, solved, rejected = None, 0, 0, 0
        results = []
        for mask in args.families:
            dimension, rank = family(mask)
            for trial in range(args.trials):
                scores = []
                rng = np.random.default_rng([args.seed, p, mask, trial])
                raw, _ = sample(model, matrix, data, p, rng, mask, args.sparse)
                base, obstruction = anchor(raw, cubic, p)
                for t in range(1, p):
                    f = evaluate(base, p, t)
                    if not f.any(axis=2).all() or not restore(f, p, rng):
                        rejected += 1
                        continue
                    starts += 1
                    score = np.count_nonzero(defect(f, p))
                    for _ in range(args.sweeps):
                        if score == 0:
                            break
                        # Commit a whole mode pass or a whole voting pass
                        # only after repairing and checking all six ranks.
                        for mode_pass in (True, False):
                            proposal = f.copy()
                            if mode_pass:
                                for axis in rng.permutation(3):
                                    if solve_mode(proposal, p, axis, rng, args.gpu):
                                        solved += 1
                                        break
                            else:
                                sweep(proposal, p, rng)
                            if not restore(proposal, p, rng):
                                continue
                            new = np.count_nonzero(defect(proposal, p))
                            if new <= score:
                                f, score = proposal, new
                            if not score:
                                break
                    scores.append(int(score))
                    if best is None or score < best[0]:
                        best = (score, f.copy(), trial, mask, t, base)
                results.append(dict(mask=mask, dimension=dimension, rank=rank, trial=trial,
                                    cubic=obstruction, starts=len(scores), best=min(scores, default=None)))
        check(best is not None, "No full starts")
        score, f, trial, mask, t, base = best
        series = specialize_top(base, f, p, t)
        check(np.array_equal(evaluate(series, p, t), f), "Series replay failed")
        check(record(f, p, args.save) == score, "Invalid best")
        if args.save:
            (args.save / f"families-p{p}.json").write_text(json.dumps(results)+"\n")
        print(f"p={p} masks={len(args.families)} starts={starts} rejected={rejected} "
              f"consistent={solved} best={score} family={mask} trial={trial} t={t} "
              f"{diagnostics(f, p)}", flush=True)


if __name__ == "__main__":
    main()
