"""Exact coupled leading-space and tail refits for the order-two chart."""

from collections import Counter
from itertools import product
from random import Random

from exact import (Elimination, TARGET, accumulate, add, check, columns,
                   constant, residual, transpose, vary)
from lift import changes


def motion(change, x, maps):
    """Induced displacement in the three Grassmannian tangent spaces."""
    result = {}
    for (a, i, j), c in change.items():
        for r in range(a, len(x), 3):
            if j in x[r]:
                for h, v in maps[a][i].items():
                    add(result, (r, h), c*constant(x[r][j])*v)
    return result


def linearize(model, maps):
    # In the pulled-back frame the equation is
    # J(X,M)(W,D) + Q(X,Y) + F(S) = (I+L0)(I+L1)(I+L2)T.
    # Include all 1584 Y entries and all 432 M entries, with R1 as
    # additional rows. This admits changes of M compensated by Y.
    x = model["X"]
    fit = Elimination()
    for key, col in columns(x + model["M"]):
        fit.insert({(2, *k): c for k, c in col.items()}, {key: 1})
    for key, col in columns(model["S"]):
        fit.insert({(2, *k): c for k, c in col.items()}, {("S", *key): 1})
    variables = [(name, r, i) for name in "YM" for r in range(len(model[name])) for i in range(16)]
    varied = dict(model)
    for name, offset in (("Y", 0), ("M", 1584)):
        varied[name] = vary(model[name], [{(r, i): 1} for n, r, i in variables if n == name], offset)
    equations = residual(varied, [1, 2])
    matrices = {d: transpose(rows) for d, rows in equations.items()}
    for i, key in enumerate(variables):
        fit.insert({(d, *k): c for d, mat in matrices.items()
                    for k, c in mat.get((i,), {}).items()}, {key: 1})

    frames = list(changes())
    target, stabilizer = Elimination(), Elimination()
    for key, col in frames:
        relation = target.insert(col, {key: 1})
        if relation is not None:
            stabilizer.insert(motion(relation, x, maps))
    gauge = len(stabilizer.pivots)
    # Put transformations preserving each leading space first. Elimination
    # then exposes the moving directions modulo these and Stab(T).
    moving, controls = [], []
    for key, col in sorted(frames, key=lambda entry: bool(motion({entry[0]: 1}, x, maps))):
        relation = fit.insert({(2, *k): v for k, v in col.items()}, {("L", *key): -1})
        if relation is None:
            continue
        frame = {k[1:]: v for k, v in relation.items() if k[0] == "L"}
        displacement = motion(frame, x, maps)
        if stabilizer.insert(displacement) is None:
            moving.append(relation)
        elif displacement:
            controls.append(relation)
    print(f"coupled Y=1584 M=432 S=240 frame=768 rank={len(fit.pivots)} "
          f"stabilizer_motion={gauge} independent_motion={len(moving)}", flush=True)
    return fit, moving, controls


def pullback(frame):
    target = dict.fromkeys(TARGET, 1)
    inverses = []
    for mode in range(3):
        inverse = Elimination()
        image = target.copy()
        for j in range(16):
            col = {j: 1}
            for (axis, dest, src), v in frame.items():
                if axis != mode or src != j:
                    continue
                add(col, dest, v)
                for h, c in target.items():
                    if h[mode] == j:
                        add(image, h[:mode]+(dest,)+h[mode+1:], v*c)
            inverse.insert(col, {j: -1})
        if len(inverse.pivots) != 16:
            return None, None
        inverses.append(inverse)
        target = image
    return target, inverses


def rebuild(model, weights):
    updated = {}
    frame = {}
    for key, c in weights.items():
        if key[0] == "L":
            frame[key[1:]] = c
        elif key[0] in ("Y", "M", "S"):
            updated.setdefault(key[0], {})[key[1:]] = c
        else:
            r, i = key
            updated.setdefault("W" if r < 99 else "D", {})[(r if r < 99 else r-99, i)] = c
    candidate = dict(model)
    for name, delta in updated.items():
        rows = [{i: p.copy() for i, p in row.items()} for row in model[name]]
        for (r, i), c in delta.items():
            add(rows[r].setdefault(i, {}), (), c)
            if not rows[r][i]:
                del rows[r][i]
        candidate[name] = rows
    return candidate, frame


def quotient_check(candidate, target, maps):
    # In the pulled-back frame the three leading spaces are unchanged.
    # Verify explicitly that the five projected tail products suffice.
    diff = target.copy()
    tail = residual(candidate, [0], groups=("S",))[0]
    for key, value in tail.items():
        add(diff, key, -constant(value))
    projected = {}
    for (i, j, k), value in diff.items():
        a, b, c = maps[0][i], maps[1][j], maps[2][k]
        for h, u, v in product(a, b, c):
            add(projected, (h, u, v), value*a[h]*b[u]*c[v])
    return not projected


def refit(model, maps, fit, weights, counts):
    # Refit at finite amplitude, with the base Jacobian as a chord step.
    # Only the full nonlinear replay can certify a direction.
    for step in range(4):
        candidate, frame = rebuild(model, weights)
        target, inverses = pullback(frame)
        if target is None:
            counts["singular"] += 1
            return
        low = residual(candidate, [1, 2])
        error = {(d, *k): constant(v) for d, rows in low.items() for k, v in rows.items()}
        for h in TARGET:
            add(error, (2, *h), 1)
        for h, v in target.items():
            add(error, (2, *h), -v)
        if not error:
            break
        rem, correction = fit.reduce(error)
        if rem:
            counts["unresolved"] += 1
            return
        accumulate(weights, 1, correction)
    else:
        counts["iteration_limit"] += 1
        return
    result = {}
    for name, rows in candidate.items():
        result[name] = []
        for r, row in enumerate(rows):
            rem, vector = inverses[r % 3].reduce({i: constant(v) for i, v in row.items()})
            check(not rem, "Singular frame")
            result[name].append({i: {(): c} for i, c in vector.items()})
    check(not any(residual(result, range(3)).values()), "Coupled replay failed")
    moved = set()
    for r, row in enumerate(result["X"]):
        image = {}
        for i, v in row.items():
            accumulate(image, constant(v), maps[r % 3][i])
        if image:
            moved.add(r % 3)
    counts[f"verified_{len(moved)}_modes"] += 1
    if len(moved) == 3:
        if quotient_check(candidate, target, maps):
            counts["projected_tail_verified"] += 1
            return result
        counts["projected_tail_failed"] += 1


def coupled(model, maps, trials, seed):
    fit, directions, controls = linearize(model, maps)
    counts = Counter()
    # Positive control. Cycle the four contracted indices in each mode.
    # This moves all three subspaces and preserves T by construction.
    control = {}
    for a in range(3):
        for j in range(16):
            control["L", a, j, j] = -1
            control["L", a, 4*((j//4+1) % 4)+(j+1) % 4, j] = 1
    check(refit(model, maps, fit, control, Counter()) is not None, "Frame control")
    rng = Random(seed)
    if not directions:
        print("Only stabilizer tangent motions. Testing finite refits as controls.")
        directions = controls
    for trial in range(trials if directions else 0):
        weights = {}
        if trial < min(trials//2, len(directions)):
            weights.update(directions[trial])
        else:
            for row in rng.sample(directions, min(len(directions), rng.randint(2, 4))):
                accumulate(weights, rng.choice((-1, 1)), row)
        candidate = refit(model, maps, fit, weights, counts)
        if candidate is not None:
            yield "order2", ("coupled", trial), candidate
    print("Coupled finite refits", dict(counts))
