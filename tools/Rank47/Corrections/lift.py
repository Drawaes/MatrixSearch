"""Can arbitrary power series with the same initial X, M, S reach degree four?"""

from itertools import product

from exact import (TARGET, Elimination, accumulate, add, check, columns, constant,
                   corrections, difference, multiply_into, read, repeat_orbits,
                   reps, residual, system, transpose, vary)
from search import OUTPUT


PAIR = ((2, 8, 13), (1, 4, 13))
CUBIC = (
    (1, 12, 10), (1, 4, 2), (1, 4, 13), (0, 2, 13), (13, 4, 13),
    (4, 8, 13), (4, 4, 13), (2, 4, 1), (2, 12, 1), (1, 9, 5), (1, 13, 5),
    (1, 4, 4), (2, 8, 4), (2, 8, 2), (2, 11, 13), (1, 6, 9), (2, 10, 9),
)


def changes(cyclic=False):
    """Columns for the first derivative of (I+tL) acting on each mode of T."""
    for mode in range(1 if cyclic else 3):
        for dest, src in product(range(16), repeat=2):
            col = {}
            for key in TARGET:
                for axis in range(3) if cyclic else (mode,):
                    if key[axis] == src:
                        pos = key[:axis] + (dest,) + key[axis+1:]
                        add(col, pos, 1)
            yield (mode, dest, src), col


def example(model):
    """Solve R3 = J(X,Z) + J(M,E) + L.T, then subtract all three contributions."""
    cubic = residual(model, [3])[3]
    matrix = Elimination()
    for key, col in columns(reps(model["X"] + model["M"]), cyclic=True):
        matrix.insert(col, {key: 1})
    for key, col in changes(cyclic=True):
        matrix.insert(col, {key: 1})
    remainder, solution = matrix.reduce({k: constant(p) for k, p in cubic.items()})
    check(not remainder, "Failed to lift the reduced formula through degree three")
    slopes = [{} for _ in range(42)]
    transform = {}
    for key, value in solution.items():
        if len(key) == 2:
            row, i = key
            slopes[row][i] = {(): value}
        else:
            _, dest, src = key
            transform[dest, src] = value

    # The solver returned negative weights. First include those for Z,E,
    # then apply the common linear map to every row in all three families.
    base = dict(model, Z=repeat_orbits(slopes[:33]), E=repeat_orbits(slopes[33:]))
    lifted = {}
    groups = ("XYWZH", "MDEF", "SUV")
    for group in groups:
        prev = [{} for _ in base[group[0]]]
        for name in group:
            rows = base.get(name, [{} for _ in prev])
            adjusted = []
            for row, old in zip(rows, prev):
                new = {i: p.copy() for i, p in row.items()}
                for (dest, src), v in transform.items():
                    if src in old:
                        accumulate(new.setdefault(dest, {}), v, old[src])
                adjusted.append({i: p for i, p in new.items() if p})
            lifted[name] = adjusted
            prev = rows
    result = residual(lifted, range(13), groups)
    check(not any(result[d] for d in range(4)) and len(result[4]) == 132,
          "Lift failed direct expansion")
    isolated = set(result[4]).difference(*(result[d] for d in range(5, 13)))
    witness = (0, 0, 2)
    check(witness in isolated and constant(result[4][witness]) == -1,
          "Expected a residual of exactly -t^4")
    print("Lifted example, degrees 0..12:", [len(t) for t in result.values()])
    print(f"Residual at {witness} is {constant(result[4][witness])} * t^4.")
    return lifted


def normalize_first_order(model):
    # The derivative of F(X)=0 under three arbitrary changes of basis lies
    # in ker J(X). Keep a complement. The inverse changes act on T below.
    _, kernel = system(model["X"])
    span = Elimination()
    for mode, dest, src in product(range(3), range(16), range(16)):
        span.insert({(r, dest): constant(row[src]) for r, row in enumerate(model["X"])
                     if r % 3 == mode and src in row})
    dimension = len(span.pivots)
    extra = [v for v in kernel if span.insert(v) is None]
    check((len(kernel), dimension, len(extra)) == (642, 528, 114),
          "Unexpected first-order decomposition")
    return extra


def general_series(model):
    series, matrix, kernel = corrections(model, cyclic=False)
    extra = normalize_first_order(model)
    series["Y"] = vary(model["Y"], extra, offset=len(kernel))
    low = residual(series, range(3))
    check(not low[0] and not low[1], "First-order normalization failed")
    rows = series["W"] + series["D"]
    for m, col in transpose(low[2]).items():
        # Solve the pivot equations symbolically. Ignoring the remaining
        # consistency equations enlarges the set tested for an obstruction.
        _, solution = matrix.reduce(col)
        for (r, i), v in solution.items():
            add(rows[r].setdefault(i, {}), m, v)

    # Include every further leg coefficient that can occur through degree 4.
    n = len(kernel) + len(extra)
    for group in ("XZH", "MEF", "SUV"):
        count = len(model[group[0]])
        for name in group[1:]:
            series[name] = [{i: {(n + 16*r + i,): 1} for i in range(16)}
                            for r in range(count)]
            n += 16 * count
    return series


def possible_changes():
    """Parametrize maps L whose first derivative on T vanishes on CUBIC."""
    matrix = Elimination()
    linear = {}
    free = 0
    for key, col in changes():
        check(col.get(CUBIC[0], 0) == 0, "Target can affect the first cubic coordinate")
        check(col.get(PAIR[0], 0) == col.get(PAIR[1], 0),
              "A second-order target change affects the pair")
        dep = matrix.insert({k: v for k, v in col.items() if k in CUBIC}, {key: 1})
        if dep is not None:
            for entry, v in dep.items():
                linear.setdefault(entry, {})[(free,)] = v
            free += 1
    return linear


def quadratic_target(linear, pos):
    # Choose the two modes acted on by L, leaving mode a unchanged.
    result = {}
    for key in TARGET:
        for a in range(3):
            if key[a] == pos[a]:
                b, c = (a+1) % 3, (a+2) % 3
                multiply_into(result, {(): 1}, linear.get((b, pos[b], key[b]), {}),
                              linear.get((c, pos[c], key[c]), {}))
    return result


def obstruction(model, middle_row=23):
    series = general_series(model)
    groups = ("XYWZH", "MDEF", "SUV")
    cubic = residual(series, [3], groups, positions=CUBIC)[3]
    # Only the first two entries can survive and they are opposites.
    # The target derivative is zero at the first, forcing both to vanish.
    check(cubic.keys() == set(CUBIC[:2]), "Unexpected cubic terms")
    p = cubic[CUBIC[0]]
    check(p == {m: -v for m, v in cubic[CUBIC[1]].items()}, "Cubic mismatch")
    quartic = residual(series, [4], groups, positions=PAIR)[4]
    delta = difference(quartic, *PAIR)
    expected = {(): -1}
    multiply_into(expected, {(): 1}, p, series["D"][middle_row][13])
    check(delta == expected, "Fourth-order product difference mismatch")
    linear = possible_changes()
    check(quadratic_target(linear, PAIR[0]) == quadratic_target(linear, PAIR[1]),
          "Quadratic target difference did not cancel")
    print(f"Degree 4 at {PAIR[0]} minus {PAIR[1]}: product difference -1, target difference 0.")


if __name__ == "__main__":
    source = read()
    reduced = read(OUTPUT)
    check(all(reduced[k] == source[k] for k in "XYMS"), "Unexpected reduced formula")
    example(reduced)
    obstruction(source)
