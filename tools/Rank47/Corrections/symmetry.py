"""Independent rank-47 searches with tied finite-group orbit coordinates."""

from itertools import combinations, permutations

import numpy as np

from exact import check
from prime import T, defect, options, pivots, record


PARTITIONS = {"D4": [8]*5+[4, 2, 1], "A4": [12]*3+[6, 3, 1, 1],
              "S3xC2": [12]*3+[6, 3, 2]}


def group(name):
    # Independently permuting the three contracted 4-dimensional indices
    # preserves tr(ABC). Elements store inverse images for array indexing.
    if name == "D4":
        left = [tuple((a*i+b) % 4 for i in range(4)) for a in (1, -1) for b in range(4)]
        elements = [(g, g, g) for g in left]
    elif name == "A4":
        elements = [(g, g, g) for g in permutations(range(4))
                    if sum(g[i] > g[j] for i, j in combinations(range(4), 2)) % 2 == 0]
    else:
        elements = [(g+(3,), g+(3,), h) for g in permutations(range(3))
                    for h in ((0, 1, 2, 3), (1, 0, 3, 2))]
    maps = np.array([[[4*g[a][i//4]+g[(a+1) % 3][i % 4] for i in range(16)]
                      for a in range(3)] for g in elements])
    lookup = {g.tobytes(): i for i, g in enumerate(maps)}
    table = np.array([[lookup[np.take_along_axis(h, g, axis=1).tobytes()] for h in maps]
                      for g in maps])
    check(np.all(maps[0] == np.arange(16)), "Identity must be first")
    for g in maps:
        check(np.array_equal(T[np.ix_(*g)], T), "Invalid tensor symmetry")
    return maps, table


def designs(name, rng):
    maps, table = group(name)
    order = len(maps)
    result = []
    for size in PARTITIONS[name]:
        check(order % size == 0, "Invalid orbit size")
        choices = []
        for rest in combinations(range(1, order), order//size-1):
            h = np.array([0, *rest])
            if np.isin(table[np.ix_(h, h)], h).all():
                choices.append(h)
        h = choices[rng.integers(len(choices))]
        # Label each stabilizer orbit on a leg by one scalar variable,
        # then expand a single representative over the left cosets.
        labels = maps[h].min(axis=0)
        representatives = np.unique(table[:, h].min(axis=1))
        result.append(np.take_along_axis(labels[None], maps[representatives], axis=2))
        check(len(result[-1]) == size, "Incorrect coset count")
    return maps, result


def signatures(f, p):
    # Distinct rank-one products, including scalar weights.
    x = f.copy()
    for axis in (0, 1):
        for row in x:
            i = np.flatnonzero(row[axis])[0]
            scale = int(row[axis, i])
            row[axis] = row[axis]*pow(scale, -1, p) % p
            row[2] = row[2]*scale % p
    return {r.tobytes() for r in x}


def leg_rank(rows, p):
    return sum(len(pivots(row.reshape(4, 4).copy(), 4, p)) for row in rows)


def totals(f, p):
    return [leg_rank(f[:, a], p) for a in range(3)]


def validate(f, maps, p):
    keys = signatures(f, p)
    check(len(keys) == 47, "Short or duplicate orbit")
    for g in maps:
        check(signatures(np.take_along_axis(f, g[None], axis=2), p) == keys, "Broken orbit")
    return totals(f, p)


def initialize(patterns, p, rng, sparse):
    parts = []
    for labels in patterns:
        for _ in range(256):
            values = rng.integers(1, p, size=(3, 16))
            if sparse:
                for a in range(3):
                    choices = np.unique(labels[:, a])
                    keep = rng.choice(choices, min(2, len(choices)), replace=False)
                    values[a, ~np.isin(np.arange(16), keep)] = 0
            else:
                values[rng.random((3, 16)) < .55] = 0
            block = np.take_along_axis(values[None], labels, axis=2)
            if block.any(axis=2).all() and len(signatures(block, p)) == len(block):
                parts.append(block)
                break
        else:
            raise ValueError("Could not initialize full orbit")
    return np.concatenate(parts)


def improve(f, patterns, p, rng):
    error = defect(f, p)
    offset = 0
    coordinates = []
    for labels in patterns:
        for a in range(3):
            for i in np.unique(labels[:, a]):
                coordinates.append((offset, a, labels[:, a] == i))
        offset += len(labels)
    inv = np.array([0] + [pow(i, -1, p) for i in range(1, p)])
    ranks = totals(f, p)
    for index in rng.permutation(len(coordinates)):
        start, a, mask = coordinates[index]
        block = f[start:start+len(mask)]
        legs = [block[:, j] for j in range(3)]
        legs[a] = mask.astype(np.int64)
        # This is the exact change for a unit step. Each tied scalar
        # appears on just one leg per product, so no cross terms arise.
        delta = np.einsum("ri,rj,rk->ijk", *legs, optimize=True) % p
        live = delta != 0
        votes = np.bincount(error[live]*inv[delta[live]] % p, minlength=p)
        best = votes.argmax()
        if not best:
            continue
        old = block[:, a].copy()
        block[:, a] = (old + best*mask) % p
        if not block[:, a].any(axis=1).all() or len(signatures(f, p)) < 47:
            block[:, a] = old
            continue
        new_rank = ranks[a] + leg_rank(block[:, a], p) - leg_rank(old, p)
        # Retain a complete identity even at a smaller rank sum.
        if new_rank < min(65, ranks[a]) and votes[best]-votes[0] < np.count_nonzero(error):
            block[:, a] = old
            continue
        ranks[a] = new_rank
        error = (error-best*delta) % p
    check(np.array_equal(defect(f, p), error), "Orbit sweep mismatch")
    return len(coordinates)


def main():
    parser = options(__doc__)
    parser.add_argument("--group", nargs="+", choices=PARTITIONS, default=list(PARTITIONS))
    args = parser.parse_args()
    check(args.trials > 0 and args.sweeps > 0, "Invalid budget")
    for name in args.group:
        for p in args.prime:
            rng = np.random.default_rng([args.seed, p, list(PARTITIONS).index(name)])
            best = None
            for trial in range(args.trials):
                maps, patterns = designs(name, rng)
                f = initialize(patterns, p, rng, sparse=trial % 2 == 1)
                for _ in range(args.sweeps):
                    size = improve(f, patterns, p, rng)
                    ranks = validate(f, maps, p)
                    score = np.count_nonzero(defect(f, p))
                    if score and min(ranks) < 65:
                        continue
                    if best is None or score < best[0]:
                        best = score, f.copy(), ranks, size
            if best is None:
                print(f"{name} p={p} no nonsaturated survivor")
                continue
            score, f, ranks, size = best
            path = args.save / name if args.save else None
            check(record(f, p, path) == score, "Invalid best")
            print(f"{name} p={p} variables={size} ranks={ranks} best={score}", flush=True)


if __name__ == "__main__":
    main()
