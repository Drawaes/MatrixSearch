"""Independent rank-47 searches with tied finite-group orbit coordinates."""

from itertools import combinations, permutations

import numpy as np

from exact import check
from prime import T, defect, diagnostics, independent, options, pivots, record, tensor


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
                labels = maps[h].min(axis=0)
                expanded = np.take_along_axis(labels[None], maps, axis=2)
                if len(np.unique(expanded, axis=0)) == size:
                    choices.append(h)
        check(choices, f"No realizable subgroup of index {size}")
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
        for attempt in range(256):
            values = rng.integers(1, p, size=(3, 16))
            if sparse and attempt < 32:
                for a in range(3):
                    choices = np.unique(labels[:, a])
                    keep = rng.choice(choices, min(2+attempt//8, len(choices)), replace=False)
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


def coordinates_for(patterns):
    offset = 0
    coordinates = []
    for labels in patterns:
        for a in range(3):
            for i in np.unique(labels[:, a]):
                coordinates.append((offset, a, labels[:, a] == i))
        offset += len(labels)
    return coordinates


def direction(f, item, p):
    start, axis, mask = item
    block = f[start:start+len(mask)]
    legs = [block[:, j] for j in range(3)]
    legs[axis] = mask.astype(np.int64)
    return np.einsum("ri,rj,rk->ijk", *legs, optimize=True) % p


def mode(f, coords, axis, p, rng, target=T, batch=0):
    """Exact tied mode solve. All 4096 equations include coset multiplicities."""
    items = [item for item in coords if item[1] == axis]
    columns = np.column_stack([direction(f, item, p).ravel() for item in items])
    rhs = (target-tensor(f, p)).ravel() % p
    # Proportional and repeated equations occur frequently. Exact duplicate
    # rows can be removed for solving. Score proposals on the full tensor.
    rows = np.unique(np.column_stack((columns, rhs)), axis=0)
    rng.shuffle(rows)
    piv = pivots(rows, len(items), p)
    consistent = not rows[len(piv):, -1].any()
    trial = f.copy()
    for j, k in enumerate(piv):
        start, _, mask = items[k]
        block = trial[start:start+len(mask), axis]
        block[:] = (block+rows[j, -1]*mask) % p
    check(np.array_equal((target-tensor(trial, p)).ravel() % p,
                         (rhs-columns[:, piv] @ rows[:len(piv), -1]) % p), "Tied mode mismatch")
    if consistent:
        check(np.array_equal(tensor(trial, p), target), "Tied exact solve failed")
    elif batch:
        from batch import shortlist
        limit = np.count_nonzero(rhs)
        if admissible(trial, p):
            limit = min(limit, np.count_nonzero(defect(trial, p)))
        for point, score in shortlist(columns, rhs[:, None], p, batch, rng):
            if score >= limit:
                break
            candidate = f.copy()
            for (start, _, mask), v in zip(items, point[:, 0]):
                block = candidate[start:start+len(mask), axis]
                block[:] = (block+v*mask) % p
            check(np.count_nonzero(defect(candidate, p)) == score, "CUDA orbit replay")
            if admissible(candidate, p):
                return candidate, False
    return trial, consistent


def check_modes(f, coords, p):
    # The same target must be recovered when an entire tied mode is lost.
    target = tensor(f, p)
    rng = np.random.default_rng(47)
    for a in range(3):
        damaged = f.copy()
        damaged[:, a] = 0
        solved, ok = mode(damaged, coords, a, p, rng, target)
        check(ok and np.array_equal(solved, f), "Planted orbit recovery")


def admissible(f, p):
    return f.any(axis=2).all() and independent(f, p) and min(totals(f, p)) >= 65


def improve(f, coordinates, p, rng):
    error = defect(f, p)
    inv = np.array([0] + [pow(i, -1, p) for i in range(1, p)])
    ranks = totals(f, p)
    # Try one entire orbit leg at a time. An update to leg a only
    # changes its own span and the two pair matrices containing it.
    groups = {}
    for index, (start, a, _) in enumerate(coordinates):
        groups.setdefault((start, a), []).append(index)
    for key in rng.permutation(list(groups)):
        start, a = key
        items = groups[start, a]
        length = len(coordinates[items[0]][2])
        old_block = f[start:start+length, a].copy()
        old_error = error
        old_rank = ranks[a]
        for index in rng.permutation(items):
            start, a, mask = coordinates[index]
            block = f[start:start+len(mask)]
            delta = direction(f, coordinates[index], p)
            live = delta != 0
            votes = np.bincount(error[live]*inv[delta[live]] % p, minlength=p)
            best = votes.argmax()
            if not best:
                continue
            old = block[:, a].copy()
            block[:, a] = (old + best*mask) % p
            if not block[:, a].any(axis=1).all():
                block[:, a] = old
                continue
            new_rank = ranks[a] + leg_rank(block[:, a], p) - leg_rank(old, p)
            # Retain a complete identity even at a smaller rank sum.
            if new_rank < min(65, ranks[a]) and votes[best]-votes[0] < np.count_nonzero(error):
                block[:, a] = old
                continue
            ranks[a] = new_rank
            error = (error-best*delta) % p
        if error is not old_error and error.any() and not independent(f, p):
            f[start:start+length, a] = old_block
            error = old_error
            ranks[a] = old_rank
    check(np.array_equal(defect(f, p), error), "Orbit sweep mismatch")


def main():
    parser = options(__doc__)
    parser.add_argument("--group", nargs="+", choices=PARTITIONS, default=list(PARTITIONS))
    args = parser.parse_args()
    check(0 <= args.gpu <= 131072 and args.trials > 0 and args.sweeps > 0, "Invalid budget")
    for name in args.group:
        for p in args.prime:
            rng = np.random.default_rng([args.seed, p, list(PARTITIONS).index(name)])
            best = None
            solves, escapes, skipped = 0, 0, 0
            for trial in range(args.trials):
                for attempt in range(40):
                    maps, patterns = designs(name, rng)
                    f = initialize(patterns, p, rng, sparse=trial % 2 == 1 and attempt < 24)
                    if admissible(f, p):
                        break
                else:
                    skipped += 1
                    continue
                coords = coordinates_for(patterns)
                if best is None:
                    check_modes(f, coords, p)
                score = np.count_nonzero(defect(f, p))
                for step in range(args.sweeps):
                    before = score
                    for a in rng.permutation(3):
                        proposal, solved = mode(f, coords, a, p, rng, batch=args.gpu)
                        solves += solved
                        new = np.count_nonzero(defect(proposal, p))
                        if solved:
                            # The independent pair columns determine a unique
                            # solution. A zero term can be padded after solving.
                            empty = ~proposal.any(axis=2).all(axis=1)
                            i = np.flatnonzero(~empty)[0]
                            for j in np.flatnonzero(empty):
                                proposal[i, a] = proposal[i, a]*pow(2, -1, p) % p
                                proposal[j] = proposal[i]
                            score, f = new, proposal
                            break
                        if new < score and admissible(proposal, p):
                            f, score = proposal, new
                    if score:
                        proposal = f.copy()
                        improve(proposal, coords, p, rng)
                        new = np.count_nonzero(defect(proposal, p))
                        if not new or admissible(proposal, p):
                            f, score = proposal, new
                    if best is None or score < best[0]:
                        ranks = validate(f, maps, p) if score else totals(f, p)
                        best = score, f.copy(), ranks, len(coords)
                    if not score:
                        break
                    if score >= before and step+1 < args.sweeps:
                        proposal = f.copy()
                        for j in rng.choice(len(coords), 3, replace=False):
                            start, a, mask = coords[j]
                            block = proposal[start:start+len(mask), a]
                            block[:] = (block+rng.integers(1, p)*mask) % p
                        if admissible(proposal, p):
                            f, score = proposal, np.count_nonzero(defect(proposal, p))
                            escapes += 1
                if not score:
                    break
            check(best is not None, "No independent orbit design")
            score, f, ranks, size = best
            path = args.save / name if args.save else None
            check(record(f, p, path) == score, "Invalid best")
            print(f"{name} p={p} variables={size} ranks={ranks} best={score} "
                  f"consistent={solves} escapes={escapes} skipped={skipped} {diagnostics(f, p)}", flush=True)


if __name__ == "__main__":
    main()
