"""Full deformation calculation over Q. Run from the repository root."""

from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import lcm
from jets import U, V, W, step, elim

base = [U, V, W]
N = 2304


def integers(row):
    s = lcm(*(v.denominator for v in row.values()))
    return {i: int(s * v) for i, v in row.items() if v}


def gauges():
    # A change of basis at a vertex acts by X on one leg and
    # by -X on the right of its predecessor.
    for a, i, j in product(range(3), range(4), range(4)):
        b = (a + 2) % 3
        row = {}
        for t, k in product(range(48), range(4)):
            row[a * 768 + 16 * t + 4 * i + k] = base[a][t][4 * j + k]
            row[b * 768 + 16 * t + 4 * k + j] = -base[b][t][4 * k + i]
        yield integers(row)
    for a, t in product(range(2), range(48)):
        yield integers(
            {
                b * 768 + 16 * t + i: v * sign
                for b, sign in [(a, 1), (2, -1)]
                for i, v in enumerate(base[b][t])
            }
        )


def triple(u, v, w):
    result = {}
    for rows in zip(u, v, w):
        if not all(any(r) for r in rows):
            continue
        terms = [[(i, x) for i, x in enumerate(r) if x] for r in rows]
        for (i, x), (j, y), (k, z) in product(*terms):
            h = 256 * i + 16 * j + k
            result[h] = result.get(h, 0) + x * y * z
    return result


def rhs(seq, n):
    total = {}
    for i in range(n):
        for j in range(n - i + 1):
            k = n - i - j
            if j >= n or k >= n:
                continue
            for h, x in triple(seq[i][0], seq[j][1], seq[k][2]).items():
                total[h] = total.get(h, 0) - 256 * x
    return total


def unpack(h):
    return [[[h.get(768 * a + 16 * t + j, 0) for j in range(16)] for t in range(48)] for a in range(3)]


def backsolve(piv, h):
    for i, row in sorted(piv.items(), reverse=True):
        if i >= N:
            continue
        v = -sum(x * h[j] for j, x in row.items() if j in h)
        if v:
            h[i] = F(v, row[i])
    return h


def solve(mat, right):
    rows = [dict(row) for row in mat]
    scales = []
    for i, r in enumerate(right, N):
        scale = lcm(*(x.denominator for x in r.values()))
        scales.append(scale)
        for j, x in r.items():
            if x:
                rows[j][i] = int(scale * x)
    piv = elim([dict(row) for row in rows])
    answers = []
    for col, s in enumerate(scales, N):
        h = backsolve(piv, {col: F(-1, s)})
        ok = all(not sum(x * h[j] for j, x in row.items() if j in h) for row in rows)
        answers.append(unpack(h) if ok else None)
    return answers


def geometry():
    gauge = list(gauges())
    pins = set(elim([dict(r) for r in gauge]))
    print("gauge", len(pins), flush=True)
    assert len(pins) == 141
    for a in range(3):
        rank = len(elim(step([i for i in range(3) if i != a])))
        projected = len(elim([{j: x for j, x in r.items() if j // 768 == a} for r in gauge]))
        print(
            "fixed",
            "UVW"[a],
            1536 - rank,
            "gauge",
            len(pins) - projected,
            "intrinsic",
            1536 - rank - len(pins) + projected,
            flush=True,
        )
    raw = step(range(3))
    assert all(
        (256 * x * y).denominator == 1
        for a in range(3)
        for t in range(48)
        for x in base[a][t]
        for y in base[(a + 1) % 3][t]
    )
    # The selected gauge coordinates vanish identically on this slice.
    mat = [{j: v for j, v in r.items() if j not in pins} for r in raw]
    piv = elim([dict(row) for row in mat])
    free = sorted(set(range(N)) - set(piv) - pins)
    print("rank", len(piv), "free", free, flush=True)
    assert len(free) == 10 and len(piv) == 2153
    directions = []
    for j in free:
        h = backsolve(piv, {j: F(1)})
        assert all(not sum(v * h[k] for k, v in row.items() if k in h) for row in raw)
        directions.append(unpack(h))
        print(j, "changes", [sum(any(t) for t in a) for a in directions[-1]], flush=True)
    # Select independent motions of U modulo all projected gauges.
    columns = [{j: x for j, x in r.items() if j < 768} for r in gauge]
    dimension = len(elim([dict(r) for r in columns]))
    moving = []
    for i, d in enumerate(directions):
        candidate = integers(dict(enumerate(sum(d[0], []))))
        if len(elim([dict(r) for r in columns] + [dict(candidate)])) > dimension:
            columns.append(candidate)
            dimension += 1
            moving.append(i)
    print("independent U motions", moving, flush=True)
    assert len(moving) == 9
    return mat, directions


def obstructions(mat, directions):
    pairs = list(combinations_with_replacement(range(len(directions)), 2))
    r = []
    for i, j in pairs:
        total = {}
        for a, b in [(i, j)] if i == j else [(i, j), (j, i)]:
            for fixed in range(3):
                legs = [
                    base[h] if h == fixed else directions[a if h == (fixed + 1) % 3 else b][h]
                    for h in range(3)
                ]
                for key, x in triple(*legs).items():
                    total[key] = total.get(key, 0) - 256 * x
        r.append(total)
    solutions = solve(mat, r)
    print("quadratic pairs solved", sum(s is not None for s in solutions), "of", len(r), flush=True)
    return [s for (i, j), s in zip(pairs, solutions) if i == j]


def polynomial(seq):
    # Common Padé denominator with exact coefficient verification.
    d = (len(seq) - 1) // 2
    pivots = {}
    for n in range(d + 1, len(seq)):
        for a, t, j in product(range(3), range(48), range(16)):
            r = [F(seq[n - i][a][t][j]) for i in range(1, d + 1)] + [-F(seq[n][a][t][j])]
            for k in range(d):
                if not r[k]:
                    continue
                if k not in pivots:
                    pivots[k] = [x / r[k] for x in r]
                    break
                r = [x - r[k] * v for x, v in zip(r, pivots[k])]
            else:
                if r[-1]:
                    return
    q = [F(1)] + [F(0)] * d
    for k, row in sorted(pivots.items(), reverse=True):
        q[k + 1] = row[-1] - sum(x * y for x, y in zip(row, q[1:]))
    num = [
        [
            [[sum(q[i] * seq[n - i][a][t][j] for i in range(n + 1)) for j in range(16)] for t in range(48)]
            for a in (0, 1, 2)
        ]
        for n in range(d + 1)
    ]
    while len(q) > 1 and q[-1] == 0 and not any(x for m in num[-1] for row in m for x in row):
        q.pop()
        num.pop()
    target = {256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i for i, j, k in product(range(4), repeat=3)}
    total, coeff = {}, {}
    for i, j, k in product(range(len(q)), repeat=3):
        n = i + j + k
        coeff[n] = coeff.get(n, 0) + q[i] * q[j] * q[k]
        for h, x in triple(num[i][0], num[j][1], num[k][2]).items():
            total[n, h] = total.get((n, h), 0) + x
    if any(total.get((n, h), 0) != (v if h in target else 0) for n, v in coeff.items() for h in range(4096)):
        return
    scale = lcm(
        *(v.denominator for v in q), *(F(x).denominator for c in num for m in c for row in m for x in row)
    )
    return dict(
        Den=[int(v * scale) for v in q],
        Num=[[[[int(x * scale) for x in row] for row in m] for m in c] for c in num],
    )


def rank(rows, p):
    piv = {}
    for vector in rows:
        v = list(vector)
        for j in range(len(v)):
            x = v[j]
            if not x:
                continue
            if j not in piv:
                inv = pow(x, -1, p)
                piv[j] = [z * inv % p for z in v]
                break
            v = [(u - x * b) % p for u, b in zip(v, piv[j])]
    return len(piv)


def refit(point, axis, p):
    # Keep two modes fixed and solve all 16 columns for the other one.
    # The cyclic targets have i=(a,b), j=(b,c), k=(c,a).
    left, right = point[(axis + 1) % 3], point[(axis + 2) % 3]
    piv = {}
    for j, k in product(range(16), repeat=2):
        row = [u[j] * v[k] % p for u, v in zip(left, right)] + [0] * 16
        if j % 4 == k // 4:
            row[48 + 4 * (k % 4) + j // 4] = 1
        for i in range(48):
            if not row[i]:
                continue
            if i not in piv:
                inv = pow(row[i], -1, p)
                piv[i] = [v * inv % p for v in row]
                break
            x = row[i]
            row = [(v - x * b) % p for v, b in zip(row, piv[i])]
        else:
            if any(row[48:]):
                return
    out = [[0] * 16 for _ in range(48)]
    for i, row in sorted(piv.items(), reverse=True):
        out[i] = [(row[48 + j] - sum(row[k] * out[k][j] for k in range(i + 1, 48))) % p for j in range(16)]
    result = point.copy()
    result[axis] = out
    assert exact(result, p)
    return result


def exact(point, p):
    tensor = triple(*point)
    for i, j, k in product(range(4), repeat=3):
        h = 256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i
        tensor[h] = tensor.get(h, 0) - 1
    return all(v % p == 0 for v in tensor.values())


def scan(paths):
    # Search finite specializations of truncated jets. First check every
    # pair of the original coplanar blocks, then replay the full tensor.
    from itertools import combinations

    def residue(x, p):
        return x.numerator * pow(x.denominator, -1, p) % p

    for p in (7, 11, 13):
        ref = [[residue(x, p) for x in row] for row in U]
        blocks = [b for b in combinations(range(48), 3) if rank([ref[i] for i in b], p) == 2]
        assert len(blocks) == 16
        pairs = list(combinations(blocks, 2))
        assert all(rank([ref[i] for i in a + b], p) == 4 for a, b in pairs)
        hits = points = meet = smaller = refits = repairs = 0
        for idx, seq in paths.items():
            if any(x.denominator % p == 0 for step in seq for m in step for row in m for x in row):
                continue
            coeff = [[[[residue(x, p) for x in row] for row in m] for m in step] for step in seq]
            for v in range(1, p):
                powers = [pow(v, k, p) for k in range(len(seq))]
                point = [
                    [
                        [sum(scale * c[a][t][i] for scale, c in zip(powers, coeff)) % p for i in range(16)]
                        for t in range(48)
                    ]
                    for a in range(3)
                ]
                points += 1
                ranks = {b: rank([point[0][i] for i in b], p) for b in blocks}
                before = smaller
                for a, b in pairs:
                    r = rank([point[0][i] for i in a + b], p)
                    meet += r < ranks[a] + ranks[b]
                    smaller += r < 4
                if smaller > before:
                    for axis in (1, 2, 0):
                        refits += 1
                        fitted = refit(point, axis, p)
                        if fitted:
                            repairs += 1
                            print("exact refit", idx, p, v, axis, fitted, flush=True)
                if exact(point, p):
                    print("exact point", idx, p, v, flush=True)
                    hits += 1
        print(
            p,
            "specializations",
            points,
            "pair tests",
            len(pairs) * points,
            "intersections",
            meet,
            "rank<4",
            smaller,
            "exact",
            hits,
            "refits",
            refits,
            "repairs",
            repairs,
            flush=True,
        )


def paths(mat, directions, second, degree):
    seq = {i: [base, d, s] for i, (d, s) in enumerate(zip(directions, second)) if s is not None}
    result = []
    for n in range(2, degree + 1):
        if n > 2:
            solutions = solve(mat, [rhs(v, n) for v in seq.values()])
            for i, s in zip(list(seq), solutions):
                if s is None:
                    del seq[i]
                else:
                    seq[i].append(s)
        print("order", n, "solved", list(seq), flush=True)
        if n % 2 == 0:
            for i in list(seq):
                c = polynomial(seq[i])
                if c:
                    print("exact path", i, "degree", len(c["Den"]) - 1, flush=True)
                    result.append(dict(c, Index=i))
                    del seq[i]
        if not seq:
            break
    scan(seq)
    return result


def exact_moving_curves(degree):
    """Extract and test exact non-gauge moving-U rational curves on Fixed-V and Fixed-W."""
    from jets import gauge_basis, moving_axis

    g_rows, g_rk = gauge_basis()
    verified = []
    if degree >= 14:
        for fixed_ax in (1, 2):
            _, mv = moving_axis(fixed_ax, degree, g_rows, g_rk)
            verified.extend(mv)
        assert len(verified) == 12
    else:
        for fixed_ax in (1, 2):
            _, mv = moving_axis(fixed_ax, 16, g_rows, g_rk)
            verified.extend(mv)
        assert len(verified) == 12

    specializations(verified)
    return verified


def specializations(verified):
    """Replay regular points and distinguish changed coordinates from changed spans."""
    from itertools import combinations

    def eval_curve(path, val, p):
        fixed_ax = path["Fixed"]
        a0 = 0
        a1 = 2 if fixed_ax == 1 else 1
        den_c = path["Den"]
        num_c = path["Num"]
        n = len(den_c)
        weights = [[0] * n for _ in range(n)]
        if val == p:
            for k in range(n):
                weights[k][n - 1 - k] = 1
        else:
            weights[0][0] = 1
            for k in range(1, n):
                for h in range(k + 1):
                    weights[h][k] = (weights[h][k - 1] * val + (0 if h == 0 else weights[h - 1][k - 1])) % p
        order = 0
        den = 0
        while order < n:
            den = sum(weights[order][k] * den_c[k] for k in range(n)) % p
            if den:
                break
            order += 1
        if not den:
            return None
        inv = pow(den, -1, p)
        out = [[[0] * 16 for _ in range(48)] for _ in range(3)]
        for t in range(48):
            for i in range(16):
                x = base[fixed_ax][t][i]
                out[fixed_ax][t][i] = x.numerator * pow(x.denominator, -1, p) % p
            val_ord = -2 * order
            for aa, leg_ax in enumerate((a0, a1)):
                h = 0
                leg = [0] * 16
                while h < n:
                    leg = [
                        sum(weights[h][k] * num_c[k][aa][t][i] for k in range(n) if weights[h][k]) % p
                        for i in range(16)
                    ]
                    if any(leg):
                        break
                    h += 1
                if h == n:
                    val_ord = 1
                    break
                out[leg_ax][t] = [z * inv % p for z in leg]
                val_ord += h
            if val_ord < 0:
                return None
            if val_ord > 0:
                for leg_ax in range(3):
                    out[leg_ax][t] = [0] * 16
        return out

    for p in (3, 5, 7, 11, 13):
        ref = [[x.numerator * pow(x.denominator, -1, p) % p for x in row] for row in U]
        blocks = [b for b in combinations(range(48), 3) if rank([ref[i] for i in b], p) == 2]
        pairs = list(combinations(blocks, 2))
        reg = poles = u_changed = u_drops = broken = moved = 0
        for path in verified:
            for v in range(p + 1):
                pt = eval_curve(path, v, p)
                if pt is None:
                    poles += 1
                    continue
                reg += 1
                assert exact(pt, p), f"Exact moving-U curve failed mod {p}"
                if pt[0] != ref:
                    u_changed += 1
                broken += any(rank([pt[0][i] for i in b],p)!=2 for b in blocks)
                moved += any(rank([ref[i] for i in b]+[pt[0][i] for i in b],p)>2 for b in blocks)
                for a, b in pairs:
                    active = [pt[0][i] for i in a + b if any(pt[0][i])]
                    if len(active) == 6 and rank(active, p) < 4:
                        u_drops += 1
        print(f"exact moving-U F{p}: regular={reg} poles={poles} moved_U={u_changed} moved_spans={moved} broken_triples={broken} U_pair_rank<4={u_drops}", flush=True)



if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    args = argparse.ArgumentParser()
    args.add_argument("--degree", type=int, default=10)
    args.add_argument("--export", type=Path)
    opts = args.parse_args()
    if opts.degree < 2:
        args.error("degree must be at least two")
    for p in (7, 11, 13):
        point = [[[x.numerator * pow(x.denominator, -1, p) % p for x in row] for row in m] for m in base]
        assert all(refit(point, a, p) == point for a in range(3))
    mat, directions = geometry()
    second = obstructions(mat, directions)
    curves = paths(mat, directions, second, opts.degree)
    moving = exact_moving_curves(opts.degree)
    if opts.export:
        opts.export.write_bytes(json.dumps(curves + moving, separators=(",", ":")).encode() + b"\n")
