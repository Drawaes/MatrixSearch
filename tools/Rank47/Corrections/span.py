"""Trace the exported paths through the rational tangent quotient."""

from itertools import combinations_with_replacement
from pathlib import Path
import json
from intrinsic import base, elim, gauges, geometry, step, triple, integers, backsolve, specializations


def tangents():
    data = json.loads(Path("src/RankAffine.json").read_bytes())
    for path in data["Curves"] + data["MovingCurves"]:
        fixed = path.get("Fixed", 0)
        q, r = path["Den"][:2]
        a, b = path["Num"][:2]
        row = {}
        for j, m in enumerate(i for i in range(3) if i != fixed):
            for t in range(48):
                for h in range(16):
                    assert a[j][t][h] == q * base[m][t][h]
                    x = q * b[j][t][h] - r * a[j][t][h]
                    if x:
                        row[768 * m + 16 * t + h] = x
        yield fixed, path["Index"], row


def coverage():
    jac = step(range(3))
    gauge = list(gauges())

    def dim(rows):
        return len(elim([dict(x) for x in rows]))

    paths = list(tangents())
    for _, _, d in paths:
        assert all(not sum(x * d.get(j, 0) for j, x in row.items()) for row in jac)

    def projected(rows):
        return [{j: x for j, x in r.items() if j < 768} for r in rows]

    expected = {(0,): (16, 1, 0), (1,): (5, 2, 2), (2,): (7, 2, 2), (1, 2): (12, 4, 4), (0, 1, 2): (28, 5, 4)}
    for fixed, check in expected.items():
        selected = [d for a, _, d in paths if a in fixed]
        space = gauge + selected

        total = dim(space) - dim(gauge)
        motion = dim(projected(space)) - dim(projected(gauge))
        assert (len(selected), total, motion) == check
        print(
            "fixed",
            fixed,
            "paths",
            len(selected),
            "intrinsic",
            total,
            "U projection",
            motion,
            flush=True,
        )


def straight():
    # Linearize in all pair products c_i c_j. The resulting kernel
    # must contain a rank-one matrix for a nonzero straight direction.
    _, directions = geometry()
    pairs = list(combinations_with_replacement(range(len(directions)), 2))
    rows = [{} for _ in range(4096)]
    for col, (i, j) in enumerate(pairs):
        for a, b in {(i, j), (j, i)}:
            for f in range(3):
                legs = [base[k] if k == f else directions[a if k == (f + 1) % 3 else b][k] for k in range(3)]
                for h, x in triple(*legs).items():
                    rows[h][col] = rows[h].get(col, 0) + x
    piv = elim([integers(r) for r in rows])
    free = sorted(set(range(len(pairs))) - set(piv))
    print(
        "quadratic coefficient rank",
        len(piv),
        "of",
        len(pairs),
        "free pairs",
        [pairs[k] for k in free],
        flush=True,
    )
    assert len(free) == 1
    # backsolve expects pivots in the full coordinate space. Only this
    # one free monomial is prescribed and the remaining pivots are solved.
    kernel = backsolve(piv, {free[0]: 1})
    assert all(not sum(x * kernel.get(j, 0) for j, x in row.items()) for row in rows)
    square = [{} for _ in directions]
    for k, (i, j) in enumerate(pairs):
        if k in kernel:
            square[i][j] = square[j][i] = kernel[k]
    rank = len(elim([integers(row) for row in square]))
    print("symmetric kernel rank", rank, flush=True)
    assert rank == 2  # cannot equal c c^T for any nonzero c


def coplanarity_kernel():
    from itertools import combinations
    from intrinsic import U

    blocks = [
        b
        for b in combinations(range(48), 3)
        if len(elim([integers({j: U[i][j] for j in range(16) if U[i][j]}) for i in b])) == 2
    ]
    assert len(blocks) == 16

    def phi(d_row):
        out = {}
        for q, (i, j, k) in enumerate(blocks):
            piv2 = elim(
                [
                    integers({h: U[i][h] for h in range(16) if U[i][h]}),
                    integers({h: U[j][h] for h in range(16) if U[j][h]}),
                ]
            )
            c0, c1 = sorted(piv2)[:2]
            det = U[i][c0] * U[j][c1] - U[i][c1] * U[j][c0]
            alpha = (U[k][c0] * U[j][c1] - U[k][c1] * U[j][c0]) / det
            beta = (U[i][c0] * U[k][c1] - U[i][c1] * U[k][c0]) / det
            comb = [
                d_row.get(16 * k + h, 0) - alpha * d_row.get(16 * i + h, 0) - beta * d_row.get(16 * j + h, 0)
                for h in range(16)
            ]
            lam_i = (comb[c0] * U[j][c1] - comb[c1] * U[j][c0]) / det
            lam_j = (U[i][c0] * comb[c1] - U[i][c1] * comb[c0]) / det
            for h in range(16):
                val = comb[h] - lam_i * U[i][h] - lam_j * U[j][h]
                if val:
                    out[16 * q + h] = val
        return integers(out) if out else {}

    assert all(not phi(d) for _, _, d in tangents())
    _, directions = geometry()
    rows = []
    for d in directions:
        flat = {768 * a + 16 * t + j: d[a][t][j] for a in range(3) for t in range(48) for j in range(16) if d[a][t][j]}
        r = phi(flat)
        if r:
            rows.append(r)
    rk = len(elim([dict(r) for r in rows]))
    print("coplanarity-breaking rank", rk, "kernel", 10 - rk, flush=True)
    assert rk == 5


if __name__ == "__main__":
    coverage()
    specializations(json.loads(Path("src/RankAffine.json").read_bytes())["MovingCurves"])
    straight()
    coplanarity_kernel()
