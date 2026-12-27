"""Check the matrix-unit contractions and signed stabilizers from the stored seed."""

from base64 import b64decode
from collections import Counter
from zipfile import ZipFile
from itertools import product
from pathlib import Path
import json

z = json.loads(Path("src/RankOrbitSeeds.json").read_bytes())
maps = z["Maps"]


def sign(i):
    return 1 if i > 0 else -1


def gen(index):
    g = maps[index]["Parameters"]
    return tuple(
        sign(u * v) * (16 * a + 4 * (abs(u) - 1) + abs(v))
        for a in range(3)
        for u in g[a]
        for v in g[(a + 1) % 3]
    )


def compose(x, y):
    return tuple(sign(i) * x[abs(i) - 1] for i in y)


def normalize(g):
    u, v = sign(g[0]), sign(g[16])
    return tuple((u, v, u * v)[i // 16] * x for i, x in enumerate(g))


identity = tuple(range(1, 49))


def apply(g, t):
    v = [0] * 48
    for i, j in enumerate(g):
        v[abs(j) - 1] = t[i] * sign(j)
    return v


def norm(t):
    a, b = (sign(next(i for i in t[k : k + 16] if i)) for k in (0, 16))
    return tuple(x * (a, b, a * b)[i // 16] for i, x in enumerate(t))


T = list(map(norm, [z["Sixteenths"][i : i + 48] for i in range(0, 2304, 48)]))


def subgroup(ids):
    group = [identity]
    for j in ids:
        group += [compose(gen(j), g) for g in group]
    C = set(map(normalize, group))
    if len(C) != len(group) or any(normalize(compose(x, y)) not in C for x, y in product(C, repeat=2)):
        return []
    return group


def orbits(group):
    seen = set()
    counts = Counter()
    for t in T:
        if t in seen:
            continue
        ims = [apply(g, t) for g in group]
        orbit = set(map(norm, ims))
        assert orbit <= set(T)
        seen.update(orbit)
        fixes = []
        for k, u in enumerate(ims[1:], 1):
            if norm(u) == t:
                mask = sum((u[j * 16 : j * 16 + 16] != list(t[j * 16 : j * 16 + 16])) << j for j in range(3))
                fixes.append((k, mask))
        counts[len(orbit), tuple(fixes)] += 1
    return counts


def rank(a, p=0):
    basis = {}
    for i in range(0, 16, 4):
        v = a[i : i + 4]
        for j in range(4):
            if not v[j]:
                continue
            if j not in basis:
                basis[j] = v
                break
            b = basis[j]
            v = [b[j] * u - v[j] * x for u, x in zip(v, b)]
            if p:
                v = [x % p for x in v]
    return len(basis)


def sums(terms, p=0):
    return [sum(rank(row, p) for row in leg) for leg in zip(*terms)]


def multiply(a, b):
    return [sum(a[i * 4 + k] * b[k * 4 + j] for k in range(4)) for i, j in product(range(4), repeat=2)]


def verify(terms, p=0, unit=1):
    tensor = [0] * 4096
    for a, b, c in terms:
        for i, x in enumerate(a):
            if not x:
                continue
            for j, y in enumerate(b):
                if y:
                    for k, z in enumerate(c):
                        tensor[256 * i + 16 * j + k] += x * y * z
    for i, j, k in product(range(4), repeat=3):
        tensor[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= unit
    return sum(bool(x % p if p else x) for x in tensor)


def main():
    terms = [[t[i : i + 16] for i in (0, 16, 32)] for t in T]
    assert verify(terms, unit=16**3) == 0 and sums(terms) == [64] * 3
    for a in range(3):
        for r, s in product(range(48), repeat=2):
            u, v = terms[r][a], terms[s][(a + 1) % 3]
            w, h = terms[r][(a + 2) % 3], terms[s][a]
            assert multiply(multiply(u, v), multiply(w, h)) == [16**3 * x * (r == s) for x in u]
    print("Sixteenths: 3 x 2304 loop identities verified")
    for n in range(2, 6):
        group = subgroup([17, 18, 16, 2, 7][:n])
        assert len(group) == 2**n
        counts = orbits(group)
        assert sum(size * count for (size, _), count in counts.items()) == 48
        for _, fixes in counts:
            for k, _ in fixes:
                g = group[k]
                assert compose(g, g) == identity
                for i in (0, 16, 32):
                    assert sum(sign(g[j]) for j in range(i, i + 16) if abs(g[j]) == j + 1) == 0
        print("group", len(group), dict(counts))

    with ZipFile("proofs/Matrix-rank47-screened-run.zip") as archive:
        for row in json.loads(archive.read("partial.json")):
            terms = row["terms"]
            assert verify(terms) == 3 and min(sums(terms)) == 61
            print("partial sums", sums(terms))
        for name in ("lower", "signed"):
            scores = Counter()
            tight = 0
            rows = json.loads(archive.read(name + ".json"))
            for row in rows:
                p, n = row["P"], row["Rank"]
                x = b64decode(row["Factors"])
                assert len(x) == 48 * n and max(x) < p
                terms = [[x[t + i : t + i + 16] for i in (0, 16, 32)] for t in range(0, len(x), 48)]
                ranks = sums(terms, p)
                errors = verify(terms, p)
                assert errors == row["Errors"] == min(row["scores"])
                floor = max(0, 64 - min(ranks))
                assert errors >= floor
                tight += errors == floor
                for e in row["scores"]:
                    scores[(e > 64 - n) - (e < 64 - n)] += 1
                if errors < 64 - n:
                    print("below 64-R", row["Origin"], p, n, errors, ranks)
            print(
                name,
                "below/equal/above 64-R",
                *[scores[i] for i in (-1, 0, 1)],
                "winners at matrix-rank floor",
                tight,
                "of",
                len(rows),
            )


if __name__ == "__main__":
    main()
