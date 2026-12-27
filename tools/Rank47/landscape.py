"""Recompute the cubic residual Gram matrix used by docs/landscape.html."""
import itertools
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]


def read(name):
    return json.loads((root / name).read_bytes())


def norm(row):
    return math.sqrt(math.fsum(v*v for v in row))


def balanced(rows, weight=1.0):
    lengths = [norm(r) for r in rows]
    scale = (weight * math.prod(lengths)) ** (1/3)
    return [[v * scale / n for v in r] for r, n in zip(rows, lengths)]


def anchors():
    family = read("proofs/Family48/PencilFamily.json")
    # At b=1 every power of b is one. Drop the smallest product.
    a = [balanced([term["Coefficients"][i:i+16] for i in (0,16,32)],
                  1/family["Denominator"]) for term in family["Products"]]
    k = min(range(48), key=lambda i: math.prod(map(norm, a[i])))
    missing = a.pop(k)
    print("Omitted term (one-based)", k+1)
    t = 1/16
    data = read("tools/Rank47/Corrections/reduced.json")
    b = []
    for arrays, scale in [("XYW", t**-2), ("MD", t**-1), ("S", 1)]:
        rows = [[sum(v*t**i for i, v in enumerate(column)) for column in zip(*items)]
                for items in zip(*(data[key] for key in arrays))]
        b.extend(balanced(rows[j:j+3], scale) for j in range(0,len(rows),3))
    lab = read("tools/Rank47/Lab/curve/trial-4096.json")
    factors = lab["corrected"]
    c = [balanced([factors[j:j+16] for j in (i,i+16,i+32)]) for i in range(0,len(factors),48)]
    assert len(a) == len(b) == len(c) == 47
    return [a,b,c], math.prod(map(norm, missing))/8, lab["error"]


def gram():
    pts, dropped, lab = anchors()
    # Use homogeneous cubic coordinates. Subtract the target times (u+v+w)^3.
    exps = list(itertools.combinations_with_replacement(range(3), 3))
    coeff = [[0.0]*4096 for _ in exps]
    for seq in itertools.product(range(3), repeat=3):
        row = coeff[exps.index(tuple(sorted(seq)))]
        for a,b,c in itertools.product(range(4), repeat=3):
            row[256*(4*a+b)+16*(4*b+c)+4*c+a] -= 1
        for i in range(47):
            x,y,z = [pts[q][i][j] for j,q in enumerate(seq)]
            for a,u in enumerate(x):
                if not u:
                    continue
                for b,v in enumerate(y):
                    if v:
                        h = 256*a+16*b
                        for j,w in enumerate(z):
                            row[h+j] += u*v*w
    g = [[math.fsum(u*v for u,v in zip(x,y))/64 for y in coeff] for x in coeff]
    assert math.isclose(math.sqrt(g[0][0]), dropped, rel_tol=1e-9)
    assert math.isclose(math.sqrt(g[9][9]), lab, rel_tol=1e-9)
    print("Anchor relative errors", [math.sqrt(g[i][i]) for i in (0,6,9)])
    for u,v in ((.23,.15),(.52,.34),(-.11,.96)):
        w = (u,v,1-u-v)
        m = [math.prod(w[i] for i in e) for e in exps]
        value = sum(m[i]*x*m[j] for i,r in enumerate(g) for j,x in enumerate(r))
        mix = [[[sum(w[h]*pts[h][i][j][k] for h in range(3))
                 for k in range(16)] for j in range(3)] for i in range(47)]
        direct = 0
        for a,b,c in itertools.product(range(16), repeat=3):
            goal = int(a%4==b//4 and b%4==c//4 and c%4==a//4)
            direct += (sum(x[a]*y[b]*z[c] for x,y,z in mix)-goal)**2
        assert math.isclose(value, direct/64, rel_tol=1e-10)
    return g


if __name__ == "__main__":
    path = root / "docs/landscape.html"
    data = gram()
    page = path.read_text("utf-8")
    start = page.index("const gram = ") + len("const gram = ")
    end = page.index(";", start)
    if "--write" in sys.argv:
        path.write_bytes((page[:start]+json.dumps(data,separators=(",",":"))+page[end:]).encode())
    else:
        saved = json.loads(page[start:end])
        assert len(saved)==10 and all(len(row)==10 for row in saved)
        assert all(math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-10)
                   for a,b in zip(saved,data) for x,y in zip(a,b))
        print("Landscape verified")
