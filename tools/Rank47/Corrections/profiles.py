"""Run from the matrix repository root with Python 3.10+, no third-party packages."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from zipfile import ZipFile
import json

def check(value):
    if not value:
        raise ValueError("Failed audit check")

def multiply(x,y):
    return [sum(x[4*i+l]*y[4*l+j] for l in range(4)) for i,j in product(range(4),repeat=2)]

def rank(x):
    basis = {}
    for i in range(4):
        w = list(map(Fraction,x[4*i:4*i+4]))
        for j in range(4):
            z = w[j]
            if z == 0:
                continue
            if j not in basis:
                basis[j] = [u/z for u in w]
                break
            w = [u-z*v for u,v in zip(w,basis[j])]
    return len(basis)

target = {(4*i+j,4*j+k,4*k+i) for i,j,k in product(range(4),repeat=3)}
rows = json.loads(Path("fixtures/partial.json").read_bytes())

count=0
for row in rows:
    tr = Counter()
    sums = [0,0,0]
    output = Counter()
    for x,y,z in row["terms"]:
        ids = [[i for i,u in enumerate(leg) if u] for leg in (x,y,z)]
        for i,j,k in product(*ids):
            output[i,j,k] += x[i]*y[j]*z[k]
        for a in range(3):
            sums[a] += rank(x)
            m = multiply(multiply(x,y),z)
            check(multiply(m,m)==m)
            count += 1
            if a==0:
                tr[sum(m[::5])] += 1
            x,y,z = y,z,x
    missed = set(map(tuple,row['missing']))
    check(len(missed)==3 and missed<=target)
    check({k:v for k,v in output.items() if v}==dict.fromkeys(target-missed,1))
    check(tr=={1:35,2:11,4:1})
    print(row['section'],row['index'],'trace histogram',dict(tr),'leg rank sums',sums)
print('Idempotent cyclic matrix products checked:',count)

# The trilinear functional sum X[ij,jk,ki] equals tr(ABC) on a product.
# It is invariant under cyclic shifts, transposed reversal and linked
# signed index permutations. A layout with orbit sizes divisible by 3
# cannot reach 64 if every individual trace is integral at 3.
check(len(target)==64)
for name,r,parts in [('Cycle',45,[3]*15),('A4',45,[12]*3+[3]*3),('SkewS3',42,[6]*7)]:
    check(sum(parts)==r and all(s%3==0 for s in parts) and len(target)%3!=0)
    print(name,r,'needs a factor 3 in some denominator over Q')

# Reconstruct the nested projective subgroups in src/LiveModularOrbit/Signed.cs.
maps = json.loads(Path('src/RankOrbitSeeds.json').read_bytes())['Maps']
def sign(i):
    return 1 if i>0 else -1
def gen(index):
    g=maps[index]['Parameters']
    return tuple(sign(u*v)*(16*a+4*(abs(u)-1)+abs(v))
                 for a in range(3) for u in g[a] for v in g[(a+1)%3])
def compose(x,y):
    return tuple(sign(i)*x[abs(i)-1] for i in y)
def normalize(g):
    u,v=sign(g[0]),sign(g[16])
    return tuple((u,v,u*v)[i//16]*x for i,x in enumerate(g))
identity = tuple(range(1,49))
group=[identity]
for i in (17,18,16):
    group += [compose(gen(i),g) for g in group]
    classes=set(map(normalize,group))
    check(len(classes)==len(group))
    check(all(normalize(compose(x,y)) in classes for x,y in product(group,repeat=2)))
    counts = Counter()
    for t in target:
        stabilizer=0
        for g in group:
            u,v,w=[g[16*a+j] for a,j in enumerate(t)]
            dest=(abs(u)-1,abs(v)-17,abs(w)-33)
            check(dest in target and u*v*w>0)
            stabilizer += dest==t
        counts[stabilizer]+=1
    check(counts=={(2 if len(group)==8 else 1):64})
    print('H'+str(len(group)),'target coordinate stabilizer sizes',dict(counts))
# This nontrivial element pairs terms with equal contributions to every
# target coordinate. A sum of free H8 orbits therefore cannot be integral
# at 2 term by term and give coefficient 1 on a target coordinate.
g = compose(gen(16),gen(17))
check(normalize(g)!=identity and all(abs(x)==j+1 for j,x in enumerate(g)))
check(all(g[i]*g[16+j]*g[32+k]>0 for i,j,k in target))

# Optional campaign telemetry is separate from the identity checks.
report = Path("proofs/Matrix-rank47-screened-run.zip")
if report.exists():
    with ZipFile(report) as archive:
        stats = json.loads(archive.read("metrics.json"))
    lanes=[l for l in stats['primeLanes'] if l['Rank']==47 and l['Origin'].startswith('orbit/')]
    zero=[l for l in lanes if l['Gains']==0]
    print('Orbit lanes without a strict local gain',len(zero),'of',len(lanes),
          'mode solves on those lanes',sum(l['Visits'] for l in zero))
print('All checks passed.')
