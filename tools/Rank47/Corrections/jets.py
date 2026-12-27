"""Exact fixed-U charts and higher jets. Run from the repository root.
Sparse elimination adapted from fixed.py in Matrix-rank47-screened-run.zip.
"""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
from math import gcd, lcm
import argparse
import json
import random

X=json.loads(Path('results/orbit-rank48/best.json').read_bytes())['Terms']
U,V,W=[[[F(z) for z in t[k]] for t in X]for k in 'UVW']
def step(A):
    M=[{} for _ in range(4096)]
    for t in range(48):
        for a in A:
            b,c=(a+1)%3,(a+2)%3
            for j,v in enumerate((U,V,W)[b][t]):
                if not v:continue
                for k,w in enumerate((U,V,W)[c][t]):
                    if not w:continue
                    for i in range(16):
                        h=(i<<(8-4*a))+(j<<(8-4*b))+(k<<(8-4*c))
                        M[h][768*a+16*t+i]=int(256*v*w)
    return M
def elim(M):
    piv={}
    for row in sorted(M,key=len):
        while row:
            i=min(row)
            if i not in piv:
                piv[i]=row;break
            v=piv[i]
            a,b=v[i],row[i]
            if a!=b:
                g=gcd(a,b)
                a,b=a//g,b//g
                row={j:x*a for j,x in row.items()}
            else:b=1
            for j,w in v.items():
                z=row.get(j,0)-b*w
                if z:row[j]=z
                else:row.pop(j,None)
            if row and abs(next(iter(row.values())))>100000:
                g=gcd(*row.values())
                if g>1:row={j:x//g for j,x in row.items()}
    return piv
def tangents(pin, last):
    original=step((1,2))
    assert all((256*u*v).denominator==1 for m in [V,W] for t in range(48) for u in U[t] for v in m[t])
    cols=set(range(768,2304))
    for t in range(48):
        cols.remove(pin*768+16*t+next(i for i in (reversed(range(16)) if last else range(16)) if (U,V,W)[pin][t][i]))
    piv=elim([{i:z for i,z in row.items() if i in cols}for row in original])
    print('fixed U rank',len(piv),'remaining',len(cols)-len(piv),flush=True)
    out=[]
    for free in sorted(cols-set(piv)):
        h={free:F(1)}
        for i,row in sorted(piv.items(),reverse=True):
            v=-sum(x*h[j]for j,x in row.items()if j in h)
            if v:h[i]=F(v,row[i])
        assert all(sum(x*h[j]for j,x in row.items() if j in h)==0 for row in original)
        out.append([[[h.get(k*768+16*t+j,0)for j in range(16)]for t in range(48)]for k in (1,2)])
    return out
def quad(A,B):
    r={}
    for t in range(48):
        for j,v in enumerate(A[0][t]):
            if v:
                for k,w in enumerate(B[1][t]):
                    if w:
                        for i,u in enumerate(U[t]):
                            if u:
                                h=(i,j,k)
                                r[h]=r.get(h,0)+u*v*w
    return r
def straight(T):
    pairs=set()
    for i,j in combinations_with_replacement(range(len(T)),2):
        a,b=quad(T[i],T[j]),quad(T[j],T[i])
        if not any(a.get(k,0)+b.get(k,0)for k in set(a)|set(b)):pairs.add((i,j))
    ids=[i for i in range(len(T))if(i,i)in pairs]
    for d in range(len(ids),-1,-1):
        good=next((z for z in combinations(ids,d)if all(key in pairs for key in combinations(z,2))),None)
        if good is not None:
            print('straight',ids,'compatible',good,flush=True)
            return good



def coefficients(h):
    return [[[h.get(k*768+16*t+j, 0) for j in range(16)] for t in range(48)] for k in (1, 2)]


def integral(d):
    # Rescale the whole direction, leaving its affine span unchanged.
    scale = lcm(*(F(x).denominator for leg in d for row in leg for x in row))
    return [[[int(scale*x) for x in row] for row in leg] for leg in d]



def curve(jet):
    """Fit a common scalar denominator. Accept only a polynomial identity."""
    seq = [[V,W], *jet[1:]]
    # Look for P(s)/q(s) with deg(P),deg(q) <= floor(n/2).
    # All entries must satisfy the same linear recurrence.
    d = (len(seq)-1)//2
    pivots = {}
    for n in range(d+1,len(seq)):
        for a,t,j in product(range(2),range(48),range(16)):
            r = [F(seq[n-i][a][t][j]) for i in range(1,d+1)] + [-F(seq[n][a][t][j])]
            for k in range(d):
                if not r[k]:
                    continue
                if k not in pivots:
                    pivots[k] = [x/r[k] for x in r]
                    break
                r = [x-r[k]*v for x,v in zip(r,pivots[k])]
            else:
                if r[-1]:
                    return
    q = [F(1)] + [F(0)]*d
    for k,row in sorted(pivots.items(),reverse=True):
        q[k+1] = row[-1]-sum(x*y for x,y in zip(row,q[1:]))
    num = [[[[sum(q[i]*seq[n-i][a][t][j] for i in range(n+1)) for j in range(16)]
              for t in range(48)] for a in (0,1)] for n in range(d+1)]
    target = {(4*i+j,4*j+k,4*k+i):1 for i,j,k in product(range(4),repeat=3)}
    for n in range(2*d+1):
        total = {}
        coeff = 0
        for i in range(max(0,n-d),min(n,d)+1):
            coeff += q[i]*q[n-i]
            for key,v in quad(num[i],num[n-i]).items():
                total[key] = total.get(key,0)+v
        if any(total.get(k,0)!=coeff*target.get(k,0) for k in set(total)|set(target)):
            return
    while len(q)>1 and q[-1]==0 and not any(x for m in num[-1] for row in m for x in row):
        q.pop()
        num.pop()
    scale = lcm(*(v.denominator for v in q),
                *(F(x).denominator for c in num for m in c for row in m for x in row))
    return dict(Den=[int(v*scale) for v in q],
                Num=[[[[int(x*scale) for x in row] for row in m] for m in c] for c in num])


def series(t, degree, mixed):
    rng = random.Random(4816)
    jets = [[None, x] for x in t]
    for _ in range(mixed):
        w = [rng.randint(-2, 2) for _ in t]
        jets.append([None, [[[sum(c*b[a][r][j] for c,b in zip(w,t))
                            for j in range(16)] for r in range(48)] for a in (0,1)]])
    indexed = dict(enumerate(jets))
    for n in range(2, degree+1):
        # Fix the 48 product gauges and set all free tangent coefficients
        # at orders >=2 to zero. A failure concerns this jet only.
        matrix = step((1,2))
        for r in range(48):
            j = next(j for j,v in enumerate(W[r]) if v)
            matrix.append({1536+16*r+j: 1})
        scales = []
        for col,jet in enumerate(jets,2304):
            rhs = {}
            for i in range(1,n):
                for (a,b,c),v in quad(jet[i],jet[n-i]).items():
                    h = a*256+b*16+c
                    rhs[h] = rhs.get(h,0)-256*v
            scale = lcm(*(F(x).denominator for x in rhs.values()))
            scales.append(scale)
            for h,v in rhs.items():
                if v:
                    matrix[h][col] = int(scale*v)
        piv = elim([dict(row) for row in matrix])
        assert len([k for k in piv if k < 2304]) == 1520
        solved = []
        for col,jet in enumerate(jets,2304):
            h = {col: F(-1,scales[col-2304])}
            for i,row in sorted(piv.items(), reverse=True):
                if i >= 2304:
                    continue
                v = -sum(x*h[j] for j,x in row.items() if j in h)
                if v:
                    h[i] = F(v,row[i])
            if all(sum(x*h[j] for j,x in row.items() if j in h)==0 for row in matrix):
                jet.append(coefficients(h))
                solved.append(jet)
        print('order',n,'solved',len(solved),'of',len(jets),flush=True)
        jets = solved
        if not jets:
            break
    exact = [dict(c,Index=i) for i,jet in indexed.items() if len(jet)==degree+1 and (c:=curve(jet))]
    print('verified curves',[(c['Index'],c['Den']) for c in exact],flush=True)
    return exact


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--degree', type=int, default=16)
    args.add_argument('--mixed', type=int, default=8)
    args.add_argument('--export', type=Path)
    opts = args.parse_args()
    if opts.degree<2 or opts.mixed<0:
        args.error("Need degree >= 2 and mixed >= 0")
    expected = {(4*i+j,4*j+k,4*k+i):1 for i in range(4) for j in range(4) for k in range(4)}
    assert {k:v for k,v in quad([V,W],[V,W]).items() if v} == expected
    charts = []
    for pin,last in [(2,False),(2,True),(1,False),(1,True)]:
        t = tangents(pin,last)
        assert len(t)==16
        if not charts:
            curves=series(t,opts.degree,opts.mixed)
        ids = straight(t)
        charts.append([integral(t[i]) for i in ids])
    if opts.export:
        # Export only verified rational identities and compatible affine directions.
        base = [U,V,W]
        assert all((x*256).denominator==1 for m in base for r in m for x in r)
        data = dict(Base=[[[int(x*256) for x in r] for r in m] for m in base], Charts=charts,Curves=curves)
        opts.export.write_bytes(json.dumps(data,separators=(',',':')).encode()+b'\n')


if __name__=='__main__':
    main()
