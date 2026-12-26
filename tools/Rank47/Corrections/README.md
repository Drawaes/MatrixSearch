# Higher-order errors in the 47-product formula

**No ordinary 47-product algorithm was found.** The [reduced formula](reduced.json) uses only −1, 0 and 1 in its factor arrays. It eliminates degrees five and six and attains the smallest possible number of nonzero degree-three entries with X, Y, M and S fixed. Changing Y as well can cancel degree three, but the starting X, M and S already obstruct cancellation through degree four.

## Reproduce on CPU

Run from `tools/Rank47` with Python 3.10+ and .NET 10. The exact checks use dictionaries of polynomial coefficients, integer arithmetic and rational elimination from the standard library. The default commands do not write any certificates.

```powershell
python Corrections/search.py
python Corrections/lift.py
dotnet run --project Certificate -c Release -- ExactBorder/border47.json Corrections/reduced.json
```

Use `python Corrections/search.py --write` to regenerate only `Corrections/reduced.json`. The independent .NET verifier expands all 4,096 coordinates and compares with direct evaluations at eleven dyadic parameters. Its exit code tests the limit. A successful limit check allows higher-order errors.

## What the free dimensions can change

Use the [trace convention and definitions of F, J and Q](../README.md#proof). Indices start at zero. Write Rᵢ for the tensor multiplying tⁱ in

```text
F(X + tY + t²W) + t F(M + tD) + t² F(S) − t² T.
```

The [original cyclic solution](../ExactBorder/border47.json) supplies W₀,D₀. With X,Y,M,S fixed the entire solution of R₂ = 0 is

```text
(W,D) = (W₀,D₀) + Σ zⱼ Kⱼ,     Kⱼ ∈ ker [J(X,·) J(M,·)].
```

[Column elimination](exact.py) replaces each leg in turn by a coordinate vector. For the cyclic system it sums the three rotations of each column. Every dependent column gives a kernel vector with coefficient one on that new column and zero on all later columns. The vectors are independent and their count is the nullity. [The checker](search.py) substitutes the affine family and requires every polynomial coefficient of R₀,R₁,R₂ to vanish.

| Corrections | Columns | Pivots | Free |
|---|---:|---:|---:|
| Cyclic | 672 | 410 | 262 |
| Independent | 2,016 | 1,230 | 786 |

In both systems R₃ is +1 at (2,11,4), (4,11,13), (6,10,11), (7,10,11) and −1 at (6,10,15), (7,10,15), (10,15,12), including all rotations. That fixes 21 entries. At (4,3,15), (6,11,15), (7,11,15) the values are 1+x, x, x for a common scalar x. The same relation holds after either simultaneous rotation, possibly with different x. These three disjoint triples force at least three more nonzero entries. The reduced formula attains **24**.

For a test at one parameter, let Δ take the entry at (4,14,5) minus the entry at (0,14,4). Direct symbolic expansion gives

```text
ΔR₃ = 0,   ΔR₄ = −1,   ΔR₅ = 0,
Δ(P(t) − t²T) = t⁴ (−1 + t² ΔF(W)).
```

Thus every nonzero finite solution requires ΔF(W) = 1/t². Eliminating degree six precludes this. For integer corrections and rational t, the fixed +1 cubic entry also forces t = ±1/q for a positive integer q by the rational root theorem. If W has ternary entries, each of the two entries of F(W) has magnitude at most 33, so q² ≤ 66 and q ≤ 8.

## Finding a sparse correction

For the constructive search, keep cyclic symmetry. Set D equal to D₀ with coordinate 10 of the second leg of middle product 6 set to −1, including its rotations. Require R₃ to have just the 21 fixed entries and +1 at the rotations of (4,3,15). Fixing D makes these constraints linear in W. Require one unchanged leg in each leading product, so that every leading product has degree at most four. An unchanged leg has both Y and W zero. The nine middle products already have degree at most four.

Branching over the choice of unchanged leg leaves 32 feasible patterns, which can overlap. Within each pattern substitute the remaining affine solution into R₄. Group entries by their entire nonconstant polynomial part. In a group of size n whose most frequent constant occurs m times, at least n−m entries survive at any assignment. Nonzero constant polynomials always survive. The smallest summed bound across the patterns is **96**. Evaluating the free coordinates at zero and trying single-coordinate roots of affine entries attains that bound. The optimality claim for R₄ uses all these extra restrictions.

| Formula | Nonzero entries of R₃…R₆ | Squared Frobenius norms of R₃…R₆ |
|---|---|---|
| Original | 45, 225, 0, 174 | 45, 306, 0, 276 |
| Reduced | 24, 96, 0, 0 | 24, 96, 0, 0 |

## Allowing arbitrary higher coefficients

[lift.py](lift.py) first constructs an example that clears R₃. It solves a linear system for extra coefficients at t³ in the leading factors and t² in the middle factors, together with a map I+tL applied to all legs. The map contributes the derivative of its action on T at degree three because the original sum starts at t²T. Direct expansion gives 132 nonzeros at degree four. At (0,0,2) the residual is exactly −t⁴, so this example has no nonzero exact specialization either.

The second check establishes an obstruction over characteristic zero for **any** formal series with the same X,M,S and outer powers 0,1,2. No cyclic symmetry is required. Only the following coefficients can affect degrees through four.

```text
F(X + tY′ + t²W′ + t³Z + t⁴H)
+ t F(M + tD′ + t²E + t³F′)
+ t² F(S + tU + t²V).
```

1. Every admissible Y′ differs from Y by an element of ker J(X,·), of dimension 642. Infinitesimal linear maps on the three modes of X span 528 dimensions there, since F(X) = 0. Choose a complementary 114 directions. Applying an invertible formal change of coordinates independently on each mode removes the other 528 components. This also transforms the target to t² times the action of the three maps I+tLᵢ+O(t²) on T. The constant legs X,M,S stay fixed.
2. The degree-two target is still T. Solve its pivot equations polynomially in the 114 parameters, adding all 786 homogeneous directions. Dropping any unsolved consistency equations only enlarges the family. Give Z,H,E,F′,U,V independent entries.
3. At the 17 coordinates in `CUBIC`, the normalized product's degree-three coefficients are p, −p and fifteen zeros, in order. The first coordinate (1,12,10) has zero target derivative for every choice of maps. Hence p must vanish and the target derivative must vanish at all 17 coordinates.
4. Take the degree-four entry at (2,8,13) minus that at (1,4,13). The normalized product difference is identically −1 + p D′[23,13], using the flat row numbering. Its required value is therefore −1. On the target side the terms linear in the second-order maps cancel in this difference. The code parametrizes all first-order maps satisfying step 3 and expands the three pairwise products of maps on T. Their difference is identically zero. This contradicts −1.

This excludes a power-series identity through degree four with those starting factors. It leaves open an isolated nonzero parameter when the degree-six term is retained, as well as constructions with different initial factors.

## Finite-parameter probe

The [optional numerical search](finite.py) uses NumPy on CPU. From `tools/Rank47` run

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
python Corrections/finite.py
```

The probe starts separately from the original and reduced formulas at each of the 16 values ±1/q above. It minimizes ‖t⁻²P(t) − T‖ using damped least squares with up to 250 iterations. All 262 real parameters are free, including directions that restore degree six. The iterates need not remain integral or ternary. The solver checks its analytic Jacobian against directional differences and weights each cyclic orbit by its multiplicity.

None of the 32 runs reached zero. The smallest observed residual norm was about 0.308814 at t = 1/8 from both starts, using NumPy 2.5.5 and two OpenBLAS threads. Numerical fits cannot exclude solutions elsewhere in the same family.
