# Finite remainder of the rank-47 fold

At N = 24,414 the 21 linear products have Frobenius norm 4.4345044. The remaining terms have combined norm 0.0132473. The full expansion agrees with the saved tensor to 8.1 × 10⁻¹² or better at all six lower-family points. The [joint fit](joint.json) supplies the numerical data for [integer reconstruction](../Geometry/README.md). The [integer certificate](../ExactBorder/border47.json) solves the constant equation exactly.

## Factor reconstruction

Let F sum the outer products of successive triples of length-16 rows. Write J(X,V), Q(X,V) for the coefficients of s and s² in F(X+sV). The target T has ones at (4i+j,4j+k,4k+i) for i,j,k in 0..3 and norm 8.

Use the local cyclic modes a,b,c and groups (d,p,q,r,t) from [Limit.cs](../Lab/next/limit/Limit.cs). Write A,B for the shared a,b legs of p and H,C for the shared a,c legs of q. Let m be the mean of the nine medium weights and h = 1/m. Absorb signed projections into the other legs. In local order the three medium products divided by m become

```text
(f A + l H + h E) (B + h U) (C + h Vc)
(A + h I) (B + h K) R
(H + h P) L (C + h Jc)
```

Juxtaposition denotes outer product. For example, if the unit bridge legs are (αA+βH+e, bB+u, cC+v), then f,l = (w_d/m)bc(α,β), E = w_d bc e, U = m u/b and Vc = m v/c. For r with unit legs (a' A+i, b' B+k, r_c), take R = (w_r/m)a'b' r_c, I = m i/a' and K = m k/b'. Apply the same rule in a,c for t.

The fold absorbs m times A B [R + f(C+h Vc)] and H [L + l(B+h U)] C. Subtraction gives these seven linear products per group in the split used by Limit.cs

```text
E B (C+h Vc) + f A U (C+h Vc) + l H (B+h U) Vc
+ I B R + A K R + P L C + H L Jc
```

The rest is h times [E U (C+h Vc) + I K R + P L Jc]. Each finite-N JSON stores the four projected triples per group in `z` (p half, r, t, q half), the scaled displacements in `delta`, and the 21 linear triples in `terms`, all in original mode order. The full remainder is J(z,delta) + h Q(z,delta) + h² F(delta). In [results.txt](results.txt), max_delta uses unit legs before scaling and linear_gap omits the higher terms.

If m diverges and the displayed factors converge, the limiting remainder is the seven-product expression at h = 0 summed over groups. Across the samples m times the largest unit-leg change lies near 1.80 and m times the higher-order norm lies near 3.2. These measurements do not establish convergence.

## Constant equation

For a candidate folded family with factors X+sV+O(s²) and multiplier 1/s, the equations are F(X) = 0 and J(X,V) + remainder + F(S) = T. The bounded five terms S have indices 0,1,2,45,46. The tool uses the largest point, folds the large weights divided by N into one leg per product, and projects these factors toward F(X) = 0. Each of three truncated SVDs supplies two corrections with the same Jacobian. The initial V is N times the difference between the input folded factors and X. A linear least-squares fit adjusts V and the 21 displacement vectors with X, f, l, R, L and S fixed. The export uses the singular gap 0.10492 to 0.000014564. Including 14 more directions costs an adjustment of 5.056 versus 0.06446 for a gap reduction below 8 × 10⁻⁸.

[Replay.cs](Replay.cs) unfolds the candidate with s = t². This choice constructs a test family independently of the observed scaling of m with N. Read the arrays in factors.json as

```text
t⁻² F(X + tY + t²W) + t⁻¹ F(M + tD) + F(S).
```

X has 33 triples in order 6..38. M has nine in group order (d,r,t). Y changes only p's c leg by −R−fC and q's b leg by −L−lB, so J(X,Y)+F(M) cancels and Q(X,Y) vanishes. Subtract f Vc and l U from the same legs of V to obtain W. Thus J(X,W)+J(M,D) equals J(X,V)+F(remainder), where `remainder` holds the 21 fitted triples. The two constant evaluations agree within 2.54 × 10⁻¹⁵. The measured double and simple pole norms are 6.79 × 10⁻¹⁶ and 4.72 × 10⁻¹⁶. Floating-point pole residuals can grow under division by t² or t. The fit gives no exact cancellation or border-rank certificate.

## Joint fit

The four-argument mode uses the sparse frame exported by [Circuit](../Circuit/README.md). The variables comprise the 33 basis vectors, two logarithmic parameters, first-order directions V and D, the two free legs per block and the five constant triples. The 2,786 scalar variables enter a damped least-squares solve of the 4,096 constant equations. A directional finite difference checks the Jacobian. Both pole identities are built into the model over exact coefficients. Floating-point evaluation leaves small residuals at all three powers in [joint.json](joint.json), which the [integer replay](../Certificate/results.txt) measures. [joint.txt](joint.txt) gives solver diagnostics.

## Reproduce

Run from this directory with .NET 10 and a Windows x64 ILP64 OpenBLAS DLL exporting scipy_LAPACKE_dgesdd64_. Set $blas to its containing directory. The CPU tool writes the JSON files in the working directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:DOTNET_PROCESSOR_COUNT = '2'
dotnet build -c Release -p:RestoreSources="$pwd" -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
dotnet bin/Release/net10.0/Remainder.dll ../Lab/next/lower $blas | Tee-Object results.txt
dotnet bin/Release/net10.0/Remainder.dll ../Lab/next/lower $blas ../Circuit/frame.json 12 | Tee-Object joint.txt
```
