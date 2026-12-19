# Integral symmetry catalog for 4×4 multiplication

From the repository root, use the .NET 10 SDK. The app uses two CPU workers at most for fits, no GPU and no package references. It writes results under the supplied directory. Use a fresh directory for a new run.

```powershell
$p = 'tools/Discovery/Catalog'
$o = 'results/discovery-audit/Catalog'
dotnet run -c Release --project $p -- $o 24 2400 16
dotnet run -c Release --project $p -- verify $o
```

Supply just `$o` to emit the catalog alone. Three numbers give the short iteration limit, long iteration limit and long runs per action and rank. The verifier reads the saved symplectic rank-49 control and numerical best, cut and hit files independently. It checks the rank-49 integer coefficients and symmetry exactly. It checks numerical residuals to absolute tolerance 1e-9.

## Actions and assumptions

A product has three row-major 4×4 factors U,V,W in trace order. The coefficient W[k,i] contributes to output [i,k]. Write S(P,Q,R) for (P U Q⁻¹, Q V R⁻¹, R W P⁻¹), D(P) for S(P,P,P), C for (W,U,V), and T for (Uᵀ,Wᵀ,Vᵀ). Products compose right to left. A permutation sends column eᵢ to eₚ₍ᵢ₎ with one-based cycle notation. F sends e₁,e₂,e₃,e₄ to e₂,e₃,e₄,−Σeᵢ. K sends them to e₂,−e₁,e₃,e₄. J = [0 I₂; −I₂ 0] and H = diag(1,−1,−1,1).

| Action | Generators in order |
|---|---|
| C5 | D(F) |
| C15 | D(F) C |
| D5 | D(F), D((14)(23)) |
| A4 | D((123)), D((12)(34)) |
| S4 | D((1234)), D((12)) |
| Q8 | S(K,K⁻¹,I), S(I,K²,I) T |
| D4 | D((1234)), D((24)) |
| Z2^3 | Three D(P) with a single diagonal minus at positions 1, 2, 3 respectively |
| Split, Skew | D(H) T or D(J) T respectively |
| SplitS3, SkewS3 | C followed in the generator list by the corresponding involution |
| Cycle, Free | C or the trivial group respectively |

D4 and D5 have orders 8 and 10. Q8 has equal nonidentity generator squares and conjugation inverts the first generator. The program checks closure, expected order, faithfulness via distinct integer tensors on a probe, and all 4,096 target coefficients after every group element. It averages tensor traces to compute invariant equation counts over characteristic zero.

## Catalog format

Each action JSON includes sparse 48×48 generator triples [row,column,value] with zero-based indices. Element indices refer to `words` in breadth-first order, with identity e and generators a,b,c. Each subgroup entry lists its members h, generating indices and index size. The program enumerates subgroups up to conjugacy by adjoining elements.

For a product fixed by a stabilizer, allow each factor to pick up a sign, with sign product +1. For rational factors the signs suffice after rescaling legs. Indeed the scalar on any preserved line is a rational root of unity. Transport a vector around each orbit of lines, then adjust lengths to preserve the product. For a transitive three-leg action this last step can require a real cube root. The integral witnesses certify existence of the orbit sizes over Q. The numerical fit operates over R.

`Signs` gives the mask of negative output legs, with −1 outside the stabilizer. The program extends all generator masks by composition, discards inconsistent assignments and sums the signed stabilizer matrices. A missing leg forces a zero product. An `extra` triple records the packed 2-bit generator assignment, outside element and even sign mask fixing the entire image. Each retained type has a nonzero integer `Witness` whose product stabilizer was checked exactly. `Reps` indexes left coset representatives and `Dim` counts linear coordinates before scale redundancies. Sign choices can describe equivalent products.

`Layouts[rank]` lists every nonnegative count vector in `Sizes` order summing with those weights to the rank. Counts refer to product slots, allowing repeated orbits. The catalog covers these embeddings only. A partition makes no assertion about spanning the target.

## Search and controls

The app orthonormalizes the expanded signed stabilizer columns by two passes of modified Gram–Schmidt. It fits the full trace tensor by FP64 L-BFGS with 12 history pairs and Armijo backtracking. The step loop stops on tiny relative improvement, a tiny residual or a failed line search. Every endpoint gets a scalar matrix-unit residual check and a generator check. A relative error below 1e-8 triggers a numerical checkpoint. Exact rational reconstruction is outside the search.

- `pilot.csv` samples a type uniformly per orbit for every size partition. `deep.csv` alternates fresh starts on the lexicographically largest count vector with reruns of the best pilots from their original seeds. `Free` supplies unrestricted starts.
- `controls.csv` records directional derivative tests, perturbed synthetic fits and a schoolbook recovery. `anchors.csv` records rank-49 Strassen-square recoveries. `deletions.csv` compares every whole-orbit deletion of two or three products for those anchors against unrestricted fits with independent perturbations of equal Euclidean length. Both arms use up to 1,200 steps. Deleted indices refer to the anchor orbit order.
- Relative error is the Frobenius norm of the residual divided by 8. `normRatio` is the sum of product norms divided by 8. `peakTerm` is the largest product norm. `ms` includes setup and validation and overlaps between workers. `timing.txt` gives elapsed seconds. Floating-point trajectories and timings can vary with processor and runtime.

The search samples stabilizer types and starts. It does not exhaust signed assignments per partition, impose a norm bound or decide existence at either rank.
