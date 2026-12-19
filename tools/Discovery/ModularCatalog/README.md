# Modular orbit search

Run from the repository root with the .NET 10 SDK and a fresh output directory. The project links the [catalog](../Catalog/README.md) action and orbit code, including its Fit dependency. It regenerates the group descriptions under bin and reads type IDs and integer anchors from results/discovery-audit/Catalog. The search uses integer arithmetic, two CPU workers and no external packages.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '2'
$p = 'tools/Discovery/ModularCatalog'
$o = "$p/obj/example"
dotnet build $p -c Release -m:1
$exe = "$p/bin/Release/net10.0/ModularCatalog.exe"
& $exe $o 12 8
& $exe refine $o 24
& $exe verify $o "$o/profile.csv"
```

The first command after the build sets the number of starts per action, field, basis and rank and the number of sweeps. The first start uses the type IDs of the best catalog fit and fresh modular coefficients. Remaining starts alternate layout zero with a random partition and draw types uniformly within each size. The cut arm additionally removes every union of whole orbits of the required size from five Strassen-square anchors. Seeds depend on group order in the catalog, field, rank and job index. Keep the same start count to reproduce cut seeds.

## Moves

- Each representative belongs to the image of the catalog's signed stabilizer sum. The prime must be coprime to the group order. Sparse projected matrix units initialize the factors with a dense fallback. Each orbit has one nonzero scalar weight, including orbits that permute all three legs. Products must be nonzero and distinct within their orbit. Different orbits can overlap.
- A sweep visits every orbit in random order. It proposes six replacements from random nonzero residual entries after removing the orbit, then probes six random projected coordinate directions. Each probe scans all nonzero steps for 5, 7 and 11, or ±1 and two random nonzero steps for 101. For each proposal, an exact histogram selects a weight minimizing the number of wrong coefficients. The walk allows some ties. The joint weight solve can accept zero weights only at an exact solution.
- Each sweep finishes with elimination for all weights. The refine command runs separate joint factor solves on saved endpoints. It picks up to ten orbits, choosing one stabilizer-fixed leg on each. All 16 projected columns per selected leg are eligible. Different cosets may send that leg to different positions. The combined map is linear because each product varies in just one factor. Both solves take a maximal independent set of shuffled equations, set free corrections to zero and accept only improvements on the full target.
- For C5, C15 and D5 over 11 and 101, a second search conjugates all factors by the matrix evaluating degree-three polynomials at the four nontrivial fifth roots. This diagonalizes the companion generator on the vertices. Hamming counts depend on basis. Verification also checks whether the residual vanishes in the original coordinates.

## Data and limits

`runs.csv` counts full orbit scores in tested, changed blocks in moves, the subset from replacement steps in rewriteMoves and accepted weight solves in joint. Timings overlap across workers. `controls.csv` covers recovery of damaged weights and one damaged coordinate in a known free orbit. `linear.csv` includes the refinement controls with several free orbits damaged on the first leg. `timing.txt` gives elapsed seconds.

Checkpoints store each orbit's catalog ID, scalar Weight and concatenated triples of row-major 4×4 trace factors in coset order, reduced modulo P. Fifth selects the evaluation basis. The verifier checks signed stabilizers, exact orbit size, coset images and all trace coefficients. It separately multiplies every matrix-unit pair with transposed output factors. Its optional CSV contains the ranks of the three residual flattenings.

The solver samples signed sectors only. Finite fields can admit additional characters. Hamming descent can stall at sparse errors, and inconsistent linear systems admit many row subsets. Neither a failed search nor residual flattening ranks give a lower bound on unrestricted multiplication rank. Exact field identities would still need separate lifting and verification over the desired coefficient domain.
