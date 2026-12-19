# Exact quadratic walks and projective completion

Run from the repository root with .NET 10. The executable uses one CPU worker and the BCL. The two optional integers specify trials per ordinary start and maximum moves per trial. Output goes under the directory argument.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '2'
$app = 'tools/Discovery/Quadratic'
$exe = "$app/bin/Release/net10.0/Quadratic.dll"
$out = "$app/obj/demo"
dotnet build $app -c Release -m:2 -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true -p:UseSharedCompilation=false
dotnet $exe walk "$out/greedy" 64 384
dotnet $exe explore "$out/explore" 64 384
dotnet $exe dyadic "$out/dyadic" 64 384
dotnet $exe screen $out
```

## Exact walks

Each coefficient is (a + bz)/4 with z² = −1 − Ez. E is 0 for i and 1 for ω. The real comparison uses b = 0. The 48-product start evaluates [the rational family](../../../results/upgrade-85/rational-48.json) at z or at 1 for real runs. Strassen squared and schoolbook start over the integers. Each term stores A, B and C in row-major order for tr(ABC). Saved JSON contains flat term-major numerator arrays a and b.

For two terms (A,B,C) and (qA,D,F), replace B by B + uqD and F by F − uC. The code tests both orientations and all three modes. Units u include ±i or ±ω and ±ω² in the respective rings. The dyadic search adds twice and half each unit. Exact division, integer numerators and squared numerator norm at most 256 limit the moves. Two parallel modes permit a merge if the remaining vector fits. A two-to-three expansion of (A,B,C) and (D,F,G) gives

    (A − hD,B,C) + (D,F + uB,G) + (hD,B,C − (u/h)G)

for units h and u. The greedy walk mixes random flips with scored flips favoring sparsity and possible merges. Explore and dyadic sample up to 96 expansion candidates for additional proportional legs and use bursts of random moves. The ceilings are 54 from the family and square, 64 from schoolbook. The planted test expands the family once, disables further expansion and allows 12 moves.

The program checks each seed, planted expansion, final state and saved sample by independently multiplying polynomials in Z[X], then reducing the sums modulo the defining polynomial at all 4,096 positions. It stops a trial at 47 or fewer products and saves every such hit. One changed sample at the minimum product count is saved when available. The 64-bit projection fingerprints used for tabu filtering and revisit counts can collide and do not classify equivalence. Peak non-real terms count terms having a non-real entry ratio within at least one leg. Non-real flips count u outside Q. Aimed edge raises count expansions with score above 400, sufficient to require an additional proportional leg.

## Projective completion

The screen reads all JSON endpoints in results/discovery-audit/Complex/deep. For every leg divide by its largest entry in modulus. For each radius 1, 2, 3, 4, 6, 8, 12 and 16, enumerate nonzero lattice pivots up to units within that radius. Fit nearest lattice numerators independently and retain the least squared ratio error per leg. This permits complex pivots even on real inputs.

For each cyclic pair of fitted legs form the design columns from their tensor products. Append the 16 target slices and compute ranks at both roots of the field polynomial modulo 277 and 313. Both primes exceed the maximum pivot norm 256. A nonzero minor after reduction stays nonzero over the quadratic field. If the augmented rank exceeds the number of distinct projective pair columns, the remaining leg has no solution even with unrestricted field coefficients. Equality or a smaller rank is inconclusive. The screen checks noisy, rescaled known legs against their original directions and tests deletion of a term.

These searches cover bounded walks and selected projective fits. They do not undo arbitrary changes of basis, enumerate all nearby fits or certify a tensor rank lower bound.
