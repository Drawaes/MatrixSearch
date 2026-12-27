# Search campaigns

The runs below used different budgets, starting populations and objectives. A start may revisit a previous point. Finite-field identities require a separate lift to obtain a rational formula. None of these campaigns produced an exact rational formula with fewer than 48 products.

The [verification guide](../tools/Rank47/README.md) gives the arithmetic checks. The [core proofs](../proofs/) include the reference formulas and verification code. The full campaign directories, checkpoints and optional replay archives are local working data.

## Five-day GPU campaign

The run ended on 18 December 2026 after 35,312,357 rounds and 22,275,502,063 starts, including restarts and controls. No candidate passed verification at a lower product count.

| Target products | Final relative error | Final relative error with coefficient limits |
|---:|---:|---:|
| 47 | 0.3169683% | 0.5074916% |
| 46 | 0.4447339% | 0.9124099% |
| 45 | 1.1167903% | 2.2018438% |

These are numerical fits from the final checkpoint. The pre-restart log recorded a lower rank-47 error of 0.2662084%. Recovery restored an earlier set of coefficients.

## Continuations

| Run | Finding | Further details |
|---|---|---|
| [Lab starts](../tools/Rank47/README.md#live-search-results) | Numerical leaders improved along a known border construction. The norm constraint matters when comparing residuals. | [Lab curve](../tools/Rank47/Lab/curve/) |
| Coplanar walks, 30 minutes | Wider dependency detection found circuits of up to 33 products. All nine new binary formulas failed the fixed-digit lift modulo four. | [41 obstructions](../tools/Rank47/README.md#coplanar-continuation) |
| [Field search, two hours](../tools/Rank47/README.md#two-hour-field-run) | The 19 retained candidates over the field of seven elements reduced to nine distinct formulas after normalizing scales and product order. | [62 obstructions](../tools/Rank47/README.md#two-hour-field-run) |
| [Diversity search, one hour](../tools/Rank47/README.md#one-hour-diversity-run) | Distinct two-error candidates could still share 46 of 47 products. This led to checking product overlap during selection. | [Candidate comparisons](../tools/ChecksDefect/DiversityControls.cs) |
| [Screened search, one hour](../tools/Rank47/README.md#one-hour-screened-run) | Four integer formulas recovered 61 required monomials without introducing any off-target terms. The remaining three monomials prevent full multiplication. | [Partial identities](../fixtures/partial.json) |

The screened run finished at round 39,966,705. [Subsequent work](../tools/Rank47/README.md#search-after-the-screened-run) examines the geometry of the rank-48 family, explores symmetric decompositions at lower ranks and tests coupled repairs.

## Research controls

The [live portfolio](rank-search.md#live-portfolio) keeps rank-47 and rank-46 populations. Its nine GPU engines include signed symmetry searches at ranks 46 and 44, independent field starts at ranks 44–47, exact walks from [rational rank-48 deformations](../tools/Rank47/README.md#higher-orders-and-exact-paths), joint defect repairs, numerical optimization and [scaled-target repair](../src/LiveScaled.cs). The worker distributes elapsed batch time using measured outcomes and adjusts targets every eight seconds of CUDA work. CPU tasks enumerate local graph paths, check dependencies, fit degree-one through degree-three polynomials, repair modular windows and try rational and quadratic reconstruction. Use `live.scheduler.adaptive` for current shares, `live.scheduler.leaders` for matched norm limits and `live.research` for separate reconstruction and polynomial results.

The [quotient graph](rank-search.md#binary-quotient-graph) groups binary formulas related by changes of basis, trace symmetries and product permutations. The original formula and [47 binary exchanges](../fixtures/binary47.json) form five classes under these operations. All five fail the first lifting condition. The worker keeps a persistent archive in `quotient.sqlite`, searches for directed connections between classes and sends obstructed representatives to repair windows. Keep the database with the checkpoint. A binary identity alone leaves the rational question open.

The [live circuit search](../src/LiveWideCircuits.cs) enumerates every non-singleton support whose binary pair sum has rank one for each completed rank-48 parent. It records tested pivots and explores short exchanges and [paths up to 32 steps](../src/LiveCircuitBeamSearch.cs) through ranks 48–52. It reserves starts for [roots with no known exit](../src/LiveCircuitBeamQueue.cs), tests two to four coordinated exchanges and compares [mixed block starts](../src/LiveWalkBlocks.cs) against matched controls on CUDA. The [walk scheduler](../src/LiveWalkSources.cs) allocates structural starts by rank and measures novel descents per GPU second. Inspect `live.walk.quotient.neighborhood.CircuitStatus.wide` for coverage and `live.walk.quotient.NewEndpoints` for new reduced classes. Different paths can end in the same class.

The [trajectory portfolio](../src/RankLivePortfolio.cs) maintains up to 24 numerical paths per rank. It follows nearby norm targets, takes [pseudo-arclength steps](../src/LiveArc.cs) that can reverse norm direction, and tests [transitions between paths](../src/LiveCrossing.cs). [CUDA corrections](../native/trajectory.cu) handle continuation, projected descent and groups of cancelling products. Read `live.research.trajectories` for the intermediate norm records and GPU results. The [branch analysis](../src/LiveBranch.cs) tests held-out predictions, looks for groups of 8–32 cancelling products and solves Laurent coefficient equations with individual pole orders. The [Jacobian search](../src/LiveNullEscape.cs) looks for simultaneous decreases in norm and residual. Inspect `live.research.branches` for the fitted trajectories and GPU polishing outcomes. The [cross-cap analysis](../src/LiveFamily.cs) runs separately. A formal border certificate establishes a limiting construction. An ordinary formula requires exact verification at finite coefficients.

The scheduler follows two anchors for six visits each per 15 selections and reserves three selections for other paths. Check `RepeatedSteps` and `DeepestArc` to see how far continuation has progressed. The [worker measurements](rank-search.md#status-and-verification) under `live.usage` report CPU use by the search and SAT processes alongside CUDA kernel time for the same interval.

The [analytical reconstruction](rank-search.md#analytical-reconstruction) fits all 4,096 residual coefficients across five same-origin norm limits. It prioritizes rank 47, tests Laurent expansions against the exact order equations and searches for complementary errors without increasing the product count. The beam search also samples structurally different rank-48 roots with no recorded return to the five reference classes. See the [offline checks](../tools/ChecksExpansion/Program.cs) to export a fitted residual and polynomial coefficients without starting a campaign.

The [class 3–4 certificate](../proofs/binary-circuit-3-4.json) gives a path through rank-48 vertex 172 with 47 splits, 86 flips and 47 merges. The path reaches at most 62 products. The checker also constructs elementary paths for all 20 ordered pairs of the five reference classes, using at most 63 products. All five endpoints remain obstructed modulo four. Run `dotnet run -c Release --project tools/ChecksCircuit` to verify the moves and the two endpoint classes.

## Restricted families

The [research guide](../Matrix-search-eliminations.md) explains each exclusion and its assumptions. The full witness archives for these historical computations are kept locally.

| Question | Verified result |
|---|---|
| Can one unrestricted product complete 46 products that each retain two factor directions from a single reference product? | All 1,128 pairs of omitted reference labels are excluded. |
| What if two products are unrestricted and the other 45 follow the same rule? | 128 of 17,296 omitted triples are excluded. |
| Can a triangular splitting with 26 fixed products reach 47? | 999,694 of 1,000,000 tested parameter tuples are excluded. The remaining 306 are unresolved. |
| Can two of the reference formula’s four 12-product blocks be compressed together? | Each of the six block pairs has rank exactly 24 over characteristic zero. |

These counts describe different, potentially overlapping families. Adding them would not give a count of distinct algorithms.
