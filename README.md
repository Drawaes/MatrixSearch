# Exact 4×4 matrix multiplication

## Research objectives

The primary goal is to multiply two arbitrary 4×4 matrices using **47 or fewer bilinear products** with rational coefficients, then reduce the product count further. Each product multiplies a linear combination of entries from the first matrix by a linear combination from the second. Linear combinations of these products must give all 16 output entries. The count excludes additions and multiplication by fixed constants.

- **Find an exact formula.** Search ranks 40–47 and independently verify all 4,096 tensor coefficients using exact arithmetic. [Wierenga's lower bound of 40](https://github.com/NicholasWierenga/matmul-rank-4x4-lower-40) for exact complex bilinear formulas applies over the rationals by inclusion.
- **Prove exclusions.** Specify which coefficients, factors or symmetries a proof assumes, and record what remains open.
- **Measure search quality.** Compare methods on matched inputs, track coefficient growth and cancellation, and distinguish new candidates from repeated starts.

**The lowest product count verified here for general 4×4 multiplication over the rationals is 48.** The [one-parameter family](proofs/Matrix-exact-48-family.zip) works for every nonzero rational parameter. The search leaves open whether a smaller formula exists.

**The verified border-rank upper bound here is 47.** The [integer certificate](tools/Rank47/ExactBorder/border47.json) uses 47 parameter-dependent products. The coefficient of the second power of the parameter recovers the target, with all lower coefficients zero. A [search over the 262 free corrections](tools/Rank47/Corrections/README.md) eliminated degrees five and six and proved that at least 24 degree-three entries survive for these fixed starting factors. Ordinary rank at most 47 remains open here. See the [proof, verification commands and research handoff](tools/Rank47/README.md). Verification uses .NET 10 on CPU and leaves the search checkpoint untouched.

## Results and proof archives

The [discovery benchmarks](results/discovery-audit/Report.md) cover exact GPU walks, finite-field projection, numerical optimization, symmetry, solver and learned-search tests. The [reproduction guide](tools/Discovery/README.md) lists their controls and limits.

The [two-hour continuation](tools/Rank47/README.md#two-hour-field-run) ended at round 39,645,131. Rank-47 relative error improved by 9.07% at norm cap 1,024 and 8.46% at 2,048. Both leaders descend from the Lab border formula. None of the 18 additional binary sums lifted modulo four. The [run archive](proofs/Matrix-rank47-field-run.zip) verifies numerical leaders, the retained prime-7 candidates and 62 fixed-digit obstructions.

[Follow-up rank-47 controls](tools/Rank47/README.md#follow-up-controls-after-b9b5193c) tested 64 algebraic families, coupled leading-space changes, the F₇ walk and lower-digit repairs. The best new finite-field point still has 44 incorrect entries. The [standalone replay](proofs/Matrix-rank47-field-controls.zip) checks all 18 field leaders.

The [preceding 30-minute continuation](tools/Rank47/README.md#coplanar-continuation) lowered rank-47 relative error by 9.16% at norm cap 1,536. The wider GPU dependency detector found circuits of up to 33 products. All nine additional binary representations were blocked from lifting modulo four with their binary factors fixed. The [replay archive](proofs/Matrix-rank47-coplanar-run.zip) includes the numerical points and obstruction witnesses. The verified ordinary upper bound remains 48.

The [live portfolio](docs/rank-search.md#live-portfolio) keeps rank-47 and rank-46 populations. Its nine GPU engines include signed symmetry searches at ranks 46 and 44, independent field starts at ranks 44–47, exact walks from [rational rank-48 deformations](tools/Rank47/README.md#higher-orders-and-exact-paths), joint defect repairs, numerical optimization and [scaled-target repair](src/LiveScaled.cs). The worker distributes elapsed batch time using measured outcomes and adjusts targets every eight seconds of CUDA work. CPU tasks enumerate local graph paths, check dependencies, fit degree-one through degree-three polynomials, repair modular windows and try rational and quadratic reconstruction. Use `live.scheduler.adaptive` for current shares, `live.scheduler.leaders` for matched norm limits and `live.research` for separate reconstruction and polynomial results.

The [quotient graph](docs/rank-search.md#binary-quotient-graph) groups binary formulas related by changes of basis, trace symmetries and product permutations. The original formula and [47 binary exchanges](results/discovery-audit/Report.md#binary-exchange-family) form five classes under these operations. All five fail the first lifting condition. The worker keeps a persistent archive in `quotient.sqlite`, searches for directed connections between classes and sends obstructed representatives to repair windows. Keep the database with the checkpoint. A binary identity alone leaves the rational question open.

The [live circuit search](src/LiveWideCircuits.cs) enumerates every non-singleton support whose binary pair sum has rank one for each completed rank-48 parent. It records tested pivots and explores short exchanges and [paths up to 32 steps](src/LiveCircuitBeamSearch.cs) through ranks 48–52. It reserves starts for [roots with no known exit](src/LiveCircuitBeamQueue.cs), tests two to four coordinated exchanges and compares [mixed block starts](src/LiveWalkBlocks.cs) against matched controls on CUDA. The [walk scheduler](src/LiveWalkSources.cs) allocates structural starts by rank and measures novel descents per GPU second. Inspect `live.walk.quotient.neighborhood.CircuitStatus.wide` for coverage and `live.walk.quotient.NewEndpoints` for new reduced classes. Different paths can end in the same class.

The [trajectory portfolio](src/RankLivePortfolio.cs) maintains up to 24 numerical paths per rank. It follows nearby norm targets, takes [pseudo-arclength steps](src/LiveArc.cs) that can reverse norm direction, and tests [transitions between paths](src/LiveCrossing.cs). [CUDA corrections](native/trajectory.cu) handle continuation, projected descent and groups of cancelling products. Read `live.research.trajectories` for the intermediate norm records and GPU results. The [branch analysis](src/LiveBranch.cs) tests held-out predictions, looks for groups of 8–32 cancelling products and solves Laurent coefficient equations with individual pole orders. The [Jacobian search](src/LiveNullEscape.cs) looks for simultaneous decreases in norm and residual. Inspect `live.research.branches` for the fitted trajectories and GPU polishing outcomes. The [cross-cap analysis](src/LiveFamily.cs) runs separately. A formal border certificate establishes a limiting construction. An ordinary formula requires exact verification at finite coefficients.

The scheduler follows two anchors for six visits each per 15 selections and reserves three selections for other paths. Check `RepeatedSteps` and `DeepestArc` to see how far continuation has progressed. The [worker measurements](docs/rank-search.md#status-and-verification) under `live.usage` report CPU use by the search and SAT processes alongside CUDA kernel time for the same interval.

The [analytical reconstruction](docs/rank-search.md#analytical-reconstruction) fits all 4,096 residual coefficients across five same-origin norm limits. It prioritizes rank 47, tests Laurent expansions against the exact order equations and searches for complementary errors without increasing the product count. The beam search also samples structurally different rank-48 roots with no recorded return to the five reference classes. See the [offline checks](tools/ChecksExpansion/Program.cs) to export a fitted residual and polynomial coefficients without starting a campaign.

The [class 3–4 certificate](proofs/binary-circuit-3-4.json) gives a path through rank-48 vertex 172 with 47 splits, 86 flips and 47 merges. The path reaches at most 62 products. The checker also constructs elementary paths for all 20 ordered pairs of the five reference classes, using at most 63 products. All five endpoints remain obstructed modulo four. Run `dotnet run -c Release --project tools/ChecksCircuit` to verify the moves and the two endpoint classes.

The [deployment checkpoint](results/deployment-20261219/status.json) contains 35,312,447 completed rounds. Its best numerical relative errors are 0.124636% at rank 47 and 0.235189% at rank 46. The sums of product norms are approximately 113,789 and 98,301 times the target norm. [Verification tests](results/deployment-20261219/release-verified.log) cover exact arithmetic, CPU and CUDA agreement, corruption detection and checkpoint recovery. The [run directory guide](docs/rank-search.md#live-portfolio) explains how to continue from the saved state.

The [research guide](Matrix-search-eliminations.md) explains the exclusions and links to the [proof archives](proofs/). Extract each archive into a separate directory and read the enclosed Markdown files for its assumptions and verification steps.

| Question | Verified result |
|---|---|
| Can one unrestricted product complete 46 products that each retain two factor directions from a single reference product? | [All 1,128 pairs of omitted reference labels are excluded](proofs/Matrix-free-product-proof.zip). |
| What if two products are unrestricted and the other 45 follow the same rule? | [128 of 17,296 omitted triples are excluded](proofs/Matrix-two-free-128.zip). |
| Can a triangular splitting with 26 fixed products reach 47? | [999,694 of 1,000,000 tested parameter tuples are excluded](proofs/Matrix-triangular-466.zip). The remaining 306 are unresolved. |
| Can two of the reference formula’s four 12-product blocks be compressed together? | [Each of the six block pairs has rank exactly 24](results/upgrade-96/PairCertificate.md) over characteristic zero. |

These counts describe different, potentially overlapping families. Adding them would not give a count of distinct algorithms.

### Completed five-day GPU campaign

The [final report](results/rank-5d-20261213-1410/latest.md) covers the campaign that ended on 18 December 2026. The [saved state](results/rank-5d-20261213-1410/search/status.json) records 35,312,357 completed rounds and 22,275,502,063 starts, including restarts and controls. The [verified improvement list](results/rank-5d-20261213-1410/verified-ranks.json) is empty.

| Target products | Final relative error | Final relative error with coefficient limits |
|---:|---:|---:|
| 47 | 0.3169683% | 0.5074916% |
| 46 | 0.4447339% | 0.9124099% |
| 45 | 1.1167903% | 2.2018438% |

These are numerical fits from the final checkpoint. The pre-restart log recorded a lower rank-47 error of 0.2662084%. Recovery restored an earlier set of coefficients. The [research record](results/upgrade-117/Research.md) distinguishes the deployed worker from the isolated trials of the current two-slot selection rule.

## Build and test

Run the PowerShell commands from the project root. The Windows [build script](build.cmd) targets CUDA compute capability 12.0 (`sm_120`). It uses the installation paths for CUDA 13.4, Visual Studio 2022 Enterprise and MSVC 14.44.35207. Adjust those paths and the GPU target for other systems. The [project](MatrixSearch.csproj) uses .NET 10 and C# 14. [global.json](global.json) requests SDK 10.0.403 with patch roll-forward.

The rank verifier launches `python` from `PATH`. Keep [dyadic_gpu_verify.py](dyadic_gpu_verify.py) and [replay.py](replay.py) together in the project root. The default rank-48 control is [results/orbit-rank48/best.json](results/orbit-rank48/best.json), with a separate [verification report](results/orbit-rank48/independent-verification.json).

```powershell
.\build.cmd
if ($LASTEXITCODE) { throw "Build failed" }
$app = 'bin/Release/net10.0/MatrixSearch.dll'
dotnet $app rank-gpu-test
```

The test checks CPU and CUDA scores, recovers a damaged 48-product control, rejects corrupted coefficients and exercises archive recovery and checkpoint migration. It writes test results under `results/rank-gpu-test/`. The [live route tests](docs/rank-search.md#live-route-tests) cover the production search components, equivalence checks, graph recovery and adaptive scheduling.

## Run the GPU search

For the integrated search, run from the repository root. The release build compiles the CUDA kernels, the search executable and the SAT worker. Keep the three pinned repositories in `upstream/` available. On a fresh checkout use `git submodule update --init --recursive`. Historical results include large SQLite files and checkpoints. Allow enough storage for both the Git object database and the expanded working tree.

```powershell
$app = 'bin/Release/net10.0/MatrixSearch.exe'
& $app rank-campaign --live --days 1 --output results/live-new
```

To give a stopped or completed exploratory portfolio a new duration, add `--resume` and use the directory containing `checkpoint.json` and its matching `starts.sqlite`. To preserve the deadline after an orderly stop, remove the stop marker and specify `--resume --keep-deadline` without a duration. After a crash use `--recover`. The [live status fields](docs/rank-search.md#status-and-verification) distinguish discrete work from numerical starts. Directories matching `results/live-*/` are working data outside the committed research snapshot.

Use a new or empty output directory. These commands start a short run and then continue it for one additional round. Use `--minutes 15` in place of `--rounds 1` for a timed run.

```powershell
$app = 'bin/Release/net10.0/MatrixSearch.dll'
dotnet $app rank-gpu --rank portfolio --core --rounds 1 --output results/smoke
dotnet $app rank-gpu --resume --rounds 1 --output results/smoke
```

The default `rank-gpu` portfolio targets 47 down to 40 products. It uses seed `20261213`, 1,024 walks and 256 sweeps by default. Individual search methods can use different batch sizes. The solver combines numerical refinement, compression, transfers between ranks and modular repairs. After verifying an improvement, the portfolio focuses on the next lower rank until it reaches 40.

| Option | Behavior |
|---|---|
| `--live` | Runs the [live scheduler](docs/rank-search.md#scheduling-and-recovery) with its own batch sizes. Requires the exploratory portfolio. Use a separate directory for `--core` or dedicated symmetry trials. |
| `--core` | Adds the [15-product residual search](docs/rank-search.md#fifteen-product-core-search) and related full-formula experiments to the exploratory portfolio. One route fixes 32 products and tries to replace the remaining 16 with 15. |
| `--rank 47` or `--rank 45-47` | Selects specific targets instead of the portfolio. Omit `--core`. The solver also accepts 48 as a control. |
| `--explore off` | Disables the exploratory strategies for a comparison run. Omit `--core` because it requires exploration. |
| `--source none` | Omits the default source formula. The separate `rank-gpu-blind` benchmark targets 48 from random starts. |
| `--parents PATH` and `--warm-start PATH` | Import checkpoint candidates for deletion or for the same ranks, respectively, when starting a run. |
| `--resume` | Restores the saved solver settings, populations and counters. Supply the same output directory and a new duration or round limit. |
| `--inject PATH` | Imports additional candidates at matching ranks during resume. You can repeat `--parents`, `--warm-start` or `--inject` to read multiple checkpoints. |

For a supervised run, choose a separate output directory.

```powershell
dotnet bin/Release/net10.0/MatrixSearch.dll rank-campaign --core --days 3 --output results/three-days
```

The supervisor stores the deadline and worker state in `campaign.json`. It retries failed workers up to its failure limit. Use `--recover` for a pending campaign, or `--resume --keep-deadline` for a stopped or failed campaign with time remaining. The optional `--on-logon` flag registers Windows sign-in recovery. See [supervised runs](docs/rank-search.md#supervised-multi-day-runs) for the recovery commands.

To request a stop, create a file named `stop` in the run directory. Remove it before resuming. Copy a stopped run as a complete directory, including both checkpoints when available, `starts.sqlite`, `source.json` when present, and `records/`.

### Interpret the output

- `status.json` reports `bestNumerical`, `boundedCandidates` and `normCandidates`. Relative error is the Frobenius norm of the tensor residual divided by 8. For a bounded candidate, each term’s three maximum absolute factor entries have a product greater than zero and at most 64. The separate norm limits constrain the sum of the product norms divided by 8. A large ratio can indicate cancellation. For ranks 45 and higher, `geometry` reports alignment between pairs of factors and opposition between whole products.
- `coreSearch.free47.cuts` tracks the ternary search. The [selection rule](src/RankCutArchive.cs) keeps up to nine low-error profiles and gives two of three exploratory slots priority to candidates missing the fewest independent target slices across the three orientations. A lower defect score alone does not certify a solution.
- A proposed improvement is written to `improvement-<rank>.json`. Check `independent-verification.json` and the matching formula hash before reporting a result. A small residual, a modular identity or a limiting family with growing coefficients cannot certify an exact rational formula.

The [GPU search guide](docs/rank-search.md) covers the solver, symmetry trials, compression, cancellation controls and checkpoint formats. For the parameterized rank-48 identity, see the [rational coefficients](results/upgrade-85/rational-48.json) and [verification log](results/upgrade-85/family-check.log).

## Related experiments

| Guide | Purpose |
|---|---|
| [Rank-48 symmetry search](docs/orbit-search.md) | `orbit-search` fits a 48-product formula from random coefficients under a fixed group action. `orbit-benchmark` compares FP32 execution with a 49-product control and cuBLAS. |
| [Bounded construction search](docs/structural-search.md) | `structural` explores compositions and embedded subproducts, then checks the rational identities. |
| [Dyadic search](docs/dyadic-search.md) | `dyadic-gpu` explores exact scaled-integer splits, merges and flips. The 68,455-move replay uses a known rank-48 target. `dyadic-gpu-recovery` tests local recovery separately. |

### Replay the integer formulas and shifted-chain certificates

The independent replay checks the upstream certificate report, baseline fixtures, saved family specifications and integer formulas, including a deliberately corrupted sign. It requires the local `upstream/finite-extraction/supplement-shifted-chains/` directory. The generated multiplier test compares 3,000 products with a `BigInteger` implementation.

```powershell
python -I -B replay.py --all-improvements
dotnet bin/Release/net10.0/MatrixSearch.dll generated-test
```

### Run the certificate and integer searches

Run the following workflow after building. It uses the local `upstream/` sources and shares fixed paths under `results/`. Use a separate working copy to preserve the supplied results. The `formulas` and `generate` commands also write generated C# source. Rebuild before testing generated code.

```powershell
python -I -B verify.py --baseline --output results/baselines.json
dotnet bin/Release/net10.0/MatrixSearch.dll test
dotnet bin/Release/net10.0/MatrixSearch.dll formulas
dotnet build -c Release
dotnet bin/Release/net10.0/MatrixSearch.dll generated-test
dotnet bin/Release/net10.0/MatrixSearch.dll order-dp
dotnet bin/Release/net10.0/MatrixSearch.dll recurrence
dotnet bin/Release/net10.0/MatrixSearch.dll search --minutes 45
dotnet bin/Release/net10.0/MatrixSearch.dll flips --minutes 15
dotnet bin/Release/net10.0/MatrixSearch.dll generate
dotnet build -c Release
dotnet bin/Release/net10.0/MatrixSearch.dll generated-test
dotnet bin/Release/net10.0/MatrixSearch.dll benchmark
python -I -B replay.py --all-improvements
dotnet bin/Release/net10.0/MatrixSearch.dll report
```

The `search` and `flips` commands use seed `20261211` for a fresh run. The duration applies to each invocation. Resume them from their respective checkpoints with the following commands.

```powershell
dotnet bin/Release/net10.0/MatrixSearch.dll search --resume --minutes 10
dotnet bin/Release/net10.0/MatrixSearch.dll flips --resume --minutes 10
```

Use `dotnet bin/Release/net10.0/MatrixSearch.dll replay-flip results/flip-improvement-1.json` to replay the supplied flip witness. Ctrl+C or a stop file (`results/stop-family` for `search`, `results/stop-flips` for `flips`) requests a stop at a batch boundary. Remove the stop file before resuming. The family checkpoint stores the random state, iteration count, beam, screened frontier and timing counters. The flip checkpoint stores the next seed, counters and verified winners.

## Shifted-chain certificates

The `search` command looks for finite certificates in the [shifted-chain construction](upstream/finite-extraction/README.md). It uses floating-point scores to choose candidates and the upstream rational-interval checker to certify them. The counts `rStar` and `mStar` refer to batches of copies in that construction. The separate `rank-gpu` command targets the product count for a single 4×4 multiplication.

Forward arities consist of a repeated arity `D`, an ordered variable sequence, and the ramp `(3j,3j-1)` for descending `j`. The initial grid uses `D=4`, `t=1`, `R=2..18`, sequence lengths `0..3`, variable arities `2..16`, `L=1180..1260` in steps of five, and `N=28336`. Regression counters are 61,472 paths, 1,045,024 settings, 2,084 incoming pairs, 13,872 histogram/ramp groups, and 235,824 grouped scores. See [the saved grid measurements](results/score-benchmarks.json) for the counts.

For equal histograms, the exact final `s` determines order dependence. Partial-chain pruning uses componentwise dominance of both coordinates. The order dynamic program retains a frontier for each remaining multiset and carries a compact order witness. It uses exact affine bounds to compare completed chains and exact recurrence when those bounds overlap.

For a repeated arity `D`, write `x=3c-1`, `y=3r-1`. A transition satisfies `(x,y) -> (y,((D+2)x+y+3e)/D)` with integer `0<=e<D`. The implementation computes an exact prefix and uses powers of the integer matrix `[[0,D],[D+2,1]]` divided by `D^L` to enclose the remainder. Equal prefix pairs share the same exact continuation. All narrowing operations in the small-state dynamic program are checked.

Expanded exploration uses thresholds `2.26`, `2.255`, `2.2525`, variable lengths through eight, variable arities through 32, and a beam of 96 distinct structures per threshold. Mutations refine `L` and `N` at unit resolution and change order, length and ramp. Random restarts use `scale=.01/(target-2.25)`, `D` from `max(2,floor(3*sqrt(scale)))` through `floor(8*sqrt(scale))`, `L` in `[floor(700*scale),floor(3000*scale))`, `R` in `[2,40)`, and `N` in `[floor(14000*scale),floor(60000*scale))`. Mutated widths are clamped to `1,000..500,000`, ramps to `2..64`, and repeated-run lengths are at least ten. At batch indices divisible by 16, the solver runs order optimization if the sequence has more than three variable arities.

The screen uses cached multinomial-mode logarithms and binary-searches the least feasible `k`. The logarithmic approximations and beam pruning are heuristic. The [screened frontier](results/pareto-screened.json) contains unverified candidates. Its iteration marker identifies the coverage of the retained history. The [verified frontier](results/verified-frontier.json) contains independently certified checkpoint winners. Coefficient-generation cost and seed-size bounds are separate from copy-count scoring.

### Certified costs

The [saved certificates](results/best-certificates.json) include factored counts, digit counts, outward logarithm intervals and a conservative seed-size bound. The [summary](results/summary.json) lists the following bounds for the supplied specifications.

| Threshold | Certified Phi upper bound | Decimal digits of rStar | Decimal digits of mStar |
|---|---:|---:|---:|
| 2.26 | 2.259999990565 | 205,419,474,324 | 175,651,575,970 |
| 2.255 | 2.254999942815 | 6,533,305,929,138 | 5,922,905,953,224 |
| 2.2525 | 2.252499994427 | 198,169,926,332,746 | 186,531,438,383,799 |

For the family screen, batches smaller than 2,048 use the CPU. Larger batches use CUDA with reusable pinned staging buffers. The [dispatch measurements](results/score-dispatch.json) give median CPU and pinned CUDA end-to-end times of 46.63 ms and 1.99 ms for 235,824 scores. For 512 scores, the medians are 0.11 ms and 0.19 ms. These timings exclude preprocessing and certification.

The [interpolation experiment](results/interpolation.json) tests a conservative enclosure of the two-stage support. It gives no saving over `139 × 67 = 9,313`. The actual composed support, the complete extraction identity and an overhead bound for unbounded depth remain open. The certificate search uses no interpolation discount.

## Integer formulas and performance

The 2×2 regression recovers two seven-product formulas by searching signed cyclic orbits. For the 3×3 and 4×4 integer formulas, the verifier uses the `tr(ABZ)` convention. The coefficient `W[k,i]` contributes to the output entry `C[i,k]`. The `flips` command runs 256 walks of 1,024 steps per batch. It tests signed changes in the ternary or wider integer encoding and keeps schedule improvements separately from raw addition counts.

The generated C# multipliers use `Int64`. Callers must keep intermediate values in range. The table counts binary additions and subtractions in the generated schedules.

| Multiplier | Products | Additions and subtractions |
|---|---:|---:|
| [2×2](src/GeneratedRankSeven.cs) | 7 | 18 |
| [3×3](src/GeneratedSide3.cs) | 23 | 60 |
| [4×4](src/GeneratedSide4.cs) | 49 | 175 |

The 4×4 integer schedule and the 48-product rational family use different coefficients. The [integer schedule file](results/schedule-winners.json) identifies the formula used by `generate` for each of sides 3 and 4.

### FP32 multiplication benchmark

The multiplication benchmark tests sizes 255, 256, 257, 1,024 and 4,096 with random, sparse, identity and cancellation-heavy FP32 inputs. Methods include cuBLAS pedantic FP32, explicitly enabled TF32, conventional CUDA tiles of 16 and 32, one and two Strassen levels, fused Strassen packing, and verified 3×3/4×4 formulas. The recursive formula benchmarks use cuBLAS pedantic FP32 for their leaf products. Three warm-ups precede 15 timed repetitions. A full FP64 product of the same FP32 inputs supplies the error reference.

The strict comparison requires `max_abs_error / (n * max_abs(A) * max_abs(B)) <= 1e-6`. The relaxed threshold is `1e-4`. The output-relative comparison requires both the strict bound and relative Frobenius error at most `1e-5`. This matters for cancellation-heavy inputs where a small input-scaled error can still be large compared with the output.

The [saved benchmark](results/multiply-benchmarks.json) includes the following medians for random 4,096×4,096 inputs. Device-resident times include packing, padding, products and recombination where applicable. Host-to-host times include transfers and output initialization. The [summary](results/summary.json) groups the results by accuracy threshold.

| Method | Device-resident | Host-to-host | Relative Frobenius error |
|---|---:|---:|---:|
| cuBLAS pedantic FP32 | 1.914 ms | 14.327 ms | 5.75 × 10⁻⁷ |
| Fused one-level Strassen | 1.981 ms | 13.864 ms | 1.62 × 10⁻⁶ |
| cuBLAS TF32 | 0.835 ms | 13.928 ms | 2.61 × 10⁻⁴ |

### Additional checks and benchmarks

```powershell
dotnet bin/Release/net10.0/MatrixSearch.dll orderbench
dotnet bin/Release/net10.0/MatrixSearch.dll scorebench
dotnet bin/Release/net10.0/MatrixSearch.dll cpu-flips
dotnet bin/Release/net10.0/MatrixSearch.dll benchmark --smoke
python -I -B interpolation_check.py
dotnet build -c Release -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
dotnet format style MatrixSearch.csproj --diagnostics IDE0005 --verify-no-changes --no-restore
```

## Sources

- [Shifted-chain manuscript and supplement](https://github.com/SECQUOIA/finite-extraction-matrix-multiplication), revision `db13b629728ea5b3606b27959ceec93596557313`.
- [Public rational schemes](https://github.com/dronperminov/FastMatrixMultiplication), revision `17eeaf7e60843ce7e0b75cb7a839fb4373759cc3`.
- [Ternary flip-graph reference](https://github.com/dronperminov/ternary_flip_graph), revision `1ab814b34a592ee8fd4a7dac1ac174c1d8baca69`.
- [GPU flip-graph paper](https://arxiv.org/abs/2609.17533) and [artifact](https://zenodo.org/records/23043062). Its measurements concern GF(2) arithmetic.
