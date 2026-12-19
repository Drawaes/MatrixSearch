# Rational 4×4 symmetry search

The solver targets exactly 48 bilinear products. It uses the subgroup, orbit sizes and matrix types in [Dumas, Pernet and Sedoglavic, sections 3–4](https://arxiv.org/pdf/2506.13242). The program initializes coefficients randomly and reads no reference formula or walk witness. This is a symmetry-guided rediscovery of a known upper bound. The model cannot search for 47 products or establish a lower bound.

## Reproduction

For 34–48 terms use the [direct GPU solver](rank-search.md). It supports unrestricted factors and paired sign symmetries.

Run from the project root. Use a fresh directory for each search. The CPU solver requires .NET 10 and Python with the standard library. The benchmark requires the CUDA build, GPU and imported 49-product control.

```powershell
dotnet build -c Release
dotnet bin/Release/net10.0/MatrixSearch.dll orbit-search --seed 1234 --trials 24 --output results/orbit-trial
python -I -B dyadic_gpu_verify.py results/orbit-trial
.\build.cmd
dotnet bin/Release/net10.0/MatrixSearch.dll orbit-benchmark results/orbit-trial --smoke
dotnet bin/Release/net10.0/MatrixSearch.dll orbit-benchmark results/orbit-trial
```

The search calls the independent verifier automatically. The separate Python command rechecks a saved run. To isolate the solve, place only `MatrixSearch.dll`, `MatrixSearch.runtimeconfig.json`, `MatrixSearch.deps.json`, `dyadic_gpu_verify.py` and `replay.py` in an empty directory and run `dotnet MatrixSearch.dll orbit-search` there.

`report.json` records the random seeds, model identifiers, numerical residuals, basis matrices, coverage and elapsed times. `improvement-*.json` contains the first exact hit per successful model. Different hits may be equivalent under changes of basis. `best.json` contains the selected solution after basis optimization. Each term computes `sum(U*A) * sum(V*B)` and contributes the product times `W[4*column+row]` to the output at that row and column. All input arrays use row-major order. `independent-verification.json` contains endpoint hashes and the corruption test result.

## Model

Each generator in `src/OrbitSearch.cs` consists of three signed permutations on four coordinates. Each entry gives a signed one-based image. These are the actions from equations 24–27 after rationalization with equation 33, removing scalar factors and changing the vertex bases. The three bases, written as columns, are:

```text
(1,0,0,0)  (0,0,0,1)    (0,1,0,0)   (0,0,1,0)
(0,1,1,0)  (1,0,0,1)    (0,1,-1,0)  (1,0,0,-1)
(1,1,0,0)  (1,-1,-1,-1) (0,0,1,0)   (0,0,0,1)
```

The group has 32 elements modulo per-vertex signs. Every action must preserve the schoolbook tensor including signs. The solver keeps one equation per signed coordinate orbit and omits orbits fixed with opposite signs. This leaves 128 scalar equations. The exact verifier always uses all 4,096 coordinates.

The first seed has three rank-one factor matrices, each represented as an outer product of two four-vectors. Its 32 images supply 32 products. For the other seed the solver enumerates involutions and triples of eigenvalue signs with product +1. The resulting 52 models impose a stabilizer on the second seed and use 16 coset representatives. Its three factor matrices vary freely in the selected eigenspaces. No specific coefficient from the published seeds is required.

Each model gets at most `--trials` initializations with consecutive seeds and up to 100 damped Gauss–Newton iterations per initialization. The program checks the analytic Jacobian with a centered directional finite difference. Numerical solutions with squared residual below `1e-16` proceed to reconstruction. It rescales each invariant coordinate pair and transfers scalar factors between legs, then requires every coefficient to be within `0.001/512` of the dyadic grid. A full integer tensor equality and independent Python `Fraction` check certify the exported results. The solver may miss valid solutions because of initialization, numerical convergence or the reconstruction grid.

## Basis optimization

For the least dense raw hit, the solver minimizes total nonzero coefficients over triples of 5,840 bases. Each basis has four distinct ternary rows, first nonzero positive, sorted by enumeration index. It has at most eight nonzeros or mutually orthogonal rows, and absolute determinant in {1, 2, 4, 8, 16}. The row order and signs only permute and sign the transformed entries.

For bases P, Q and R the factors transform as `P U Q^-1`, `Q V R^-1` and `R W P^-1`. The adjacent inverses cancel in the matrix multiplication tensor. Each factor's support cost depends on only two bases. The solver tabulates three pairwise cost matrices using integer cofactors. For fixed P and Q, it adds the minimum second cost over R to the minimum third cost over R. These independent minima give a lower bound even when different R attain them. A pair is skipped only if that bound plus the first cost cannot improve the incumbent. The search covers 199,176,704,000 triples and uses about 195 MiB for the three cost matrices.

The selected formula has 684 nonzero coefficients. This minimum applies to the chosen raw hit and basis library. Without shared sums it uses 572 linear additions or subtractions per 4×4 product. Scalar weights, memory traffic and finite-precision error affect execution cost separately.

## GPU execution

`orbit-benchmark` reloads and verifies the formula. It compares one level of that decomposition with the imported rank-49 algorithm through the same fused packing and recombination kernels, and with pedantic FP32 cuBLAS. Each thread packs or recombines one position across all subblocks. The kernels apply all coefficients including zeros. The reported linear operation counts describe the algebraic formula. Timings include the actual kernel work.

`multiply-smoke.json` covers sizes 31, 32 and 33 including an exact small-integer test. `multiply-benchmarks.json` covers 255, 256, 257, 1,024 and 4,096 with 15 measured trials after three warm-ups. At 4,096 the rank-48 method uses 768 MiB for inputs, output and explicit temporary arrays, excluding coefficient storage, the FP64 reference and library allocations.

Use `meetsBothTolerances` to require input-scaled maximum error at most `1e-6` and relative Frobenius error at most `1e-5`. The input-scaled test alone can accept substantial relative error when the product is close to zero. Both decompositions fail the relative test on the cancellation cases at 256, 1,024 and 4,096. Use the pedantic cuBLAS path for those cases.
