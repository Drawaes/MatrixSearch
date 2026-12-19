# Complex 4×4 multiplication search

Run from the repository root with .NET 10. The project uses the BCL and two CPU workers. The real arm uses identical complex-double kernels on real inputs. Each run checks zero imaginary output in that arm.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '2'
$app = 'tools/Discovery/Complex'
$exe = "$app/bin/Release/net10.0/ComplexSearch.dll"
dotnet build $app -c Release -m:2 -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true -p:UseSharedCompilation=false
dotnet $exe
dotnet $exe "$app/obj/demo/trials" 2 512 32 qr,full,lm,ridge random,drop
dotnet $exe verify "$app/obj/demo/trials"
dotnet $exe summary "$app/obj/demo"
```

The positional arguments are output directory, pairs per rank and start, L-BFGS iteration budget, LM attempt budget, methods, starts and optional seed offset. Use a fresh directory per batch. The program writes `runs.csv` and JSON for the best endpoint of each group, all exact hits and every error below 1e-8. JSON contains term-major real and imaginary arrays, with 16 entries each for A, B and transposed output C. The `verify` command accepts one or more batch directories. The `summary` command reads batches under one parent and writes paired statistics to `summary.csv`.

## Methods

For the cyclic tensor with ones at (ij, jk, ki), minimize half the squared Frobenius norm of the complex residual. Multiplication is trilinear. The adjoint uses conjugation. Both real and imaginary components remain free in complex runs.

- `qr` solves for C using unpivoted complex Householder QR of the 256 × rank matrix with columns A ⊗ B. L-BFGS updates A and B through unit-norm normalization. The objective gradient uses stationarity of C. Pivots below 1e-14 fail the solve.
- `weighted` scales the free coordinates by max(1, initial projected C leg norm) per term before optimization. `soft` appends sqrt(1e-13) times the identity to the design with zero RHS. `ridge` uses four equal stages of augmented QR with penalties 1e-2, 1e-4, 1e-6 and 1e-8. Each stage resets L-BFGS memory.
- `full` updates all three legs with L-BFGS. All L-BFGS variants use 16 curvature pairs and Armijo backtracking.
- `lm` applies inexact Levenberg–Marquardt to all three legs, with up to 24 conjugate gradient iterations per attempt using Jacobian and adjoint products. It scales damping by the diagonal of J*J and adjusts it by the ratio of actual to predicted decrease. Conditioning and the limited inner solve can slow convergence.

## Inputs and verification

Seeds equal 280000 + 1000 × rank + pair index. Paired draws reuse the real component. Complex noise combines two independent draws divided by √2 for equal expected energy. `random` uses uniform components with scale 0.45. `drop` and `square` randomly retain the requested number of terms from the known 48 and Strassen squared respectively. Both add component noise at 0.04 times the leg RMS. `elite` perturbs a single A or B coordinate by 1e-8 along the real or imaginary axis. `near` perturbs every component at 1e-4 times the leg RMS. Both read the first elite per rank in `results/rank-5d-20261213-1410/search/checkpoint.json`. The known identity comes from the adjacent `source.json`.

`control` adds noise at 2e-4 times the leg RMS to rank 48. Complex controls use a shear by i/3 or ω/3 on the shared A and C index, where ω² + ω + 1 = 0. These are equivalent to the known identity. Startup checks include recovering C from A and B, corrupted and wrong-field coefficients, a directional derivative test and a complex Jacobian adjoint test.

The independent scalar contraction reverses term order and reassociates products. Relative error divides the residual Frobenius norm by the target norm 8. `Projected` is the first QR residual before optimization, zero for methods without QR. `Imag` measures imaginary coefficient norm divided by total coefficient norm. It depends on factor scaling and phase. `TermFrob` is the Euclidean norm of the vector of term norms, and `Peak` is its largest entry. Timings cover optimization. `Evaluations` counts objective calls and `Products` counts LM inner iterations.

The exact screen rounds both field coordinates independently on common denominators 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 and 64, directly and after restoring the input A and B lengths with reciprocal scaling of C. BigInteger arithmetic checks all 4,096 coefficients for a hit. A second checker accumulates unreduced cubic polynomials and reduces after summation. The screen can miss solutions in other bases or scales. This is continuous optimization with limited algebraic recognition. It gives no rank lower bound or certified border decomposition.
