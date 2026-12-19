# Real continuation for 4 × 4 multiplication

Run from the repository root with .NET 10. The project uses the runtime libraries and two CPU workers. It reads the local rational control, panel archive and campaign checkpoint. It writes benchmark files under `results/discovery-audit/Continuation`.

```powershell
$env:DOTNET_PROCESSOR_COUNT = "2"
$p = "tools/Discovery/Continuation"
dotnet build $p -c Release -m:2 -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
$dll = "$p/bin/Release/net10.0/Continuation.dll"
dotnet $dll
dotnet $dll 12 16 64 4
dotnet $dll 12 16 64 4 tiers
```

Arguments are total stages, steps per stage, conjugate gradient iterations per solve and extra stages at the final target. Defaults are `8 8 32 0`. The extra stages count toward the total. Each run replaces the files for its configuration.

The ordinary suite uses two panel starts, six perturbed panels, six Strassen-square deletions, eight rational-control deletions, two campaign starts rounded to multiples of 2⁻²⁰ and nine planted controls. The optional fifth argument `tiers` selects only checkpoint starts, rounded to multiples of 2⁻³². For each term count it selects the lowest-loss elite under each starting norm ratio limit and the unrestricted minimum. The CSV seed is the initial limit, with zero for unrestricted. Optimization can exceed these initial limits.

## Methods

A factor array contains consecutive products, each with 16 row-major entries per leg for tr(ABC). The third leg stores the output transposed. Write Φ(X) for the sum of outer products and T for the target.

- `admm` minimizes ½‖Φ(X)−T‖² + λ‖Z‖₁ subject to X = Z and |Z| ≤ B entrywise. Each scaled ADMM update takes two cyclic least-squares sweeps on X with ridge ρ and center Z−U, soft thresholds X+U by λ/ρ, clips to the box, then adds X−Z to U. Each stage takes twice the requested step count in ADMM updates. Scores use feasible box coordinates Z. The X solve is inexact and the objective is nonconvex.
- Let P be the largest initial absolute coefficient and s run from zero to one over the moving updates. Use ρ = max(0.2, 0.05 P²), λ = 0.01 × 10^(−4s) and B = max(1.8 + 0.25s, P(1 − 0.16s)). The `light-` variants use λ = 0.00008 × 10^(−4s) and B = P(0.997 + 0.025s). Both schedules hold their terminal values during extra stages. The `l1` and `box` controls each omit the other constraint or penalty. `prox` keeps the same sweeps and ridge with λ = 0 and no clipping.
- `predict` tracks T(t) = (1−t)Φ(X₀) + tT at uniformly spaced t. Each moving stage starts with a damped tangent solve JΔX ≈ ΔT. Subsequent Levenberg–Marquardt steps use the current residual. Each step solves the damped normal system by conjugate gradients in coordinates scaled to unit Jacobian column norms. A backtracking gain test accepts steps and adjusts damping. `ramp` uses only corrections on the same path. `direct` uses only corrections at T. All three use the same step count, including predictors. The algorithm tracks least-squares approximations. An exact solution along the segment need not exist.

## Checks and outputs

`Inputs.cs` builds dyadic starts and expands each with checked 128-bit integer arithmetic before conversion to double. A term count bounds tensor rank from above. The planted 46- and 47-term targets omit terms from the 48-product control and therefore compute different tensors. Each planted start perturbs twelve zero entries by ±¼. The program rejects any start that already rounds to the target on a tested grid. It also tests a corrupted control and checks the scaled Jacobian against centered finite differences.

`runs.csv` records relative Frobenius error at the endpoint, best error over stage boundaries including stage zero, sum of term norms divided by target norm, final diagnostics and solver milliseconds. Timing includes stage scoring and excludes setup of the start tensors, rational checks and file output. `path.csv` gives errors against both the moving and final targets. The `clipped` count totals entries clipped across all updates. Primal and dual values are ‖X−Z‖ and ρ‖ΔZ‖. Compare work within each solver family. The two families have different iteration costs.

The program rounds final factors on common denominator grids 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 and 64. It checks all coefficients with integers and independently evaluates exact hits on every pair of matrix units using BigInteger. It saves distinct verified formulas and the best numerical factors per ordinary term count. A separate decimal evaluation checks the saved numerical errors. Grid recovery is gauge sensitive and incomplete. Small residuals and large cancellation ratios cannot certify exact or border rank.
