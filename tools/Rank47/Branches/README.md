# Rank-47 asymmetric saddles

At each of four fixed norms, the 4 × 4 matrix multiplication approximation has a third numerical stationary point with one negative curvature coefficient. The saved lower solution has smaller error at every norm. At 6,400 the saddle also has slightly higher error than the equal-weight solution. At the other three norms its error lies between the two saved errors.

| N | Saddle error | Lowest coefficient | Second coefficient | Maximum triple spread | Trace distance to equal | Trace distance to lower |
|---:|---:|---:|---:|---:|---:|---:|
| 6,400 | 0.000572358590416 | −0.01955 | 0.05250 | 0.334% | 0.005705 | 0.020412 |
| 8,000 | 0.000456886778533 | −0.11271 | 0.02769 | 0.345% | 0.005879 | 0.022399 |
| 10,000 | 0.000364784732871 | −0.40877 | 0.06315 | 0.765% | 0.013010 | 0.017564 |
| 12,500 | 0.000291301782856 | −0.79381 | 0.08601 | 1.064% | 0.018029 | 0.016540 |

At 12,500 the saddle error is 10.14 parts per million below the equal-weight error and 142.13 parts per million above the lower error. At every norm, both signs of a finite step reduce the error along the first mode and increase it along the second. Integer replay of the [saved factors](results/) gives 4,096 nonzero residual entries at each norm. The four independent samples leave continuity between norms and the location of any bifurcation open.

## Computation

For the [Lab tensor and coordinates](../Lab/README.md), N is the sum of products of the three leg lengths divided by 8. The relative error is ‖R‖/8. The solver starts from the equal-weight factors in `branch` at 6,400 and `signed` elsewhere. The lower comparisons use `escape` at 6,400 and `lower` elsewhere.

In the two softest directions, the normalized squared loss change is approximately A s² + B(θ) s³. The first-order tensor displacement has length |s| ‖R‖. A is the mean of the two quadratic coefficients. Assuming the observed threefold angular dependence, the solver estimates a cubic maximum at θ = atan2(−B(π/2), B(0))/3 and takes the nonzero stationary step s = −2A/(3B(θ)). The initial path cancels tangent displacement and mass changes through order six after the linear term. Signed Newton iterations use fourth-order paths and rescale the factors to the input mass.

The constrained spectrum excludes term rescalings and 18 rotations. In [results.csv](results/results.csv), `tangentSquared` is the squared norm of the fixed-mass tangent residual divided by ‖R‖². Convergence requires a value below 10⁻¹⁶. Columns h1 through h3 include the unit linear displacement cost. The finite columns evaluate (‖R(s)‖²/‖R(0)‖² − 1)/s² at s = ±0.0001 along each of the first two modes. The spread is the largest range divided by mean term mass among the first 15 consecutive triples.

## Equivalence test

Reshape each term into three row-major 4 × 4 matrices A, B, C. Under (P A Q⁻¹, Q B S⁻¹, S C P⁻¹), the product transforms by conjugation, preserving tr(ABC). Cyclic permutations, reversal with transposition and term rescalings with product one also preserve this trace. Sorting the 47 traces removes term order. Each distance is the largest absolute difference between corresponding sorted entries.

The tool checks that all input factors are multiples of 2⁻¹²⁸, computes traces and differences with integers, and rounds only the reported distance. Positive distances establish inequivalence of the stored tuples under these operations. This test gives no bound on the distance between hypothetical exact stationary solutions.

## Reproduction

Use .NET 10 and the Windows x64 NumPy ILP64 OpenBLAS directory with a single `*blas*.dll`. Run from this directory and set `$blas` to the external directory. The tool uses CPU routines only.

```powershell
$blas = 'D:\path\to\numpy.libs'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:DOTNET_PROCESSOR_COUNT = '2'
dotnet build Branches.csproj -c Release -p:RestoreSources="$pwd" -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
$app = 'bin/Release/net10.0/Branches.dll'
dotnet $app $blas ../Lab/next check results
dotnet $app $blas ../Lab/next solve obj/repro
```

Append one or more norms to either command to restrict the run. The check command reads the saved points and prints diagnostics and CSV rows. The solve command writes saddle JSON files and results.csv in the specified directory. The nearly degenerate starting plane allows different eigenbasis orientations, so signs and term ordering may vary. Compare energies, curvature signs and trace distances. The [Lab audit](../Lab/next/verify/Audit.cs) accepts the saddle files for integer replay of the residuals.
