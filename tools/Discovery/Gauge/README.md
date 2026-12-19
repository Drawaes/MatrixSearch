# Gauge reconstruction

This .NET 10 CPU tool recovers rational 4×4 matrix multiplication formulas from floating-point factors in an unknown real basis. Run from the repository root in PowerShell.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '2'
dotnet restore tools/Discovery/Gauge --source "$HOME/.nuget/packages/mathnet.numerics/5.0.0"
dotnet build tools/Discovery/Gauge -c Release --no-restore -m:1 -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
$app = 'tools/Discovery/Gauge/bin/Release/net10.0/Gauge.dll'
dotnet $app 12 12
dotnet $app --verify
```

The arguments set replicates per group and frame attempts per search. Both default to 12. The benchmark replaces `runs.csv` and `verified.jsonl.gz` under [results/discovery-audit/Gauge](../../../results/discovery-audit/Gauge/Report.md). Verification replays each archived formula on all 256 matrix-unit pairs using integer arithmetic. The project restores MathNet.Numerics 5.0.0 into its own `obj/packages`. Omit `--source` to use configured feeds when the cache is unavailable.

For one input, run `dotnet $app --recover candidate.json`. Supply a numeric array or an object with a `Factors` array. Each term has 48 consecutive entries for row-major U, V and W in trace order, so output coefficients use W transposed. All legs must be nonzero. This command tries 12 direct frames and up to 12 product frames. It prints a verified formula as JSON or exits with code 1 on a miss.

## Method and limits

For leg i, the action is `G[i] M G[i+1]^-1` with cyclic indices. Rank-one images, dual row lines and isolated one-dimensional kernels give candidate directions. A second route uses adjacent products, where the intermediate bases cancel. Four independent lines per space form a basis. Coordinates of additional lines fix relative column scales along a spanning tree. A dual line supplies reciprocal ratios. Applying `B[i]^-1 M B[i+1]` can leave rational coordinates up to term scales. Different frames can yield different rational representatives.

The solver normalizes each leg by its peak. Integer LLL proposes a shared denominator from up to four ratios. Continued fractions supply a fallback and recover term weights. Every proposal must fit all 16 entries. The solver tries tolerances from 1e-10 to 0.01, with leg denominators up to 65,536 and weight denominators up to 1,000,000. If two modes survive, it can solve the third modulo 2,147,483,647 and lift numerators and denominators up to 32,767. That step needs full column rank modulo the prime and an integer representation that fits the coefficient array.

Approximate singular vectors can pick incorrect directions, especially when the exact lines fail to span or their scales remain disconnected. The search skips frames with condition number at least 10⁷. A miss leaves other frames, heights and formulas open. The tool performs reconstruction only and never refines a checkpoint.
