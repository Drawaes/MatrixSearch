# Rank-47 CPU experiments

Each `corrected` array stores 47 terms in order, with three consecutive 16-entry legs per term. For the 4 × 4 matrix multiplication tensor T, the relative error is ‖Σ a ⊗ b ⊗ c − T‖ / 8. The norm N is Σ ‖a‖ ‖b‖ ‖c‖ / 8. Both use Euclidean norms.

## Findings

- At N = 4,096, Jets measures a threefold cubic variation and a mean quartic coefficient of 23.23 in the two soft directions. All five [symmetry perturbations](next/sym/results.csv) finish above the baseline error after release. Two reach only part of the requested contrast.
- At 6,400, allowing transverse motion lowers the quartic coefficient from 33.82 to −16.87. A finite step followed by refinement gives error 0.000572354013 versus 0.000572358519. The family with unequal weights within triples also has lower error at 8,000, 10,000 and 12,500. On the nearly equal-weight family the smallest constrained quadratic coefficient changes from +0.01898 at 6,400 to −0.03325 at 8,000.
- At 24,414, error is 0.000148437139 and N times error is 3.62394. After folding shared legs, the smallest singular value of the 33 unit tensors is 0.00021817, with remainder norm 4.434. These finite samples establish neither convergence nor a border-rank certificate.

## Build and exact replay

Run in PowerShell from `tools/Rank47/Lab` with .NET 10. Audit uses only managed code.

```powershell
dotnet build Lab.slnx -c Release -m:1 -p:UseSharedCompilation=false -p:RestoreSources="$pwd" -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true -warnaserror:IDE0005
Push-Location next/verify
$files = Import-Csv replay.csv | Where-Object grid -eq '-1' | Select-Object -ExpandProperty file
$actual = dotnet bin/Release/net10.0/Audit.dll $files
if ($LASTEXITCODE -or ($actual -join "`n") -cne ((Get-Content replay.csv) -join "`n")) { throw "Replay mismatch" }
Pop-Location
```

Grid −1 evaluates the stored binary64 factors with integer arithmetic. All 13 stationary points have 4,096 nonzero residual entries. Each of the 325 direct roundings to grids 2⁻ᵇ (b = 0…24) has an odd scaled residual entry. Error display, norm and weight spread use floating point. `lower/point-8000.json` has the same factors as `branch/point-8000.json` and separate curvature diagnostics, so Audit counts it once.

## Numerical experiments

Use the Windows x64 ILP64 OpenBLAS DLL from NumPy 2.5.5. Set `$blas` to the directory containing the DLL and its dependencies. The example uses the local installation. Jets requires two OpenBLAS threads. Floating-point differences can affect directions and branch selection.

```powershell
$blas = Resolve-Path ../../../tmp/cancel26/linalg/numpy.libs
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:DOTNET_PROCESSOR_COUNT = '2'
$curve = Resolve-Path curve
$next = Resolve-Path next
dotnet "$next/jets/bin/Release/net10.0/Jets.dll" $blas $curve
$trials = Get-ChildItem "$curve/trial-*.json" | Select-Object -ExpandProperty FullName
dotnet "$next/limit/bin/Release/net10.0/Limit.dll" $blas $trials "$next/lower/point-24414.json"
```

Branch writes points in the working directory. Use separate folders for overlapping norms. Mode 2 accepts decreases, −2 follows signed Newton corrections and a final 0 refines at the current norm. Free writes a gain file only for a measured improvement. The escape command uses the saved finite step.

```powershell
$branch = "$next/branch/bin/Release/net10.0/Branch.dll"
$out = New-Item -ItemType Directory -Path "obj/run-$([guid]::NewGuid())"
Push-Location $out
dotnet $branch $blas "$curve/trial-4096.json" 2 5120 6400 8000 0
dotnet "$next/free/bin/Release/net10.0/Free.dll" $blas "$next/branch/point-6400.json"
foreach ($dir in 'signed','escape','lower','sym') { New-Item -ItemType Directory $dir }
Set-Location signed
dotnet $branch $blas "$next/branch/point-6400.json" -2 8000 10000 12500 0
Set-Location ../escape
dotnet $branch $blas "$next/free/gain-6400.json" 2 0
Set-Location ../lower
dotnet $branch $blas "$next/branch/point-8000.json" 2 10000 12500 15625 19531 24414 0
Set-Location ../sym
$sym = "$next/sym/bin/Release/net10.0/Sym.dll"
# First term (zero-based), contrast, push, hold and release limits
dotnet $sym $blas $curve 33 -400 14 10 25
dotnet $sym $blas $curve 33 400 14 10 25
dotnet $sym $blas $curve 12 800 55 14 55
dotnet $sym $blas $curve 33 -1400 45 14 55
dotnet $sym $blas $curve 6 850 50 14 110
dotnet $sym verify $curve > results.csv
Pop-Location
```
