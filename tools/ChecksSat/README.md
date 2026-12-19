# LiveSat CPU controls

Run from the repository root in PowerShell on Windows x64 with .NET 10.
The checks use the local AlphaTensor submodule and archived CPU inputs.
Both builds and all worker copies stay under `tmp/R6Sat`.

```powershell
$root = Join-Path $PWD 'tmp/R6Sat'
function Build-SatControl([string]$project, [string]$name) {
    $obj = "$root/obj/$name/"
    dotnet build $project -c Release -m:1 --no-incremental `
        -p:BaseIntermediateOutputPath=$obj -p:MSBuildProjectExtensionsPath=$obj `
        -p:BaseOutputPath="$root/bin/$name/" '-p:DefaultItemExcludes=obj/**' `
        -p:RestoreLockedMode=true -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
    if ($LASTEXITCODE) { throw "Failed to build $project" }
}
Build-SatControl tools/LiveSat/LiveSat.csproj worker
Build-SatControl tools/ChecksSat/ChecksSat.csproj checks
$out = "$root/bin/checks/Release/net10.0"
$worker = "$root/bin/worker/Release/net10.0/win-x64"
New-Item -ItemType Directory -Force "$out/LiveSat" | Out-Null
Copy-Item "$worker/*" "$out/LiveSat"
& "$out/ChecksSat.exe"
if ($LASTEXITCODE) { throw 'LiveSat controls failed' }
& "$out/ChecksSat.exe" windows
if ($LASTEXITCODE) { throw 'Coordinated window controls failed' }
& "$out/ChecksSat.exe" parallel
if ($LASTEXITCODE) { throw 'Independent clients failed' }
```

The window controls replay synthetic tensors with simultaneous low-bit
changes, high bits outside the window, mod-4 carries and inconsistent lifts.
They also test one-error relocation and an infeasible support constraint in
F3 and F5. The parallel controls use three independent persistent clients.
For a frozen checkpoint with rank-47 one-error entries in both fields, run
the following commands with the same isolated build.

```powershell
& "$out/ChecksSat.exe" binary "$root/checkpoint.json" 3000
& "$out/ChecksSat.exe" snapshot "$root/checkpoint.json" 8 3000
& "$out/ChecksSat.exe" diversity "$root/checkpoint.json"
& "$out/ChecksSat.exe" portfolio "$root/checkpoint.json" 1200 2
& "$out/ChecksSat.exe" reduction "$root/checkpoint.json"
& "$out/ChecksSat.exe" batch "$root/checkpoint.json" 3000
```

`portfolio` compares 1, 2 and 4 native CP-SAT workers on the same selected
terms, masks, seeds and deadlines. It rotates execution order across windows.
The arguments set milliseconds per window and the number of seed repetitions.
Each timed call includes model construction. The binary models here bypass
the separate XOR reduction. The CSV records process CPU time, elapsed time,
solver status and verified Hamming errors. Coupled binary windows use mod 4,
and projected windows use mod 2.

`reduction` checks XOR propagation against exhaustive alternatives for
three products with two-coordinate legs. It measures how often binary
checkpoint windows cannot change two products as masks expand.

`batch` runs three persistent clients together on checkpoint parents with a
shared starting barrier per round. It checks all returned tensors, including
the binary variants. Run from the same frozen checkpoint for comparisons.

`binary` replays rank-47 graph vertices, checks each obstruction certificate
against the full Jacobian, and verifies returned graph variants independently.
Failure counts depend on the equation order. Class indices refer to the
checkpoint's rank-47 vertices, with -1 for a variant matching none of them.

`snapshot` tests up to eight one-error entries and one other archive entry
per field with a 3,000 ms budget. It verifies each result on matrix units.
`supportEdits` counts positions where a coefficient became zero or nonzero.
`incidenceChanged` compares sorted counts of zero products of adjacent
factor matrices. Equal counts leave basis equivalence undecided.
`diversity` compares support multisets over 12 seeds on one input per
field, ignoring product order and nonzero coefficient values.

The timeout test runs a separate copy of the checks executable as a stalled
worker. Further requests test rejection of a forged mod-4 witness and an
invalid binary graph variant.

```powershell
$hang = "$root/hang"
New-Item -ItemType Directory -Force "$hang/LiveSat" | Out-Null
Copy-Item "$out/ChecksSat.*" $hang
Copy-Item "$out/ChecksSat.*" "$hang/LiveSat"
Copy-Item "$out/ChecksSat.exe" "$hang/LiveSat/LiveSat.exe"
& "$hang/ChecksSat.exe" timeout
if ($LASTEXITCODE) { throw 'Timeout controls failed' }
```
