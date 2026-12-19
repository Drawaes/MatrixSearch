# LiveSat CPU controls

Run from the repository root in PowerShell on Windows x64 with .NET 10.
The checks use the local AlphaTensor submodule and archived CPU inputs.
Both builds and all worker copies stay under `tmp/QSat`.

```powershell
$root = Join-Path $PWD 'tmp/QSat'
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
```

The window controls use synthetic tensors to test simultaneous support edits,
one-error relocation and an infeasible support constraint in F3 and F5.
For a frozen checkpoint with rank-47 one-error entries in both fields, run
the following commands with the same isolated build.

```powershell
& "$out/ChecksSat.exe" snapshot "$root/checkpoint.json" 8 3000
& "$out/ChecksSat.exe" diversity "$root/checkpoint.json"
```

`snapshot` tests up to eight one-error entries and one other archive entry
per field with a 3,000 ms budget. It verifies each result on matrix units.
`supportEdits` counts positions where a coefficient became zero or nonzero.
`incidenceChanged` compares sorted counts of zero products of adjacent
factor matrices. Equal counts leave basis equivalence undecided.
`diversity` compares support multisets over 12 seeds on one input per
field, ignoring product order and nonzero coefficient values.

The timeout test runs a separate copy of the checks executable as a stalled
worker. A second request tests rejection of a forged mod-4 witness.

```powershell
$hang = "$root/hang"
New-Item -ItemType Directory -Force "$hang/LiveSat" | Out-Null
Copy-Item "$out/ChecksSat.*" $hang
Copy-Item "$out/ChecksSat.*" "$hang/LiveSat"
Copy-Item "$out/ChecksSat.exe" "$hang/LiveSat/LiveSat.exe"
& "$hang/ChecksSat.exe" timeout
if ($LASTEXITCODE) { throw 'Timeout controls failed' }
```
