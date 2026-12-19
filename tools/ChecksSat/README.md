# LiveSat CPU controls

Run from the repository root in PowerShell on Windows x64 with .NET 10.
The checks use the local AlphaTensor submodule and archived CPU inputs.
Both builds and all worker copies stay under `tmp/FixSat`.

```powershell
$root = Join-Path $PWD 'tmp/FixSat'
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
```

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
