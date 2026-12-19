@echo off
setlocal
cd /d "%~dp0..\.."
set "PATH=C:\Windows\System32;C:\Windows;C:\Program Files\dotnet;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "dst=results\discovery-audit\Gpu\bin"
if not exist "%dst%" mkdir "%dst%"
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD native\discovery.cu native\discovery_polish.cu -o "%dst%\matrix_discovery.dll"
if errorlevel 1 exit /b 1
dotnet build MatrixSearch.csproj -c Release -o "%dst%" -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
