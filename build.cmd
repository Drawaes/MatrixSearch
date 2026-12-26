@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\Windows\System32;C:\Windows;C:\Program Files\dotnet;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist bin\Release\net10.0 mkdir bin\Release\net10.0
dotnet restore tools\LiveSat\LiveSat.csproj --locked-mode
if errorlevel 1 exit /b 1
dotnet build tools\LiveSat\LiveSat.csproj -c Release --no-restore -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD native\trajectory.cu -o bin\Release\net10.0\matrix_trajectory.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD native\circuits.cu -o bin\Release\net10.0\matrix_circuits.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD native\scaled.cu -o bin\Release\net10.0\matrix_scaled.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD native\field.cu -o bin\Release\net10.0\matrix_field.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD native\complex_varpro.cu -o bin\Release\net10.0\matrix_complex.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD native\discovery.cu native\discovery_polish.cu -o bin\Release\net10.0\matrix_discovery.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\search.cu -o bin\Release\net10.0\matrix_cuda.dll -lcublas
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\benchmark.cu -o bin\Release\net10.0\matrix_bench.dll -lcublas
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\flips.cu -o bin\Release\net10.0\matrix_flips.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\dyadic.cu -o bin\Release\net10.0\matrix_dyadic.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\rank.cu -o bin\Release\net10.0\matrix_rank.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\repair.cu -o bin\Release\net10.0\matrix_repair.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\support.cu -o bin\Release\net10.0\matrix_support.dll
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\core.cu -o bin\Release\net10.0\matrix_core.dll
if errorlevel 1 exit /b 1
dotnet build -c Release -p:Platform=AnyCPU -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
if errorlevel 1 exit /b 1
nvcc -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler /MD -Xptxas=-v native\orders.cu -o bin\Release\net10.0\matrix_orders.dll
