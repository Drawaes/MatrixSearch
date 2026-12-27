# syntax=docker/dockerfile:1
# MatrixSearch on Linux x64 or arm64 with CUDA: the official .NET 11 SDK image
# combined with the CUDA toolkit and cuBLAS that Build.cs drives.
#
#   docker build -t matrixsearch -f docker/linux-cuda.Dockerfile docker
#   docker run --rm --gpus all -v "$PWD:/src" -w /src matrixsearch dotnet run --file Build.cs
#   docker run --rm --gpus all -v "$PWD:/src" -w /src matrixsearch dotnet bin/MatrixSearch.dll benchmark --smoke
#
# The base tag selects the compiler version. Build.cs reads the GPU architecture
# from the driver; pass `-- --arch sm_103` to override it.
FROM nvidia/cuda:13.4.3-devel-ubuntu24.04

COPY --from=mcr.microsoft.com/dotnet/sdk:11.0 /usr/share/dotnet /usr/share/dotnet

# Certificates for NuGet, libicu for globalization and python3 for the independent verifiers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libicu74 python3 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/share/dotnet/dotnet /usr/bin/dotnet

ENV DOTNET_ROOT=/usr/share/dotnet \
    DOTNET_CLI_TELEMETRY_OPTOUT=1 \
    DOTNET_NOLOGO=1 \
    DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1 \
    NUGET_XML_DOC_MODE=skip

WORKDIR /src
