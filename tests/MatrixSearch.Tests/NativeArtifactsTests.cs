using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Checks incremental native stamp computation and automatic native rebuild preflight.</summary>
public sealed class NativeArtifactsTests
{
    /// <summary>Hashes only the module translation unit and its transitively included local headers.</summary>
    [Fact]
    public void CudaSourceHashTracksTransitiveHeadersAndIgnoresUnrelatedHeaders()
    {
        var sandbox = Directory.CreateTempSubdirectory();
        try
        {
            string root = sandbox.FullName;
            string nativeDir = Path.Combine(root, "native");
            Directory.CreateDirectory(nativeDir);
            File.WriteAllText(Path.Combine(root, "Build.cs"), "// build\r\n");
            File.WriteAllText(Path.Combine(nativeDir, "export.h"), "#pragma once\n");
            File.WriteAllText(Path.Combine(nativeDir, "rank_blocks.cuh"), "#include \"export.h\"\n// blocks v1\n");
            File.WriteAllText(Path.Combine(nativeDir, "field.cu"), "#include \"export.h\"\n// field v1\n");
            File.WriteAllText(Path.Combine(nativeDir, "rank.cu"), "#include \"rank_blocks.cuh\"\n// rank v1\n");

            string fieldV1 = NativeArtifacts.ComputeCudaSourceHash(root, "field");
            string rankV1 = NativeArtifacts.ComputeCudaSourceHash(root, "rank");

            // Normalization makes CRLF vs LF line endings produce identical hashes.
            File.WriteAllText(Path.Combine(nativeDir, "field.cu"), "#include \"export.h\"\r\n// field v1\r\n");
            Assert.Equal(fieldV1, NativeArtifacts.ComputeCudaSourceHash(root, "field"));

            // Editing rank_blocks.cuh changes matrix_rank without invalidating matrix_field.
            File.WriteAllText(Path.Combine(nativeDir, "rank_blocks.cuh"), "#include \"export.h\"\n// blocks v2\n");
            Assert.Equal(fieldV1, NativeArtifacts.ComputeCudaSourceHash(root, "field"));
            string rankV2 = NativeArtifacts.ComputeCudaSourceHash(root, "rank");
            Assert.NotEqual(rankV1, rankV2);

            // Editing shared export.h invalidates both modules.
            File.WriteAllText(Path.Combine(nativeDir, "export.h"), "#pragma once\n// export v2\n");
            Assert.NotEqual(fieldV1, NativeArtifacts.ComputeCudaSourceHash(root, "field"));
            Assert.NotEqual(rankV2, NativeArtifacts.ComputeCudaSourceHash(root, "rank"));
        }
        finally
        {
            sandbox.Delete(recursive: true);
        }
    }

    /// <summary>Triggers the native builder only when a module is missing or its source stamp changed.</summary>
    [Fact]
    public void EnsureLibrariesRebuildsMissingOrStaleModulesAndSkipsCurrentOnes()
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux())
            return;

        var sandbox = Directory.CreateTempSubdirectory();
        try
        {
            string root = Path.Combine(sandbox.FullName, "repo");
            string nativeDir = Path.Combine(root, "native");
            string targetDir = Path.Combine(sandbox.FullName, "bin");
            Directory.CreateDirectory(nativeDir);
            Directory.CreateDirectory(targetDir);
            File.WriteAllText(Path.Combine(root, "Build.cs"), "// build\n");
            File.WriteAllText(Path.Combine(root, "MatrixSearch.csproj"), "<Project />\n");
            File.WriteAllText(Path.Combine(nativeDir, "export.h"), "#pragma once\n");
            File.WriteAllText(Path.Combine(nativeDir, "field.cu"), "#include \"export.h\"\n// v1\n");

            int invocations = 0;
            string[] lastArgs = [];
            void FakeBuilder(string buildRoot, string[] args)
            {
                Assert.Equal(root, buildRoot);
                invocations++;
                lastArgs = args;
                string libPath = Path.Combine(targetDir, NativeArtifacts.PlatformLibraryFileName("matrix_field"));
                File.WriteAllBytes(libPath, [1, 2, 3, 4]);
                string hash = NativeArtifacts.ComputeCudaSourceHash(root, "field");
                File.WriteAllText(Path.Combine(targetDir, ".cuda-stamp"), $"matrix_field={hash}@sm_120:0\n");
            }

            // 1. Missing library triggers targeted single-module native build.
            NativeArtifacts.EnsureLibrariesCore(targetDir, root, ["matrix_field"], requireLiveSat: false, autoBuild: true, FakeBuilder);
            Assert.Equal(1, invocations);
            Assert.Contains("--native-only", lastArgs);
            Assert.Contains("matrix_field", lastArgs);

            // 2. Up-to-date library + matching stamp skips the builder completely.
            NativeArtifacts.EnsureLibrariesCore(targetDir, root, ["matrix_field"], requireLiveSat: false, autoBuild: true, FakeBuilder);
            Assert.Equal(1, invocations);

            // 3. Modifying native/field.cu invalidates the stamp and triggers one rebuild.
            File.WriteAllText(Path.Combine(nativeDir, "field.cu"), "#include \"export.h\"\n// v2\n");
            NativeArtifacts.EnsureLibrariesCore(targetDir, root, ["matrix_field"], requireLiveSat: false, autoBuild: true, FakeBuilder);
            Assert.Equal(2, invocations);
        }
        finally
        {
            sandbox.Delete(recursive: true);
        }
    }

    /// <summary>Reports the missing library path and Build.cs remediation when deployed without sources.</summary>
    [Fact]
    public void StandaloneMissingLibraryThrowsActionableDllNotFound()
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux())
            return;

        var sandbox = Directory.CreateTempSubdirectory();
        try
        {
            var ex = Assert.Throws<DllNotFoundException>(() =>
                NativeArtifacts.EnsureLibrariesCore(sandbox.FullName, sourceRoot: null, ["matrix_field"],
                    requireLiveSat: false, autoBuild: true, (_, _) => throw new InvalidOperationException("Should not build")));
            Assert.Contains(NativeArtifacts.PlatformLibraryFileName("matrix_field"), ex.Message);
            Assert.Contains("Build.cs", ex.Message);
        }
        finally
        {
            sandbox.Delete(recursive: true);
        }
    }

    /// <summary>Verifies Build.cs and NativeArtifacts compute identical LiveSat stamps in the repository checkout.</summary>
    [Fact]
    public void DeployedLiveSatStampMatchesRuntimeSourceHash()
    {
        string? rid = NativeArtifacts.HostLiveSatRid();
        string? root = NativeArtifacts.FindSourceRoot(AppContext.BaseDirectory);
        if (rid == null || root == null)
            return;

        string stampFile = Path.Combine(root, "bin", "LiveSat", ".build-stamp");
        if (!File.Exists(stampFile))
            return;

        Assert.Equal(File.ReadAllText(stampFile).Trim(), NativeArtifacts.ComputeLiveSatSourceHash(root, rid));
    }
}
