using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;

internal static class NativeArtifacts
{
    internal static readonly string[] SearchLibraries =
    [
        "matrix_trajectory", "matrix_circuits", "matrix_scaled", "matrix_field", "matrix_complex",
        "matrix_discovery", "matrix_dyadic", "matrix_rank", "matrix_repair", "matrix_support", "matrix_core"
    ];

    private static readonly Lock Gate = new();
    private static readonly HashSet<string> VerifiedLibraries = new(StringComparer.Ordinal);
    private static bool liveSatVerified;

    [ModuleInitializer]
    internal static void Initialize() =>
        NativeLibrary.SetDllImportResolver(typeof(NativeArtifacts).Assembly, ResolveLibrary);

    // Ensure all search CUDA modules (and optionally LiveSat) are present and up to date
    // in one parallel Build.cs invocation before the search timer starts.
    internal static void EnsureForSearch(bool requireLiveSat)
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux())
            return;
        string baseDir = AppContext.BaseDirectory;
        string? sourceRoot = FindSourceRoot(baseDir);
        bool autoBuild = Environment.GetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD") != "1";
        EnsureLibrariesCore(baseDir, sourceRoot, SearchLibraries, requireLiveSat, autoBuild, RunBuildScript);
    }

    internal static void TryEnsureLiveSat()
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux())
            return;
        if (Environment.GetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD") == "1")
            return;
        string baseDir = AppContext.BaseDirectory;
        string? sourceRoot = FindSourceRoot(baseDir);
        if (sourceRoot == null)
            return;
        lock (Gate)
        {
            if (liveSatVerified)
                return;
            if (!IsLiveSatStaleOrMissing(baseDir, sourceRoot, allowRepoFallback: true))
            {
                liveSatVerified = true;
                return;
            }
            RunBuildScript(sourceRoot, ["--live-sat-only", "--target", Path.TrimEndingDirectorySeparator(baseDir)]);
            liveSatVerified = true;
        }
    }

    private static nint ResolveLibrary(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (!libraryName.StartsWith("matrix_", StringComparison.Ordinal))
            return 0;
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux())
            return 0;

        string baseDir = AppContext.BaseDirectory;
        string? sourceRoot = FindSourceRoot(baseDir);
        bool autoBuild = Environment.GetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD") != "1";
        EnsureLibrariesCore(baseDir, sourceRoot, [libraryName], requireLiveSat: false, autoBuild, RunBuildScript);

        string candidate = Path.Combine(baseDir, PlatformLibraryFileName(libraryName));
        if (NativeLibrary.TryLoad(candidate, out nint handle))
            return handle;
        if (NativeLibrary.TryLoad(libraryName, assembly, searchPath, out handle))
            return handle;
        throw new DllNotFoundException(
            $"Missing native CUDA library '{candidate}'. Run 'dotnet run --file Build.cs' from the repository root or deploy the native modules beside MatrixSearch.dll.");
    }

    internal static void EnsureLibrariesCore(string baseDir, string? sourceRoot, ReadOnlySpan<string> libraries,
        bool requireLiveSat, bool autoBuild, Action<string, string[]> builder)
    {
        lock (Gate)
        {
            bool trackedBase = string.Equals(
                Path.TrimEndingDirectorySeparator(Path.GetFullPath(baseDir)),
                Path.TrimEndingDirectorySeparator(Path.GetFullPath(AppContext.BaseDirectory)),
                StringComparison.OrdinalIgnoreCase);

            List<string>? needCuda = null;
            Dictionary<string, string>? stamps = null;
            foreach (string lib in libraries)
            {
                if (trackedBase && VerifiedLibraries.Contains(lib))
                    continue;
                string file = Path.Combine(baseDir, PlatformLibraryFileName(lib));
                bool exists = File.Exists(file);
                bool stale = false;
                if (exists && autoBuild && sourceRoot != null)
                {
                    stamps ??= ReadStamps(Path.Combine(baseDir, ".cuda-stamp"));
                    stale = IsCudaModuleStale(sourceRoot, lib, file, stamps);
                }
                if (!exists || stale)
                {
                    needCuda ??= [];
                    needCuda.Add(lib);
                }
                else if (trackedBase)
                {
                    VerifiedLibraries.Add(lib);
                }
            }

            bool needSat = requireLiveSat && !(trackedBase && liveSatVerified) &&
                IsLiveSatStaleOrMissing(baseDir, sourceRoot, allowRepoFallback: true);

            if ((needCuda is { Count: > 0 } || needSat) && autoBuild && sourceRoot != null)
            {
                string trimmedTarget = Path.TrimEndingDirectorySeparator(Path.GetFullPath(baseDir));
                string[] buildArgs = needCuda is { Count: 1 } && !needSat
                    ? ["--native-only", "--target", trimmedTarget, "--module", needCuda[0]]
                    : needCuda is { Count: > 0 }
                        ? ["--native-only", "--target", trimmedTarget]
                        : ["--live-sat-only", "--target", trimmedTarget];
                builder(sourceRoot, buildArgs);
                if (trackedBase && needSat)
                    liveSatVerified = true;
            }

            foreach (string lib in libraries)
            {
                string file = Path.Combine(baseDir, PlatformLibraryFileName(lib));
                if (!File.Exists(file))
                {
                    throw new DllNotFoundException(
                        $"Missing native CUDA library '{file}'. Run 'dotnet run --file Build.cs' from the repository root or deploy the native modules beside MatrixSearch.dll.");
                }
                if (trackedBase)
                    VerifiedLibraries.Add(lib);
            }
        }
    }

    internal static string PlatformLibraryFileName(string libraryName) =>
        OperatingSystem.IsWindows() ? $"{libraryName}.dll" : $"lib{libraryName}.so";

    internal static string? HostLiveSatRid() =>
        (OperatingSystem.IsWindows(), OperatingSystem.IsLinux(), RuntimeInformation.OSArchitecture) switch
        {
            (true, _, Architecture.X64) => "win-x64",
            (_, true, Architecture.X64) => "linux-x64",
            (_, true, Architecture.Arm64) => "linux-arm64",
            _ => null
        };

    internal static string? FindSourceRoot(string baseDir)
    {
        DirectoryInfo? current = new(Path.GetFullPath(baseDir));
        for (int depth = 0; depth <= 6 && current != null; depth++, current = current.Parent)
        {
            string dir = current.FullName;
            if (File.Exists(Path.Combine(dir, "Build.cs")) &&
                File.Exists(Path.Combine(dir, "MatrixSearch.csproj")) &&
                Directory.Exists(Path.Combine(dir, "native")))
            {
                return dir;
            }
        }
        return null;
    }

    internal static string ModuleFromLibraryName(string libraryName)
    {
        string shortName = libraryName.StartsWith("matrix_", StringComparison.Ordinal)
            ? libraryName["matrix_".Length..]
            : libraryName;
        return shortName switch
        {
            "complex" => "complex_varpro",
            "cuda" => "search",
            "bench" => "benchmark",
            _ => shortName
        };
    }

    private static bool IsCudaModuleStale(string sourceRoot, string libraryName, string libraryPath,
        Dictionary<string, string> stamps)
    {
        string module = ModuleFromLibraryName(libraryName);
        if (stamps.TryGetValue(libraryName, out string? recorded))
        {
            int at = recorded.IndexOf('@');
            string recordedHash = at >= 0 ? recorded[..at] : recorded;
            return !string.Equals(recordedHash, ComputeCudaSourceHash(sourceRoot, module), StringComparison.Ordinal);
        }

        // Without a stamp file (e.g. copied check directory), compare file timestamps.
        DateTime builtUtc = File.GetLastWriteTimeUtc(libraryPath);
        foreach (string input in EnumerateCudaInputs(sourceRoot, module))
        {
            if (File.GetLastWriteTimeUtc(input) > builtUtc)
                return true;
        }
        return false;
    }

    private static bool IsLiveSatStaleOrMissing(string baseDir, string? sourceRoot, bool allowRepoFallback)
    {
        string? rid = HostLiveSatRid();
        if (rid == null)
            return false;
        string exeName = OperatingSystem.IsWindows() ? "LiveSat.exe" : "LiveSat";
        string deployedExe = Path.Combine(baseDir, "LiveSat", exeName);
        if (File.Exists(deployedExe))
        {
            if (sourceRoot == null)
                return false;
            string stampPath = Path.Combine(baseDir, "LiveSat", ".build-stamp");
            if (!File.Exists(stampPath))
                return false;
            return !string.Equals(File.ReadAllText(stampPath).Trim(),
                ComputeLiveSatSourceHash(sourceRoot, rid), StringComparison.Ordinal);
        }
        if (allowRepoFallback && sourceRoot != null &&
            File.Exists(Path.Combine(sourceRoot, "tools", "LiveSat", "bin", rid, exeName)))
        {
            return false;
        }
        return true;
    }

    internal static string ComputeCudaSourceHash(string root, string module)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (string input in EnumerateCudaInputs(root, module))
            AppendNormalizedFile(sha, root, input);
        return Convert.ToHexString(sha.GetHashAndReset());
    }

    private static List<string> EnumerateCudaInputs(string root, string module)
    {
        var inputs = new List<string> { Path.Combine(root, "Build.cs") };
        string nativeDir = Path.Combine(root, "native");
        var visited = new SortedSet<string>(StringComparer.Ordinal);
        var queue = new Queue<string>();
        EnqueueIfPresent(queue, visited, nativeDir, $"{module}.cu");
        if (module == "discovery")
            EnqueueIfPresent(queue, visited, nativeDir, "discovery_polish.cu");
        while (queue.TryDequeue(out string? current))
        {
            foreach (string line in File.ReadLines(Path.Combine(nativeDir, current)))
            {
                Match match = Regex.Match(line, "^\\s*#\\s*include\\s*\"([^\"]+)\"");
                if (match.Success)
                    EnqueueIfPresent(queue, visited, nativeDir, match.Groups[1].Value);
            }
        }
        foreach (string file in visited)
            inputs.Add(Path.Combine(nativeDir, file));
        return inputs;

        static void EnqueueIfPresent(Queue<string> pending, SortedSet<string> seen, string folder, string name)
        {
            string normalized = name.Replace('\\', '/');
            if (File.Exists(Path.Combine(folder, normalized)) && seen.Add(normalized))
                pending.Enqueue(normalized);
        }
    }

    internal static string ComputeLiveSatSourceHash(string root, string rid)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        sha.AppendData(Encoding.UTF8.GetBytes($"rid={rid}\n"));
        var files = new List<string>
        {
            Path.Combine(root, "Build.cs"),
            Path.Combine(root, "Directory.Build.props"),
            Path.Combine(root, "Directory.Packages.props"),
            Path.Combine(root, "tools", "LiveSat", "LiveSat.csproj")
        };
        string lockFile = Path.Combine(root, "tools", "LiveSat", "packages.lock.json");
        if (File.Exists(lockFile))
            files.Add(lockFile);
        files.AddRange(Directory.GetFiles(Path.Combine(root, "tools", "LiveSat"), "*.cs", SearchOption.TopDirectoryOnly));
        files.AddRange(Directory.GetFiles(Path.Combine(root, "tools", "Discovery", "Sat"), "*.cs", SearchOption.TopDirectoryOnly));
        foreach (string file in files.OrderBy(f => Path.GetRelativePath(root, f).Replace('\\', '/'), StringComparer.Ordinal))
            AppendNormalizedFile(sha, root, file);
        return Convert.ToHexString(sha.GetHashAndReset());
    }

    private static void AppendNormalizedFile(IncrementalHash sha, string root, string fullPath)
    {
        string rel = Path.GetRelativePath(root, fullPath).Replace('\\', '/');
        sha.AppendData(Encoding.UTF8.GetBytes(rel + "\n"));
        byte[] raw = File.ReadAllBytes(fullPath);
        byte[] normalized = new byte[raw.Length];
        int len = 0;
        for (int i = 0; i < raw.Length; i++)
        {
            if (raw[i] != (byte)'\r')
                normalized[len++] = raw[i];
        }
        sha.AppendData(normalized.AsSpan(0, len));
        sha.AppendData([0]);
    }

    private static Dictionary<string, string> ReadStamps(string path)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        if (!File.Exists(path))
            return map;
        foreach (string line in File.ReadLines(path))
        {
            int eq = line.IndexOf('=');
            if (eq > 0)
                map[line[..eq].Trim()] = line[(eq + 1)..].Trim();
        }
        return map;
    }

    private static void RunBuildScript(string sourceRoot, string[] buildArgs)
    {
        string dotnet = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH")
            ?? (Environment.ProcessPath is { Length: > 0 } proc &&
                Path.GetFileNameWithoutExtension(proc).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
                ? proc
                : "dotnet");
        var start = new ProcessStartInfo(dotnet)
        {
            WorkingDirectory = sourceRoot,
            UseShellExecute = false
        };
        start.ArgumentList.Add("run");
        start.ArgumentList.Add("--file");
        start.ArgumentList.Add(Path.Combine(sourceRoot, "Build.cs"));
        start.ArgumentList.Add("--");
        foreach (string arg in buildArgs)
            start.ArgumentList.Add(arg);
        Console.WriteLine($"Rebuilding native solver artifacts ({string.Join(' ', buildArgs)})...");
        using var child = Process.Start(start)
            ?? throw new InvalidOperationException("Failed to launch dotnet Build.cs for native artifacts.");
        child.WaitForExit();
        if (child.ExitCode != 0)
            throw new InvalidOperationException($"Automatic native build failed ({child.ExitCode}). Run 'dotnet run --file Build.cs' to inspect compiler errors.");
    }
}
