#:property PublishAot=false
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;

if (args is ["--help"] or ["-h"])
{
    Console.WriteLine("""
        dotnet run --file Build.cs -- [--managed-only | --native-only | --live-sat-only | [--discovery]] [--rebuild] [--target DIR] [--module NAME] [--arch sm_120]
        Windows and Linux build LiveSat and CUDA libraries. Use --managed-only to skip CUDA.
        --native-only builds missing or outdated LiveSat and CUDA libraries without recompiling MatrixSearch.
        --live-sat-only publishes only the LiveSat worker when missing or outdated.
        --rebuild forces recompilation of LiveSat and all selected CUDA modules.
        --discovery builds only the isolated discovery benchmark and its CUDA library.
        Set MATRIX_CUDA_JOBS to limit concurrent CUDA compiler processes.
        """);
    return 0;
}

bool windows = OperatingSystem.IsWindows();
bool linux = OperatingSystem.IsLinux();
bool discovery = false, managedOnly = false, nativeOnly = false, liveSatOnly = false, rebuild = false;
string? explicitArch = null, explicitTarget = null, explicitModule = null;

for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--discovery":
            discovery = true;
            break;
        case "--managed-only":
            managedOnly = true;
            break;
        case "--native-only":
            nativeOnly = true;
            break;
        case "--live-sat-only":
            liveSatOnly = true;
            break;
        case "--rebuild":
            rebuild = true;
            break;
        case "--arch" when i + 1 < args.Length && args[i + 1].StartsWith("sm_", StringComparison.Ordinal) && args[i + 1].Length > 3:
            explicitArch = args[++i];
            break;
        case "--target" when i + 1 < args.Length && args[i + 1].Length > 0:
            explicitTarget = args[++i];
            break;
        case "--module" when i + 1 < args.Length && args[i + 1].Length > 0:
            explicitModule = args[++i];
            break;
        default:
            Console.Error.WriteLine("Invalid build options. Use --help for usage.");
            return 2;
    }
}

int modeCount = (discovery ? 1 : 0) + (managedOnly ? 1 : 0) + (nativeOnly ? 1 : 0) + (liveSatOnly ? 1 : 0);
if (modeCount > 1 || (explicitTarget != null && !nativeOnly && !liveSatOnly) || (explicitModule != null && !nativeOnly))
{
    Console.Error.WriteLine("Invalid build options. Use --help for usage.");
    return 2;
}

string? liveSatRid = (windows, linux, RuntimeInformation.OSArchitecture) switch
{
    (true, _, Architecture.X64) => "win-x64",
    (_, true, Architecture.X64) => "linux-x64",
    (_, true, Architecture.Arm64) => "linux-arm64",
    _ => null
};
bool cuda = !managedOnly && !liveSatOnly && (windows || linux);
if (!cuda && (discovery || nativeOnly || explicitArch != null))
{
    Console.Error.WriteLine("--arch, --discovery and --native-only select a Windows or Linux CUDA build.");
    return 1;
}

try
{
    string root = SourceRoot();
    Directory.SetCurrentDirectory(root);
    // A developer command prompt can otherwise redirect outputs into bin/x64.
    Environment.SetEnvironmentVariable("Platform", "AnyCPU");

    string[] checks = ["-c", "Release", "-warnaserror", "-p:EnforceCodeStyleInBuild=true", "-p:GenerateDocumentationFile=true"];
    string target;
    if (explicitTarget != null)
    {
        target = Path.GetFullPath(explicitTarget);
        Directory.CreateDirectory(target);
    }
    else if (discovery)
    {
        target = Path.GetFullPath("results/discovery-audit/Gpu/bin");
        Run("dotnet", ["build", "MatrixSearch.csproj", "-o", target, .. checks]);
    }
    else if (nativeOnly || liveSatOnly)
    {
        target = Path.GetFullPath(Run("dotnet", ["msbuild", "MatrixSearch.csproj", "-nologo",
            "-getProperty:TargetDir", "-p:Configuration=Release"], capture: true));
        Directory.CreateDirectory(target);
    }
    else
    {
        Run("dotnet", ["build", "MatrixSearch.csproj", .. checks]);
        Run("dotnet", ["build", "tools/Rank47/Corrections/Research/Research.csproj", .. checks]);
        target = Run("dotnet", ["msbuild", "MatrixSearch.csproj", "-nologo",
            "-getProperty:TargetDir", "-p:Configuration=Release"], capture: true);
    }

    if (!Path.IsPathFullyQualified(target) || (!nativeOnly && !liveSatOnly && !File.Exists(Path.Combine(target, "MatrixSearch.dll"))))
        throw new InvalidDataException($"Invalid build directory '{target}'");

    if (!discovery && explicitModule == null && liveSatRid is not null)
    {
        string satDir = Path.Combine(target, "LiveSat");
        string satExe = Path.Combine(satDir, windows ? "LiveSat.exe" : "LiveSat");
        string satStampPath = Path.Combine(satDir, ".build-stamp");
        string satStamp = ComputeLiveSatSourceHash(root, liveSatRid);
        if (!rebuild && File.Exists(satExe) && File.Exists(satStampPath) &&
            File.ReadAllText(satStampPath).Trim() == satStamp)
        {
            Console.WriteLine($"LiveSat worker up to date ({liveSatRid}).");
        }
        else
        {
            // The isolated SAT process needs the apphost and native solver libraries of its host.
            const string sat = "tools/LiveSat/LiveSat.csproj";
            Run("dotnet", ["restore", sat, "--locked-mode"]);
            Run("dotnet", ["publish", sat, "--no-restore", "-r", liveSatRid, "--no-self-contained",
                "-o", satDir, .. checks]);
            File.WriteAllText(satStampPath, satStamp + "\n");
        }
    }

    if (!cuda)
    {
        Console.WriteLine(liveSatOnly ? "LiveSat worker build complete." : "Managed build complete. Skipped CUDA libraries.");
        return 0;
    }

    string arch = explicitArch ?? DetectArchitecture() ?? "sm_120";
    string[] allModules =
    [
        "trajectory", "circuits", "scaled", "field", "complex_varpro", "discovery",
        "search", "benchmark", "flips", "dyadic", "rank", "repair", "support", "core", "orders"
    ];
    string[] modules;
    if (discovery)
    {
        modules = ["discovery"];
    }
    else if (explicitModule != null)
    {
        string normalized = explicitModule.StartsWith("matrix_", StringComparison.Ordinal)
            ? explicitModule["matrix_".Length..]
            : explicitModule;
        string mapped = normalized switch
        {
            "complex" => "complex_varpro",
            "cuda" => "search",
            "bench" => "benchmark",
            _ => normalized
        };
        if (!allModules.Contains(mapped, StringComparer.Ordinal))
            throw new ArgumentException($"Unknown CUDA module '{explicitModule}'.");
        modules = [mapped];
    }
    else
    {
        modules = allModules;
    }

    string verbose = Environment.GetEnvironmentVariable("MATRIX_PTXAS_VERBOSE") == "1" ? "1" : "0";
    string cudaStampPath = Path.Combine(target, ".cuda-stamp");
    Dictionary<string, string> stamps = ReadStamps(cudaStampPath);
    var desiredStamps = new Dictionary<string, string>(modules.Length, StringComparer.Ordinal);
    var staleModules = new List<string>(modules.Length);
    foreach (string module in modules)
    {
        string libName = LibraryName(module);
        string outputPath = Path.Combine(target, windows ? $"{libName}.dll" : $"lib{libName}.so");
        string sourceHash = ComputeCudaSourceHash(root, module);
        string fullStamp = $"{sourceHash}@{arch}:{verbose}";
        desiredStamps[libName] = fullStamp;
        if (rebuild || !File.Exists(outputPath) || !stamps.TryGetValue(libName, out string? existing) || existing != fullStamp)
            staleModules.Add(module);
    }

    if (staleModules.Count == 0)
    {
        Console.WriteLine($"{modules.Length} CUDA modules up to date for {arch}.");
        return 0;
    }

    string nvcc = FindNvcc();
    if (!Path.IsPathFullyQualified(nvcc))
        nvcc = Locate(nvcc) ?? throw new FileNotFoundException($"Install the CUDA toolkit or set CUDACXX. '{nvcc}' is not on PATH.");

    // nvcc launches cmd.exe internally. A long developer PATH can exceed its
    // 8191-character limit once the Visual Studio tools are added.
    string? compiler = null;
    if (windows)
    {
        compiler = FindHostCompiler();
        Environment.SetEnvironmentVariable("PATH", string.Join(Path.PathSeparator,
            Environment.SystemDirectory, Environment.GetFolderPath(Environment.SpecialFolder.Windows),
            Path.GetDirectoryName(nvcc)));
        Environment.SetEnvironmentVariable("Platform", null);
        LoadCompilerEnvironment(compiler);
        Console.WriteLine($"MSVC environment {Environment.GetEnvironmentVariable("VCToolsInstallDir")} SDK {Environment.GetEnvironmentVariable("WindowsSDKVersion")}");
    }

    // Each module has a separate translation unit and output. Bound both the
    // number of host compilers and the memory used by concurrent nvcc jobs.
    int jobs = Math.Min(staleModules.Count, CudaJobs());
    Console.WriteLine($"Building {staleModules.Count} of {modules.Length} CUDA modules for {arch} with {compiler ?? nvcc} ({jobs} concurrent)");
    var completed = new ConcurrentDictionary<string, string>(StringComparer.Ordinal);
    try
    {
        Parallel.ForEach(staleModules, new ParallelOptions { MaxDegreeOfParallelism = jobs }, module =>
        {
            string libName = LibraryName(module);
            string outputPath = Path.Combine(target, windows ? $"{libName}.dll" : $"lib{libName}.so");
            stamps.Remove(libName);
            // Linux resolves LibraryImport("matrix_x") to libmatrix_x.so beside the application.
            List<string> flags = windows
                ? ["-ccbin", compiler!, "-O3", "-std=c++17", $"-arch={arch}", "--shared", "-Xcompiler", "/MD"]
                : ["-O3", "-std=c++17", $"-arch={arch}", "--shared", "-Xcompiler", "-fPIC"];
            if (verbose == "1")
                flags.Add("-Xptxas=-v");
            flags.Add($"native/{module}.cu");
            if (module == "discovery")
                flags.Add("native/discovery_polish.cu");
            flags.AddRange(["-o", outputPath]);
            if (module is "benchmark" or "search")
                flags.Add("-lcublas");
            Run(nvcc, flags);
            completed[libName] = desiredStamps[libName];
        });
    }
    finally
    {
        foreach (var pair in completed)
            stamps[pair.Key] = pair.Value;
        WriteStamps(cudaStampPath, stamps);
    }

    return 0;
}
catch (Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}

static string SourceRoot([CallerFilePath] string path = "") => Path.GetDirectoryName(path)!;

static string LibraryName(string module)
{
    string shortName = module switch
    {
        "complex_varpro" => "complex",
        "search" => "cuda",
        "benchmark" => "bench",
        _ => module
    };
    return $"matrix_{shortName}";
}

static Dictionary<string, string> ReadStamps(string path)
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

static void WriteStamps(string path, Dictionary<string, string> stamps)
{
    var lines = stamps.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => $"{p.Key}={p.Value}");
    File.WriteAllText(path, string.Join('\n', lines) + "\n");
}

static string ComputeCudaSourceHash(string root, string module)
{
    using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    AppendNormalizedFile(sha, root, Path.Combine(root, "Build.cs"));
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
        AppendNormalizedFile(sha, root, Path.Combine(nativeDir, file));
    return Convert.ToHexString(sha.GetHashAndReset());

    static void EnqueueIfPresent(Queue<string> pending, SortedSet<string> seen, string folder, string name)
    {
        string normalized = name.Replace('\\', '/');
        if (File.Exists(Path.Combine(folder, normalized)) && seen.Add(normalized))
            pending.Enqueue(normalized);
    }
}

static string ComputeLiveSatSourceHash(string root, string rid)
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

static void AppendNormalizedFile(IncrementalHash sha, string root, string fullPath)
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

static int CudaJobs()
{
    if (Environment.GetEnvironmentVariable("MATRIX_CUDA_JOBS") is { Length: > 0 } value)
    {
        if (!int.TryParse(value, out int jobs) || jobs < 1)
            throw new ArgumentException("MATRIX_CUDA_JOBS must be a positive integer.");
        return jobs;
    }

    long memorySlots = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (2L << 30);
    return (int)Math.Clamp(Math.Min(Environment.ProcessorCount, memorySlots), 1, 4);
}

static string Run(string file, IEnumerable<string> args, bool capture = false)
{
    var start = new ProcessStartInfo(file) { UseShellExecute = false, RedirectStandardOutput = capture };
    foreach (string arg in args)
        start.ArgumentList.Add(arg);
    using var child = Process.Start(start) ?? throw new InvalidOperationException($"Failed to launch {file}");
    string output = capture ? child.StandardOutput.ReadToEnd().Trim() : "";
    child.WaitForExit();
    if (child.ExitCode != 0)
        throw new InvalidOperationException($"{file} failed ({child.ExitCode}) {output}");
    return output;
}

// The first PATH match, or null when the executable is not installed.
static string? Locate(string executable)
{
    var start = new ProcessStartInfo(OperatingSystem.IsWindows() ? "where.exe" : "which")
    { UseShellExecute = false, RedirectStandardOutput = true };
    start.ArgumentList.Add(executable);
    using var child = Process.Start(start) ?? throw new InvalidOperationException("Could not query PATH");
    string? line = child.StandardOutput.ReadToEnd().Split('\n').Select(entry => entry.Trim()).FirstOrDefault(entry => entry.Length > 0);
    child.WaitForExit();
    return child.ExitCode == 0 ? line : null;
}

// CUDACXX selects one installation; otherwise CUDA_HOME or CUDA_PATH, then the PATH.
static string FindNvcc()
{
    if (Environment.GetEnvironmentVariable("CUDACXX") is string selected)
        return selected;
    string executable = OperatingSystem.IsWindows() ? "nvcc.exe" : "nvcc";
    foreach (string variable in new[] { "CUDA_HOME", "CUDA_PATH" })
    {
        if (Environment.GetEnvironmentVariable(variable) is string home && File.Exists(Path.Combine(home, "bin", executable)))
            return Path.Combine(home, "bin", executable);
    }
    return executable;
}

// The driver reports the compute capability of each GPU, such as 10.3 for sm_103.
static string? DetectArchitecture()
{
    try
    {
        var start = new ProcessStartInfo(OperatingSystem.IsWindows() ? "nvidia-smi.exe" : "nvidia-smi")
        { UseShellExecute = false, RedirectStandardOutput = true };
        foreach (string argument in new[] { "--query-gpu=compute_cap", "--format=csv,noheader" })
            start.ArgumentList.Add(argument);
        using var child = Process.Start(start) ?? throw new InvalidOperationException("Could not query the driver");
        string capability = child.StandardOutput.ReadToEnd().Split('\n').Select(line => line.Trim())
            .FirstOrDefault(line => Regex.IsMatch(line, @"^\d+\.\d+$")) ?? "";
        child.WaitForExit();
        return child.ExitCode == 0 && capability.Length > 0 ? "sm_" + capability.Replace(".", "") : null;
    }
    catch (Exception error) when (error is System.ComponentModel.Win32Exception or InvalidOperationException or IOException)
    {
        // No driver on this host; the documented default applies.
        return null;
    }
}

static string FindHostCompiler()
{
    if (Environment.GetEnvironmentVariable("VCToolsInstallDir") is string tools)
    {
        string selected = Path.Combine(tools, "bin", "Hostx64", "x64");
        if (File.Exists(Path.Combine(selected, "cl.exe")))
            return selected;
    }
    string vswhere = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
        "Microsoft Visual Studio", "Installer", "vswhere.exe");
    // Prefer the tested VS 2022 toolchain when several releases coexist.
    foreach (string version in new[] { "[17.0,18.0)", "[17.0,)" })
    {
        string install = Run(vswhere, ["-latest", "-products", "*", "-version", version, "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], true);
        if (install.Length == 0)
            continue;
        string vc = Path.Combine(install, "VC");
        string toolset = File.ReadAllText(Path.Combine(vc, "Auxiliary", "Build", "Microsoft.VCToolsVersion.default.txt")).Trim();
        string dir = Path.Combine(vc, "Tools", "MSVC", toolset, "bin", "Hostx64", "x64");
        if (File.Exists(Path.Combine(dir, "cl.exe")))
            return dir;
    }
    throw new FileNotFoundException("Install Visual Studio C++ build tools or set VCToolsInstallDir.");
}

static void LoadCompilerEnvironment(string compiler)
{
    // nvcc also invokes the host linker and Windows SDK tools from PATH.
    // Import the vendor setup once, after MSBuild has resolved AnyCPU paths.
    string setup = Path.GetFullPath(Path.Combine(compiler, @"..\..\..\..\..\..\Auxiliary\Build\vcvars64.bat"));
    if (!File.Exists(setup))
        throw new FileNotFoundException($"Missing Visual Studio environment script {setup}");
    var start = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "cmd.exe"))
    {
        Arguments = "/d /u /c call \"%MATRIX_VCVARS%\" >nul && set",
        RedirectStandardOutput = true,
        StandardOutputEncoding = Encoding.Unicode,
        UseShellExecute = false
    };
    start.Environment["MATRIX_VCVARS"] = setup;
    using var process = Process.Start(start)!;
    string variables = process.StandardOutput.ReadToEnd();
    process.WaitForExit();
    if (process.ExitCode != 0)
        throw new InvalidOperationException("Visual Studio environment setup failed");
    foreach (string line in variables.Split("\r\n", StringSplitOptions.RemoveEmptyEntries))
    {
        int sep = line.IndexOf('=');
        if (sep > 0)
            Environment.SetEnvironmentVariable(line[..sep], line[(sep + 1)..]);
    }
}
