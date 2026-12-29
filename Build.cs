#:property PublishAot=false
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

if (args is ["--help"] or ["-h"])
{
    Console.WriteLine("""
        dotnet run --file Build.cs -- [--managed-only | [--discovery] [--arch sm_120]]
        Windows and Linux build LiveSat and CUDA libraries. Use --managed-only to skip CUDA.
        --discovery builds only the isolated discovery benchmark and its CUDA library.
        Set MATRIX_CUDA_JOBS to limit concurrent CUDA compiler processes.
        """);
    return 0;
}
bool windows = OperatingSystem.IsWindows();
bool linux = OperatingSystem.IsLinux();
bool discovery = args is ["--discovery", ..];
if (discovery)
    args = args[1..];
bool managedOnly = args is ["--managed-only"];
string? liveSatRid = (windows, linux, RuntimeInformation.OSArchitecture) switch
{
    (true, _, Architecture.X64) => "win-x64",
    (_, true, Architecture.X64) => "linux-x64",
    (_, true, Architecture.Arm64) => "linux-arm64",
    _ => null
};
bool cuda = !managedOnly && (windows || linux);
string arch = args switch
{
    [] => cuda ? DetectArchitecture() ?? "sm_120" : "sm_120",
    ["--managed-only"] => "sm_120",
    ["--arch", var value] when value.StartsWith("sm_") && value.Length > 3 => value,
    _ => ""
};
if (arch.Length == 0 || discovery && managedOnly)
{
    Console.Error.WriteLine("Invalid build options. Use --help for usage.");
    return 2;
}

try
{
    Directory.SetCurrentDirectory(SourceRoot());
    // A developer command prompt can otherwise redirect outputs into bin/x64.
    Environment.SetEnvironmentVariable("Platform", "AnyCPU");
    if (!cuda && (discovery || args is ["--arch", _]))
        throw new PlatformNotSupportedException("--arch and --discovery select a Windows or Linux CUDA build.");

    string[] checks = ["-c", "Release", "-warnaserror", "-p:EnforceCodeStyleInBuild=true", "-p:GenerateDocumentationFile=true"];
    string target;
    if (discovery)
    {
        target = Path.GetFullPath("results/discovery-audit/Gpu/bin");
        Run("dotnet", ["build", "MatrixSearch.csproj", "-o", target, .. checks]);
    }
    else
    {
        Run("dotnet", ["build", "MatrixSearch.csproj", .. checks]);
        Run("dotnet", ["build", "tools/Rank47/Corrections/Research/Research.csproj", .. checks]);
        target = Run("dotnet", ["msbuild", "MatrixSearch.csproj", "-nologo",
            "-getProperty:TargetDir", "-p:Configuration=Release"], capture: true);
    }
    if (!Path.IsPathFullyQualified(target) || !File.Exists(Path.Combine(target, "MatrixSearch.dll")))
        throw new InvalidDataException($"Invalid build directory '{target}'");

    if (!discovery && liveSatRid is not null)
    {
        // The isolated SAT process needs the apphost and native solver libraries of its host.
        const string sat = "tools/LiveSat/LiveSat.csproj";
        Run("dotnet", ["restore", sat, "--locked-mode"]);
        Run("dotnet", ["publish", sat, "--no-restore", "-r", liveSatRid, "--no-self-contained",
            "-o", Path.Combine(target, "LiveSat"), .. checks]);
    }
    if (!cuda)
    {
        Console.WriteLine("Managed build complete. Skipped CUDA libraries.");
        return 0;
    }

    string nvcc = FindNvcc();
    if (!Path.IsPathFullyQualified(nvcc))
        nvcc = Locate(nvcc) ?? throw new FileNotFoundException($"Install the CUDA toolkit or set CUDACXX. '{nvcc}' is not on PATH.");

    string[] modules = discovery ? ["discovery"] :
    [
        "trajectory", "circuits", "scaled", "field", "complex_varpro", "discovery",
        "search", "benchmark", "flips", "dyadic", "rank", "repair", "support", "core", "orders"
    ];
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
    int jobs = Math.Min(modules.Length, CudaJobs());
    Console.WriteLine($"Building {modules.Length} CUDA modules for {arch} with {compiler ?? nvcc} ({jobs} concurrent)");
    Parallel.ForEach(modules, new ParallelOptions { MaxDegreeOfParallelism = jobs }, module =>
    {
        string name = module switch { "complex_varpro" => "complex", "search" => "cuda", "benchmark" => "bench", _ => module };
        // Linux resolves LibraryImport("matrix_x") to libmatrix_x.so beside the application.
        List<string> flags = windows
            ? ["-ccbin", compiler!, "-O3", "-std=c++17", $"-arch={arch}", "--shared", "-Xcompiler", "/MD"]
            : ["-O3", "-std=c++17", $"-arch={arch}", "--shared", "-Xcompiler", "-fPIC"];
        if (Environment.GetEnvironmentVariable("MATRIX_PTXAS_VERBOSE") == "1")
            flags.Add("-Xptxas=-v");
        flags.Add($"native/{module}.cu");
        if (module == "discovery")
            flags.Add("native/discovery_polish.cu");
        flags.AddRange(["-o", Path.Combine(target, windows ? $"matrix_{name}.dll" : $"libmatrix_{name}.so")]);
        if (module is "benchmark" or "search")
            flags.Add("-lcublas");
        Run(nvcc, flags);
    });
    return 0;
}
catch (Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}

static string SourceRoot([CallerFilePath] string path = "") => Path.GetDirectoryName(path)!;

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
        if (Environment.GetEnvironmentVariable(variable) is string home && File.Exists(Path.Combine(home, "bin", executable)))
            return Path.Combine(home, "bin", executable);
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
        string install = Run(vswhere, ["-latest","-products","*","-version",version,"-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"], true);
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
        StandardOutputEncoding = System.Text.Encoding.Unicode,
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
