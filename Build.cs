#:property PublishAot=false
using System.Diagnostics;
using System.Runtime.CompilerServices;

if (args is ["--help"] or ["-h"])
{
    Console.WriteLine("dotnet run --file Build.cs -- [--managed-only | --arch sm_120]");
    Console.WriteLine("Builds managed tools on all hosts. Windows also builds LiveSat and, unless --managed-only is specified, CUDA libraries.");
    return 0;
}
bool windows = OperatingSystem.IsWindows();
bool managedOnly = args is ["--managed-only"] || (!windows && args.Length == 0);
string arch = args switch
{
    [] or ["--managed-only"] => "sm_120",
    ["--arch", var value] when value.StartsWith("sm_") && value.Length > 3 => value,
    _ => ""
};
if (arch.Length == 0)
{
    Console.Error.WriteLine("Invalid build options. Use --help for usage.");
    return 2;
}

try
{
    Directory.SetCurrentDirectory(SourceRoot());
    // A developer command prompt can otherwise redirect outputs into bin/x64.
    Environment.SetEnvironmentVariable("Platform", "AnyCPU");
    if (!managedOnly && !windows)
        throw new PlatformNotSupportedException("--arch selects a Windows CUDA build. Omit it for a CPU build.");

    string[] checks = ["-c", "Release", "-p:EnforceCodeStyleInBuild=true", "-p:GenerateDocumentationFile=true"];
    Run("dotnet", ["build", "MatrixSearch.csproj", .. checks]);
    Run("dotnet", ["build", "tools/Rank47/Corrections/Research/Research.csproj", .. checks]);
    if (windows)
    {
        // The isolated SAT process uses Windows job objects and a win-x64 apphost.
        const string sat = "tools/LiveSat/LiveSat.csproj";
        Run("dotnet", ["restore", sat, "--locked-mode"]);
        Run("dotnet", ["build", sat, "--no-restore", .. checks]);
    }
    if (managedOnly)
    {
        Console.WriteLine("Managed build complete. Skipped Windows CUDA libraries.");
        return 0;
    }

    string compiler = FindHostCompiler();
    string nvcc = Environment.GetEnvironmentVariable("CUDACXX") ??
        (Environment.GetEnvironmentVariable("CUDA_PATH") is string cuda ? Path.Combine(cuda, "bin", "nvcc.exe") : "nvcc.exe");

    string target = Run("dotnet", ["msbuild","MatrixSearch.csproj","-nologo",
        "-getProperty:TargetDir","-p:Configuration=Release"], capture: true);
    if (!Path.IsPathFullyQualified(target) || !File.Exists(Path.Combine(target, "MatrixSearch.dll")))
        throw new InvalidDataException($"Invalid build directory '{target}'");

    string[] modules = ["trajectory","circuits","scaled","field","complex_varpro","discovery",
        "search","benchmark","flips","dyadic","rank","repair","support","core","orders"];
    // nvcc launches cmd.exe internally. A long developer PATH can exceed its
    // 8191-character limit once the Visual Studio tools are added.
    if (!Path.IsPathFullyQualified(nvcc))
        nvcc = Run("where.exe", [nvcc], true).Split(Environment.NewLine)[0];
    Environment.SetEnvironmentVariable("PATH", string.Join(Path.PathSeparator,
        Environment.SystemDirectory, Environment.GetFolderPath(Environment.SpecialFolder.Windows),
        Path.GetDirectoryName(nvcc)));
    Environment.SetEnvironmentVariable("Platform", null);
    LoadCompilerEnvironment(compiler);
    Console.WriteLine($"MSVC environment {Environment.GetEnvironmentVariable("VCToolsInstallDir")} SDK {Environment.GetEnvironmentVariable("WindowsSDKVersion")}");
    Console.WriteLine($"Building {modules.Length} CUDA modules for {arch} with {compiler}");
    foreach (string module in modules)
    {
        string name = module switch { "complex_varpro" => "complex", "search" => "cuda", "benchmark" => "bench", _ => module };
        List<string> flags = ["-ccbin", compiler, "-O3", "-std=c++17", $"-arch={arch}", "--shared", "-Xcompiler", "/MD"];
        if (Environment.GetEnvironmentVariable("MATRIX_PTXAS_VERBOSE") == "1") flags.Add("-Xptxas=-v");
        flags.Add($"native/{module}.cu");
        if (module == "discovery") flags.Add("native/discovery_polish.cu");
        flags.AddRange(["-o", Path.Combine(target, $"matrix_{name}.dll")]);
        if (module is "benchmark" or "search") flags.Add("-lcublas");
        Run(nvcc, flags);
    }
    return 0;
}
catch (Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}

static string SourceRoot([CallerFilePath] string path = "") => Path.GetDirectoryName(path)!;

static string Run(string file, IEnumerable<string> args, bool capture = false)
{
    var start = new ProcessStartInfo(file) { UseShellExecute = false, RedirectStandardOutput = capture };
    foreach (string arg in args) start.ArgumentList.Add(arg);
    using var child = Process.Start(start) ?? throw new InvalidOperationException($"Failed to launch {file}");
    string output = capture ? child.StandardOutput.ReadToEnd().Trim() : "";
    child.WaitForExit();
    if (child.ExitCode != 0) throw new InvalidOperationException($"{file} failed ({child.ExitCode}) {output}");
    return output;
}

static string FindHostCompiler()
{
    if (Environment.GetEnvironmentVariable("VCToolsInstallDir") is string tools)
    {
        string selected = Path.Combine(tools, "bin", "Hostx64", "x64");
        if (File.Exists(Path.Combine(selected, "cl.exe"))) return selected;
    }
    string vswhere = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
        "Microsoft Visual Studio", "Installer", "vswhere.exe");
    // Prefer the tested VS 2022 toolchain when several releases coexist.
    foreach (string version in new[] { "[17.0,18.0)", "[17.0,)" })
    {
        string install = Run(vswhere, ["-latest","-products","*","-version",version,"-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"], true);
        if (install.Length == 0) continue;
        string vc = Path.Combine(install, "VC");
        string toolset = File.ReadAllText(Path.Combine(vc, "Auxiliary", "Build", "Microsoft.VCToolsVersion.default.txt")).Trim();
        string dir = Path.Combine(vc, "Tools", "MSVC", toolset, "bin", "Hostx64", "x64");
        if (File.Exists(Path.Combine(dir, "cl.exe"))) return dir;
    }
    throw new FileNotFoundException("Install Visual Studio C++ build tools or set VCToolsInstallDir.");
}

static void LoadCompilerEnvironment(string compiler)
{
    // nvcc also invokes the host linker and Windows SDK tools from PATH.
    // Import the vendor setup once, after MSBuild has resolved AnyCPU paths.
    string setup = Path.GetFullPath(Path.Combine(compiler, @"..\..\..\..\..\..\Auxiliary\Build\vcvars64.bat"));
    if (!File.Exists(setup)) throw new FileNotFoundException($"Missing Visual Studio environment script {setup}");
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
    if (process.ExitCode != 0) throw new InvalidOperationException("Visual Studio environment setup failed");
    foreach (string line in variables.Split("\r\n", StringSplitOptions.RemoveEmptyEntries))
    {
        int sep = line.IndexOf('=');
        if (sep > 0) Environment.SetEnvironmentVariable(line[..sep], line[(sep + 1)..]);
    }
}
