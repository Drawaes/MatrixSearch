using System.Diagnostics;

internal static class IndependentVerifier
{
    private static Process Start(string script, bool capture, ReadOnlySpan<string> arguments)
    {
        var info = new ProcessStartInfo(OperatingSystem.IsWindows() ? "python" : "python3")
        {
            UseShellExecute = false,
            RedirectStandardOutput = capture,
            RedirectStandardError = capture,
            CreateNoWindow = capture
        };
        info.ArgumentList.Add("-I");
        info.ArgumentList.Add("-B");
        info.ArgumentList.Add(script);
        foreach (string argument in arguments)
            info.ArgumentList.Add(argument);
        return Process.Start(info) ?? throw new InvalidOperationException($"Could not start {script}.");
    }

    internal static bool VerifyStructural(string directory)
    {
        using Process process = Start("structural_verify.py", capture: false, [directory]);
        process.WaitForExit();
        return process.ExitCode == 0;
    }

    internal static void Run(string script, params ReadOnlySpan<string> arguments)
    {
        using Process process = Start(script, capture: true, arguments);
        // Drain both pipes concurrently. Either one can exceed the pipe capacity.
        Task<string> output = process.StandardOutput.ReadToEndAsync();
        Task<string> error = process.StandardError.ReadToEndAsync();
        process.WaitForExit();
        string result = output.GetAwaiter().GetResult();
        string message = error.GetAwaiter().GetResult();
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"{script} exited with code {process.ExitCode}. {message.Trim()}");
        Console.WriteLine(result.Trim());
    }
}
