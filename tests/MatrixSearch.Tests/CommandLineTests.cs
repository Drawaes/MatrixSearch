using System.Diagnostics;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Runs the deployed command line in an empty working directory.</summary>
public sealed class CommandLineTests
{
    /// <summary>Help and usage errors work without CUDA, Python or repository files.</summary>
    [Theory]
    [InlineData("--help", null, 0, "rank-campaign")]
    [InlineData("rank-gpu", "--help", 0, "--skip-47")]
    [InlineData("rank-gpu-blind", "-h", 0, "rank 48")]
    [InlineData("unknown-command", null, 1, "--help")]
    [InlineData("verify", null, 1, "verify <path>")]
    [InlineData("rank-screen-audit", null, 1, "rank-screen-audit <path>")]
    [InlineData("replay-flip", null, 1, "replay-flip <path>")]
    [InlineData("dyadic-gpu-replay", null, 1, "dyadic-gpu-replay <path>")]
    public async Task UsageIsAvailableOffline(string command, string? option, int exitCode, string message)
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            var info = new ProcessStartInfo(Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet")
            {
                ArgumentList = { typeof(RankGpu).Assembly.Location, command },
                WorkingDirectory = directory.FullName,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            if (option != null)
                info.ArgumentList.Add(option);
            using var process = Process.Start(info)!;
            var output = process.StandardOutput.ReadToEndAsync();
            var error = process.StandardError.ReadToEndAsync();
            await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(30));
            Assert.Equal(exitCode, process.ExitCode);
            string text = exitCode == 0 ? await output : await error;
            Assert.Contains(message, text);
            if (command == "rank-gpu-blind")
            {
                Assert.Contains("--resume", text);
                foreach (string flag in new[] { "--live", "--skip-47", "--core", "--inject", "--explore", "--source", "--rank" })
                    Assert.DoesNotContain(flag, text);
            }
            if (exitCode == 0)
                Assert.Empty(directory.EnumerateFileSystemInfos());
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
