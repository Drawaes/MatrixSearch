using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Checks command-line policy and checkpoint imports without a CUDA device.</summary>
public sealed class RunArgumentsTests
{
    /// <summary>Resuming a live run keeps the solver settings in its checkpoint.</summary>
    [Fact]
    public void ResumeAcceptsOnlyInvocationSettings()
    {
        var request = RankGpu.ParseRunArguments([
            "rank-gpu", "--resume", "--skip-47", "--days", "1", "--rounds", "9",
            "--inject", "one.json", "--inject", "two.json", "--output", "continued"
        ]);
        Assert.True(request.Resume);
        Assert.True(request.Skip47);
        Assert.Equal(1440, request.Minutes);
        Assert.Equal(9, request.Rounds);
        Assert.Equal(Path.GetFullPath("continued"), request.Directory);
        Assert.Equal(["one.json", "two.json"], request.Injections);
    }

    /// <summary>Recover the saved live policy after publication but before the first batch.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RoundZeroResumeRetainsLowerRankPolicy(bool upgradeExistingPortfolio)
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var fresh = RankGpu.ParseRunArguments(["rank-gpu", "--output", folder.FullName, "--source", "none"]);
            var resume = RankGpu.ParseRunArguments(["rank-gpu", "--output", folder.FullName, "--resume"]);
            if (upgradeExistingPortfolio)
            {
                var seed = RankGpu.OpenRunCheckpoint(fresh, path, "", out _);
                Assert.Null(seed.Live);
                Program.SaveCheckpoint(path, seed);
                Assert.Throws<ArgumentException>(() =>
                    RankGpu.OpenRunCheckpoint(resume with { Skip47 = true }, path, "", out _));
            }

            var lower = (upgradeExistingPortfolio ? resume : fresh) with { Live = true, Skip47 = true };
            var initial = RankGpu.OpenRunCheckpoint(lower, path, "", out _);
            using var first = initial.Live;
            Program.SaveCheckpoint(path, initial);

            var recovered = RankGpu.OpenRunCheckpoint(resume, path, "", out bool fallback);
            using var live = recovered.Live;
            Assert.False(fallback);
            Assert.Equal(0, recovered.Rounds);
            Assert.NotNull(live);
            Assert.True(live.Skip47);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>Reject conflicting flags before taking an output lock.</summary>
    [Theory]
    [InlineData("rank-gpu --skip-47")]
    [InlineData("rank-gpu --live --core")]
    [InlineData("rank-gpu --live --rank both")]
    [InlineData("rank-gpu --live --explore off")]
    [InlineData("rank-gpu --resume --walks 16")]
    [InlineData("rank-gpu --resume --rank all")]
    [InlineData("rank-gpu --inject other")]
    [InlineData("rank-gpu --minutes NaN")]
    [InlineData("rank-gpu --sweeps 4097")]
    [InlineData("rank-gpu --penalty NaN")]
    [InlineData("rank-gpu-blind --rank 48")]
    [InlineData("rank-gpu-blind --source none")]
    [InlineData("rank-gpu-blind --warm-start file")]
    public void RejectsIncompatibleOptions(string command)
    {
        Assert.ThrowsAny<ArgumentException>(() => RankGpu.ParseRunArguments(command.Split(' ')));
    }

    /// <summary>A sole rank-48 control gets no source coefficients.</summary>
    [Theory]
    [InlineData("rank-gpu-blind")]
    [InlineData("rank-gpu --rank 48 --source unused")]
    public void ControlDoesNotCopySource(string command)
    {
        var options = RankGpu.ParseRunArguments(command.Split(' ')).InitialSettings;
        Assert.Equal([48], options.Ranks);
        Assert.Null(options.Source);
    }

    /// <summary>Import only the requested rank, with tested fingerprints bound to solver settings.</summary>
    [Theory]
    [InlineData(64, true)]
    [InlineData(96, false)]
    public void ImportsOnlyCompatibleHistory(int sweeps, bool reuseHistory)
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "source-checkpoint.json");
            var factors = new double[44 * RankGpu.Width];
            factors[0] = factors[16] = factors[32] = 1;
            var elite = new RankGpu.Candidate(44, 9, 0, 0, 0, "random", RankGpu.Loss(factors), factors);
            var options = new RankGpu.Options(5, 16, sweeps, [45, 44], null);
            RankGpu.Progress[] progress = [new(), new() { Tested = [42UL] }];
            var state = new RankGpu.Checkpoint(options, 9, [[], [elite]], 0, progress);
            File.WriteAllBytes(path, JsonSerializer.SerializeToUtf8Bytes(state));
            var request = RankGpu.ParseRunArguments([
                "rank-gpu", "--rank", "44", "--sweeps", "64", "--source", "none", "--warm-start", path
            ]);
            RankGpu.Checkpoint imported = RankGpu.OpenRunCheckpoint(request, "", "", out bool fallback);
            Assert.False(fallback);
            Assert.Equal(-1, Assert.Single(Assert.Single(imported.Elites))!.Round);
            var history = Assert.Single(imported.History!);
            Assert.Equal(1, history.WarmCount);
            Assert.Equal(reuseHistory, history.Tested.Contains(42));
            Assert.Equal(64, imported.Options.Sweeps);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }
}
