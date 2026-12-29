using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Exercises startup and durable shutdown before the first CUDA batch.</summary>
public sealed class RankRunTests : IDisposable
{
    private const string Expired = "2000-01-01T00:00:00Z";
    private readonly DirectoryInfo directory = Directory.CreateTempSubdirectory();
    private string CheckpointPath => Path.Combine(directory.FullName, "checkpoint.json");
    private JsonElement Report => JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(Path.Combine(directory.FullName, "status.json")));

    /// <summary>An expired blind control is unsolved, and its next invocation can stop at the same round.</summary>
    [Fact]
    public void BlindRunPublishesBothTerminalPhases()
    {
        RankGpu.Run(["rank-gpu-blind", "--output", directory.FullName, "--until-utc", Expired]);
        var initial = Report;
        Assert.Equal("completed", initial.GetProperty("phase").GetString());
        Assert.Equal("unsolved", initial.GetProperty("blindBenchmark").GetString());
        Assert.False(initial.GetProperty("verifiedControl").GetBoolean());
        Assert.Equal(initial.GetProperty("startedUtc").GetDateTime(), initial.GetProperty("deadlineUtc").GetDateTime());
        Assert.Equal(JsonValueKind.Null, initial.GetProperty("gpuBudget").ValueKind);
        Assert.Equal(JsonValueKind.Null, initial.GetProperty("indexedStarts").ValueKind);
        Assert.False(File.Exists(Path.Combine(directory.FullName, "source.json")));
        var first = RankGpu.LoadCheckpoint(CheckpointPath, out _);

        File.WriteAllText(Path.Combine(directory.FullName, "stop"), "");
        RankGpu.Run(["rank-gpu-blind", "--output", directory.FullName, "--resume", "--until-utc", Expired]);
        var final = Report;
        Assert.Equal("stopped", final.GetProperty("phase").GetString());
        Assert.Equal(0, final.GetProperty("completedRounds").GetInt32());
        Assert.Equal(0, final.GetProperty("savedRounds").GetInt32());
        var checkpoint = RankGpu.LoadCheckpoint(CheckpointPath, out bool fallback);
        Assert.False(fallback);
        Assert.True(checkpoint.Options.Blind);
        Assert.True(checkpoint.Seconds >= first.Seconds);
    }

    /// <summary>Report the allocation by descending rank and keep the population in saved slot order.</summary>
    [Fact]
    public void RecoveredCheckpointPreservesSlotOrderAndSortsElites()
    {
        var options = new RankGpu.Options(17, 16, 64, [40, 44], null);
        var best = Candidate(1);
        var other = Candidate(-1);
        var saved = new RankGpu.Checkpoint(options, 7, [[other, null, best], []], 123);
        Program.SaveCheckpoint(Path.ChangeExtension(CheckpointPath, "previous.json"), saved);
        File.WriteAllText(CheckpointPath, "{");

        RankGpu.Run(["rank-gpu", "--output", directory.FullName, "--resume", "--until-utc", Expired]);
        var status = Report;
        Assert.True(status.GetProperty("recoveredPreviousCheckpoint").GetBoolean());
        Assert.Equal(7, status.GetProperty("completedRounds").GetInt32());
        Assert.Equal(7, status.GetProperty("savedRounds").GetInt32());
        Assert.Equal(2 * 7 * options.Walks, status.GetProperty("totalStarts").GetInt64());
        Assert.Equal([40, 44], status.GetProperty("scheduledRanks").EnumerateArray().Select(r => r.GetInt32()));
        Assert.Equal([44, 40], status.GetProperty("allocation").EnumerateArray().Select(a => a.GetProperty("rank").GetInt32()));
        var numerical = status.GetProperty("bestNumerical");
        Assert.Equal(JsonValueKind.Null, numerical[1].ValueKind);
        Assert.Equal(best.Loss, numerical[0].GetProperty("squaredError").GetDouble());
        Assert.Equal(Math.Sqrt(best.Loss) / 8, numerical[0].GetProperty("relativeError").GetDouble());

        var restored = RankGpu.LoadCheckpoint(CheckpointPath, out bool fallback);
        Assert.False(fallback);
        Assert.True(restored.Seconds >= saved.Seconds);
        Assert.Equal([best.Loss, other.Loss], restored.Elites[0].Select(c => c!.Loss));
        Assert.Empty(restored.Elites[1]);

        static RankGpu.Candidate Candidate(int sign)
        {
            // Forty distinct multiplication monomials with the given coefficient.
            var factors = new double[40 * RankGpu.Width];
            for (int t = 0; t < 40; t++)
            {
                int start = t * RankGpu.Width;
                factors[start + t / 4] = sign;
                factors[start + 16 + t % 16] = 1;
                factors[start + 32 + 4 * (t % 4) + t / 16] = 1;
            }
            return new(40, 5, 0, 0, 1, "random", RankGpu.Loss(factors), factors);
        }
    }

    /// <summary>Retain the full portfolio history and report only the ordinary ranks as scheduled.</summary>
    [Fact]
    public void PortfolioRetainsMeasuredBudgetAndArchivedSlots()
    {
        var options = new RankGpu.Options(17, 16, 64, RankGpu.PortfolioRanks, null, Portfolio: true);
        var budget = new RankGpu.Budget();
        budget.Record(0, RankGpu.Shares, 30);
        budget.Record(1, RankGpu.Shares, 10);
        Program.SaveCheckpoint(CheckpointPath, new RankGpu.Checkpoint(options, 2,
            options.Ranks.Select(_ => Array.Empty<RankGpu.Candidate>()).ToArray(), 123, Schedule: budget));

        RankGpu.Run(["rank-gpu", "--output", directory.FullName, "--resume", "--until-utc", Expired]);
        var status = Report;
        Assert.Equal([47, 46, 45, 44, 43, 42, 41, 40], status.GetProperty("scheduledRanks").EnumerateArray().Select(r => r.GetInt32()));
        Assert.Equal(options.Ranks.Length, status.GetProperty("allocation").GetArrayLength());
        var track = status.GetProperty("gpuBudget")[0];
        Assert.Equal("47", track.GetProperty("name").GetString());
        Assert.Equal(75, track.GetProperty("actualPercent").GetDouble());
        Assert.Equal(40, track.GetProperty("targetPercent").GetDouble());
        var checkpoint = RankGpu.LoadCheckpoint(CheckpointPath, out _);
        Assert.Equal(budget.Batches, checkpoint.Schedule!.Batches);
        Assert.Equal(budget.Milliseconds, checkpoint.Schedule.Milliseconds);
        Assert.Equal(budget.Targets, checkpoint.Schedule.Targets);
    }

    /// <summary>Remove only the temporary run files owned by this test.</summary>
    public void Dispose() => directory.Delete(recursive: true);
}
