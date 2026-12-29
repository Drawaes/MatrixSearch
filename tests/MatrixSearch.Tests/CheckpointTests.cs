using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Verifies checkpoint capture, publication and fallback on a temporary filesystem.</summary>
public sealed class CheckpointTests
{
    /// <summary>Capture must isolate in-flight data. A final save always publishes the latest state.</summary>
    [Fact]
    public void LiveCheckpointCapturesMutableStateAndRecoversPreviousRound()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new RankGpu.Options(7, 0, 0, [46], null, Portfolio: true);
            using var live = new RankGpu.LiveState { Visits = [0, 19] };
            var state = new RankGpu.Checkpoint(options, 81, [[]], 4, Live: live);

            using (var writer = new RankGpu.CheckpointWriter(path, 80))
            {
                writer.Save(state);
                live.Visits[1]++;
                // This optional save falls inside the live interval.
                writer.Save(state with { Rounds = 82, Seconds = 5 });
                live.Visits[1]++;
                writer.Save(state with { Rounds = 83, Seconds = 6 }, final: true);
                Assert.Equal(83, writer.Saved);
            }

            var latest = RankGpu.LoadCheckpoint(path, out bool fallback);
            using var current = latest.Live;
            Assert.False(fallback);
            Assert.Equal(83, latest.Rounds);
            Assert.Equal(21, current!.Visits[1]);
            Assert.False(File.Exists(path + ".tmp"));

            File.WriteAllText(path, "{");
            var recovered = RankGpu.LoadCheckpoint(path, out fallback);
            using var previous = recovered.Live;
            Assert.True(fallback);
            Assert.Equal(81, recovered.Rounds);
            Assert.Equal(19, previous!.Visits[1]);
            Assert.Single(folder.GetFiles("*.damaged"));
            using var file = File.OpenRead(path);
            using var doc = JsonDocument.Parse(file);
            Assert.Equal(81, doc.RootElement.GetProperty("Rounds").GetInt32());
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>A failed publish must surface to the caller and leave the saved round unchanged.</summary>
    [Fact]
    public void FailedPublishDoesNotAdvanceSavedRound()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new RankGpu.Options(7, 0, 0, [46], null);
            var state = new RankGpu.Checkpoint(options, 34, [[]], 9);
            var writer = new RankGpu.CheckpointWriter(path, 33);
            // A regular file cannot contain the output file.
            string invalid = Path.Combine(folder.FullName, "file");
            File.WriteAllText(invalid, "occupied");
            using (writer)
                writer.Save(state, final: true);
            Assert.True(File.Exists(path));

            var blocked = new RankGpu.CheckpointWriter(Path.Combine(invalid, "child.json"), 33);
            blocked.Save(state);
            Assert.ThrowsAny<IOException>(blocked.Dispose);
            Assert.Equal(33, blocked.Saved);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }
}
