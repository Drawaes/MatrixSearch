using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Exercises the full-repair scheduling and replay rules without invoking CUDA.</summary>
public sealed class FullRepairTests
{
    /// <summary>Empty legacy pools still restore all eight cells and consume one parent draw.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(6)]
    public void SkippedBridgeRestoresCellsAndPreservesTheInputSnapshot(int length)
    {
        var defaults = new RankGpu.FullRun();
        var original = defaults with { Cells = defaults.Cells[..length] };
        var plan = new RankGpu.CorePlan { Full = original };
        var arm = new RankGpu.CoreArm("free47", Visits: 4);
        var rng = new Random(73);
        var expected = new Random(73);
        expected.Next(2);

        var proof = RankGpu.FullRound(ref plan, [], ref arm, rng, 16);

        Assert.Null(proof);
        Assert.Equal(expected.Next(), rng.Next());
        Assert.Equal(new RankGpu.CoreArm("free47", Visits: 4), arm);
        Assert.Equal(defaults.Cells[..length], original.Cells);
        Assert.Equal(1, plan.Full.ExtensionVersion);
        Assert.Equal(["basis", "basis", "weighted", "weighted", "bridge", "bridge", "corner", "corner"],
            plan.Full.Cells.Select(c => c.Method));
        Assert.Equal(new RankGpu.FullCell(3, "bridge", Visits: 1, Skipped: 1), plan.Full.Cells[4] with { Ms = 0 });
    }

    /// <summary>Consistently losing arms fall back to their own prime's basis except on control rounds.</summary>
    [Theory]
    [InlineData(2, 7, 0)]
    [InlineData(2, 8, 2)]
    [InlineData(3, 9, 1)]
    [InlineData(4, 15, 0)]
    [InlineData(4, 16, 4)]
    [InlineData(5, 17, 1)]
    public void LosingArmsRetainTheirControlCadence(int proposed, int cycle, int expected)
    {
        var cells = new RankGpu.FullRun().Cells.Select(c =>
            c with { Visits = 1, Pairs = 8192, Losses = 8192 }).ToArray();
        var plan = new RankGpu.CorePlan { Full = new() { Cells = cells } };
        var arm = new RankGpu.CoreArm("free47", Visits: cycle * 8 + proposed);

        RankGpu.FullRound(ref plan, [], ref arm, new Random(17), 8);

        Assert.Equal(1, plan.Full.Cells[expected].Skipped);
        Assert.Equal(1, plan.Full.Cells.Sum(c => c.Skipped));
        Assert.All(cells, c => Assert.Equal(0, c.Skipped));
    }

    /// <summary>Replay all zeros first, preserving lane order within tied scores and each treatment.</summary>
    [Fact]
    public void ShortlistPreservesExactHitsTiesAndProjectedLanes()
    {
        int[] scores = [3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 3, 9, 10];
        int[] failures = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2];

        Assert.Equal([3, 14, 0, 2, 4, 6, 8, 1, 5, 7, 9, 11],
            RankGpu.FullRepairShortlist(scores, [], scores.Length));
        Assert.Equal([3, 14, 0, 2, 4, 6, 8, 1, 5, 7, 9, 11, 12, 13, 15, 16, 17],
            RankGpu.FullRepairShortlist(scores, failures, 16));
    }
}
