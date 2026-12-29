using Xunit;
using static RankGpu.LiveDefect;

namespace MatrixSearch.Tests;

/// <summary>Checks ownership of retained residuals and scratch reused during defect search.</summary>
public sealed class DefectScratchTests
{
    /// <summary>Exercises the boundary between peeled and unexpanded residuals, then reuses both paths.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(7)]
    [InlineData(13)]
    public void CutChecksPreserveCachedMasksAndRetainedSupports(int p)
    {
        var damaged = Schoolbook();
        damaged[15] = 1;
        var single = Inspect(damaged, 1, [], p);

        // Product zero can be repaired directly. Product one and the error
        // have independent first legs and independent paired columns.
        Assert.False(Screen(single, p, 1, out _));
        Assert.True(Screen(single, p, 2, out bool cached));
        Assert.False(cached);

        var dense = Schoolbook();
        for (int t = 0; t < 64; t++)
            dense[48 * t + (t / 4 + 1) % 16] = 1;
        var atLimit = Inspect(dense, 64, [], p);
        Assert.True(Screen(atLimit, p, 1, out _));
        var larger = dense.ToArray();
        larger[15] = 1;
        var aboveLimit = Inspect(larger, 65, [], p);
        Assert.True(Screen(aboveLimit, p, 1, out _));

        Assert.False(Screen(single, p, 1, out _));
        Assert.True(Screen(single, p, 2, out cached));
        Assert.True(cached);
        Assert.Equal([(15 << 16) | (p - 1)], single.Support);
        Assert.Equal([1, 1, 1], single.ResidualRanks);
        Assert.Equal(64, atLimit.Support.Length);
    }

    /// <summary>Whole-leg recoding must leave both the parent and expanded snapshots untouched.</summary>
    [Fact]
    public void RecodingAfterRankChangesRestoresTheLegAndDoesNotMutateTheArchive()
    {
        const int p = 7;
        var rng = new Random(4711);
        foreach (int rank in new[] { 64, 46, 47, 64 })
        {
            var expected = Schoolbook()[..(rank * 48)];
            var damaged = expected.ToArray();
            damaged[15] = 1;
            var expanded = Expand(damaged);
            int[] defects = [RankSpanProjection.Axis(expanded, p, 0), 0, 0];
            var parent = Inspect(damaged, 65 - rank, defects, p);
            var pool = new Population(p, rank) { Archive = [parent] };
            byte[] output = new byte[damaged.Length];
            int island = -1;
            Evolve(pool, [], [], output, 0, rng, ref island);
            Assert.Equal(expected, output);
            Assert.Equal(1, expanded[15]);
            Assert.Equal(Pack(expanded), parent.Factors);
        }
    }

    private static byte[] Schoolbook()
    {
        var f = new byte[64 * 48];
        for (int t = 0; t < 64; t++)
        {
            f[48 * t + t / 4] = 1;
            f[48 * t + 16 + t % 16] = 1;
            f[48 * t + 32 + 4 * (t % 4) + t / 16] = 1;
        }
        return f;
    }
}
