using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Exercises the CPU construction and replay of joint repair systems.</summary>
public sealed class JointTests
{
    private const int Width = 48;

    /// <summary>Compare the whole vote vector with independently scored single moves.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void AllValueScoresMatchIndividualChanges(int p)
    {
        var rng = new Random(439 + p);
        int[] inverse = Inverses(p);
        int[] scores = new int[p];
        foreach (int density in new[] { 5, 25, 75, 100 })
        {
            int[] factors = new int[46 * Width];
            for (int i = 0; i < factors.Length; i++)
                if (rng.Next(100) < density)
                    factors[i] = rng.Next(-2 * p, 2 * p);
            int[] residual = Residual(factors, p);
            for (int j = 0; j < factors.Length; j++)
            {
                RankGpu.LiveState.ScoreCoordinateValues(factors, p, residual, j, inverse, scores);
                for (int value = 0; value < p; value++)
                    Assert.Equal(RankGpu.LiveState.SingleCoordErrorDelta(factors, p, residual, j, value), scores[value]);
            }
        }
    }

    /// <summary>Compare the editable columns with explicit differences of full products.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(13)]
    public void LockedColumnsMatchFullTensorDifferences(int p)
    {
        int[] x = Schoolbook();
        int[] starts = Enumerable.Range(0, 24).Select(i => i * Width).ToArray();
        int[] axes = Enumerable.Range(0, 24).Select(i => i % 3).ToArray();
        var locks = Enumerable.Range(0, 24)
            .Select(i => RankGpu.LiveState.BuildLockedBlockMask48((31 * i + 7) % 216)).ToArray();
        var system = RankGpu.PrepareJoint(x, p, starts, axes, null, 1, 1, locks);
        Assert.Equal(385, system.Offsets.Length);
        for (int j = 0; j < system.Cols; j++)
        {
            int slot = j / 16, coordinate = axes[slot] * 16 + j % 16;
            int[] changed = (int[])x.Clone();
            if (locks[slot][coordinate] == null)
                changed[starts[slot] + coordinate] = (changed[starts[slot] + coordinate] + 1) % p;
            CheckColumn(system, j, changed);
        }
    }

    /// <summary>Verify that signed symmetry images at the same coordinate accumulate correctly.</summary>
    [Fact]
    public void TiedContributionsCancelAcrossProductsAndRotateLegs()
    {
        const int p = 7;
        int[] x = new int[3 * Width];
        int[][] images = new int[Width][];
        for (int i = 0; i < 16; i++)
        {
            // The first two products cancel their column contributions. The
            // third edits a different leg and crosses 64-cell mask boundaries.
            x[16 + i] = x[Width + 16 + i] = (i + 1) % p;
            x[32 + i] = x[Width + 32 + i] = (i + 2) % p;
            x[2 * Width + i] = (i + 3) % p;
            x[2 * Width + 32 + i] = (i + 4) % p;
            int[] image = images[i] = new int[x.Length];
            image[i] = 1;
            image[Width + i] = p - 1;
            if (i != 0)
                image[2 * Width + 16 + i] = 3;
        }

        var system = RankGpu.PrepareJoint(x, p, [0], [0], images, 1, 1);
        Assert.Equal(0, system.Offsets[1]);
        for (int col = 0; col < system.Cols; col++)
        {
            int[] changed = (int[])x.Clone();
            for (int i = 0; i < changed.Length; i++)
                changed[i] = (changed[i] + images[col][i]) % p;
            CheckColumn(system, col, changed);
        }
    }

    /// <summary>Exact hits bypass a filter that rejects all approximate candidates.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(13)]
    public void ExactWindowAndShortlistReplayRecoverSchoolbookDespiteRejectingFilter(int p)
    {
        int[] target = Schoolbook();
        int[] changed = (int[])target.Clone();
        changed[2] = 1;
        int[] starts = Enumerable.Range(0, 24).Select(i => i * Width).ToArray();
        int[] axes = Enumerable.Range(0, 24).Select(i => i % 3).ToArray();

        bool solved = RankGpu.LiveState.TrySolveExactWindowLinearClosure(changed, p, starts, axes, null,
            _ => false, out var solution, out int errors, out bool consistent);
        Assert.True(solved);
        Assert.True(consistent);
        Assert.Equal(0, errors);
        Assert.Equal(target, solution);

        var system = RankGpu.PrepareJoint(changed, p, starts, axes, null, 4, 1, accept: _ => false);
        var delta = new byte[system.Cols];
        delta[2] = (byte)(p - 1);
        var replay = RankGpu.ReplayJointTop(system, delta, [0], 1);
        Assert.Equal(0, replay.Errors);
        Assert.Equal(target, replay.X);
    }

    /// <summary>Check the retained support and measured deficit after growth.</summary>
    [Fact]
    public void GrowthReducesTheReferenceDeficitAndMarksChangedProducts()
    {
        const int p = 11;
        int[] x = Fixture(46, p, "FeasibleBest");
        int[] inverse = Inverses(p);
        Assert.Equal(202, TotalNeed(x));
        Assert.True(RankGpu.LiveState.TrySimultaneousFourLawGrowAndSwap(x, p, null, 28, 24, new Random(7229 + p),
            out var improved, out var edited));
        Assert.Equal(24, TotalNeed(improved));
        for (int t = 0; t < 46; t++)
            if (((edited >> t) & 1) == 0)
                Assert.True(x.AsSpan(t * Width, Width).SequenceEqual(improved.AsSpan(t * Width, Width)));

        int TotalNeed(int[] values)
        {
            int total = 0;
            for (int b = 0; b < 216; b++)
            {
                int score = RankGpu.LiveState.BlockNeed4Law(values, p, b, inverse);
                Assert.Equal(score == 0, RankGpu.LiveState.IsBlockClean4Law(values, p, b, inverse));
                total += score;
            }
            return total;
        }
    }

    /// <summary>Check that single-leg helpers preserve the witness constraints.</summary>
    [Fact]
    public void StrictHelpersRemainDisjointAndPreserveWitnessClearance()
    {
        const int p = 7;
        int[] x = Fixture(42, p, "ExactBlockBest");
        int[] original = (int[])x.Clone();
        Assert.True(RankGpu.LiveState.TryMultiProductNonlinearRepair(x, p, [], [], new Random(9001),
            out var repaired, out var mask, out var helpers, out var axes, out var before, out var after,
            out _, out var witnesses, out var outcome, out var coverage,
            strictSingleLegHelpers: true, allowPartialCover: false));

        Assert.Equal(original, x);
        Assert.Equal(RankGpu.LiveState.NonlinearRepairOutcome.StrictFullCover, outcome);
        Assert.Equal(11, coverage.InvisibleErrors);
        Assert.Equal(coverage.InvisibleErrors, coverage.ActualContribCovered);
        Assert.Equal(helpers.Length, axes.Length);
        for (int i = 0; i < helpers.Length; i++)
        {
            int t = helpers[i];
            Assert.Equal(0UL, (mask >> t) & 1UL);
            for (int axis = 0; axis < 3; axis++)
            {
                if (axis == axes[i])
                    continue;
                int start = t * Width + 16 * axis;
                Assert.True(original.AsSpan(start, 16).SequenceEqual(repaired.AsSpan(start, 16)));
            }
        }
        int[] residual = Residual(repaired, p);
        int actual = witnesses.Count(row => row.Sum(term => term.Weight * residual[term.Cell]) % p == 0);
        Assert.Equal(before, after);
        Assert.Equal(actual, after);
    }

    /// <summary>Check all block and slot constraints across a coordinated repair.</summary>
    [Fact]
    public void RecruitmentProtectsDisjointBlocksAndPrioritizesDonors()
    {
        int[] x = Fixture(46, 11, "FeasibleBest");
        Assert.True(RankGpu.LiveState.TryCreateMultiBlockRecruitProposal(x, 11, [], 1520,
            out var y, out var targets, out var retained, out bool unapplied, out ulong mask, out var ids));

        Assert.False(unapplied);
        Assert.Equal(new[] { 169, 157, 163 }, targets);
        Assert.Equal(new[] { 40, 46, 52, 58 }, retained);
        Assert.True(RankGpu.LiveState.BlocksAreExact(y, 11, retained));
        Assert.Equal(0x39424482502UL, mask);
        Assert.Equal(new[] { 1, 8, 10, 13, 19, 22, 26, 29, 34, 36, 39, 40, 41, 21, 11, 3, 28, 16, 6, 27, 12, 45, 0, 2 }, ids);
        foreach (int block in targets)
        {
            Assert.True(RankGpu.LiveState.ActiveProductsOnBlock(y, block) >= 7);
            Assert.True(RankGpu.LiveState.BlockHasFullLocalSpan(y, 11, block));
        }
    }

    private static int[] Fixture(int rank, int p, string record)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "nonlinear-controls.json");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var lanes = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes");
        return lanes.EnumerateArray().Single(lane => lane.GetProperty("Rank").GetInt32() == rank &&
            lane.GetProperty("P").GetInt32() == p).GetProperty(record).Deserialize<int[]>()!;
    }

    private static void CheckColumn(RankGpu.JointPrepared system, int col, int[] changed)
    {
        int[] residual = Residual(changed, system.P);
        int last = -1;
        for (int t = system.Offsets[col]; t < system.Offsets[col + 1]; t++)
        {
            int term = system.Terms[t], cell = term >> 8, value = (term >> 4) & 15;
            Assert.True(cell > last);
            Assert.Equal(1, value * (term & 15) % system.P);
            residual[cell] = (residual[cell] + value) % system.P;
            last = cell;
        }
        Assert.Equal(system.Rhs, Array.ConvertAll(residual, static v => (byte)v));
    }

    private static int[] Inverses(int p)
    {
        var inverse = new int[p];
        for (int a = 1; a < p; a++)
            for (int b = 1; b < p; b++)
                if (a * b % p == 1)
                    inverse[a] = b;
        return inverse;
    }

    private static int[] Schoolbook()
    {
        int[] x = new int[64 * Width];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                {
                    int offset = (16 * i + 4 * j + k) * Width;
                    x[offset + 4 * i + j] = x[offset + 16 + 4 * j + k] = x[offset + 32 + 4 * k + i] = 1;
                }
        return x;
    }

    private static int[] Residual(int[] x, int p)
    {
        int[] result = new int[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    result[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
        for (int t = 0; t < x.Length; t += Width)
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                {
                    int ab = x[t + a] * x[t + 16 + b];
                    if (ab == 0)
                        continue;
                    for (int c = 0; c < 16; c++)
                    {
                        int cell = a * 256 + b * 16 + c;
                        result[cell] = ((result[cell] - ab * x[t + 32 + c]) % p + p) % p;
                    }
                }
        return result;
    }
}
