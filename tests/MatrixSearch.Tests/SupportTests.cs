using Xunit;
using static RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Exercises sparse support and the limits of the packed owner masks.</summary>
public sealed class SupportTests
{
    /// <summary>Different representatives of zero must produce identical block activity.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(13)]
    public void LocalActivityCountsTermsModuloTheField(int p)
    {
        int[] x = new int[46 * 48];
        for (int i = 0; i < x.Length; i++)
            x[i] = i % 2 == 0 ? p : -p;
        var summary = Evaluate216(x, p);
        Assert.Equal(216, summary.DeficientBlocks);
        Assert.Equal(0, summary.MinActive);
        Assert.All(summary.DeficientActiveMasks, mask => Assert.Equal(0UL, mask));
        Evaluate216FastGate(x, p, null, out int activity, out int span);
        Assert.Equal(summary.DeficientBlocks, activity);
        Assert.Equal(summary.SpanDeficientBlocks, span);
    }

    /// <summary>A diagonal frame scales the first leg on the left and the third by its inverse on the right.</summary>
    [Theory]
    [InlineData(1, 5, 1)]
    [InlineData(2, 3, 4)]
    public void FrameRestorationReducesFactorsAndBasisBeforeMultiplication(int scale, int first, int third)
    {
        const int multipleOfSeven = int.MaxValue - 1;
        int[] x = new int[48];
        x[0] = int.MinValue; // 5 mod 7
        x[1] = multipleOfSeven;
        x[16] = -1;
        x[32] = int.MaxValue; // 1 mod 7
        int[] expected = new int[48];
        expected[0] = first;
        expected[16] = 6;
        expected[32] = third;

        int[] frame = IdentityFrame48();
        frame[0] = scale;
        Assert.Equal(expected, UnapplyBasisFrame(x, frame, 7));
        frame[0] -= multipleOfSeven;
        Assert.Equal(expected, UnapplyBasisFrame(x, frame, 7));
    }

    /// <summary>Doubling int.MinValue in the second frame must preserve its nonzero residue.</summary>
    [Fact]
    public void DualFrameActivitySurvivesLargeRepresentatives()
    {
        int[] frame = IdentityFrame48();
        frame[0] = 2;
        int[] x = new int[7 * 48];
        for (int t = 0; t < x.Length; t += 48)
        {
            x[t] = int.MinValue;
            x[t + 16] = x[t + 32] = 1;
        }

        // The seven products are active together on the 3³ blocks containing index zero on each axis.
        Assert.Equal(216 - 27, Evaluate216(x, 7, frame).DeficientBlocks);
        Evaluate216FastGate(x, 7, frame, out int activity, out _);
        Assert.Equal(216 - 27, activity);
    }

    /// <summary>The last product has a distinct bit even when all 64 owners are in use.</summary>
    [Fact]
    public void SupportAtTheLastOwnerIsDistinct()
    {
        int[] x = new int[64 * 48];
        x[0] = 7;
        x[63 * 48] = -1;
        x[16] = 1;
        int[] residual = new int[4096];
        residual[0] = 1;
        residual[256] = 7;
        residual[272] = -2;
        var cover = ComputeNonlinearSupportCover(x, 7, residual);
        Assert.Equal(2, cover.InvisibleErrors);
        Assert.Equal([272], cover.ColdCells);
        Assert.NotNull(cover.InvisibleCells);
        Assert.Equal([0], cover.InvisibleCells);
        Assert.Equal((UInt128)1, cover.SlotSupportMasks![3 * 63]);
        Assert.Equal((UInt128)0, cover.SlotSupportMasks[0]);
        Assert.Equal((UInt128)1, cover.SlotSupportMasks[1]);
        Assert.Equal(1, cover.TwoLegCoverSize);
    }

    /// <summary>A solution for the first 128 cells can miss a required product beyond the mask.</summary>
    [Fact]
    public void TruncatedSupportOnlyCertifiesALowerBound()
    {
        int[] x = new int[2 * 48];
        x[0] = x[49] = 1;
        int[] residual = new int[4096];
        residual.AsSpan(0, 128).Fill(1);
        var complete = ComputeNonlinearSupportCover(x, 7, residual);
        Assert.True(complete.IsExact);
        Assert.Equal(1, complete.UpperBound);
        residual[256] = 1;
        var truncated = ComputeNonlinearSupportCover(x, 7, residual);
        Assert.Equal(129, truncated.InvisibleErrors);
        Assert.False(truncated.IsExact);
        Assert.Equal(1, truncated.LowerBound);
        Assert.True(truncated.UpperBound >= 2);
    }
}
