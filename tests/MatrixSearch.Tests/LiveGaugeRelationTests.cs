using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Tests rational reconstruction and the per-candidate work limit.</summary>
public sealed class LiveGaugeRelationTests
{
    /// <summary>Fitting samples at most four values. Validation checks every coordinate.</summary>
    [Fact]
    public void DenominatorUsesTheFirstFourDistinctInteriorCoordinates()
    {
        const double tolerance = 1e-10;
        double[] ratios = [0, 1, -1, tolerance, 1 - tolerance, 1d / 17, -1d / 17, 1d / 17,
            1d / 19, 2d / 23, 3d / 17, 1d / 31];

        Assert.Equal(1, LiveGauge.Lattice(ratios[..5], tolerance));
        Assert.Equal(17, LiveGauge.Lattice(ratios[..8], tolerance));
        Assert.Equal(17 * 19, LiveGauge.Lattice(ratios[..9], tolerance));
        Assert.Equal(17 * 19 * 23, LiveGauge.Lattice(ratios, tolerance));

        // The last coordinate is outside the sample, but Height must still check it.
        int budget = 1;
        Assert.Equal(0, LiveGauge.Height(ratios, tolerance, ref budget));
        Assert.Equal(0, budget);
    }

    /// <summary>Reuse a successful denominator without spending a second budget entry.</summary>
    [Fact]
    public void FittedDenominatorConsumesOnlyOneAttempt()
    {
        double[] ratios = [1, .34493212852756405, .4145547773212692, .46835480934725426, .6487298000214645];
        int budget = 1;
        Assert.Equal(316, LiveGauge.Height(ratios, 1e-5, ref budget));
        Assert.Equal(0, budget);
        Assert.Equal(0, LiveGauge.Height(ratios, 1e-5, ref budget));
    }
}
