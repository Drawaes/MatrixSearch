using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Checks ridge projection with reused scratch space.</summary>
public sealed class LiveQrReplayTests
{
    /// <summary>Exercises real and complex data after returning a larger projection to the pool.</summary>
    [Theory]
    [InlineData(46, false)]
    [InlineData(47, true)]
    public void RidgeProjectionReplaysAfterDifferentWorkspaceContents(int rank, bool complex)
    {
        // The warm-up and the smaller solve rent from the same size class.
        // A change in row stride makes stale reflector data visible as extra equations.
        var random = new Random(357);
        var warmup = new double[48 * 48];
        for (int i = 0; i < warmup.Length; i++)
            warmup[i] = random.NextDouble() - 0.5;
        _ = LiveQR.Refine(warmup, null, 1, 1.0);

        var real = new double[48 * rank];
        double[]? imaginary = complex ? new double[real.Length] : null;
        for (int t = 0; t < rank; t++)
        {
            int i = t / 16, j = t / 4 % 4, k = t % 4;
            (imaginary ?? real)[48 * t + 4 * i + j] = 1;
            real[48 * t + 16 + 4 * j + k] = 1;
        }

        // Unit, orthogonal A*B columns decouple the ridge equations. Multiplication
        // by i on A requires the opposite phase on the recovered C coefficient.
        const double ridge = 0.125;
        double c = 1 / (1 + ridge);
        double expected = Math.Sqrt(64 - rank + rank * (1 - c) * (1 - c)) / 8;
        var fit = LiveQR.Refine(real, imaginary, 0, ridge);
        Assert.Equal(expected, fit.Relative, 12);
        Assert.Equal(fit.Relative, LiveQR.Replay(fit.Real, fit.Imaginary));
        for (int t = 0; t < rank; t++)
        {
            int left = t / 16, right = t % 4;
            int index = 48 * t + 32 + 4 * right + left;
            Assert.Equal(complex ? 0 : c, fit.Real[index], 12);
            Assert.Equal(complex ? -c : 0, fit.Imaginary[index], 12);
        }
    }
}
