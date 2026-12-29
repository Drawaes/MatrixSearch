using System.Numerics;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Checks ridge projection with reused scratch space.</summary>
public sealed class LiveQrReplayTests
{
    /// <summary>Each packed coordinate must reproduce the reverse-order scalar contraction bit for bit.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(47)]
    [InlineData(48)]
    public void ReplayPreservesScalarReductionOrder(int rank)
    {
        var random = new Random(461 + rank);
        var real = new double[48 * rank];
        var imaginary = new double[real.Length];
        var x = new Complex[real.Length];
        for (int t = 0; t < x.Length; t++)
        {
            real[t] = random.NextDouble() - 0.5;
            imaginary[t] = random.NextDouble() - 0.5;
            x[t] = new(real[t], imaginary[t]);
        }

        double total = 0;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    Complex value = 0;
                    for (int t = x.Length - 48; t >= 0; t -= 48)
                        value += x[t + i] * (x[t + 16 + j] * x[t + 32 + k]);
                    if (i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4)
                        value -= Complex.One;
                    total += value.Real * value.Real + value.Imaginary * value.Imaginary;
                }
        Assert.Equal(Math.Sqrt(total) / 8, LiveQR.Replay(real, imaginary));
    }

    /// <summary>Different row strides may share a pool bucket between evaluations, even across sessions.</summary>
    [Fact]
    public void ConcurrentSessionsMatchSequentialRefinement()
    {
        var random = new Random(34);
        double[] real = new double[48 * 47];
        double[] imaginary = new double[real.Length];
        for (int i = 0; i < real.Length; i++)
        {
            real[i] = random.NextDouble() - 0.5;
            imaginary[i] = random.NextDouble() - 0.5;
        }

        var expected = LiveQR.Refine(real, imaginary, 3, 0.125);
        Parallel.For(0, 4, _ =>
        {
            var session = new LiveQR.Session(real, imaginary, 0.125);
            var first = session.Advance(1);
            Array.Clear(first.Real);
            LiveQR.Refine(real, null, 0, 0);
            var actual = session.Advance(2);
            Assert.Equal(expected.Real, actual.Real);
            Assert.Equal(expected.Imaginary, actual.Imaginary);
            Assert.Equal(expected.Relative, actual.Relative);
        });
    }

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
