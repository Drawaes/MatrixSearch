using System.Text.Json;
using Xunit;
using LiveState = RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Checks elimination and scratch-buffer isolation in paired column repair.</summary>
public sealed class RefillTests
{
    /// <summary>Close an overcomplete schoolbook formula by absorbing the last term and solving its residual.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(13)]
    public void DependentPairClosesExactly(int p)
    {
        var x = new int[65 * 48];
        for (int t = 0; t < 64; t++)
        {
            int i = t / 16, j = t / 4 % 4, k = t % 4;
            x[48 * t + 4 * i + j] = 1;
            x[48 * t + 16 + 4 * j + k] = 1;
            x[48 * t + 32 + 4 * k + i] = 1;
        }
        var target = (int[])x.Clone();
        x[64 * 48 + 1] = x[64 * 48 + 16] = x[64 * 48 + 32] = 1;
        var damaged = (int[])x.Clone();

        var result = LiveState.AbsorbAndRefill(x, p);

        Assert.Equal(0, result.Errors);
        Assert.Equal(1, result.Absorbed);
        Assert.Equal(target, result.X);
        Assert.Equal(damaged, x);
    }

    /// <summary>Recompute the full residual after each repair on different fields and shapes.</summary>
    [Fact]
    public void RepairsOfMissingLegsAreRepeatableInParallel()
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var data = JsonDocument.Parse(file);
        var cases = data.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Select(lane =>
            {
                int p = lane.GetProperty("P").GetInt32();
                var x = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
                // Collapse the first leg of each product to a single coordinate.
                for (int t = 0; t < x.Length; t += 48)
                {
                    Array.Clear(x, t, 16);
                    x[t + t / 48 % 16] = 1;
                }
                return (p, x, reference: LiveState.AbsorbAndRefill(x, p));
            }).ToArray();

        Parallel.For(0, 4 * cases.Length, i =>
        {
            var (p, x, reference) = cases[i % cases.Length];
            var actual = LiveState.AbsorbAndRefill(x, p);
            Assert.Equal(reference.X, actual.X);
            Assert.Equal(reference.Absorbed, actual.Absorbed);
            Assert.Equal(RankGpu.CountFieldErrors(actual.X, p), actual.Errors);
        });
    }
}
