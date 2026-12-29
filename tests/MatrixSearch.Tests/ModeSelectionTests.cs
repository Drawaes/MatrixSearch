using Xunit;
using Live = RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Replays sorted per-fibre CUDA choices on the CPU.</summary>
public sealed class ModeSelectionTests
{
    /// <summary>Only the first fibre can take e3. Tied alternatives must follow the original column.</summary>
    [Theory]
    [InlineData(0, 7)]
    [InlineData(1, 11)]
    [InlineData(2, 13)]
    public void DependentFibresRespectStableOrderAndFallback(int axis, int p)
    {
        const int rank = 16, keep = 3;
        int[] x = Identity();
        var prep = Live.PrepareModeSystem(x, p, axis, 17, keep);
        byte[] deltas = new byte[16 * keep * rank];
        int[] scores = new int[16 * keep];
        for (int i = 0; i < 16; i++)
        {
            // In increasing score order offer zero, e3, then 2 ei tied with ei.
            int first = i * keep;
            deltas[first * rank + i] = (byte)(p - 1);
            if (i != 3)
            {
                deltas[(first + 1) * rank + i] = (byte)(p - 1);
                deltas[(first + 1) * rank + 3] = 1;
            }
            deltas[(first + 2) * rank + i] = 1;
            scores[first] = 1;
            scores[first + 1] = 2;
            scores[first + 2] = prep.OrigFibreScore[i];
        }

        var result = Live.PostProcessModeSystemTop(prep, deltas, scores, Enumerable.Repeat(keep, 16).ToArray(), absorb: false);

        // Fibre 0 takes e3. Fibre 3 needs the first independent perturbation e3 + e0.
        int[] expected = Identity();
        expected[axis * 16] = 0;
        expected[3 * 48 + axis * 16] = 1;
        expected[axis * 16 + 3] = 1;
        Assert.Equal(expected, result.X);
        Assert.Equal(Identity(), x);
        Assert.Equal(RankGpu.CountFieldErrors(expected, p), result.Errors);
    }

    /// <summary>An empty fibre needs an independent column even when the GPU returns no options.</summary>
    [Fact]
    public void EmptyFibreIsRepairedWithoutEditingParent()
    {
        int[] x = Identity();
        x[0] = 0;
        var prep = Live.PrepareModeSystem(x, 7, 0, 17, 1);

        var result = Live.PostProcessModeSystemTop(prep, new byte[256], prep.OrigFibreScore, new int[16], absorb: false);

        Assert.Equal(Identity(), result.X);
        Assert.Equal(0, x[0]);
    }

    /// <summary>Only a prechecked unchanged result may reference its input directly.</summary>
    [Fact]
    public void UnchangedPrecheckedResultReusesInputOnlyDuringAbsorption()
    {
        int[] x = new int[64 * 48];
        for (int t = 0; t < 64; t++)
        {
            x[48 * t + t / 4] = 1;
            x[48 * t + 16 + t % 16] = 1;
            x[48 * t + 32 + 4 * (t % 4) + t / 16] = 1;
        }
        x[0] = 2;
        var prep = Live.PrepareModeSystem(x, 7, 2, 17, 1, inputKnownFeasible: true);
        int[] counts = Enumerable.Repeat(1, 16).ToArray();
        byte[] zero = new byte[64 * 16];
        var same = Live.PostProcessModeSystemTop(prep, zero, prep.OrigFibreScore, counts, absorb: true);
        var copy = Live.PostProcessModeSystemTop(prep, zero, prep.OrigFibreScore, counts, absorb: false);

        Assert.Same(x, same.X);
        Assert.Equal(1, same.Errors);
        Assert.NotSame(x, copy.X);
        Assert.Equal(x, copy.X);
    }

    private static int[] Identity()
    {
        int[] x = new int[16 * 48];
        for (int i = 0; i < 16; i++)
            for (int axis = 0; axis < 3; axis++)
                x[48 * i + 16 * axis + i] = 1;
        return x;
    }
}
