using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Checks the immutable product multisets used to constrain repair windows.</summary>
public sealed class PartialAncestorTests
{
    /// <summary>Permuting products and redistributing their scales preserves the matches in both frames.</summary>
    [Theory]
    [InlineData(0, 7, 11)]
    [InlineData(1, 7, 11)]
    [InlineData(2, 7, 10)]
    [InlineData(3, 11, 10)]
    public void MatchesEachOccurrenceOnce(int index, int p, int drops)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
        var terms = document.RootElement[index].GetProperty("terms").Deserialize<int[][][]>()!;
        int[] factors = terms.Reverse().SelectMany(t => t.SelectMany(leg => leg)).ToArray();
        const ulong all = (1UL << 47) - 1;
        for (int i = 0; i < factors.Length; i++)
        {
            int scale = (i % 48 / 16) switch
            {
                0 => 2,
                1 => 3,
                _ => RankGpu.Reciprocal(6, p)
            };
            factors[i] = factors[i] * scale - p;
        }
        Assert.Equal((all, drops), RankGpu.LiveState.DetectPartialAncestorConstraint(factors, p));

        // Duplicate a product, remove one leg and change the scale of a third product.
        factors.AsSpan(0, 48).CopyTo(factors.AsSpan(3 * 48));
        factors.AsSpan(17 * 48 + 16, 16).Fill(-p);
        for (int i = 46 * 48 + 32; i < factors.Length; i++)
            factors[i] *= 2;
        ulong mask = all ^ (1UL << 3) ^ (1UL << 17) ^ (1UL << 46);
        Assert.Equal((mask, drops - 3), RankGpu.LiveState.DetectPartialAncestorConstraint(factors, p));

        int[] frame = RankGpu.LiveState.IdentityFrame48();
        frame[1] = 2;
        int[] changed = RankGpu.LiveState.ApplyBasisFrame(factors, frame, p);
        Assert.Equal((mask, drops - 3), RankGpu.LiveState.DetectPartialAncestorConstraint(changed, p, frame));
    }
}
