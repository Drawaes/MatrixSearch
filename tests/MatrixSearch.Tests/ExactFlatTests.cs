using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Exact re-decomposition of drop sets over F_p.</summary>
public sealed class ExactFlatTests
{
    /// <summary>
    /// Dropping products of the exact rank-48 formula leaves a tensor of rank at most the drop size,
    /// which the solver rebuilds exactly; a perturbed kept product makes the same drop set dead.
    /// </summary>
    [Theory]
    [InlineData(7, 2)]
    [InlineData(7, 5)]
    [InlineData(7, 9)]
    [InlineData(11, 6)]
    [InlineData(13, 8)]
    public void ExactDropSetsAreRebuiltAndPerturbedOnesAreDead(int p, int k)
    {
        int[] formula = LoadExactRank48Mod(p);
        Assert.Equal(0, CountFieldErrors(formula, p));
        var random = new Random(4242 + p + k);
        ulong set = 0;
        foreach (int t in Enumerable.Range(0, formula.Length / 48).OrderBy(_ => random.Next()).Take(k))
            set |= 1UL << t;

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Live, RankGpu.LiveState.DecideExactFlat(formula, set, p, out int[]? repair));
        Assert.NotNull(repair);
        Assert.InRange(repair!.Length / 48, 48 - k, 48);
        Assert.Equal(0, CountFieldErrors(repair, p));

        int perturbedProduct = Enumerable.Range(0, formula.Length / 48).First(t => (set >> t & 1) == 0);
        int[] perturbed = (int[])formula.Clone();
        perturbed[48 * perturbedProduct] = (perturbed[48 * perturbedProduct] + 1) % p;
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(perturbed, set, p, out _));
    }

    /// <summary>A perturbed kept product leaves more than one mode dimension, so one replacement cannot close the gap.</summary>
    [Fact]
    public void DroppingOneProductOfAPerturbedFormulaIsDead()
    {
        const int p = 7;
        int[] perturbed = LoadExactRank48Mod(p);
        perturbed[48] = (perturbed[48] + 1) % p;
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(perturbed, 1, p, out _));
    }

    private static int[] LoadExactRank48Mod(int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
        var terms = doc.RootElement.GetProperty("Terms");
        return Enumerable.Range(0, terms.GetArrayLength()).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)));
        }).ToArray();

        static int ParseRationalMod(string s, int modulus)
        {
            string[] parts = s.Split('/');
            int num = Mod(int.Parse(parts[0]), modulus);
            if (parts.Length == 1)
                return num;
            int den = Mod(int.Parse(parts[1]), modulus);
            return num * Reciprocal(den, modulus) % modulus;
        }
    }
}
