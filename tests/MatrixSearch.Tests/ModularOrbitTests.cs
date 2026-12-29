using Xunit;
using ModularOrbit = RankGpu.LiveModularOrbit;

namespace MatrixSearch.Tests;

/// <summary>Checks deterministic orbit searches and factored loop contractions.</summary>
public sealed class ModularOrbitTests
{
    /// <summary>Replays twelve untimed sweeps against fixed-seed reference runs.</summary>
    [Theory]
    [InlineData("Cycle", 7, 45, 19, 98, 8820, 0, 1313333247)]
    [InlineData("Split", 101, 46, 19, 118, 10212, 1, 1311064325)]
    [InlineData("SkewS3", 13, 42, 22, 40, 3108, 0, 1678494960)]
    public void SearchPreservesArchiveAndRandomSequence(string name, int p, int rank,
        int errors, int moves, int tested, int batchWins, int next)
    {
        var rng = new Random(913);
        var field = new ModularOrbit.Field(name, p);
        int count = rank / field.Types[0].Size;
        var saved = Enumerable.Range(0, count).Select(_ => field.Draw(0, rng)).ToArray();
        var factors = saved.SelectMany(b => b.Factors).ToArray();
        var search = new ModularOrbit.Search(field, [.. saved], rng, new());

        search.Start();
        search.Run(null);

        Assert.Equal(errors, search.Errors);
        Assert.Equal(moves, search.Moves);
        Assert.Equal(tested, search.Tested);
        Assert.Equal(batchWins, search.BatchWins);
        Assert.Equal(next, rng.Next());
        Assert.Equal(factors, saved.SelectMany(b => b.Factors));
        Assert.Equal(48 * rank, search.Verify(rank).Length);
    }

    /// <summary>Contracts R_i, V_j, W_i and L_j directly after solving all six layers.</summary>
    [Theory]
    [InlineData("H4", 7, 46, 0)]
    [InlineData("H8", 11, 44, 5)]
    [InlineData("H16", 13, 40, 8)]
    public void LoopMatrixMatchesExpandedProducts(string name, int p, int rank, int restart)
    {
        var rng = new Random(211 * p + rank);
        var ids = ModularOrbit.Layout(name, rank, rng, restart == 0, restart);
        var plan = new ModularOrbit.LoopPlan(name, p, ids);
        int[] z = plan.Draw(rng, out _, restart == 0);
        int[] start = z.ToArray();
        int[] initialMatrix = plan.Matrix(z);
        int errors = plan.Errors(z);
        for (int layer = 0; layer < 6; layer++)
        {
            var result = plan.Solve(z, layer, rng);
            Assert.InRange(result.Errors, 0, errors);
            (z, errors) = result;
        }
        Assert.Equal(initialMatrix, plan.Matrix(start));
        int[] x = plan.Expand(z);
        Assert.Equal(48 * rank, x.Length);
        int[] terms = new int[64];
        int column = 0;
        for (int t = 0; t < rank; t++)
        {
            int size = plan.BlockSize(column);
            terms.AsSpan(column, size).Fill(48 * t);
            column += size;
        }
        Assert.Equal(64, column);
        var left = Enumerable.Range(0, 64).Select(j => plan.ColumnVector(z, 0, j)).ToArray();
        var right = Enumerable.Range(0, 64).Select(i => plan.ColumnVector(z, 1, i)).ToArray();
        var expected = new int[4096];
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 64; j++)
            {
                int value = 0;
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        for (int c = 0; c < 4; c++)
                            value += right[i][a] * x[terms[j] + 16 + 4 * a + b] *
                                x[terms[i] + 32 + 4 * b + c] * left[j][c];
                expected[64 * i + j] = value % p;
            }
        Assert.Equal(expected, plan.Matrix(z));
        Assert.Equal(errors, expected.Where((v, h) => v != (h % 65 == 0 ? 1 : 0)).Count());
    }
}
