using Xunit;

namespace MatrixSearch.Tests;

/// <summary>CPU controls for the span projection and the five-slice exclusion test.</summary>
public sealed class ProjectionTests
{
    /// <summary>Each schoolbook product is the only contributor on its paired row.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(101)]
    public void ProjectionRepairsTheSelectedLegAndPreservesFreeProducts(int p)
    {
        int[] exact = new int[64 * 48];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                {
                    int offset = 48 * (16 * i + 4 * j + k);
                    exact[offset + 4 * i + j] = 1;
                    exact[offset + 16 + 4 * j + k] = 1;
                    exact[offset + 32 + 4 * k + i] = 1;
                }

        for (int axis = 0; axis < 3; axis++)
        {
            int[] shortForm = exact[..^48];
            Assert.Equal(1, RankSpanProjection.Axis(shortForm, p, axis));
            Assert.True(exact.AsSpan(0, shortForm.Length).SequenceEqual(shortForm));

            int[] damaged = exact.ToArray();
            damaged.AsSpan(63 * 48 + 16 * axis, 16).Clear();
            var expected = new Random(47 + axis);
            var actual = new Random(47 + axis);
            expected.Shuffle(new int[256]);
            Assert.Equal(0, RankSpanProjection.Axis(damaged, p, axis, actual));
            Assert.Equal(exact, damaged);
            Assert.Equal(expected.Next(), actual.Next());

            // Duplicating a product leaves its appended leg unconstrained.
            int[] duplicate = [.. exact, .. exact[..48]];
            Assert.Equal(0, RankSpanProjection.Axis(duplicate, p, axis, actual));
            Assert.True(exact.AsSpan(0, 48).SequenceEqual(duplicate.AsSpan(64 * 48)));
            Assert.Equal(0, RankSpanProjection.Wrong(duplicate, p));
        }
    }

    /// <summary>The nine independent diagonal terms meet the rank-nine budget exactly.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void ExteriorRankExcludesEightTermsButAcceptsNine(int p)
    {
        int[] diagonal = new int[4096];
        for (int i = 0; i < 9; i++)
            diagonal[273 * i] = p - 1;
        Assert.True(RankLineCover.KoszulFive(diagonal, p, 8, 48));
        Assert.False(RankLineCover.KoszulFive(diagonal, p, 9));
        Assert.False(RankLineCover.KoszulFive(new int[4096], p, 1));
    }
}
