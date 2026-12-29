using System.Numerics;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Check both the leading-coordinate shortcut and elimination on a shared pivot.</summary>
public sealed class CleanBlockTests
{
    /// <summary>Each pair of legs uniquely identifies a schoolbook product, even after a basis change.</summary>
    [Theory]
    [InlineData(2, false)]
    [InlineData(2, true)]
    [InlineData(7, false)]
    [InlineData(7, true)]
    [InlineData(13, true)]
    public void ScoresAllSubsetsOfEightIndependentPairs(int p, bool commonPivot)
    {
        const int block = 59;
        var coords = RankGpu.LiveState.BlockCoords216[block];
        int[] inverse = new int[p];
        for (int i = 1; i < p; i++)
            inverse[i] = RankGpu.Reciprocal(i, p);

        // The four leg vectors are e_i or the basis e_0, e_0 + e_1, e_0 + e_2,
        // e_0 + e_3. Only the last vector in the second basis has matrix rank two.
        for (int subset = 0; subset < 256; subset++)
        {
            int[] factors = new int[8 * 48];
            int count = BitOperations.PopCount((uint)subset);
            int expected = 7 * Math.Max(0, 7 - count); // Activity weight four plus three paired deficits.
            for (int axis = 0; axis < 3; axis++)
            {
                uint distinct = 0;
                int rankSum = count;
                for (int t = 0; t < 8; t++)
                {
                    int start = 48 * t + 16 * axis;
                    factors[start + coords[axis][0]] = p; // Inactive even with a noncanonical zero.
                    if ((subset & (1 << t)) == 0)
                        continue;

                    int i = t >> 2, j = (t >> 1) & 1, k = t & 1;
                    int index = axis switch { 0 => 2 * i + j, 1 => 2 * j + k, _ => 2 * k + i };
                    distinct |= 1u << index;
                    if (commonPivot)
                    {
                        factors[start + coords[axis][0]] = -1;
                        if (index == 3)
                            rankSum++;
                    }
                    factors[start + coords[axis][index]] = -1;
                }
                expected += 3 * (4 - BitOperations.PopCount(distinct)) + Math.Max(0, 8 - rankSum);
            }

            Assert.Equal(expected, RankGpu.LiveState.BlockNeed4Law(factors, p, block, inverse));
            Assert.Equal(expected == 0, RankGpu.LiveState.IsBlockClean4Law(factors, p, block, inverse));
        }
    }
}
