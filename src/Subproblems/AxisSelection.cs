using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Editable-leg-aware initial axis selector for GPU PrepareJoint passes:
        // directs Pass-0 editable legs onto the missing third leg of 2-leg donors on activity-deficient blocks,
        // onto rank-deficient legs of 4D-span-deficient blocks, and onto the two paired legs (never the frozen-pair mode)
        // of redundant active products on 16D-paired-rank-deficient blocks.
        internal static int[] SelectBlockAwareJointAxes(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> winIds,
            int[]?[][]? blocks, Random rng)
        {
            int w = winIds.Length;
            int[] axes = new int[w];
            int n = x.Length / Width;
            if (w == 0 || n == 0 || p < 2)
            {
                for (int k = 0; k < w; k++)
                    axes[k] = rng.Next(3);
                return axes;
            }

            Span<int> slotOf = stackalloc int[64];
            slotOf.Slice(0, n).Fill(-1);
            for (int k = 0; k < w; k++)
                if ((uint)winIds[k] < (uint)n)
                    slotOf[winIds[k]] = k;

            Span<int> scores = stackalloc int[3 * w];
            scores.Clear();
            for (int k = 0; k < w; k++)
                for (int a = 0; a < 3; a++)
                    scores[3 * k + a] = rng.Next(5);

            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            Span<ulong> support = stackalloc ulong[Width];
            x = ReducedCoordinates(x, p);
            FillSubmatrixActivity(x, legSubActive, support);

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> actProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> pairMat = stackalloc int[16 * 64];

            static bool HasUnlockedBlockCoord(int[]?[]? slotBlock, int axis, int[] ca)
            {
                if (slotBlock == null)
                    return true;
                foreach (int c in ca)
                {
                    int col = 16 * axis + c;
                    if (col >= slotBlock.Length || slotBlock[col] == null || slotBlock[col]!.Length > 0)
                        return true;
                }
                return false;
            }

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                var bc = BlockCoords216[b];

                if (count < 7)
                {
                    int def = 7 - count;
                    // Reward opening the missing leg on 2-leg donors inside winIds.
                    ulong miss0 = (l1 & l2) & ~l0;
                    ulong miss1 = (l0 & l2) & ~l1;
                    ulong miss2 = (l0 & l1) & ~l2;
                    for (ulong bits = miss0; bits != 0; bits &= bits - 1)
                    {
                        int k = slotOf[BitOperations.TrailingZeroCount(bits)];
                        if (k >= 0 && HasUnlockedBlockCoord(blocks?[k], 0, bc[0]))
                            scores[3 * k] += 24 * def;
                    }
                    for (ulong bits = miss1; bits != 0; bits &= bits - 1)
                    {
                        int k = slotOf[BitOperations.TrailingZeroCount(bits)];
                        if (k >= 0 && HasUnlockedBlockCoord(blocks?[k], 1, bc[1]))
                            scores[3 * k + 1] += 24 * def;
                    }
                    for (ulong bits = miss2; bits != 0; bits &= bits - 1)
                    {
                        int k = slotOf[BitOperations.TrailingZeroCount(bits)];
                        if (k >= 0 && HasUnlockedBlockCoord(blocks?[k], 2, bc[2]))
                            scores[3 * k + 2] += 24 * def;
                    }
                }

                if (count == 0)
                    continue;
                int ac = 0;
                for (ulong bits = active; bits != 0; bits &= bits - 1)
                    actProds[ac++] = BitOperations.TrailingZeroCount(bits);

                for (int a = 0; a < 3; a++)
                {
                    var ca = bc[a];
                    ulong rank2ActiveMask = ac < 8 ? RestrictedRankTwoMask(x, p, a, ca, actProds[..ac]) : 0;
                    int sigma = ac + BitOperations.PopCount(rank2ActiveMask);
                    if (sigma < 8)
                    {
                        int sigBonus = 6 * (8 - sigma);
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int t = actProds[idx];
                            int k = slotOf[t];
                            if (k < 0 || !HasUnlockedBlockCoord(blocks?[k], a, ca))
                                continue;
                            if ((rank2ActiveMask & (1UL << t)) == 0)
                                scores[3 * k + a] += sigBonus;
                        }
                    }
                    int sRk = RestrictedLegRank(x, p, a, ca, active, actProds[..ac], support, inv, legMat, out ulong sCoLoops);
                    if (sRk < 4)
                    {
                        int bonus = 10 * (4 - sRk);
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int t = actProds[idx];
                            int k = slotOf[t];
                            if (k < 0 || !HasUnlockedBlockCoord(blocks?[k], a, ca))
                                continue;
                            bool isCoLoop = ((sCoLoops >> t) & 1UL) != 0;
                            scores[3 * k + a] += isCoLoop ? bonus / 2 : bonus;
                        }
                    }

                    int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                    var cb = bc[bAx];
                    var cc = bc[cAx];
                    int pRk = RestrictedPairedRank(x, p, a, bc, active, actProds[..ac], support, inv, pairMat, out ulong pCoLoops);
                    if (pRk < 7)
                    {
                        int bonus = 8 * (7 - pRk);
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int t = actProds[idx];
                            int k = slotOf[t];
                            if (k < 0)
                                continue;
                            bool isCoLoop = ((pCoLoops >> t) & 1UL) != 0;
                            int wBonus = isCoLoop ? bonus / 2 : bonus;
                            if (HasUnlockedBlockCoord(blocks?[k], bAx, cb))
                                scores[3 * k + bAx] += wBonus;
                            if (HasUnlockedBlockCoord(blocks?[k], cAx, cc))
                                scores[3 * k + cAx] += wBonus;
                        }
                    }
                }
            }

            for (int k = 0; k < w; k++)
            {
                int s0 = scores[3 * k], s1 = scores[3 * k + 1], s2 = scores[3 * k + 2];
                axes[k] = s0 >= s1 && s0 >= s2 ? 0 : (s1 >= s2 ? 1 : 2);
            }
            return axes;
        }
    }
}
