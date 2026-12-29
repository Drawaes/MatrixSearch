using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // 216 coordinate-pair restrictions (I, J, K) in C(4, 2)^3 mapping T_4 to <2, 2, 2>.
        // Over every field F:
        // (1) Winograd (1971): |A_b(P)| >= 7 active products on each of the 216 blocks;
        // (2) Local 4D conciseness: dim span{u_{b,r}^{(a)} : r in A_b(P)} = 4 on all 3 legs,
        //     with ||Pi_b(T_4 - P)||_0 >= 2 * (4 - min_a s_{b,a}(P)) and 27 disjoint 8-block partition floors;
        // (3) Local 16D paired-column Winograd rank: rk{u_{b,r}^{(b)} x u_{b,r}^{(c)} : r in A_b(P)} >= 7,
        //     yielding monotone co-loop matroid replacement covers |S \ C_{b,a}(P)| >= 7 - rho_{b,a}(P)
        //     and |S \ L_{b,a}(P)| >= 4 - s_{b,a}(P).
        internal static readonly int[][] IndexPairs2x2 =
        [
            [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
        ];

        // The 3 partitions of {0, 1, 2, 3} into two complementary 2-element index pairs:
        // ({0,1}, {2,3}) -> (0, 5), ({0,2}, {1,3}) -> (1, 4), ({0,3}, {1,2}) -> (2, 3).
        private static readonly int[][] DisjointPairSplits3 =
        [
            [0, 5], [1, 4], [2, 3]
        ];

        internal static readonly ushort[] SubmatrixMasks36 = BuildSubmatrixMasks36();
        internal static readonly (int M0, int M1, int M2)[] BlockMaskTriples216 = BuildBlockTriples216();
        internal static readonly int[][][] BlockCoords216 = BuildBlockCoords216();

        private static ushort[] BuildSubmatrixMasks36()
        {
            var masks = new ushort[36];
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                {
                    ushort m = 0;
                    foreach (int i in IndexPairs2x2[r])
                        foreach (int j in IndexPairs2x2[c])
                            m |= (ushort)(1 << (4 * i + j));
                    masks[6 * r + c] = m;
                }
            return masks;
        }

        // Transpose the term supports once. Each 2x2 restriction is the union of
        // its four coordinate masks, shared across all six choices of the third index.
        private static void FillSubmatrixActivity(ReadOnlySpan<int> x, Span<ulong> activity, int p) =>
            FillSubmatrixActivity(ReducedCoordinates(x, p), activity, stackalloc ulong[Width]);

        private static void FillCoordinateSupport(ReadOnlySpan<int> x, Span<ulong> support)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThan(x.Length / Width, 64);
            support.Clear();
            for (int t = 0; t < x.Length / Width; t++)
            {
                ulong bit = 1UL << t;
                for (int c = 0; c < Width; c++)
                {
                    int value = x[Width * t + c];
                    if (value != 0)
                        support[c] |= bit;
                }
            }
        }

        private static void FillSubmatrixActivity(ReadOnlySpan<int> x, Span<ulong> activity, Span<ulong> support)
        {
            FillCoordinateSupport(x, support);
            for (int m = 0; m < SubmatrixMasks36.Length; m++)
            {
                ulong u = 0, v = 0, w = 0;
                for (int bits = SubmatrixMasks36[m]; bits != 0; bits &= bits - 1)
                {
                    int c = BitOperations.TrailingZeroCount(bits);
                    u |= support[c];
                    v |= support[16 + c];
                    w |= support[32 + c];
                }
                activity[m] = u;
                activity[36 + m] = v;
                activity[72 + m] = w;
            }
        }

        private static ReadOnlySpan<int> ReducedCoordinates(ReadOnlySpan<int> x, int p, Span<int> scratch = default)
        {
            if (p < 2 || !x.ContainsAnyExceptInRange(0, p - 1))
                return x;
            // Build all activity masks from residues. Nonzero multiples of p are absent.
            Span<int> reduced = scratch.Length >= x.Length ? scratch[..x.Length] : GC.AllocateUninitializedArray<int>(x.Length);
            for (int i = 0; i < reduced.Length; i++)
                reduced[i] = Mod(x[i], p);
            return reduced;
        }

        private static (int M0, int M1, int M2)[] BuildBlockTriples216()
        {
            var triples = new (int, int, int)[216];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                        triples[idx++] = (6 * i + j, 6 * j + k, 6 * k + i);
            return triples;
        }

        private static int[][][] BuildBlockCoords216()
        {
            var blocks = new int[216][][];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                    {
                        blocks[idx++] =
                        [
                            RectCoords(IndexPairs2x2[i], IndexPairs2x2[j]),
                            RectCoords(IndexPairs2x2[j], IndexPairs2x2[k]),
                            RectCoords(IndexPairs2x2[k], IndexPairs2x2[i]),
                        ];
                    }
            return blocks;

            static int[] RectCoords(int[] rows, int[] cols)
            {
                int[] res = new int[4];
                int pos = 0;
                foreach (int r in rows)
                    foreach (int c in cols)
                        res[pos++] = 4 * r + c;
                return res;
            }
        }

        internal readonly record struct SubproblemSummary(
            int MinActive,
            int DeficientBlocks,
            int TotalDeficit,
            int WorstBlock,
            bool WorstFromOriginalFrame,
            ulong WorstActiveMask,
            ulong WorstTwoLegDonors,
            ulong WorstOneLegDonors,
            ulong WorstZeroLegDonors,
            ulong[] DeficientActiveMasks,
            int[] DeficientBlockIds,
            int SpanDeficientBlocks = 0,
            int SpanTotalDeficit = 0,
            int PairedDeficientBlocks = 0,
            int ExactBlocks = 0,
            int PartitionErrorFloor = 0,
            int WorstSpanBlock = -1,
            bool WorstSpanFromOriginalFrame = false,
            ulong WorstSpanActiveMask = 0,
            ulong WorstSpanCoLoopsMask = 0,
            int MaxCoLoopNeed = 0,
            (ulong CoLoopMask, byte NeedOutside)[]? CoLoopCovers = null,
            int StructuralPartitionFloor = 0,
            int OrigPartitionErrorFloor = 0,
            int LocalRankSumDeficientBlocks = 0);

        // Count how many of the 216 <2, 2, 2> blocks compute T_2 with zero error in the given residual.
        internal static int CountExactBlocksFromResidual(ReadOnlySpan<int> residual)
        {
            if (residual.Length < 4096)
                return 0;
            int exact = 0;
            for (int b = 0; b < 216; b++)
            {
                var bc = BlockCoords216[b];
                bool ok = true;
                for (int i0 = 0; i0 < 4 && ok; i0++)
                {
                    int u0 = bc[0][i0] << 8;
                    for (int i1 = 0; i1 < 4 && ok; i1++)
                    {
                        int u01 = u0 | (bc[1][i1] << 4);
                        for (int i2 = 0; i2 < 4; i2++)
                            if (residual[u01 | bc[2][i2]] != 0)
                            {
                                ok = false;
                                break;
                            }
                    }
                }
                if (ok)
                    exact++;
            }
            return exact;
        }

        internal static bool BlocksAreExact(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> blockIds, ReadOnlySpan<int> precomputedResidual = default)
        {
            if (blockIds.IsEmpty)
                return true;
            int n = x.Length / Width;
            Span<int> act = stackalloc int[64];
            for (int bi = 0; bi < blockIds.Length; bi++)
            {
                int b = blockIds[bi];
                if ((uint)b >= 216)
                    continue;
                var bc = BlockCoords216[b];
                if (!precomputedResidual.IsEmpty)
                {
                    for (int i0 = 0; i0 < 4; i0++)
                    {
                        int u0 = bc[0][i0] << 8;
                        for (int i1 = 0; i1 < 4; i1++)
                        {
                            int u01 = u0 | (bc[1][i1] << 4);
                            for (int i2 = 0; i2 < 4; i2++)
                                if (precomputedResidual[u01 | bc[2][i2]] != 0)
                                    return false;
                        }
                    }
                    continue;
                }

                int ac = 0;
                for (int t = 0; t < n; t++)
                {
                    bool ok = true;
                    for (int a = 0; a < 3; a++)
                    {
                        int off = Width * t + 16 * a;
                        var ca = bc[a];
                        if (x[off + ca[0]] == 0 && x[off + ca[1]] == 0 && x[off + ca[2]] == 0 && x[off + ca[3]] == 0)
                        {
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        act[ac++] = t;
                }
                if (ac < 7)
                    return false;
                for (int i0 = 0; i0 < 4; i0++)
                {
                    int c0 = bc[0][i0];
                    for (int i1 = 0; i1 < 4; i1++)
                    {
                        int c1 = bc[1][i1];
                        for (int i2 = 0; i2 < 4; i2++)
                        {
                            int c2 = bc[2][i2];
                            int want = (c0 & 3) == (c1 >> 2) && (c1 & 3) == (c2 >> 2) && (c2 & 3) == (c0 >> 2) ? 1 : 0;
                            int got = 0;
                            for (int idx = 0; idx < ac; idx++)
                            {
                                int t = act[idx];
                                int v0 = x[Width * t + c0];
                                if (v0 == 0)
                                    continue;
                                int v1 = x[Width * t + 16 + c1];
                                if (v1 == 0)
                                    continue;
                                int v2 = x[Width * t + 32 + c2];
                                if (v2 == 0)
                                    continue;
                                got += v0 * v1 % p * v2;
                            }
                            if (Mod(want - got, p) != 0)
                                return false;
                        }
                    }
                }
            }
            return true;
        }
    }
}
