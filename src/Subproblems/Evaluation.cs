using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Each synchronous frame materializes its covers before the next frame or merge.
        // At most ten masks per block can enter this scratch map.
        [ThreadStatic]
        private static Dictionary<ulong, byte>? coverScratch;

        private static Dictionary<ulong, byte> BeginCovers()
        {
            var map = coverScratch ??= [];
            map.Clear();
            return map;
        }

        private static void RequireOutside(Dictionary<ulong, byte> map, ulong mask, byte need)
        {
            ref byte current = ref CollectionsMarshal.GetValueRefOrAddDefault(map, mask, out _);
            if (need > current)
                current = need;
        }

        private static (ulong CoLoopMask, byte NeedOutside)[] SnapshotCovers(Dictionary<ulong, byte> map)
        {
            var covers = new (ulong, byte)[map.Count];
            int i = 0;
            foreach (var pair in map)
                covers[i++] = (pair.Key, pair.Value);
            return covers;
        }

        internal static SubproblemSummary Evaluate216SingleFrame(ReadOnlySpan<int> x, ReadOnlySpan<int> residual,
            bool fromOriginalFrame = false, int p = 0)
        {
            int n = x.Length / Width;
            ulong fullMask = n >= 64 ? ulong.MaxValue : (1UL << n) - 1;
            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            Span<ulong> support = stackalloc ulong[Width];
            x = ReducedCoordinates(x, p);
            FillSubmatrixActivity(x, legSubActive, support);

            Span<int> inv = stackalloc int[Math.Max(2, p)];
            if (p >= 2)
                for (int v = 1; v < p; v++)
                    inv[v] = Reciprocal(v, p);

            int minActive = n + 1;
            int deficientBlocks = 0;
            int totalDeficit = 0;
            int spanDeficientBlocks = 0;
            int spanTotalDeficit = 0;
            int pairedDeficientBlocks = 0;
            int localRankSumDeficientBlocks = 0;
            int exactBlocks = 0;
            int worstBlock = 0;
            int worstResHits = -1;
            ulong worstActive = 0, worstTwo = 0, worstOne = 0, worstZero = 0;

            int worstSpanBlock = -1;
            int worstSpanScore = int.MaxValue;
            ulong worstSpanActive = 0, worstSpanCoLoops = 0;
            int maxCoLoopNeed = 0;

            Span<ulong> defMasks = stackalloc ulong[216];
            Span<int> defIds = stackalloc int[216];
            Dictionary<ulong, byte>? coLoopNeeds = null;

            Span<int> blockMinSpan = stackalloc int[216];
            Span<int> blockMinPaired = stackalloc int[216];
            Span<int> blockMinRankSum = stackalloc int[216];
            Span<byte> blockInexact = stackalloc byte[216];
            blockInexact.Clear();
            Span<int> actProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> pairMat = stackalloc int[16 * 64];

            void AddCover(ulong coLoopMask, int need)
            {
                if (need <= 0)
                    return;
                if (need > maxCoLoopNeed)
                    maxCoLoopNeed = need;
                if (p < 2)
                    return;
                RequireOutside(coLoopNeeds ??= BeginCovers(), coLoopMask, (byte)need);
            }

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                if (count < 7)
                {
                    defMasks[deficientBlocks] = active;
                    defIds[deficientBlocks++] = b;
                    int actNeed = 7 - count;
                    totalDeficit += actNeed;
                    AddCover(active, actNeed);
                }

                int resHits = 0;
                if (!residual.IsEmpty)
                {
                    var bc = BlockCoords216[b];
                    for (int i0 = 0; i0 < 4; i0++)
                    {
                        int u0 = bc[0][i0] << 8;
                        for (int i1 = 0; i1 < 4; i1++)
                        {
                            int u01 = u0 | (bc[1][i1] << 4);
                            for (int i2 = 0; i2 < 4; i2++)
                                if (residual[u01 | bc[2][i2]] != 0)
                                    resHits++;
                        }
                    }
                    if (resHits == 0)
                        exactBlocks++;
                    else
                        blockInexact[b] = 1;
                }
                else if (count < 7)
                {
                    blockInexact[b] = 1;
                }

                if (p >= 2)
                {
                    int ac = 0;
                    for (ulong bits = active; bits != 0; bits &= bits - 1)
                        actProds[ac++] = BitOperations.TrailingZeroCount(bits);
                    var bc = BlockCoords216[b];
                    int minS = 4;
                    int minP = 7;
                    int minSig = 8;
                    ulong spanDefCoLoopUnion = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = bc[a];
                        ulong rank2ActiveMask = ac < 8 ? RestrictedRankTwoMask(x, p, a, ca, actProds[..ac]) : 0;
                        int sigma = ac + BitOperations.PopCount(rank2ActiveMask);
                        if (sigma < 8)
                        {
                            // Post-edit local rank sum <= sigma + |S \cap A_b^(1)| + 2|S \ A_b| <= sigma + 2|S \ A_b^(2)|,
                            // hence |S \ A_b^(2,a)| >= ceil((8 - sigma) / 2).
                            AddCover(rank2ActiveMask, (8 - sigma + 1) / 2);
                            if (sigma < minSig)
                                minSig = sigma;
                        }
                        int sRk = RestrictedLegRank(x, p, a, ca, active, actProds[..ac], support, inv, legMat, out ulong sCoLoops);
                        if (sRk < 4)
                        {
                            spanTotalDeficit += 4 - sRk;
                            AddCover(sCoLoops, 4 - sRk);
                            spanDefCoLoopUnion |= sCoLoops;
                        }
                        if (sRk < minS)
                            minS = sRk;

                        int pRk = RestrictedPairedRank(x, p, a, bc, active, actProds[..ac], support, inv, pairMat, out ulong pCoLoops);
                        if (pRk < 7)
                        {
                            AddCover(pCoLoops, 7 - pRk);
                            if (sRk == 4)
                                spanDefCoLoopUnion |= pCoLoops;
                            if (pRk < minP)
                                minP = pRk;
                        }
                    }
                    blockMinSpan[b] = minS;
                    blockMinPaired[b] = minP;
                    blockMinRankSum[b] = minSig;
                    if (minS < 4)
                    {
                        spanDeficientBlocks++;
                        if (residual.IsEmpty)
                            blockInexact[b] = 1;
                    }
                    if (minP < 7)
                    {
                        pairedDeficientBlocks++;
                        if (residual.IsEmpty)
                            blockInexact[b] = 1;
                    }
                    if (minSig < 8)
                    {
                        localRankSumDeficientBlocks++;
                        if (residual.IsEmpty)
                            blockInexact[b] = 1;
                    }
                    if (minS < 4 || minP < 7 || minSig < 8)
                    {
                        int sc = 512 * minS + 64 * minP + 8 * minSig + count - resHits;
                        if (sc < worstSpanScore)
                        {
                            worstSpanScore = sc;
                            worstSpanBlock = b;
                            worstSpanActive = active;
                            worstSpanCoLoops = spanDefCoLoopUnion;
                        }
                    }
                }
                else
                {
                    blockMinSpan[b] = 4;
                    blockMinPaired[b] = Math.Min(7, count);
                    blockMinRankSum[b] = Math.Min(8, 2 * count);
                }

                if (count < minActive || (count == minActive && resHits > worstResHits))
                {
                    minActive = count;
                    worstResHits = resHits;
                    worstBlock = b;
                    worstActive = active;
                    worstTwo = ((l0 & l1) | (l0 & l2) | (l1 & l2)) & ~active;
                    worstOne = (l0 ^ l1 ^ l2) & ~active;
                    worstZero = fullMask & ~(l0 | l1 | l2);
                }
            }

            int partitionFloor = 0;
            int structuralPartitionFloor = 0;
            for (int pi = 0; pi < 3; pi++)
                for (int pj = 0; pj < 3; pj++)
                    for (int pk = 0; pk < 3; pk++)
                    {
                        int sumLb = 0;
                        int sumStruct = 0;
                        foreach (int ii in DisjointPairSplits3[pi])
                            foreach (int jj in DisjointPairSplits3[pj])
                                foreach (int kk in DisjointPairSplits3[pk])
                                {
                                    int b = 36 * ii + 6 * jj + kk;
                                    int structLb = Math.Max(2 * (4 - blockMinSpan[b]),
                                        Math.Max(7 - blockMinPaired[b], 8 - blockMinRankSum[b]));
                                    sumStruct += structLb;
                                    sumLb += Math.Max(blockInexact[b], structLb);
                                }
                        if (sumLb > partitionFloor)
                            partitionFloor = sumLb;
                        if (sumStruct > structuralPartitionFloor)
                            structuralPartitionFloor = sumStruct;
                    }

            return new(
                minActive,
                deficientBlocks,
                totalDeficit,
                worstBlock,
                fromOriginalFrame,
                worstActive,
                worstTwo,
                worstOne,
                worstZero,
                defMasks[..deficientBlocks].ToArray(),
                defIds[..deficientBlocks].ToArray(),
                spanDeficientBlocks,
                spanTotalDeficit,
                pairedDeficientBlocks,
                exactBlocks,
                partitionFloor,
                worstSpanBlock,
                fromOriginalFrame,
                worstSpanActive,
                worstSpanCoLoops,
                maxCoLoopNeed,
                coLoopNeeds is null ? null : SnapshotCovers(coLoopNeeds),
                structuralPartitionFloor,
                partitionFloor,
                localRankSumDeficientBlocks);
        }

        internal static SubproblemSummary Evaluate216(ReadOnlySpan<int> x, int p, int[]? basisInv48 = null, ReadOnlySpan<int> residual = default)
        {
            var cur = Evaluate216SingleFrame(x, residual, fromOriginalFrame: false, p: p);
            if (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48))
                return cur;
            Span<int> origX = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
            RestoreOriginalFrame(x, basisInv48, p, origX);
            Span<int> origRes = residual.IsEmpty ? [] : stackalloc int[4096];
            if (!residual.IsEmpty)
                FieldResidual(origX, p, origRes);
            var orig = Evaluate216SingleFrame(origX, origRes, fromOriginalFrame: true, p: p);

            // Merge co-loop cover inequalities across both frames (product index t is invariant under basis change!).
            (ulong CoLoopMask, byte NeedOutside)[]? mergedCovers = cur.CoLoopCovers;
            if (mergedCovers is null)
            {
                mergedCovers = orig.CoLoopCovers;
            }
            else if (orig.CoLoopCovers is { Length: > 0 })
            {
                var map = BeginCovers();
                foreach (var (m, need) in mergedCovers)
                    map[m] = need;
                foreach (var (m, need) in orig.CoLoopCovers)
                    RequireOutside(map, m, need);
                mergedCovers = SnapshotCovers(map);
            }

            bool pickOrigSpan = orig.SpanDeficientBlocks > cur.SpanDeficientBlocks ||
                (orig.SpanDeficientBlocks == cur.SpanDeficientBlocks && (orig.PairedDeficientBlocks > cur.PairedDeficientBlocks ||
                    (orig.PairedDeficientBlocks == cur.PairedDeficientBlocks && orig.LocalRankSumDeficientBlocks > cur.LocalRankSumDeficientBlocks)));
            int mergedWorstSpanBlock = pickOrigSpan && orig.WorstSpanBlock >= 0 ? orig.WorstSpanBlock : cur.WorstSpanBlock;
            bool mergedWorstSpanOrig = pickOrigSpan && orig.WorstSpanBlock >= 0;
            ulong mergedWorstSpanActive = mergedWorstSpanOrig ? orig.WorstSpanActiveMask : cur.WorstSpanActiveMask;
            ulong mergedWorstSpanCoLoops = mergedWorstSpanOrig ? orig.WorstSpanCoLoopsMask : cur.WorstSpanCoLoopsMask;

            if (orig.DeficientBlocks == 0 && cur.DeficientBlocks == 0)
            {
                return cur with
                {
                    MinActive = Math.Min(cur.MinActive, orig.MinActive),
                    SpanDeficientBlocks = Math.Max(cur.SpanDeficientBlocks, orig.SpanDeficientBlocks),
                    SpanTotalDeficit = Math.Max(cur.SpanTotalDeficit, orig.SpanTotalDeficit),
                    PairedDeficientBlocks = Math.Max(cur.PairedDeficientBlocks, orig.PairedDeficientBlocks),
                    LocalRankSumDeficientBlocks = Math.Max(cur.LocalRankSumDeficientBlocks, orig.LocalRankSumDeficientBlocks),
                    ExactBlocks = cur.ExactBlocks,
                    PartitionErrorFloor = cur.PartitionErrorFloor,
                    StructuralPartitionFloor = cur.StructuralPartitionFloor,
                    OrigPartitionErrorFloor = orig.PartitionErrorFloor,
                    WorstSpanBlock = mergedWorstSpanBlock,
                    WorstSpanFromOriginalFrame = mergedWorstSpanOrig,
                    WorstSpanActiveMask = mergedWorstSpanActive,
                    WorstSpanCoLoopsMask = mergedWorstSpanCoLoops,
                    MaxCoLoopNeed = Math.Max(cur.MaxCoLoopNeed, orig.MaxCoLoopNeed),
                    CoLoopCovers = mergedCovers,
                };
            }

            var mergedMasks = new List<ulong>(cur.DeficientActiveMasks.Length + orig.DeficientActiveMasks.Length);
            var mergedIds = new List<int>(cur.DeficientBlockIds.Length + orig.DeficientBlockIds.Length);
            var seenMasks = new HashSet<ulong>();
            for (int i = 0; i < cur.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(cur.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(cur.DeficientActiveMasks[i]);
                    mergedIds.Add(cur.DeficientBlockIds[i]);
                }
            for (int i = 0; i < orig.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(orig.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(orig.DeficientActiveMasks[i]);
                    mergedIds.Add(-1 - orig.DeficientBlockIds[i]);
                }

            bool pickOrigWorst = orig.MinActive < cur.MinActive ||
                (orig.MinActive == cur.MinActive && orig.TotalDeficit > cur.TotalDeficit);
            var chosen = pickOrigWorst ? orig : cur;
            return chosen with
            {
                MinActive = Math.Min(cur.MinActive, orig.MinActive),
                DeficientBlocks = Math.Max(cur.DeficientBlocks, orig.DeficientBlocks),
                TotalDeficit = Math.Max(cur.TotalDeficit, orig.TotalDeficit),
                DeficientActiveMasks = [.. mergedMasks],
                DeficientBlockIds = [.. mergedIds],
                SpanDeficientBlocks = Math.Max(cur.SpanDeficientBlocks, orig.SpanDeficientBlocks),
                SpanTotalDeficit = Math.Max(cur.SpanTotalDeficit, orig.SpanTotalDeficit),
                PairedDeficientBlocks = Math.Max(cur.PairedDeficientBlocks, orig.PairedDeficientBlocks),
                LocalRankSumDeficientBlocks = Math.Max(cur.LocalRankSumDeficientBlocks, orig.LocalRankSumDeficientBlocks),
                ExactBlocks = cur.ExactBlocks,
                PartitionErrorFloor = cur.PartitionErrorFloor,
                StructuralPartitionFloor = cur.StructuralPartitionFloor,
                OrigPartitionErrorFloor = orig.PartitionErrorFloor,
                WorstSpanBlock = mergedWorstSpanBlock,
                WorstSpanFromOriginalFrame = mergedWorstSpanOrig,
                WorstSpanActiveMask = mergedWorstSpanActive,
                WorstSpanCoLoopsMask = mergedWorstSpanCoLoops,
                MaxCoLoopNeed = Math.Max(cur.MaxCoLoopNeed, orig.MaxCoLoopNeed),
                CoLoopCovers = mergedCovers,
            };
        }

        // Necessary condition for an exact single-step replacement on windowMask:
        // |windowMask \ A_b| >= 7 - |A_b|.
        internal static bool Violates216BlockCover(ReadOnlySpan<ulong> deficientActiveMasks, ulong windowMask)
        {
            for (int i = 0; i < deficientActiveMasks.Length; i++)
            {
                ulong a = deficientActiveMasks[i];
                int needOutside = 7 - BitOperations.PopCount(a);
                if (needOutside > 0 && BitOperations.PopCount(windowMask & ~a) < needOutside)
                    return true;
            }
            return false;
        }

        // Stronger co-loop matroid replacement cover across all 216 <2, 2, 2> subproblems:
        // enforces |S \ C_{b,a}(P)| >= 7 - rho_{b,a}(P) and |S \ L_{b,a}(P)| >= 4 - s_{b,a}(P)
        // in addition to |S \ A_b(P)| >= 7 - |A_b(P)|, remaining valid when |A_b(P)| >= 7.
        internal static bool Violates216CoLoopCover(ReadOnlySpan<(ulong CoLoopMask, byte NeedOutside)> covers, ulong windowMask)
        {
            for (int i = 0; i < covers.Length; i++)
            {
                var (coLoops, need) = covers[i];
                if (BitOperations.PopCount(windowMask & ~coLoops) < need)
                    return true;
            }
            return false;
        }
    }
}
