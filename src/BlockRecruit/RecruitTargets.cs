using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static bool SelectRecruitTargets(int[] x, int p, int[] residual, int primaryBlock, bool spansPass,
            Random rng, Span<int> exactTouch, out int[] targets, out int[] kept)
        {
            var (pm0, pm1, pm2) = BlockMaskTriples216[primaryBlock];
            var exactList = new List<int>(64);
            var defectiveNeighbors = new List<(int BlockId, int SharedSubmatrices, int SharedCoords, int DeficitScore)>(64);
            Span<int> inverse = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inverse[v] = Reciprocal(v, p);
            Span<int> products = stackalloc int[64];

            for (int b = 0; b < 216; b++)
            {
                int count = CollectActiveProducts(x, b, products, out _);
                if (BlocksAreExact(x, p, [b], residual))
                {
                    exactList.Add(b);
                    foreach (int t in products[..count])
                        exactTouch[t]++;
                    continue;
                }
                if (b == primaryBlock)
                    continue;
                int deficit = RecruitDeficit(x, p, b, products[..count], inverse);
                if (deficit == 0)
                    continue;

                var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                int sharedSub = (bm0 == pm0 ? 1 : 0) + (bm1 == pm1 ? 1 : 0) + (bm2 == pm2 ? 1 : 0);
                int sharedCoord = BitOperations.PopCount((uint)(SubmatrixMasks36[bm0] & SubmatrixMasks36[pm0])) +
                    BitOperations.PopCount((uint)(SubmatrixMasks36[bm1] & SubmatrixMasks36[pm1])) +
                    BitOperations.PopCount((uint)(SubmatrixMasks36[bm2] & SubmatrixMasks36[pm2]));
                defectiveNeighbors.Add((b, sharedSub, sharedCoord, deficit));
            }

            // An isolated paired-rank or rank-sum defect can still be repaired
            // together with a non-exact neighbor sharing a submatrix.
            if (defectiveNeighbors.Count == 0 && spansPass)
            {
                for (int b = 0; b < 216; b++)
                {
                    if (b == primaryBlock || exactList.Contains(b))
                        continue;
                    var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                    int sharedSub = (bm0 == pm0 ? 1 : 0) + (bm1 == pm1 ? 1 : 0) + (bm2 == pm2 ? 1 : 0);
                    if (sharedSub > 0)
                    {
                        defectiveNeighbors.Add((b, sharedSub, 4 * sharedSub, 1));
                        break;
                    }
                }
            }

            if (defectiveNeighbors.Count == 0)
            {
                targets = kept = [];
                return false;
            }

            // Randomize the last score in original block order so tied neighbors
            // retain their previous deterministic draw order.
            var orderedNeighbors = defectiveNeighbors
                .OrderByDescending(x => x.SharedSubmatrices)
                .ThenByDescending(x => x.SharedCoords)
                .ThenByDescending(x => x.DeficitScore + rng.Next(5))
                .ToList();
            var chosenTargets = new List<int>(3) { primaryBlock, orderedNeighbors[0].BlockId };
            if (orderedNeighbors.Count > 1)
                chosenTargets.Add(orderedNeighbors[1].BlockId);
            var keptExact = new List<int>(4);
            CollectDisjointExact(chosenTargets, exactList, keptExact);

            // If the three-block union covers every exact block, drop the third
            // target, then try each pair in order before giving up protection.
            if (exactList.Count > 0 && keptExact.Count == 0)
            {
                if (chosenTargets.Count == 3)
                {
                    chosenTargets.RemoveAt(2);
                    CollectDisjointExact(chosenTargets, exactList, keptExact);
                }
                for (int i = 1; i < orderedNeighbors.Count && keptExact.Count == 0; i++)
                {
                    chosenTargets[1] = orderedNeighbors[i].BlockId;
                    CollectDisjointExact(chosenTargets, exactList, keptExact);
                }
                if (keptExact.Count == 0)
                    chosenTargets[1] = orderedNeighbors[0].BlockId;
            }
            targets = [.. chosenTargets];
            kept = [.. keptExact];
            return true;
        }

        private static void CollectDisjointExact(List<int> targets, List<int> exactList, List<int> keptExact)
        {
            keptExact.Clear();
            ushort m0 = 0, m1 = 0, m2 = 0;
            foreach (int tb in targets)
            {
                var (tm0, tm1, tm2) = BlockMaskTriples216[tb];
                m0 |= SubmatrixMasks36[tm0];
                m1 |= SubmatrixMasks36[tm1];
                m2 |= SubmatrixMasks36[tm2];
            }
            foreach (int eb in exactList)
            {
                var (em0, em1, em2) = BlockMaskTriples216[eb];
                if ((SubmatrixMasks36[em0] & m0) == 0 &&
                    (SubmatrixMasks36[em1] & m1) == 0 &&
                    (SubmatrixMasks36[em2] & m2) == 0)
                {
                    keptExact.Add(eb);
                    if (keptExact.Count >= 4)
                        break;
                }
            }
        }

        private static int RecruitDeficit(ReadOnlySpan<int> x, int p, int block, ReadOnlySpan<int> products,
            ReadOnlySpan<int> inverse)
        {
            int count = products.Length;
            if (count < 7)
                return 16 * (7 - count) + 6 + 3 + 2;
            int deficit = BlockHasFullLocalSpan(x, p, block) ? 0 : 6;
            var bc = BlockCoords216[block];
            Span<int> pairs = stackalloc int[16 * 64];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                for (int i = 0; i < count; i++)
                {
                    int offB = Width * products[i] + 16 * b;
                    int offC = Width * products[i] + 16 * c;
                    for (int j = 0; j < 4; j++)
                    {
                        int bv = Mod(x[offB + bc[b][j]], p);
                        for (int k = 0; k < 4; k++)
                            pairs[(4 * j + k) * count + i] = bv * Mod(x[offC + bc[c][k]], p) % p;
                    }
                }
                if (CappedBlockRank(pairs, count, 16, 7, p, inverse) < 7)
                {
                    deficit += 3;
                    break;
                }
            }

            // Every active product contributes rank at least one. With exactly
            // seven active products each leg needs one nonsingular restriction.
            if (count == 7)
            {
                for (int a = 0; a < 3; a++)
                {
                    var leg = bc[a];
                    bool nonsingular = false;
                    foreach (int product in products)
                    {
                        int off = Width * product + 16 * a;
                        if ((Mod(x[off + leg[0]], p) * Mod(x[off + leg[3]], p) -
                            Mod(x[off + leg[1]], p) * Mod(x[off + leg[2]], p)) % p == 0)
                            continue;
                        nonsingular = true;
                        break;
                    }
                    if (!nonsingular)
                        return deficit + 2;
                }
            }
            return deficit;
        }

        private static int CollectActiveProducts(ReadOnlySpan<int> x, int block, Span<int> products, out ulong mask)
        {
            var coords = BlockCoords216[block];
            int count = 0;
            mask = 0;
            for (int t = 0; t < x.Length / Width; t++)
            {
                int a = 0;
                for (; a < 3; a++)
                    if (!HitsBlockLeg(x, t, a, coords[a]))
                        break;
                if (a != 3)
                    continue;
                products[count++] = t;
                mask |= 1UL << t;
            }
            return count;
        }

        private static bool HitsBlockLeg(ReadOnlySpan<int> x, int slot, int axis, int[] coords)
        {
            int off = Width * slot + 16 * axis;
            return (x[off + coords[0]] | x[off + coords[1]] | x[off + coords[2]] | x[off + coords[3]]) != 0;
        }
    }
}
