using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Open missing coordinates until the four local conditions hold, then
        // polish the clean state or reduce the error while preserving its score.
        internal static bool TrySimultaneousFourLawGrowAndSwap(
            int[] sourceX, int p, int[]? evalBasis, int maxGrowSteps, int maxSwapSteps, Random rng,
            out int[] improvedX, out ulong editedProdsMask)
        {
            improvedX = sourceX;
            editedProdsMask = 0;
            if (p < 2 || sourceX.Length == 0 || sourceX.Length % Width != 0)
                return false;
            if (evalBasis is { Length: 48 } && !IsIdentityFrame48(evalBasis))
                return false;

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            int[] y = sourceX.ToArray();
            Span<int> need = stackalloc int[216];
            int total = 0;
            for (int b = 0; b < need.Length; b++)
            {
                need[b] = BlockNeed4Law(y, p, b, inv);
                total += need[b];
            }
            if (total == 0)
                return TryCompensatedCleanSwapPolish(y, p, evalBasis, maxSwapSteps, rng, out improvedX);

            int[] residual = FieldResidual(y, p);
            int remaining = GrowDeficientBlocks(y, p, residual, need, total, inv, maxGrowSteps, rng, ref editedProdsMask);
            if (remaining >= total)
                return false;
            if (remaining == 0)
            {
                if (TryCompensatedCleanSwapPolish(y, p, evalBasis, maxSwapSteps, rng, out var polished))
                    y = polished;
            }
            else
            {
                PolishDeficientBlocks(y, p, residual, need, inv, rng, ref editedProdsMask);
            }

            improvedX = y;
            return !y.AsSpan().SequenceEqual(sourceX);
        }

        private static int GrowDeficientBlocks(int[] y, int p, int[] residual, Span<int> need, int total,
            ReadOnlySpan<int> inv, int maxSteps, Random rng, ref ulong editedProdsMask)
        {
            // Each slot owns 48 coordinates. A coordinate belongs to 54 of the
            // 216 blocks, so a mask per coordinate suffices for this step.
            Span<ulong> affected = stackalloc ulong[y.Length];
            Span<ushort> positions = stackalloc ushort[y.Length];
            Span<int> deltas = stackalloc int[p];
            affected.Clear();
            var edits = new List<(double Ratio, int Pos, int Val)>(128);
            double bias = rng.Next(3) switch { 0 => 0.5, 1 => 0.02, _ => 1.5 };
            for (int step = 0; step < maxSteps && total > 0; step++)
            {
                int count = CollectGrowthPositions(y, need, positions, affected);
                edits.Clear();
                foreach (int j in positions[..count])
                {
                    ulong mask = affected[j];
                    affected[j] = 0;
                    int bestV = 0, bestDe = 10000;
                    ScoreCoordinateValues(y, p, residual, j, inv, deltas);
                    for (int v = 1; v < p; v++)
                    {
                        int d = deltas[v];
                        if (d < bestDe || (d == bestDe && rng.Next(v + 1) == 0))
                        {
                            bestDe = d;
                            bestV = v;
                        }
                    }
                    if (bestDe > 24 || bestV == 0)
                        continue;

                    int gain = 0;
                    y[j] = bestV;
                    var blocks = CoordToBlocks216[j % Width];
                    for (; mask != 0; mask &= mask - 1)
                    {
                        int b = blocks[BitOperations.TrailingZeroCount(mask)];
                        gain += need[b] - BlockNeed4Law(y, p, b, inv);
                    }
                    y[j] = 0;
                    if (gain <= 0)
                        continue;
                    double ratio = (Math.Max(0.02, bestDe + bias) + rng.NextDouble() * 0.06) / gain;
                    edits.Add((ratio, j, bestV));
                }
                edits.Sort(static (a, b) => a.Ratio.CompareTo(b.Ratio));

                bool accepted = false;
                for (int i = 0; i < Math.Min(edits.Count, 24); i++)
                {
                    var (_, j, val) = edits[i];
                    if (!TryGrowthEdit(y, p, residual, need, inv, j, val, requireGain: true, out int gain))
                        continue;
                    total -= gain;
                    editedProdsMask |= 1UL << (j / Width);
                    accepted = true;
                    break;
                }
                if (!accepted)
                    break;
            }
            return total;
        }

        // Keep the order in which coordinates first appear. The random draws for
        // equal scores depend on this order, including draws for rejected edits.
        private static int CollectGrowthPositions(ReadOnlySpan<int> x, ReadOnlySpan<int> need,
            Span<ushort> positions, Span<ulong> affected)
        {
            int count = 0;
            var lookup = CoordBlockLookup216;
            for (int b = 0; b < need.Length; b++)
            {
                if (need[b] == 0)
                    continue;
                var bc = BlockCoords216[b];
                for (int h = 0; h < x.Length; h += Width)
                {
                    int active = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        int offset = h + 16 * a;
                        var q = bc[a];
                        if ((x[offset + q[0]] | x[offset + q[1]] | x[offset + q[2]] | x[offset + q[3]]) != 0)
                            active |= 1 << a;
                    }
                    for (int a = 0; a < 3; a++)
                    {
                        if ((active | (1 << a)) != 7)
                            continue;
                        foreach (int c in bc[a])
                        {
                            int coordinate = 16 * a + c, j = h + coordinate;
                            if (x[j] != 0)
                                continue;
                            if (affected[j] == 0)
                                positions[count++] = (ushort)j;
                            affected[j] |= 1UL << (lookup[coordinate][b] - 1);
                        }
                    }
                }
            }
            return count;
        }

        private static void PolishDeficientBlocks(int[] y, int p, int[] residual, Span<int> need,
            ReadOnlySpan<int> inv, Random rng, ref ulong editedProdsMask)
        {
            Span<int> deltas = stackalloc int[p];
            var moves = new List<(int De, int Tie, int Pos, int Val)>(64);
            for (int step = 0; step < 20; step++)
            {
                moves.Clear();
                for (int j = 0; j < y.Length; j++)
                {
                    int curV = y[j];
                    ScoreCoordinateValues(y, p, residual, j, inv, deltas);
                    for (int v = 0; v < p; v++)
                    {
                        if (v == curV)
                            continue;
                        int de = deltas[v];
                        if (de < 0)
                            moves.Add((de, rng.Next(16), j, v));
                    }
                }
                moves.Sort();
                bool moved = false;
                for (int i = 0; i < Math.Min(moves.Count, 32); i++)
                {
                    var (_, _, j, val) = moves[i];
                    if (!TryGrowthEdit(y, p, residual, need, inv, j, val, requireGain: false, out _))
                        continue;
                    editedProdsMask |= 1UL << (j / Width);
                    moved = true;
                    break;
                }
                if (!moved)
                    break;
            }
        }

        // A ranked growth edit may also change a previously clean block. Recheck
        // the whole incident set and publish scores only after feasibility passes.
        private static bool TryGrowthEdit(int[] y, int p, int[] residual, Span<int> need, ReadOnlySpan<int> inv,
            int j, int value, bool requireGain, out int gain)
        {
            int old = y[j];
            y[j] = value;
            int[] blocks = CoordToBlocks216[j % Width];
            Span<int> next = stackalloc int[blocks.Length];
            gain = 0;
            for (int i = 0; i < blocks.Length; i++)
            {
                next[i] = BlockNeed4Law(y, p, blocks[i], inv);
                gain += need[blocks[i]] - next[i];
            }
            if (gain < (requireGain ? 1 : 0) || !FullFeasible(y, p))
            {
                y[j] = old;
                return false;
            }

            for (int i = 0; i < blocks.Length; i++)
                need[blocks[i]] = next[i];
            ApplySingleCoordResidualDelta(y, p, residual, j, old, value);
            return true;
        }
    }
}
