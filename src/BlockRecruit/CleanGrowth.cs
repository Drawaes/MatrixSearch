internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        // Simultaneous four-criterion structural optimizer (activity + 4D span + 16D paired rank + >=8 local rank sums)
        // in a private buffer, followed by compensated 2-coordinate clean swap descent once all 216 blocks clear.
        internal static bool TrySimultaneousFourLawGrowAndSwap(
            int[] sourceX, int p, int[]? evalBasis, int maxGrowSteps, int maxSwapSteps, Random rng,
            out int[] improvedX, out ulong editedProdsMask)
        {
            improvedX = sourceX;
            editedProdsMask = 0;
            if (p < 2 || sourceX.Length == 0 || sourceX.Length % Width != 0) return false;
            if (evalBasis is { Length: 48 } && !IsIdentityFrame48(evalBasis)) return false;

            int[] inv = new int[p];
            Span<int> deltas = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            int[] y = sourceX.ToArray();
            int initTotalNeed = 0;
            for (int b = 0; b < 216; b++) initTotalNeed += BlockNeed4Law(y, p, b, inv);
            if (initTotalNeed == 0)
            {
                bool swOk = TryCompensatedCleanSwapPolish(y, p, evalBasis, maxSwapSteps, rng, out improvedX);
                return swOk;
            }

            bool Hits(int baseOff, int ax, int[] q)
            {
                int h = baseOff + 16 * ax;
                return (y[h + q[0]] | y[h + q[1]] | y[h + q[2]] | y[h + q[3]]) != 0;
            }

            int curTotalNeed = initTotalNeed;
            double bias = rng.Next(3) switch { 0 => 0.5, 1 => 0.02, _ => 1.5 };
            for (int step = 0; step < maxGrowSteps && curTotalNeed > 0; step++)
            {
                int[] res = FieldResidual(y, p);
                var bad = new Dictionary<int, List<(int Block, int Score)>>(128);
                for (int b = 0; b < 216; b++)
                {
                    int sc = BlockNeed4Law(y, p, b, inv);
                    if (sc == 0) continue;
                    var bc = BlockCoords216[b];
                    for (int h = 0; h < y.Length; h += Width)
                    {
                        for (int a = 0; a < 3; a++)
                        {
                            int u = (a + 1) % 3, v = (a + 2) % 3;
                            if (!Hits(h, u, bc[u]) || !Hits(h, v, bc[v])) continue;
                            var ca = bc[a];
                            for (int ci = 0; ci < 4; ci++)
                            {
                                int j = h + 16 * a + ca[ci];
                                if (y[j] != 0) continue;
                                if (!bad.TryGetValue(j, out var list)) bad[j] = list = new(8);
                                list.Add((b, sc));
                            }
                        }
                    }
                }
                if (bad.Count == 0) break;

                var edits = new List<(double Ratio, int Pos, int Val)>(bad.Count);
                foreach (var (j, list) in bad)
                {
                    int bestV = 0, bestDe = 10000;
                    ScoreCoordinateValues(y, p, res, j, inv, deltas);
                    for (int v = 1; v < p; v++)
                    {
                        int d = deltas[v];
                        if (d < bestDe || (d == bestDe && rng.Next(v + 1) == 0)) { bestDe = d; bestV = v; }
                    }
                    if (bestDe > 24 || bestV == 0) continue;
                    int gain = 0;
                    y[j] = bestV;
                    for (int li = 0; li < list.Count; li++)
                        gain += list[li].Score - BlockNeed4Law(y, p, list[li].Block, inv);
                    y[j] = 0;
                    if (gain <= 0) continue;
                    double ratio = (Math.Max(0.02, bestDe + bias) + rng.NextDouble() * 0.06) / gain;
                    edits.Add((ratio, j, bestV));
                }
                if (edits.Count == 0) break;
                edits.Sort((a, b) => a.Ratio.CompareTo(b.Ratio));

                bool accepted = false;
                int checkCap = Math.Min(edits.Count, 24);
                for (int ei = 0; ei < checkCap; ei++)
                {
                    var (_, j, val) = edits[ei];
                    y[j] = val;
                    int sum = 0;
                    for (int b = 0; b < 216 && sum < curTotalNeed; b++)
                        sum += BlockNeed4Law(y, p, b, inv);
                    if (sum < curTotalNeed && FullFeasible(y, p))
                    {
                        curTotalNeed = sum;
                        editedProdsMask |= 1UL << (j / Width);
                        accepted = true;
                        break;
                    }
                    y[j] = 0;
                }
                if (!accepted) break;
            }

            if (curTotalNeed >= initTotalNeed) return false;

            if (curTotalNeed == 0)
            {
                if (TryCompensatedCleanSwapPolish(y, p, evalBasis, maxSwapSteps, rng, out int[] polished))
                    y = polished;
            }
            else
            {
                // Constrained 1-coordinate descent holding per-block Need non-increasing on every affected block.
                for (int it = 0; it < 20; it++)
                {
                    int[] res = FieldResidual(y, p);
                    var moves = new List<(int De, int Tie, int Pos, int Val)>(64);
                    for (int j = 0; j < y.Length; j++)
                    {
                        int curV = y[j];
                        ScoreCoordinateValues(y, p, res, j, inv, deltas);
                        for (int v = 0; v < p; v++)
                        {
                            if (v == curV) continue;
                            int de = deltas[v];
                            if (de < 0) moves.Add((de, rng.Next(16), j, v));
                        }
                    }
                    if (moves.Count == 0) break;
                    moves.Sort();
                    bool moved = false;
                    int tryCap = Math.Min(moves.Count, 32);
                    for (int mi = 0; mi < tryCap; mi++)
                    {
                        var (_, _, j, val) = moves[mi];
                        var aff = CoordToBlocks216[j % Width];
                        int beforeSum = 0;
                        for (int bi = 0; bi < aff.Length; bi++) beforeSum += BlockNeed4Law(y, p, aff[bi], inv);
                        int prev = y[j];
                        y[j] = val;
                        int afterSum = 0;
                        for (int bi = 0; bi < aff.Length; bi++) afterSum += BlockNeed4Law(y, p, aff[bi], inv);
                        if (afterSum <= beforeSum && FullFeasible(y, p))
                        {
                            curTotalNeed += afterSum - beforeSum;
                            editedProdsMask |= 1UL << (j / Width);
                            moved = true;
                            break;
                        }
                        y[j] = prev;
                    }
                    if (!moved) break;
                }
            }

            improvedX = y;
            return !y.AsSpan().SequenceEqual(sourceX);
        }
    }
}
