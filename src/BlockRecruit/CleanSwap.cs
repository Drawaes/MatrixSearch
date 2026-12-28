internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        // Compensated two-coordinate swap + bounded uphill (+2) plateau polish strictly preserving all four local laws (0/0/0/0),
        // giving standalone legal 1-coordinate improvements a complete full-list scan before considering 2-coordinate swaps.
        internal static bool TryCompensatedCleanSwapPolish(
            int[] startX, int p, int[]? evalBasis, int maxSteps, Random rng, out int[] championX)
        {
            championX = startX;
            if (p < 2 || startX.Length == 0 || startX.Length % Width != 0 || maxSteps <= 0) return false;
            bool hasDual = evalBasis is { Length: 48 } && !IsIdentityFrame48(evalBasis);

            int[] inv = new int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            for (int b = 0; b < 216; b++)
                if (BlockNeed4Law(startX, p, b, inv) > 0) return false;
            if (hasDual && !IsDualFrameClean4Law(startX, p, evalBasis)) return false;

            int[] y = startX.ToArray();
            int[] champion = startX;
            int record = FieldResidual(y, p).Count(v => v != 0);
            int curErr = record;
            int lastGain = 0;

            bool Hits(int baseOff, int ax, int[] q)
            {
                int h = baseOff + 16 * ax;
                return (y[h + q[0]] | y[h + q[1]] | y[h + q[2]] | y[h + q[3]]) != 0;
            }

            var trial = new List<(int De, int Pos, int Val)>(256);
            var candidates = new List<int>(64);
            var badList = new List<int>(16);

            for (int step = 0; step < maxSteps; step++)
            {
                int[] res = FieldResidual(y, p);
                trial.Clear();
                for (int j = 0; j < y.Length; j++)
                {
                    int curV = y[j];
                    for (int v = 0; v < p; v++)
                    {
                        if (v == curV) continue;
                        int delta = SingleCoordErrorDelta(y, p, res, j, v);
                        if (delta < 0) trial.Add((delta, j, v));
                    }
                }
                if (trial.Count == 0) break;
                trial.Sort();

                int[]? saved = null;
                int bestDelta = 0;

                // Phase A: Full scan across ALL strictly improving standalone 1-coordinate moves before attempting 2-coord swaps.
                for (int ti = 0; ti < trial.Count; ti++)
                {
                    var (de, j, val) = trial[ti];
                    int first = y[j];
                    y[j] = val;
                    bool legal1 = true;
                    var jBlocks = CoordToBlocks216[j % Width];
                    for (int bi = 0; bi < jBlocks.Length; bi++)
                        if (BlockNeed4Law(y, p, jBlocks[bi], inv) > 0) { legal1 = false; break; }
                    if (legal1 && FullFeasible(y, p) && (!hasDual || IsDualFrameClean4Law(y, p, evalBasis)))
                    {
                        saved = y.ToArray();
                        bestDelta = de;
                        y[j] = first;
                        break;
                    }
                    y[j] = first;
                }

                // Phase B: Compensated 2-coordinate swaps on the steepest blocked 1-coordinate edits when no standalone drop exists.
                if (saved == null)
                {
                    int bestAllow = step - lastGain > 8 ? 2 : 0;
                    bestDelta = bestAllow + 1;
                    int tie = 0;
                    int scanLimit = Math.Min(trial.Count, hasDual ? 18 : 36);

                    for (int ti = 0; ti < scanLimit; ti++)
                    {
                        var (de, j, val) = trial[ti];
                        int first = y[j];
                        y[j] = val;
                        badList.Clear();
                        var jBlocks = CoordToBlocks216[j % Width];
                        for (int bi = 0; bi < jBlocks.Length; bi++)
                            if (BlockNeed4Law(y, p, jBlocks[bi], inv) > 0)
                                badList.Add(jBlocks[bi]);

                        if (badList.Count == 0)
                        {
                            // Blocked only by FullFeasible or dual-frame check; skip 2-coord block compensation.
                            y[j] = first;
                            continue;
                        }

                        int[] res1 = FieldResidual(y, p);
                        candidates.Clear();
                        var bb = BlockCoords216[badList[0]];
                        for (int a = 0; a < 3; a++)
                        {
                            var bba = bb[a];
                            for (int ci = 0; ci < 4; ci++)
                            {
                                int off = 16 * a + bba[ci];
                                var look = CoordBlockLookup216[off];
                                bool coversAll = true;
                                for (int bi = 1; bi < badList.Count; bi++)
                                    if (!look[badList[bi]]) { coversAll = false; break; }
                                if (!coversAll) continue;
                                int u = (a + 1) % 3, v = (a + 2) % 3;
                                for (int z = 0; z < y.Length; z += Width)
                                {
                                    if (z + off == j) continue;
                                    if (!Hits(z, u, bb[u]) || !Hits(z, v, bb[v])) continue;
                                    candidates.Add(z + off);
                                }
                            }
                        }

                        int candLimit = hasDual ? Math.Min(candidates.Count, 24) : candidates.Count;
                        for (int ki = 0; ki < candLimit; ki++)
                        {
                            int kPos = candidates[ki];
                            int prior = y[kPos];
                            var kBlocks = CoordToBlocks216[kPos % Width];
                            for (int val2 = 0; val2 < p; val2++)
                            {
                                if (val2 == prior) continue;
                                int delta = de + SingleCoordErrorDelta(y, p, res1, kPos, val2);
                                if (delta > bestAllow || delta > bestDelta) continue;
                                y[kPos] = val2;
                                bool good = true;
                                for (int bi = 0; bi < badList.Count; bi++)
                                    if (BlockNeed4Law(y, p, badList[bi], inv) > 0) { good = false; break; }
                                if (good)
                                {
                                    for (int bi = 0; bi < kBlocks.Length; bi++)
                                        if (BlockNeed4Law(y, p, kBlocks[bi], inv) > 0) { good = false; break; }
                                }
                                if (good && FullFeasible(y, p) && (!hasDual || IsDualFrameClean4Law(y, p, evalBasis)))
                                {
                                    if (delta < bestDelta) tie = 0;
                                    if (rng.Next(++tie) == 0)
                                    {
                                        saved = y.ToArray();
                                        bestDelta = delta;
                                    }
                                }
                                y[kPos] = prior;
                            }
                        }
                        y[j] = first;
                        if (bestDelta < 0 && saved != null) break;
                    }
                }

                if (saved == null) break;
                y = saved;
                curErr += bestDelta;
                if (curErr < record)
                {
                    champion = saved;
                    record = curErr;
                    lastGain = step;
                }
                else if (curErr > record + 4 || step - lastGain > 16)
                {
                    y = champion.ToArray();
                    curErr = record;
                    lastGain = step;
                }
            }

            championX = champion;
            return !ReferenceEquals(champion, startX);
        }
    }
}
