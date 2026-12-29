internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Compensated two-coordinate swap + bounded uphill (+2) plateau polish strictly preserving all four local laws (0/0/0/0),
        // giving standalone legal 1-coordinate improvements a complete full-list scan before considering 2-coordinate swaps.
        internal static bool TryCompensatedCleanSwapPolish(
            int[] startX, int p, int[]? evalBasis, int maxSteps, Random rng, out int[] championX)
        {
            championX = startX;
            if (p < 2 || startX.Length == 0 || startX.Length % Width != 0 || maxSteps <= 0)
                return false;
            bool hasDual = evalBasis is { Length: 48 } && !IsIdentityFrame48(evalBasis);

            Span<int> inv = stackalloc int[p];
            Span<int> deltas = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(startX, p, b, inv))
                    return false;
            if (hasDual && !IsDualFrameClean4Law(startX, p, evalBasis))
                return false;

            int[] y = startX.ToArray();
            int[] champion = startX;
            int[] res = FieldResidual(y, p);
            int record = res.Count(v => v != 0);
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
                trial.Clear();
                for (int j = 0; j < y.Length; j++)
                {
                    int curV = y[j];
                    ScoreCoordinateValues(y, p, res, j, inv, deltas);
                    for (int v = 0; v < p; v++)
                    {
                        if (v == curV)
                            continue;
                        int delta = deltas[v];
                        if (delta < 0)
                            trial.Add((delta, j, v));
                    }
                }
                if (trial.Count == 0)
                    break;
                trial.Sort();

                // Store the two edits, not a copy of every intermediate tie winner.
                (int First, int Value, int Second, int OtherValue) move = (-1, 0, -1, 0);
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
                        if (!IsBlockClean4Law(y, p, jBlocks[bi], inv))
                        {
                            legal1 = false;
                            break;
                        }
                    if (legal1 && FullFeasible(y, p) && (!hasDual || IsDualFrameClean4Law(y, p, evalBasis)))
                    {
                        move = (j, val, -1, 0);
                        bestDelta = de;
                        y[j] = first;
                        break;
                    }
                    y[j] = first;
                }

                // Phase B: Compensated 2-coordinate swaps on the steepest blocked 1-coordinate edits when no standalone drop exists.
                if (move.First < 0)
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
                            if (!IsBlockClean4Law(y, p, jBlocks[bi], inv))
                                badList.Add(jBlocks[bi]);

                        if (badList.Count == 0)
                        {
                            // Blocked only by FullFeasible or dual-frame check; skip 2-coord block compensation.
                            y[j] = first;
                            continue;
                        }

                        // Temporarily apply the blocked edit to the residual while
                        // scanning all possible compensating coordinates.
                        ApplySingleCoordResidualDelta(y, p, res, j, first, val);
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
                                    if (look[badList[bi]] == 0)
                                    {
                                        coversAll = false;
                                        break;
                                    }
                                if (!coversAll)
                                    continue;
                                int u = (a + 1) % 3, v = (a + 2) % 3;
                                for (int z = 0; z < y.Length; z += Width)
                                {
                                    if (z + off == j)
                                        continue;
                                    if (!Hits(z, u, bb[u]) || !Hits(z, v, bb[v]))
                                        continue;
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
                            ScoreCoordinateValues(y, p, res, kPos, inv, deltas);
                            for (int val2 = 0; val2 < p; val2++)
                            {
                                if (val2 == prior)
                                    continue;
                                int delta = de + deltas[val2];
                                if (delta > bestAllow || delta > bestDelta)
                                    continue;
                                y[kPos] = val2;
                                bool good = true;
                                for (int bi = 0; bi < badList.Count; bi++)
                                    if (!IsBlockClean4Law(y, p, badList[bi], inv))
                                    {
                                        good = false;
                                        break;
                                    }
                                if (good)
                                {
                                    for (int bi = 0; bi < kBlocks.Length; bi++)
                                        if (!IsBlockClean4Law(y, p, kBlocks[bi], inv))
                                        {
                                            good = false;
                                            break;
                                        }
                                }
                                if (good && FullFeasible(y, p) && (!hasDual || IsDualFrameClean4Law(y, p, evalBasis)))
                                {
                                    if (delta < bestDelta)
                                        tie = 0;
                                    if (rng.Next(++tie) == 0)
                                    {
                                        move = (j, val, kPos, val2);
                                        bestDelta = delta;
                                    }
                                }
                                y[kPos] = prior;
                            }
                        }
                        ApplySingleCoordResidualDelta(y, p, res, j, val, first);
                        y[j] = first;
                        if (bestDelta < 0 && move.First >= 0)
                            break;
                    }
                }

                if (move.First < 0)
                    break;
                Apply(move.First, move.Value);
                if (move.Second >= 0)
                    Apply(move.Second, move.OtherValue);
                curErr += bestDelta;
                if (curErr < record)
                {
                    if (ReferenceEquals(champion, startX))
                        champion = new int[y.Length];
                    y.CopyTo(champion, 0);
                    record = curErr;
                    lastGain = step;
                }
                else if (curErr > record + 4 || step - lastGain > 16)
                {
                    champion.CopyTo(y, 0);
                    res = FieldResidual(y, p);
                    curErr = record;
                    lastGain = step;
                }
            }

            championX = champion;
            return !ReferenceEquals(champion, startX);

            void Apply(int index, int value)
            {
                ApplySingleCoordResidualDelta(y, p, res, index, y[index], value);
                y[index] = value;
            }
        }
    }
}
