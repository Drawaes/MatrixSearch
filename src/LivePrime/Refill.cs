internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // The 256-coordinate rows reuse the reduction workspace. A pivot row
        // becomes visible only after all its entries have been overwritten.
        private ref struct PairBasis(Span<int> rows, Span<int> pivots, int p)
        {
            private readonly Span<int> _rows = rows;
            private readonly Span<int> _pivots = pivots;
            private int _count;

            public bool Insert(scoped ReadOnlySpan<int> pair, bool commit)
            {
                Span<int> row = stackalloc int[256];
                pair.CopyTo(row);
                for (int i = 0; i < _count; i++)
                    EliminatePair(row, _rows.Slice(i * 256, 256), _pivots[i], p);

                int pivot = row.IndexOfAnyExcept(0);
                if (pivot < 0)
                    return false;
                if (commit)
                {
                    var destination = _rows.Slice(_count * 256, 256);
                    int inv = Reciprocal(row[pivot], p);
                    destination[..pivot].Clear();
                    for (int j = pivot; j < 256; j++)
                        destination[j] = row[j] * inv % p;
                    _pivots[_count++] = pivot;
                }
                return true;
            }
        }

        // Prefer independent coordinate fibres that close the most errors and
        // supply missing coordinates in the other two modes.
        private static void RefillAxis(int[] y, int p, int a, ReadOnlySpan<bool> active, Span<int> matrix, Span<int> res)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            int n = active.Length;
            Span<int> pivots = stackalloc int[256];
            Span<int> tmpPair = stackalloc int[256];
            var basis = new PairBasis(matrix, pivots, p);
            for (int t = 0; t < n; t++)
            {
                if (!active[t])
                    continue;
                tmpPair.Clear();
                WritePairColumn(y, t, b, c, p, tmpPair, 1, 0);
                basis.Insert(tmpPair, commit: true);
            }

            Span<bool> hasB = stackalloc bool[16], hasC = stackalloc bool[16];
            hasB.Clear();
            hasC.Clear();
            LegColumnPivots(y, b, p, hasB);
            LegColumnPivots(y, c, p, hasC);
            int curSumB = AxisMatrixRankSum(y, b, p);
            int curSumC = AxisMatrixRankSum(y, c, p);
            int curSumA = AxisMatrixRankSum(y, a, p);

            for (int r = 0; r < n; r++)
            {
                if (active[r])
                    continue;
                int bestPair = -1, bestScore = int.MinValue, bestGain = 0;
                for (int pair = 0; pair < 256; pair++)
                {
                    int gain = 0;
                    for (int i = 0; i < 16; i++)
                        if (res[Index47(a, i, pair)] != 0)
                            gain++;
                    int missBonus = (!hasB[pair / 16] ? 1 : 0) + (!hasC[pair % 16] ? 1 : 0);
                    int score = gain > 0 ? 1024 * missBonus + gain : -100 + missBonus;
                    if (score <= bestScore)
                        continue;
                    tmpPair.Clear();
                    tmpPair[pair] = 1;
                    if (!basis.Insert(tmpPair, commit: false))
                        continue;
                    bestScore = score;
                    bestPair = pair;
                    bestGain = gain;
                }
                if (bestPair >= 0)
                {
                    int j0 = bestPair / 16, k0 = bestPair % 16;
                    int j1 = -1, k1 = -1;
                    bool wantB2 = curSumB < 64, wantC2 = curSumC < 64;
                    if (wantB2 || wantC2)
                    {
                        for (int jj = 0; jj < 16 && (wantB2 ? j1 < 0 : true); jj++)
                        {
                            int candJ = wantB2 ? jj : j0;
                            if (wantB2 && (candJ / 4 == j0 / 4 || candJ % 4 == j0 % 4))
                                continue;
                            for (int kk = 0; kk < 16; kk++)
                            {
                                int candK = wantC2 ? kk : k0;
                                if (wantC2 && (candK / 4 == k0 / 4 || candK % 4 == k0 % 4))
                                    continue;
                                tmpPair.Clear();
                                tmpPair[16 * j0 + k0] = 1;
                                if (wantB2)
                                    tmpPair[16 * candJ + k0] = 1;
                                if (wantC2)
                                    tmpPair[16 * j0 + candK] = 1;
                                if (wantB2 && wantC2)
                                    tmpPair[16 * candJ + candK] = 1;
                                if (basis.Insert(tmpPair, commit: false))
                                {
                                    if (wantB2)
                                        j1 = candJ;
                                    if (wantC2)
                                        k1 = candK;
                                    break;
                                }
                                if (!wantC2)
                                    break;
                            }
                            if ((wantB2 ? j1 >= 0 : true) && (wantC2 ? k1 >= 0 : true))
                                break;
                            if (!wantB2)
                                break;
                        }
                    }
                    tmpPair.Clear();
                    tmpPair[16 * j0 + k0] = 1;
                    if (j1 >= 0)
                        tmpPair[16 * j1 + k0] = 1;
                    if (k1 >= 0)
                        tmpPair[16 * j0 + k1] = 1;
                    if (j1 >= 0 && k1 >= 0)
                        tmpPair[16 * j1 + k1] = 1;
                    basis.Insert(tmpPair, commit: true);
                    hasB[j0] = true;
                    hasC[k0] = true;
                    y[Width * r + 16 * b + j0] = 1;
                    y[Width * r + 16 * c + k0] = 1;
                    if (j1 >= 0)
                    {
                        y[Width * r + 16 * b + j1] = 1;
                        hasB[j1] = true;
                        curSumB += 2;
                    }
                    else
                        curSumB++;
                    if (k1 >= 0)
                    {
                        y[Width * r + 16 * c + k1] = 1;
                        hasC[k1] = true;
                        curSumC += 2;
                    }
                    else
                        curSumC++;
                    if (bestGain > 0 && j1 < 0 && k1 < 0)
                    {
                        for (int i = 0; i < 16; i++)
                        {
                            int id = Index47(a, i, bestPair);
                            y[Width * r + 16 * a + i] = res[id];
                            res[id] = 0;
                        }
                        if (curSumA < 64 && MatrixRank4x4(y.AsSpan(Width * r + 16 * a, 16), p) == 1)
                        {
                            int nzIdx = y.AsSpan(Width * r + 16 * a, 16).IndexOfAnyExcept(0);
                            int offIdx = 4 * ((nzIdx / 4 + 1) % 4) + ((nzIdx % 4 + 1) % 4);
                            y[Width * r + 16 * a + offIdx] = 1;
                        }
                    }
                    else
                    {
                        int i0 = r % 16;
                        y[Width * r + 16 * a + i0] = 1;
                        if (curSumA < 64)
                        {
                            int i1 = 4 * ((i0 / 4 + 1) % 4) + ((i0 % 4 + 1) % 4);
                            y[Width * r + 16 * a + i1] = 1;
                        }
                        for (int jj = 0; jj < 16; jj++)
                        {
                            int bj = y[Width * r + 16 * b + jj];
                            if (bj == 0)
                                continue;
                            for (int kk = 0; kk < 16; kk++)
                            {
                                int ck = y[Width * r + 16 * c + kk];
                                if (ck == 0)
                                    continue;
                                for (int ii = 0; ii < 16; ii++)
                                {
                                    int ai = y[Width * r + 16 * a + ii];
                                    if (ai == 0)
                                        continue;
                                    int id = Index47(a, ii, 16 * jj + kk);
                                    res[id] = Mod(res[id] - ai * bj * ck, p);
                                }
                            }
                        }
                    }
                    curSumA += MatrixRank4x4(y.AsSpan(Width * r + 16 * a, 16), p);
                }
            }
        }
    }
}
