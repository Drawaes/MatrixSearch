internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        internal static (int[] X, int Errors, int Absorbed) AbsorbAndRefill(int[] x, int p)
        {
            var (y, err, abs, _) = AbsorbAndRefillCore(x, p, knownErrors: -1);
            return (y, err, abs);
        }

        // Exact paired-column absorption + residual coordinate-fibre refill.
        // Dependent paired columns L_r^{(b)} \otimes L_r^{(c)} are absorbed into
        // the independent pivot products' third leg with zero tensor change;
        // if the residual already lies in the reduced paired span, solve for an
        // exact lower-rank closure immediately, otherwise refill freed slots
        // with independent residual fibres and restore any missing leg dimension.
        private static (int[] X, int Errors, int Absorbed, bool PrecheckedFeasible) AbsorbAndRefillCore(int[] x, int p, int knownErrors)
        {
            if (FullFeasible(x, p))
            {
                int err = knownErrors >= 0 ? knownErrors : CountFieldErrors(x, p);
                return (x, err, 0, true);
            }
            int n = x.Length / Width;
            int[] y = x.ToArray();
            int totalAbsorbed = 0;
            int stride = n + 16;
            int[] rref = new int[256 * stride];
            int[] pivCols = new int[n], activeSlots = new int[n], bPiv = new int[n];
            bool[] isPiv = new bool[n], rowIsPiv = new bool[n];
            int[] basis = new int[n * 256];
            Span<int> tmpPair = stackalloc int[256];
            Span<int> rowBuf = stackalloc int[256];
            Span<bool> hasA = stackalloc bool[16], hasB = stackalloc bool[16], hasC = stackalloc bool[16];

            bool InsertPair(ReadOnlySpan<int> pairVec, Span<int> buf, ref int bCount, bool commit)
            {
                pairVec.CopyTo(buf);
                for (int q = 0; q < bCount; q++)
                {
                    int pc = bPiv[q], f = buf[pc];
                    if (f == 0) continue;
                    int bOff = q * 256;
                    for (int j = pc; j < 256; j++) buf[j] = Mod(buf[j] - f * basis[bOff + j], p);
                }
                int np = -1;
                for (int j = 0; j < 256; j++) if (buf[j] != 0) { np = j; break; }
                if (np < 0) return false;
                if (commit)
                {
                    int inv = Reciprocal(buf[np], p);
                    int bOff = bCount * 256;
                    Array.Clear(basis, bOff, 256);
                    for (int j = np; j < 256; j++) basis[bOff + j] = buf[j] * inv % p;
                    bPiv[bCount++] = np;
                }
                return true;
            }

            for (int pass = 0; pass < 6; pass++)
            {
                bool anyChanged = false;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    Array.Clear(rref);
                    Array.Clear(isPiv);
                    for (int t = 0; t < n; t++)
                        for (int j = 0; j < 16; j++)
                        {
                            int bj = y[Width * t + 16 * b + j];
                            if (bj == 0) continue;
                            for (int k = 0; k < 16; k++)
                                rref[(16 * j + k) * stride + t] = bj * y[Width * t + 16 * c + k] % p;
                        }

                    int rk = 0;
                    for (int col = 0; col < n && rk < 256; col++)
                    {
                        int piv = rk;
                        while (piv < 256 && rref[piv * stride + col] == 0) piv++;
                        if (piv == 256) continue;
                        if (piv != rk)
                            for (int j = col; j < n; j++) (rref[rk * stride + j], rref[piv * stride + j]) = (rref[piv * stride + j], rref[rk * stride + j]);
                        int inv = Reciprocal(rref[rk * stride + col], p);
                        for (int j = col; j < n; j++) rref[rk * stride + j] = rref[rk * stride + j] * inv % p;
                        for (int i = 0; i < 256; i++)
                        {
                            if (i == rk || rref[i * stride + col] == 0) continue;
                            int f = rref[i * stride + col];
                            for (int j = col; j < n; j++) rref[i * stride + j] = Mod(rref[i * stride + j] - f * rref[rk * stride + j], p);
                        }
                        pivCols[rk] = col;
                        isPiv[col] = true;
                        rk++;
                    }
                    if (rk == n) continue;

                    int[] res = FieldResidual(y, p);
                    int beforeErr = res.Count(v => v != 0);
                    if (beforeErr == 0) return (y, 0, totalAbsorbed, false);

                    for (int r = 0; r < n; r++)
                    {
                        if (isPiv[r]) continue;
                        for (int idx = 0; idx < rk; idx++)
                        {
                            int alpha = rref[idx * stride + r];
                            if (alpha == 0) continue;
                            int s = pivCols[idx];
                            for (int h = 0; h < 16; h++)
                                y[Width * s + 16 * a + h] = (y[Width * s + 16 * a + h] + alpha * y[Width * r + 16 * a + h]) % p;
                        }
                        Array.Clear(y, Width * r, Width);
                        totalAbsorbed++;
                    }
                    for (int idx = 0; idx < rk; idx++)
                    {
                        int s = pivCols[idx];
                        if (!y.AsSpan(Width * s + 16 * a, 16).ContainsAnyExcept(0))
                        {
                            Array.Clear(y, Width * s, Width);
                            isPiv[s] = false;
                            totalAbsorbed++;
                        }
                    }

                    res = FieldResidual(y, p);
                    if (res.Count(v => v != 0) != beforeErr)
                        throw new InvalidDataException("Paired absorption mismatch");

                    int activeCount = 0;
                    for (int s = 0; s < n; s++) if (isPiv[s]) activeSlots[activeCount++] = s;

                    // Check if the reduced activeCount < n paired span already solves T_4 exactly!
                    if (activeCount > 0)
                    {
                        int augCols = activeCount + 16;
                        Array.Clear(rref);
                        for (int idx = 0; idx < activeCount; idx++)
                        {
                            int s = activeSlots[idx];
                            for (int j = 0; j < 16; j++)
                                for (int k = 0; k < 16; k++)
                                    rref[(16 * j + k) * stride + idx] = y[Width * s + 16 * b + j] * y[Width * s + 16 * c + k] % p;
                        }
                        for (int pair = 0; pair < 256; pair++)
                            for (int i = 0; i < 16; i++)
                                rref[pair * stride + activeCount + i] = res[Index47(a, i, pair)];

                        int ark = 0;
                        bool inconsistent = false;
                        for (int col = 0; col < augCols && ark < 256; col++)
                        {
                            int piv = ark;
                            while (piv < 256 && rref[piv * stride + col] == 0) piv++;
                            if (piv == 256) continue;
                            if (col >= activeCount) { inconsistent = true; break; }
                            if (piv != ark)
                                for (int j = col; j < augCols; j++) (rref[ark * stride + j], rref[piv * stride + j]) = (rref[piv * stride + j], rref[ark * stride + j]);
                            int inv = Reciprocal(rref[ark * stride + col], p);
                            for (int j = col; j < augCols; j++) rref[ark * stride + j] = rref[ark * stride + j] * inv % p;
                            for (int i = 0; i < 256; i++)
                            {
                                if (i == ark || rref[i * stride + col] == 0) continue;
                                int f = rref[i * stride + col];
                                for (int j = col; j < augCols; j++) rref[i * stride + j] = Mod(rref[i * stride + j] - f * rref[ark * stride + j], p);
                            }
                            ark++;
                        }
                        if (!inconsistent && ark == activeCount)
                        {
                            for (int idx = 0; idx < activeCount; idx++)
                            {
                                int s = activeSlots[idx];
                                for (int i = 0; i < 16; i++)
                                    y[Width * s + 16 * a + i] = (y[Width * s + 16 * a + i] + rref[idx * stride + activeCount + i]) % p;
                            }
                            if (CountFieldErrors(y, p) == 0) return (y, 0, totalAbsorbed, false);
                        }
                    }

                    int bCount = 0;
                    for (int idx = 0; idx < activeCount; idx++)
                    {
                        int s = activeSlots[idx];
                        for (int j = 0; j < 16; j++)
                            for (int k = 0; k < 16; k++)
                                tmpPair[16 * j + k] = y[Width * s + 16 * b + j] * y[Width * s + 16 * c + k] % p;
                        InsertPair(tmpPair, rowBuf, ref bCount, commit: true);
                    }
                    hasB.Clear();
                    hasC.Clear();
                    LegColumnPivots(y, b, p, hasB);
                    LegColumnPivots(y, c, p, hasC);
                    int curSumB = AxisMatrixRankSum(y, b, p);
                    int curSumC = AxisMatrixRankSum(y, c, p);
                    int curSumA = AxisMatrixRankSum(y, a, p);

                    for (int r = 0; r < n; r++)
                    {
                        if (isPiv[r]) continue;
                        int bestPair = -1, bestScore = int.MinValue, bestGain = 0;
                        for (int pair = 0; pair < 256; pair++)
                        {
                            int gain = 0;
                            for (int i = 0; i < 16; i++)
                                if (res[Index47(a, i, pair)] != 0) gain++;
                            int missBonus = (!hasB[pair / 16] ? 1 : 0) + (!hasC[pair % 16] ? 1 : 0);
                            int score = gain > 0 ? 1024 * missBonus + gain : -100 + missBonus;
                            if (score <= bestScore) continue;
                            tmpPair.Clear();
                            tmpPair[pair] = 1;
                            if (!InsertPair(tmpPair, rowBuf, ref bCount, commit: false)) continue;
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
                                    if (wantB2 && (candJ / 4 == j0 / 4 || candJ % 4 == j0 % 4)) continue;
                                    for (int kk = 0; kk < 16; kk++)
                                    {
                                        int candK = wantC2 ? kk : k0;
                                        if (wantC2 && (candK / 4 == k0 / 4 || candK % 4 == k0 % 4)) continue;
                                        tmpPair.Clear();
                                        tmpPair[16 * j0 + k0] = 1;
                                        if (wantB2) tmpPair[16 * candJ + k0] = 1;
                                        if (wantC2) tmpPair[16 * j0 + candK] = 1;
                                        if (wantB2 && wantC2) tmpPair[16 * candJ + candK] = 1;
                                        if (InsertPair(tmpPair, rowBuf, ref bCount, commit: false))
                                        {
                                            if (wantB2) j1 = candJ;
                                            if (wantC2) k1 = candK;
                                            break;
                                        }
                                        if (!wantC2) break;
                                    }
                                    if ((wantB2 ? j1 >= 0 : true) && (wantC2 ? k1 >= 0 : true)) break;
                                    if (!wantB2) break;
                                }
                            }
                            tmpPair.Clear();
                            tmpPair[16 * j0 + k0] = 1;
                            if (j1 >= 0) tmpPair[16 * j1 + k0] = 1;
                            if (k1 >= 0) tmpPair[16 * j0 + k1] = 1;
                            if (j1 >= 0 && k1 >= 0) tmpPair[16 * j1 + k1] = 1;
                            InsertPair(tmpPair, rowBuf, ref bCount, commit: true);
                            hasB[j0] = true;
                            hasC[k0] = true;
                            y[Width * r + 16 * b + j0] = 1;
                            y[Width * r + 16 * c + k0] = 1;
                            if (j1 >= 0) { y[Width * r + 16 * b + j1] = 1; hasB[j1] = true; curSumB += 2; }
                            else curSumB++;
                            if (k1 >= 0) { y[Width * r + 16 * c + k1] = 1; hasC[k1] = true; curSumC += 2; }
                            else curSumC++;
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
                                    int nzIdx = Array.FindIndex(y, Width * r + 16 * a, 16, v => v != 0) - (Width * r + 16 * a);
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
                                    if (bj == 0) continue;
                                    for (int kk = 0; kk < 16; kk++)
                                    {
                                        int ck = y[Width * r + 16 * c + kk];
                                        if (ck == 0) continue;
                                        for (int ii = 0; ii < 16; ii++)
                                        {
                                            int ai = y[Width * r + 16 * a + ii];
                                            if (ai == 0) continue;
                                            int id = Index47(a, ii, 16 * jj + kk);
                                            res[id] = Mod(res[id] - ai * bj * ck, p);
                                        }
                                    }
                                }
                            }
                            curSumA += MatrixRank4x4(y.AsSpan(Width * r + 16 * a, 16), p);
                            anyChanged = true;
                        }
                    }
                }

                for (int a = 0; a < 3; a++)
                {
                    hasA.Clear();
                    int spanRk = LegColumnPivots(y, a, p, hasA);
                    if (spanRk == 16) continue;
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int[] order = Enumerable.Range(0, n).OrderByDescending(t =>
                        y.AsSpan(Width * t + 16 * b, 16).ToArray().Count(v => v != 0) *
                        y.AsSpan(Width * t + 16 * c, 16).ToArray().Count(v => v != 0)).ToArray();
                    // Find spanRk pivot rows of (L^{(a)})^T in priority order so spare rows take missing coordinates.
                    int[] tr = new int[16 * n];
                    for (int i = 0; i < 16; i++)
                        for (int idx = 0; idx < n; idx++)
                            tr[i * n + idx] = y[Width * order[idx] + 16 * a + i];
                    Array.Clear(rowIsPiv);
                    int rrk = 0;
                    for (int col = 0; col < n && rrk < 16; col++)
                    {
                        int piv = rrk;
                        while (piv < 16 && tr[piv * n + col] == 0) piv++;
                        if (piv == 16) continue;
                        if (piv != rrk)
                            for (int j = col; j < n; j++) (tr[rrk * n + j], tr[piv * n + j]) = (tr[piv * n + j], tr[rrk * n + j]);
                        int inv = Reciprocal(tr[rrk * n + col], p);
                        for (int j = col; j < n; j++) tr[rrk * n + j] = tr[rrk * n + j] * inv % p;
                        for (int i = 0; i < 16; i++)
                        {
                            if (i == rrk || tr[i * n + col] == 0) continue;
                            int f = tr[i * n + col];
                            for (int j = col; j < n; j++) tr[i * n + j] = Mod(tr[i * n + j] - f * tr[rrk * n + j], p);
                        }
                        rowIsPiv[order[col]] = true;
                        rrk++;
                    }
                    int[] res = FieldResidual(y, p);
                    int freeCursor = n - 1;
                    for (int col = 0; col < 16; col++)
                    {
                        if (hasA[col]) continue;
                        while (freeCursor >= 0 && rowIsPiv[order[freeCursor]]) freeCursor--;
                        if (freeCursor < 0) break;
                        int t = order[freeCursor--];
                        int bestVal = 1, bestDelta = int.MaxValue;
                        for (int val = 1; val < p; val++)
                        {
                            int deltaErr = 0;
                            for (int j = 0; j < 16; j++)
                            {
                                int bj = y[Width * t + 16 * b + j];
                                if (bj == 0) continue;
                                for (int k = 0; k < 16; k++)
                                {
                                    int prod = val * bj * y[Width * t + 16 * c + k] % p;
                                    if (prod == 0) continue;
                                    int cur = res[Index47(a, col, 16 * j + k)];
                                    if (cur == 0) deltaErr++;
                                    else if (cur == prod) deltaErr--;
                                }
                            }
                            if (deltaErr < bestDelta) { bestDelta = deltaErr; bestVal = val; }
                        }
                        int h = Width * t + 16 * a + col;
                        y[h] = (y[h] + bestVal) % p;
                        for (int j = 0; j < 16; j++)
                        {
                            int bj = y[Width * t + 16 * b + j];
                            if (bj == 0) continue;
                            for (int k = 0; k < 16; k++)
                            {
                                int prod = bestVal * bj * y[Width * t + 16 * c + k] % p;
                                if (prod == 0) continue;
                                int id = Index47(a, col, 16 * j + k);
                                res[id] = Mod(res[id] - prod, p);
                            }
                        }
                        anyChanged = true;
                    }
                }

                // Step 3: Preserve matrix-rank sums >= 64 on every mode by lifting
                // non-pivot rank-1 4x4 factors to rank 2 (for n >= 40, 2n - 80 >= 0
                // guarantees enough non-pivot rank-1 rows without disturbing the 16-row span basis).
                if (pass < 5)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        int sumA = AxisMatrixRankSum(y, a, p);
                        if (sumA >= 64) continue;
                        int need = 64 - sumA;
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        int[] rkA = new int[n], otherRk = new int[n];
                        for (int t = 0; t < n; t++)
                        {
                            rkA[t] = MatrixRank4x4(y.AsSpan(Width * t + 16 * a, 16), p);
                            otherRk[t] = MatrixRank4x4(y.AsSpan(Width * t + 16 * b, 16), p) +
                                MatrixRank4x4(y.AsSpan(Width * t + 16 * c, 16), p);
                        }
                        // Put rank >= 2 rows first so they preferentially form the 16-row span basis,
                        // leaving high-(rkB + rkC) rank-1 rows free to be lifted to rank 2.
                        int[] order = Enumerable.Range(0, n)
                            .OrderByDescending(t => rkA[t] >= 2 ? 1 : 0)
                            .ThenBy(t => otherRk[t])
                            .ToArray();
                        int[] tr = new int[16 * n];
                        for (int i = 0; i < 16; i++)
                            for (int idx = 0; idx < n; idx++)
                                tr[i * n + idx] = y[Width * order[idx] + 16 * a + i];
                        Array.Clear(rowIsPiv);
                        int rrk = 0;
                        for (int col = 0; col < n && rrk < 16; col++)
                        {
                            int piv = rrk;
                            while (piv < 16 && tr[piv * n + col] == 0) piv++;
                            if (piv == 16) continue;
                            if (piv != rrk)
                                for (int j = col; j < n; j++) (tr[rrk * n + j], tr[piv * n + j]) = (tr[piv * n + j], tr[rrk * n + j]);
                            int inv = Reciprocal(tr[rrk * n + col], p);
                            for (int j = col; j < n; j++) tr[rrk * n + j] = tr[rrk * n + j] * inv % p;
                            for (int i = 0; i < 16; i++)
                            {
                                if (i == rrk || tr[i * n + col] == 0) continue;
                                int f = tr[i * n + col];
                                for (int j = col; j < n; j++) tr[i * n + j] = Mod(tr[i * n + j] - f * tr[rrk * n + j], p);
                            }
                            rowIsPiv[order[col]] = true;
                            rrk++;
                        }

                        var freeRank1 = Enumerable.Range(0, n)
                            .Where(t => !rowIsPiv[t] && rkA[t] <= 1)
                            .OrderByDescending(t => otherRk[t])
                            .ToList();
                        if (freeRank1.Count == 0) continue;

                        int[] res = FieldResidual(y, p);
                        for (int step = 0; step < need && freeRank1.Count > 0; step++)
                        {
                            int bestT = -1, bestCol1 = -1, bestVal = 1, bestScore = int.MaxValue;
                            int scan = Math.Min(freeRank1.Count, 24);
                            for (int idx = 0; idx < scan; idx++)
                            {
                                int t = freeRank1[idx];
                                int baseOff = Width * t + 16 * a;
                                int nz = -1;
                                for (int h = 0; h < 16; h++) if (y[baseOff + h] != 0) { nz = h; break; }
                                if (nz < 0)
                                {
                                    bestT = t;
                                    bestCol1 = 0;
                                    bestVal = 1;
                                    break;
                                }
                                int r0 = nz / 4, c0 = nz % 4;
                                int otherBonus = otherRk[t] >= 3 ? -2 : 0;
                                for (int r1 = 0; r1 < 4; r1++)
                                {
                                    if (r1 == r0) continue;
                                    for (int c1 = 0; c1 < 4; c1++)
                                    {
                                        if (c1 == c0) continue;
                                        int col1 = 4 * r1 + c1;
                                        for (int val = 1; val < p; val++)
                                        {
                                            int deltaErr = 0, targetHits = 0, targetBroken = 0;
                                            for (int j = 0; j < 16; j++)
                                            {
                                                int bj = y[Width * t + 16 * b + j];
                                                if (bj == 0) continue;
                                                for (int k = 0; k < 16; k++)
                                                {
                                                    int prod = val * bj * y[Width * t + 16 * c + k] % p;
                                                    if (prod == 0) continue;
                                                    int id = Index47(a, col1, 16 * j + k);
                                                    int cur = res[id];
                                                    if (cur == 0)
                                                    {
                                                        deltaErr++;
                                                        if (TargetTensor4[id] != 0) targetBroken++;
                                                    }
                                                    else if (cur == prod)
                                                    {
                                                        deltaErr--;
                                                        if (TargetTensor4[id] != 0) targetHits++;
                                                    }
                                                }
                                            }
                                            // Reward net recovery of missing target monomials while penalizing
                                            // replacement holes punched into already-exact target monomials.
                                            int sc = 4 * deltaErr - 12 * (targetHits - targetBroken) + 6 * targetBroken + otherBonus;
                                            if (sc < bestScore)
                                            {
                                                bestScore = sc;
                                                bestT = t;
                                                bestCol1 = col1;
                                                bestVal = val;
                                            }
                                        }
                                    }
                                }
                            }
                            if (bestT < 0) break;
                            int tOff = Width * bestT + 16 * a;
                            if (rkA[bestT] == 0)
                            {
                                y[tOff] = 1;
                                y[tOff + 5] = 1;
                                step++;
                            }
                            else
                            {
                                y[tOff + bestCol1] = (y[tOff + bestCol1] + bestVal) % p;
                                for (int j = 0; j < 16; j++)
                                {
                                    int bj = y[Width * bestT + 16 * b + j];
                                    if (bj == 0) continue;
                                    for (int k = 0; k < 16; k++)
                                    {
                                        int prod = bestVal * bj * y[Width * bestT + 16 * c + k] % p;
                                        if (prod == 0) continue;
                                        int id = Index47(a, bestCol1, 16 * j + k);
                                        res[id] = Mod(res[id] - prod, p);
                                    }
                                }
                            }
                            freeRank1.Remove(bestT);
                            anyChanged = true;
                        }
                    }
                }
                if (!anyChanged) break;
            }
            if (!HasProducts(y))
            {
                for (int t = 0; t < n; t++)
                    for (int a = 0; a < 3; a++)
                        if (!y.AsSpan(Width * t + 16 * a, 16).ContainsAnyExcept(0))
                            y[Width * t + 16 * a + (t % 16)] = 1;
            }
            return (y, CountFieldErrors(y, p), totalAbsorbed, false);
        }
    }
}
