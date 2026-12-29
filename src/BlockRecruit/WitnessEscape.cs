internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Coupled two-leg quadratic escape guided by a sparse left-null Jacobian witness w (w^T J = 0, w^T R = 1):
        // evaluates Q_{w; t, (a,b)}(c_a, c_b) = w^T (E_{c_a}^{(a)} x E_{c_b}^{(b)} x L_t^{(c)}) (mod p)
        // and applies (Delta L_t^{(a)})_{c_a} = alpha, (Delta L_t^{(b)})_{c_b} = beta with alpha*beta = Q^{-1} (mod p),
        // annihilating the first-order obstruction w^T (T_4 - P(x + Delta)) = 0 (mod p) in one coupled step.
        internal static bool TryApplyWitnessCoupledEscape(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out int escapedProd)
        {
            escapedX = baseX;
            escapedProd = -1;
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0)
                return false;

            int[] res = FieldResidual(baseX, p);
            var wit = GetJacobianObstructionWitness(baseX, p, res);
            if (!wit.Obstructed || wit.Witness.Length == 0)
                return false;

            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            for (int ei = 0; ei < lockedExactBlocks.Length; ei++)
            {
                int eb = lockedExactBlocks[ei];
                if ((uint)eb >= 216)
                    continue;
                var ebc = BlockCoords216[eb];
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 4; h++)
                        lockedCol48[16 * a + ebc[a][h]] = true;
            }

            int n = baseX.Length / Width;
            int[] qBuf = new int[n * 3 * 256];
            foreach (var (cell, weight) in wit.Witness)
            {
                int u0 = cell >> 8, u1 = (cell >> 4) & 15, u2 = cell & 15;
                for (int t = 0; t < n; t++)
                {
                    int baseT = Width * t;
                    int tOff = t * 768;
                    int v2 = Mod(baseX[baseT + 32 + u2], p);
                    if (v2 != 0)
                        qBuf[tOff + (u0 << 4) + u1] = (qBuf[tOff + (u0 << 4) + u1] + weight * v2) % p;
                    int v0 = Mod(baseX[baseT + u0], p);
                    if (v0 != 0)
                        qBuf[tOff + 256 + (u1 << 4) + u2] = (qBuf[tOff + 256 + (u1 << 4) + u2] + weight * v0) % p;
                    int v1 = Mod(baseX[baseT + 16 + u1], p);
                    if (v1 != 0)
                        qBuf[tOff + 512 + (u2 << 4) + u0] = (qBuf[tOff + 512 + (u2 << 4) + u0] + weight * v1) % p;
                }
            }

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> legNnz = stackalloc int[n * 3];
            legNnz.Clear();
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                {
                    int cnt = 0;
                    for (int c = 0; c < 16; c++)
                        if (Mod(baseX[Width * t + 16 * a + c], p) != 0)
                            cnt++;
                    legNnz[3 * t + a] = cnt;
                }

            var proposals = new List<(int EstWeight, int Tie, int Prod, int Pair, int Ca, int Cb, int QVal)>(256);
            for (int t = 0; t < n; t++)
            {
                int tOff = t * 768;
                for (int pair = 0; pair < 3; pair++)
                {
                    int a = pair, b = (pair + 1) % 3, c = (pair + 2) % 3;
                    for (int ca = 0; ca < 16; ca++)
                    {
                        if (lockedCol48[16 * a + ca])
                            continue;
                        for (int cb = 0; cb < 16; cb++)
                        {
                            if (lockedCol48[16 * b + cb])
                                continue;
                            int qv = qBuf[tOff + 256 * pair + (ca << 4) + cb];
                            if (qv == 0)
                                continue;
                            int est = legNnz[3 * t + c] * (1 + legNnz[3 * t + a] + legNnz[3 * t + b]);
                            proposals.Add((est, rng.Next(16), t, pair, ca, cb, qv));
                        }
                    }
                }
            }
            if (proposals.Count == 0)
                return false;
            proposals.Sort();

            var initSub = Evaluate216(baseX, p, evalBasis, res);
            int initErr = res.Count(v => v != 0);
            int evalCap = Math.Min(proposals.Count, 48);
            int bestErr = int.MaxValue;
            int[]? bestCand = null;
            int bestProd = -1;

            for (int idx = 0; idx < evalCap; idx++)
            {
                var pr = proposals[idx];
                int a = pr.Pair, b = (pr.Pair + 1) % 3;
                int alpha = rng.Next(1, p);
                int beta = inv[alpha] * inv[pr.QVal] % p;
                int[] cand = baseX.ToArray();
                int posA = Width * pr.Prod + 16 * a + pr.Ca;
                int posB = Width * pr.Prod + 16 * b + pr.Cb;
                cand[posA] = (Mod(cand[posA], p) + alpha) % p;
                cand[posB] = (Mod(cand[posB], p) + beta) % p;
                if (!FullFeasible(cand, p))
                    continue;
                Evaluate216FastGate(cand, p, evalBasis, out int dOut, out int sOut);
                if (dOut > initSub.DeficientBlocks || sOut > initSub.SpanDeficientBlocks)
                    continue;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Count(v => v != 0);
                if (cErr > initErr + 24)
                    continue;
                var cSub = Evaluate216(cand, p, evalBasis, cRes);
                if (cSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks)
                    continue;
                if (lockedExactBlocks.Length > 0 && !BlocksAreExact(cand, p, lockedExactBlocks, cRes))
                    continue;
                if (cErr < bestErr)
                {
                    bestErr = cErr;
                    bestCand = cand;
                    bestProd = pr.Prod;
                    if (cErr <= initErr + 4)
                        break;
                }
            }

            if (bestCand == null)
                return false;
            escapedX = bestCand;
            escapedProd = bestProd;
            return true;
        }
    }
}
