internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Unsymmetrized 64x64 direct-sum BA = I_64 affine-kernel sweep for candidates with
        // sum_r rk_{4x4}(L_r^{(a)}) == 64 and high cross-flattening rank (such as R46 F7 Split CrossBest).
        internal static (int[] X, int Errors, bool Improved) AsymmetricDirectSumLoopStep(
            int[] sourceX, int p, int[]? basisInv48, int seed, int maxProductsToSweep = 16)
        {
            int n = sourceX.Length / Width;
            int[] y = sourceX.ToArray();
            int[] res = FieldResidual(y, p);
            int curErrors = res.Count(v => v != 0);
            int curHoles = CountTargetHoles(res);
            int curDefBlocks = Evaluate216(y, p, basisInv48, res).DeficientBlocks;

            int chosenAxis = -1;
            for (int a = 0; a < 3; a++)
            {
                if (AxisMatrixRankSum(y, a, p) == 64)
                {
                    chosenAxis = a;
                    break;
                }
            }
            if (chosenAxis < 0)
                return (sourceX, curErrors, false);

            var rng = new Random(seed);
            int bAxis = (chosenAxis + 1) % 3, cAxis = (chosenAxis + 2) % 3;

            // Factor each 4x4 matrix on chosenAxis as L_t (4 x d_t) * R_t^T (d_t x 4), sum d_t = 64.
            var leftF = new int[n][];
            var rightF = new int[n][];
            var dims = new int[n];
            int totalDim = 0;
            for (int t = 0; t < n; t++)
            {
                Factor4x4Mod(y.AsSpan(Width * t + 16 * chosenAxis, 16), p, out int[] lf, out int[] rf, out int d);
                if (d == 0)
                    return (sourceX, curErrors, false);
                leftF[t] = lf;
                rightF[t] = rf;
                dims[t] = d;
                totalDim += d;
            }
            if (totalDim != 64)
                return (sourceX, curErrors, false);

            // Prioritize frozen partial-identity core products so the sweep actively melts the 42-product core.
            var (coreMask, _) = DetectPartialAncestorConstraint(y, p, basisInv48);
            int[] order = Enumerable.Range(0, n)
                .OrderByDescending(t => (((coreMask >> t) & 1UL) != 0 ? 10 : 0) + (dims[t] <= 2 ? 4 : 0) + rng.Next(4))
                .Take(Math.Min(n, maxProductsToSweep))
                .ToArray();

            bool anyImproved = false;
            Span<int> candMat = stackalloc int[16];
            Span<int> oldMat = stackalloc int[16];
            Span<int> bcProd = stackalloc int[16];
            Span<int> mttBuf = stackalloc int[8];
            Span<int> sysBuf = stackalloc int[8];
            Span<int> pivCols = stackalloc int[4];
            Span<bool> isPiv = stackalloc bool[4];
            Span<int> nullBasisBuf = stackalloc int[16];
            Span<int> trialRBuf = stackalloc int[8];

            foreach (int t in order)
            {
                int d = dims[t];
                if (d > 2)
                    continue;
                // Compute M_tt = L_t^{(b)} * L_t^{(c)} * leftF[t] (4 x d) and target diagonal block D_tt = rightF[t]^T * M_tt (d x d).
                var matB = y.AsSpan(Width * t + 16 * bAxis, 16);
                var matC = y.AsSpan(Width * t + 16 * cAxis, 16);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        int s = 0;
                        for (int k = 0; k < 4; k++)
                            s += matB[4 * i + k] * matC[4 * k + j];
                        bcProd[4 * i + j] = s % p;
                    }

                // M_tt[i, col] = sum_j bcProd[i, j] * leftF[t][4*j + col]
                var mtt = mttBuf.Slice(0, 4 * d);
                for (int i = 0; i < 4; i++)
                    for (int col = 0; col < d; col++)
                    {
                        int s = 0;
                        for (int j = 0; j < 4; j++)
                            s += bcProd[4 * i + j] * leftF[t][j * d + col];
                        mtt[i * d + col] = s % p;
                    }

                // Target D_tt[rCol, col] = sum_i rightF[t][i * d + rCol] * mtt[i * d + col]
                // Every R_tilde solving R_tilde^T * M_tt = D_tt takes the form rightF[t] + K * Z where K spans ker(M_tt^T).
                // Find nullspace basis of M_tt^T (vectors v in F_p^4 with v^T * M_tt = 0).
                var sys = sysBuf.Slice(0, d * 4);
                for (int col = 0; col < d; col++)
                    for (int i = 0; i < 4; i++)
                        sys[4 * col + i] = mtt[i * d + col];

                int rk = 0;
                pivCols.Clear();
                isPiv.Clear();
                for (int c = 0; c < 4 && rk < d; c++)
                {
                    int piv = rk;
                    while (piv < d && sys[4 * piv + c] == 0)
                        piv++;
                    if (piv == d)
                        continue;
                    if (piv != rk)
                        for (int j = c; j < 4; j++)
                            (sys[4 * rk + j], sys[4 * piv + j]) = (sys[4 * piv + j], sys[4 * rk + j]);
                    int inv = Reciprocal(sys[4 * rk + c], p);
                    for (int j = c; j < 4; j++)
                        sys[4 * rk + j] = sys[4 * rk + j] * inv % p;
                    for (int r = 0; r < d; r++)
                    {
                        if (r == rk || sys[4 * r + c] == 0)
                            continue;
                        int f = sys[4 * r + c];
                        for (int j = c; j < 4; j++)
                            sys[4 * r + j] = Mod(sys[4 * r + j] - f * sys[4 * rk + j], p);
                    }
                    pivCols[rk++] = c;
                    isPiv[c] = true;
                }
                int nullDim = 4 - rk;
                if (nullDim <= 0)
                    continue;
                var nullBasis = nullBasisBuf.Slice(0, 4 * nullDim);
                nullBasis.Clear();
                int nb = 0;
                for (int freeC = 0; freeC < 4; freeC++)
                {
                    if (isPiv[freeC])
                        continue;
                    nullBasis[4 * nb + freeC] = 1;
                    for (int r = 0; r < rk; r++)
                        nullBasis[4 * nb + pivCols[r]] = Mod(-sys[4 * r + freeC], p);
                    nb++;
                }

                y.AsSpan(Width * t + 16 * chosenAxis, 16).CopyTo(oldMat);
                int samples = d == 1 ? Math.Min(48, (int)Math.Pow(p, nullDim)) : 48;
                int bestSc = 0;
                int[]? bestR = null;
                var trialR = trialRBuf.Slice(0, 4 * d);

                for (int tr = 0; tr < samples; tr++)
                {
                    rightF[t].AsSpan().CopyTo(trialR);
                    bool anyNz = false;
                    for (int col = 0; col < d; col++)
                        for (int q = 0; q < nb; q++)
                        {
                            int coeff = rng.Next(p);
                            if (coeff == 0)
                                continue;
                            anyNz = true;
                            for (int i = 0; i < 4; i++)
                                trialR[i * d + col] = (trialR[i * d + col] + coeff * nullBasis[4 * q + i]) % p;
                        }
                    if (!anyNz)
                        continue;

                    // Reconstruct candidate 4x4 matrix L_t * trialR^T and ensure rank == d.
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int col = 0; col < d; col++)
                                s += leftF[t][i * d + col] * trialR[j * d + col];
                            candMat[4 * i + j] = s % p;
                        }
                    if (MatrixRank4x4(candMat, p) != d)
                        continue;

                    // Compute exact incremental delta on residual and target holes.
                    int deltaErr = 0, deltaHoles = 0;
                    for (int ia = 0; ia < 16; ia++)
                    {
                        int diffA = Mod(candMat[ia] - oldMat[ia], p);
                        if (diffA == 0)
                            continue;
                        for (int ib = 0; ib < 16; ib++)
                        {
                            int bv = y[Width * t + 16 * bAxis + ib];
                            if (bv == 0)
                                continue;
                            int ab = diffA * bv % p;
                            for (int ic = 0; ic < 16; ic++)
                            {
                                int cv = y[Width * t + 16 * cAxis + ic];
                                if (cv == 0)
                                    continue;
                                int deltaVal = ab * cv % p;
                                int id = Index47(chosenAxis, ia, 16 * ib + ic);
                                int oldR = res[id];
                                int newR = Mod(oldR - deltaVal, p);
                                int step = (newR != 0 ? 1 : 0) - (oldR != 0 ? 1 : 0);
                                if (step != 0)
                                {
                                    deltaErr += step;
                                    if (TargetTensor4[id] != 0)
                                        deltaHoles += step;
                                }
                            }
                        }
                    }

                    int score = 4 * deltaErr + 16 * deltaHoles;
                    if (score < bestSc)
                    {
                        bestSc = score;
                        bestR = trialR.ToArray();
                    }
                }

                if (bestR != null)
                {
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int col = 0; col < d; col++)
                                s += leftF[t][i * d + col] * bestR[j * d + col];
                            y[Width * t + 16 * chosenAxis + 4 * i + j] = s % p;
                        }
                    if (FullFeasible(y, p))
                    {
                        int[] nextRes = FieldResidual(y, p);
                        int nextDef = Evaluate216(y, p, basisInv48, nextRes).DeficientBlocks;
                        if (nextDef <= curDefBlocks)
                        {
                            rightF[t] = bestR;
                            res = nextRes;
                            curErrors = res.Count(v => v != 0);
                            curHoles = CountTargetHoles(res);
                            curDefBlocks = nextDef;
                            anyImproved = true;
                            continue;
                        }
                    }
                    oldMat.CopyTo(y.AsSpan(Width * t + 16 * chosenAxis, 16));
                }
            }

            return anyImproved ? (y, curErrors, true) : (sourceX, curErrors, false);
        }

        private static void Factor4x4Mod(ReadOnlySpan<int> m16, int p, out int[] left, out int[] right, out int rank)
        {
            Span<int> w = stackalloc int[16];
            m16.CopyTo(w);
            Span<int> lTmp = stackalloc int[16];
            Span<int> rTmp = stackalloc int[16];
            int d = 0;
            for (int c = 0; c < 4; c++)
            {
                int piv = -1;
                for (int r = 0; r < 4; r++)
                    if (w[4 * r + c] != 0)
                    {
                        piv = r;
                        break;
                    }
                if (piv < 0)
                    continue;
                int inv = Reciprocal(w[4 * piv + c], p);
                for (int r = 0; r < 4; r++)
                    lTmp[4 * r + d] = w[4 * r + c];
                for (int j = 0; j < 4; j++)
                    rTmp[4 * j + d] = w[4 * piv + j] * inv % p;
                for (int r = 0; r < 4; r++)
                    for (int j = 0; j < 4; j++)
                        w[4 * r + j] = Mod(w[4 * r + j] - lTmp[4 * r + d] * rTmp[4 * j + d], p);
                d++;
            }
            left = new int[4 * d];
            right = new int[4 * d];
            for (int i = 0; i < 4; i++)
                for (int col = 0; col < d; col++)
                {
                    left[i * d + col] = lTmp[4 * i + col];
                    right[i * d + col] = rTmp[4 * i + col];
                }
            rank = d;
        }
    }
}
