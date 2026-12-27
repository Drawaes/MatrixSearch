using System.Numerics;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        // Canonical 7-term Strassen decomposition of <2, 2, 2> in tr(U V W) convention:
        // '6' denotes -1 (mod p). Valid over Z and every prime field F_p.
        private static readonly int[][] Strassen2x2Base =
        [
            [1, 0, 0, 1,  1, 0, 0, 1,  1, 0, 0, 1],
            [0, 0, 1, 1,  1, 0, 0, 0,  0, 1, 0, -1],
            [1, 0, 0, 0,  0, 1, 0, -1, 0, 0, 1, 1],
            [0, 0, 0, 1, -1, 0, 1, 0,  1, 1, 0, 0],
            [1, 1, 0, 0,  0, 0, 0, 1, -1, 0, 1, 0],
            [-1, 0, 1, 0, 1, 1, 0, 0,  0, 0, 0, 1],
            [0, 1, 0, -1, 0, 0, 1, 1,  1, 0, 0, 0],
        ];

        // Forward basis shear M_a = H_a^{-1}: L_a^{sheared} = M_a * L_a^{orig} * M_{(a+1)%3}^{-1}.
        internal static int[] ApplyBasisFrame(ReadOnlySpan<int> orig, int[] basisInv48, int p)
        {
            if (IsIdentityFrame48(basisInv48)) return orig.ToArray();
            Span<int> mLeftAll = stackalloc int[48];
            Span<int> aug = stackalloc int[32];
            for (int a = 0; a < 3; a++)
            {
                // Invert H_a to obtain M_a.
                aug.Clear();
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < 4; j++) aug[8 * i + j] = Mod(basisInv48[16 * a + 4 * i + j], p);
                    aug[8 * i + 4 + i] = 1;
                }
                for (int col = 0; col < 4; col++)
                {
                    int piv = col;
                    while (piv < 4 && aug[8 * piv + col] == 0) piv++;
                    if (piv == 4) return orig.ToArray();
                    if (piv != col)
                        for (int j = col; j < 8; j++) (aug[8 * col + j], aug[8 * piv + j]) = (aug[8 * piv + j], aug[8 * col + j]);
                    int inv = Reciprocal(aug[8 * col + col], p);
                    for (int j = col; j < 8; j++) aug[8 * col + j] = aug[8 * col + j] * inv % p;
                    for (int i = 0; i < 4; i++)
                    {
                        if (i == col || aug[8 * i + col] == 0) continue;
                        int f = aug[8 * i + col];
                        for (int j = col; j < 8; j++) aug[8 * i + j] = Mod(aug[8 * i + j] - f * aug[8 * col + j], p);
                    }
                }
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        mLeftAll[16 * a + 4 * i + j] = aug[8 * i + 4 + j];
            }

            int[] res = new int[orig.Length];
            Span<int> tmp = stackalloc int[16];
            for (int t = 0; t < orig.Length; t += Width)
            {
                for (int a = 0; a < 3; a++)
                {
                    var mLeft = mLeftAll.Slice(16 * a, 16);
                    var hRight = basisInv48.AsSpan(16 * ((a + 1) % 3), 16);
                    var mat = orig.Slice(t + 16 * a, 16);
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++) s += mLeft[4 * i + k] * mat[4 * k + j];
                            tmp[4 * i + j] = s % p;
                        }
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++) s += tmp[4 * i + k] * hRight[4 * k + j];
                            res[t + 16 * a + 4 * i + j] = s % p;
                        }
                }
            }
            return res;
        }

        internal static int[]?[] BuildLockedBlockMask48(int blockId)
        {
            var coords = BlockCoords216[blockId];
            var map = new int[]?[Width];
            for (int a = 0; a < 3; a++)
                foreach (int c in coords[a])
                    map[16 * a + c] = [];
            return map;
        }

        internal static int ActiveProductsOnBlock(ReadOnlySpan<int> x, int blockId)
        {
            var coords = BlockCoords216[blockId];
            int n = x.Length / Width;
            int active = 0;
            for (int t = 0; t < n; t++)
            {
                bool ok = true;
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a;
                    var ca = coords[a];
                    if (x[off + ca[0]] == 0 && x[off + ca[1]] == 0 && x[off + ca[2]] == 0 && x[off + ca[3]] == 0)
                    {
                        ok = false;
                        break;
                    }
                }
                if (ok) active++;
            }
            return active;
        }

        private static void RandomGl2Pair(Random rng, int p, Span<int> g, Span<int> gInv)
        {
            while (true)
            {
                // Favor sparse monomial / triangular 2x2 gauges 3/4 of the time to keep spillover low.
                if (rng.Next(4) != 0)
                {
                    bool swap = rng.Next(2) == 1;
                    int s0 = rng.Next(2) == 0 ? 1 : p - 1;
                    int s1 = rng.Next(2) == 0 ? 1 : p - 1;
                    int shear = rng.Next(3) == 0 ? rng.Next(1, p) : 0;
                    if (!swap)
                    {
                        g[0] = s0; g[1] = shear; g[2] = 0; g[3] = s1;
                    }
                    else
                    {
                        g[0] = shear; g[1] = s0; g[2] = s1; g[3] = 0;
                    }
                }
                else
                {
                    for (int i = 0; i < 4; i++) g[i] = rng.Next(p);
                }
                int det = Mod(g[0] * g[3] - g[1] * g[2], p);
                if (det == 0) continue;
                int invDet = Reciprocal(det, p);
                gInv[0] = g[3] * invDet % p;
                gInv[1] = Mod(-g[1], p) * invDet % p;
                gInv[2] = Mod(-g[2], p) * invDet % p;
                gInv[3] = g[0] * invDet % p;
                return;
            }
        }

        private static int[][] BuildGaugedStrassen2x2(int blockId, int p, Random rng)
        {
            var coords = BlockCoords216[blockId];
            Span<int> g = stackalloc int[12];
            Span<int> gInv = stackalloc int[12];
            bool useIdentity = rng.Next(4) == 0;
            for (int a = 0; a < 3; a++)
            {
                if (useIdentity)
                {
                    g[4 * a] = 1; g[4 * a + 1] = 0; g[4 * a + 2] = 0; g[4 * a + 3] = 1;
                    gInv[4 * a] = 1; gInv[4 * a + 1] = 0; gInv[4 * a + 2] = 0; gInv[4 * a + 3] = 1;
                }
                else
                {
                    RandomGl2Pair(rng, p, g.Slice(4 * a, 4), gInv.Slice(4 * a, 4));
                }
            }

            var terms = new int[7][];
            Span<int> m = stackalloc int[4];
            Span<int> tmp = stackalloc int[4];
            for (int j = 0; j < 7; j++)
            {
                int[] term = new int[Width];
                for (int a = 0; a < 3; a++)
                {
                    for (int h = 0; h < 4; h++) m[h] = Mod(Strassen2x2Base[j][4 * a + h], p);
                    var gl = g.Slice(4 * a, 4);
                    var gr = gInv.Slice(4 * ((a + 1) % 3), 4);
                    tmp[0] = (gl[0] * m[0] + gl[1] * m[2]) % p;
                    tmp[1] = (gl[0] * m[1] + gl[1] * m[3]) % p;
                    tmp[2] = (gl[2] * m[0] + gl[3] * m[2]) % p;
                    tmp[3] = (gl[2] * m[1] + gl[3] * m[3]) % p;
                    int c0 = (tmp[0] * gr[0] + tmp[1] * gr[2]) % p;
                    int c1 = (tmp[0] * gr[1] + tmp[1] * gr[3]) % p;
                    int c2 = (tmp[2] * gr[0] + tmp[3] * gr[2]) % p;
                    int c3 = (tmp[2] * gr[1] + tmp[3] * gr[3]) % p;
                    term[16 * a + coords[a][0]] = c0;
                    term[16 * a + coords[a][1]] = c1;
                    term[16 * a + coords[a][2]] = c2;
                    term[16 * a + coords[a][3]] = c3;
                }
                terms[j] = term;
            }
            return terms;
        }

        // Restore FullFeasible (>=64 matrix-rank sums, (16,16,16) spans) without zeroing the recruited 2x2x2 block.
        private static void RestoreRankSumsOutsideBlock(int[] y, int p, int blockId, ulong protectedProducts, Random rng)
        {
            int n = y.Length / Width;
            var coords = BlockCoords216[blockId];
            Span<bool> inBlock = stackalloc bool[16];
            for (int a = 0; a < 3; a++)
            {
                int sum = AxisMatrixRankSum(y, a, p);
                if (sum >= 64) continue;
                var ca = coords[a];
                inBlock.Clear();
                for (int h = 0; h < 4; h++) inBlock[ca[h]] = true;

                int[] order = Enumerable.Range(0, n).ToArray();
                rng.Shuffle(order);
                foreach (int t in order)
                {
                    if (sum >= 64) break;
                    int off = Width * t + 16 * a;
                    int rkBefore = MatrixRank4x4(y.AsSpan(off, 16), p);
                    if (rkBefore >= 2) continue;
                    // Pick an off-block coordinate that increases 4x4 matrix rank.
                    for (int c = 0; c < 16; c++)
                    {
                        if (inBlock[c] && ((protectedProducts >> t) & 1UL) != 0) continue;
                        if (y[off + c] != 0) continue;
                        int val = rng.Next(1, p);
                        y[off + c] = val;
                        int rkAfter = MatrixRank4x4(y.AsSpan(off, 16), p);
                        if (rkAfter > rkBefore)
                        {
                            sum += rkAfter - rkBefore;
                            break;
                        }
                        y[off + c] = 0;
                    }
                }
            }
        }

        // Build one nonlinearly recruited seed for a deficient <2, 2, 2> block, opening both missing legs
        // on 2-3 outside donors simultaneously and returning the recruited product mask + spillover cancellation window.
        internal static bool TryCreateBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed, bool strassenMode,
            out int[] workX, out int blockId, out bool unappliedFrame, out ulong recruitedBlockMask, out int[] windowIds)
        {
            var rng = new Random(seed);
            int[] res0 = FieldResidual(sourceX, p);
            var sub = Evaluate216(sourceX, p, basisInv48, res0);
            if (sub.DeficientBlocks == 0 || sub.MinActive >= 7)
            {
                workX = sourceX;
                blockId = 0;
                unappliedFrame = false;
                recruitedBlockMask = 0;
                windowIds = [];
                return false;
            }

            unappliedFrame = sub.WorstFromOriginalFrame && basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48);
            int[] baseX = unappliedFrame ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
            if (unappliedFrame)
                sub = Evaluate216SingleFrame(baseX, FieldResidual(baseX, p), fromOriginalFrame: false);

            blockId = sub.WorstBlock;
            var coords = BlockCoords216[blockId];
            int n = baseX.Length / Width;
            ulong active = sub.WorstActiveMask;
            int activeCount = BitOperations.PopCount(active);
            int deficit = Math.Max(1, 7 - activeCount);

            int[] y = baseX.ToArray();
            ulong newBlockActive = active;

            if (strassenMode)
            {
                var scheme = BuildGaugedStrassen2x2(blockId, p, rng);
                int[] schemeOrder = [0, 1, 2, 3, 4, 5, 6];
                rng.Shuffle(schemeOrder);

                var activeList = new List<int>(activeCount);
                for (ulong b = active; b != 0; b &= b - 1) activeList.Add(BitOperations.TrailingZeroCount(b));
                ulong usedDonors = active;
                int activeAssigned = 0;

                foreach (int sj in schemeOrder)
                {
                    var wanted = scheme[sj];
                    if (activeAssigned < activeList.Count && activeAssigned < 7 - deficit)
                    {
                        int t = activeList[activeAssigned++];
                        for (int a = 0; a < 3; a++)
                            foreach (int c in coords[a])
                                y[Width * t + 16 * a + c] = wanted[16 * a + c];
                        continue;
                    }

                    // Try to match an outside 2-leg or 1-leg donor up to scalar on its active leg.
                    int chosenDonor = -1, matchAxis = -1, scaleLambda = 1, scaleMu = 1;
                    ulong donorPool = (sub.WorstTwoLegDonors | sub.WorstOneLegDonors) & ~usedDonors;
                    for (ulong bits = donorPool; bits != 0 && chosenDonor < 0; bits &= bits - 1)
                    {
                        int t = BitOperations.TrailingZeroCount(bits);
                        for (int a = 0; a < 3; a++)
                        {
                            var ca = coords[a];
                            bool hasA = false;
                            for (int h = 0; h < 4; h++) if (y[Width * t + 16 * a + ca[h]] != 0) { hasA = true; break; }
                            if (!hasA) continue;
                            for (int scale = 1; scale < p; scale++)
                            {
                                bool prop = true;
                                for (int h = 0; h < 4; h++)
                                    if (y[Width * t + 16 * a + ca[h]] * scale % p != wanted[16 * a + ca[h]]) { prop = false; break; }
                                if (!prop) continue;
                                chosenDonor = t;
                                matchAxis = a;
                                scaleLambda = rng.Next(1, p);
                                scaleMu = scale * Reciprocal(scaleLambda, p) % p;
                                break;
                            }
                            if (chosenDonor >= 0) break;
                        }
                    }

                    if (chosenDonor < 0)
                    {
                        ulong fallbackPool = (donorPool != 0 ? donorPool : (~usedDonors & ((1UL << n) - 1)));
                        if (fallbackPool == 0) break;
                        int pickCount = BitOperations.PopCount(fallbackPool);
                        int pickIdx = rng.Next(pickCount);
                        for (ulong bits = fallbackPool; bits != 0; bits &= bits - 1)
                        {
                            if (pickIdx-- == 0) { chosenDonor = BitOperations.TrailingZeroCount(bits); break; }
                        }
                        for (int a = 0; a < 3; a++)
                            foreach (int c in coords[a])
                                y[Width * chosenDonor + 16 * a + c] = wanted[16 * a + c];
                    }
                    else
                    {
                        int b = (matchAxis + 1) % 3, c = (matchAxis + 2) % 3;
                        foreach (int cb in coords[b]) y[Width * chosenDonor + 16 * b + cb] = scaleLambda * wanted[16 * b + cb] % p;
                        foreach (int cc in coords[c]) y[Width * chosenDonor + 16 * c + cc] = scaleMu * wanted[16 * c + cc] % p;
                    }
                    usedDonors |= 1UL << chosenDonor;
                    newBlockActive |= 1UL << chosenDonor;
                }
            }
            else
            {
                // Quadratic two-leg simultaneous donor opening on deficit + 1 outside products.
                int recruitGoal = Math.Min(deficit + 1, n - activeCount);
                ulong pool = sub.WorstTwoLegDonors | sub.WorstOneLegDonors;
                if (BitOperations.PopCount(pool) < recruitGoal)
                    pool |= sub.WorstZeroLegDonors;
                var candidates = new List<int>(BitOperations.PopCount(pool));
                for (ulong b = pool; b != 0; b &= b - 1) candidates.Add(BitOperations.TrailingZeroCount(b));
                int[] candArr = [.. candidates];
                rng.Shuffle(candArr);
                int recruited = 0;
                foreach (int t in candArr)
                {
                    if (recruited >= recruitGoal) break;
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = coords[a];
                        int off = Width * t + 16 * a;
                        if (y[off + ca[0]] == 0 && y[off + ca[1]] == 0 && y[off + ca[2]] == 0 && y[off + ca[3]] == 0)
                        {
                            // Open two diagonally independent coordinates inside the 2x2 submatrix to boost matrix rank.
                            int idx1 = rng.Next(4);
                            int idx2 = idx1 ^ 3;
                            y[off + ca[idx1]] = rng.Next(1, p);
                            if (rng.Next(2) == 0) y[off + ca[idx2]] = rng.Next(1, p);
                        }
                    }
                    newBlockActive |= 1UL << t;
                    recruited++;
                }
            }

            RestoreRankSumsOutsideBlock(y, p, blockId, newBlockActive, rng);
            int[] spillRes = FieldResidual(y, p);
            int winWidth = Math.Min(24, n);
            int[] quotWin = SelectQuotientWindow(y, spillRes, p, winWidth, rng, out _);
            var winSet = new HashSet<int>(winWidth);
            for (ulong b = newBlockActive; b != 0 && winSet.Count < winWidth; b &= b - 1)
                winSet.Add(BitOperations.TrailingZeroCount(b));
            foreach (int t in quotWin)
            {
                if (winSet.Count >= winWidth) break;
                winSet.Add(t);
            }
            for (int t = 0; t < n && winSet.Count < winWidth; t++) winSet.Add(t);

            workX = y;
            recruitedBlockMask = newBlockActive;
            windowIds = [.. winSet];
            return true;
        }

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
                if (AxisMatrixRankSum(y, a, p) == 64) { chosenAxis = a; break; }
            }
            if (chosenAxis < 0) return (sourceX, curErrors, false);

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
                if (d == 0) return (sourceX, curErrors, false);
                leftF[t] = lf;
                rightF[t] = rf;
                dims[t] = d;
                totalDim += d;
            }
            if (totalDim != 64) return (sourceX, curErrors, false);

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
                if (d > 2) continue;
                // Compute M_tt = L_t^{(b)} * L_t^{(c)} * leftF[t] (4 x d) and target diagonal block D_tt = rightF[t]^T * M_tt (d x d).
                var matB = y.AsSpan(Width * t + 16 * bAxis, 16);
                var matC = y.AsSpan(Width * t + 16 * cAxis, 16);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        int s = 0;
                        for (int k = 0; k < 4; k++) s += matB[4 * i + k] * matC[4 * k + j];
                        bcProd[4 * i + j] = s % p;
                    }

                // M_tt[i, col] = sum_j bcProd[i, j] * leftF[t][4*j + col]
                var mtt = mttBuf.Slice(0, 4 * d);
                for (int i = 0; i < 4; i++)
                    for (int col = 0; col < d; col++)
                    {
                        int s = 0;
                        for (int j = 0; j < 4; j++) s += bcProd[4 * i + j] * leftF[t][j * d + col];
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
                    while (piv < d && sys[4 * piv + c] == 0) piv++;
                    if (piv == d) continue;
                    if (piv != rk)
                        for (int j = c; j < 4; j++) (sys[4 * rk + j], sys[4 * piv + j]) = (sys[4 * piv + j], sys[4 * rk + j]);
                    int inv = Reciprocal(sys[4 * rk + c], p);
                    for (int j = c; j < 4; j++) sys[4 * rk + j] = sys[4 * rk + j] * inv % p;
                    for (int r = 0; r < d; r++)
                    {
                        if (r == rk || sys[4 * r + c] == 0) continue;
                        int f = sys[4 * r + c];
                        for (int j = c; j < 4; j++) sys[4 * r + j] = Mod(sys[4 * r + j] - f * sys[4 * rk + j], p);
                    }
                    pivCols[rk++] = c;
                    isPiv[c] = true;
                }
                int nullDim = 4 - rk;
                if (nullDim <= 0) continue;
                var nullBasis = nullBasisBuf.Slice(0, 4 * nullDim);
                nullBasis.Clear();
                int nb = 0;
                for (int freeC = 0; freeC < 4; freeC++)
                {
                    if (isPiv[freeC]) continue;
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
                            if (coeff == 0) continue;
                            anyNz = true;
                            for (int i = 0; i < 4; i++)
                                trialR[i * d + col] = (trialR[i * d + col] + coeff * nullBasis[4 * q + i]) % p;
                        }
                    if (!anyNz) continue;

                    // Reconstruct candidate 4x4 matrix L_t * trialR^T and ensure rank == d.
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int col = 0; col < d; col++) s += leftF[t][i * d + col] * trialR[j * d + col];
                            candMat[4 * i + j] = s % p;
                        }
                    if (MatrixRank4x4(candMat, p) != d) continue;

                    // Compute exact incremental delta on residual and target holes.
                    int deltaErr = 0, deltaHoles = 0;
                    for (int ia = 0; ia < 16; ia++)
                    {
                        int diffA = Mod(candMat[ia] - oldMat[ia], p);
                        if (diffA == 0) continue;
                        for (int ib = 0; ib < 16; ib++)
                        {
                            int bv = y[Width * t + 16 * bAxis + ib];
                            if (bv == 0) continue;
                            int ab = diffA * bv % p;
                            for (int ic = 0; ic < 16; ic++)
                            {
                                int cv = y[Width * t + 16 * cAxis + ic];
                                if (cv == 0) continue;
                                int deltaVal = ab * cv % p;
                                int id = Index47(chosenAxis, ia, 16 * ib + ic);
                                int oldR = res[id];
                                int newR = Mod(oldR - deltaVal, p);
                                int step = (newR != 0 ? 1 : 0) - (oldR != 0 ? 1 : 0);
                                if (step != 0)
                                {
                                    deltaErr += step;
                                    if (TargetTensor4[id] != 0) deltaHoles += step;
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
                            for (int col = 0; col < d; col++) s += leftF[t][i * d + col] * bestR[j * d + col];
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
                for (int r = 0; r < 4; r++) if (w[4 * r + c] != 0) { piv = r; break; }
                if (piv < 0) continue;
                int inv = Reciprocal(w[4 * piv + c], p);
                for (int r = 0; r < 4; r++) lTmp[4 * r + d] = w[4 * r + c];
                for (int j = 0; j < 4; j++) rTmp[4 * j + d] = w[4 * piv + j] * inv % p;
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
