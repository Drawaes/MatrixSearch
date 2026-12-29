using System.Numerics;

internal static unsafe partial class RankGpu
{
    internal sealed partial class LiveState
    {
        // Canonical 7-term Strassen decomposition of <2, 2, 2> in tr(U V W) convention:
        // '6' denotes -1 (mod p). Valid over Z and every prime field F_p.
        internal static readonly int[][] Strassen2x2Base =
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

        internal static int[]?[] BuildLockedMultiBlockMask48(ReadOnlySpan<int> blockIds)
        {
            var map = new int[]?[Width];
            foreach (int bid in blockIds)
            {
                if ((uint)bid >= 216) continue;
                var coords = BlockCoords216[bid];
                for (int a = 0; a < 3; a++)
                    foreach (int c in coords[a])
                        map[16 * a + c] = [];
            }
            return map;
        }

        internal static bool BlockHasFullLocalSpan(ReadOnlySpan<int> x, int p, int blockId)
        {
            var coords = BlockCoords216[blockId];
            int n = x.Length / Width;
            Span<int> actProds = stackalloc int[64];
            int ac = 0;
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
                if (ok) actProds[ac++] = t;
            }
            if (ac < 7) return false;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            Span<int> mat = stackalloc int[4 * 64];
            for (int a = 0; a < 3; a++)
            {
                var ca = coords[a];
                for (int idx = 0; idx < ac; idx++)
                {
                    int off = Width * actProds[idx] + 16 * a;
                    mat[idx] = Mod(x[off + ca[0]], p);
                    mat[ac + idx] = Mod(x[off + ca[1]], p);
                    mat[2 * ac + idx] = Mod(x[off + ca[2]], p);
                    mat[3 * ac + idx] = Mod(x[off + ca[3]], p);
                }
                int rk = 0;
                for (int col = 0; col < ac && rk < 4; col++)
                {
                    int piv = rk;
                    while (piv < 4 && mat[piv * ac + col] == 0) piv++;
                    if (piv == 4) continue;
                    if (piv != rk)
                        for (int j = col; j < ac; j++) (mat[rk * ac + j], mat[piv * ac + j]) = (mat[piv * ac + j], mat[rk * ac + j]);
                    int scale = inv[mat[rk * ac + col]];
                    for (int j = col + 1; j < ac; j++) mat[rk * ac + j] = mat[rk * ac + j] * scale % p;
                    for (int i = rk + 1; i < 4; i++)
                    {
                        int f = mat[i * ac + col];
                        if (f == 0) continue;
                        int mult = p - f;
                        for (int j = col + 1; j < ac; j++) mat[i * ac + j] = (mat[i * ac + j] + mult * mat[rk * ac + j]) % p;
                    }
                    rk++;
                }
                if (rk < 4) return false;
            }
            return true;
        }

        // Find missing standard basis coordinates in F_p^4 outside span{u_{b,r}^{(a)} : r in active}.
        private static int MissingLocalBasisCoords(ReadOnlySpan<int> y, int p, int blockId, int axis, ulong activeMask, Span<int> missingCoordsOut)
        {
            var ca = BlockCoords216[blockId][axis];
            int ac = BitOperations.PopCount(activeMask);
            if (ac == 0)
            {
                for (int h = 0; h < 4; h++) missingCoordsOut[h] = ca[h];
                return 4;
            }
            Span<int> rref = stackalloc int[4 * 4];
            rref.Clear();
            Span<bool> hasPiv = stackalloc bool[4];
            int rk = 0;
            for (ulong bits = activeMask; bits != 0 && rk < 4; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                int off = Width * t + 16 * axis;
                Span<int> v = [Mod(y[off + ca[0]], p), Mod(y[off + ca[1]], p), Mod(y[off + ca[2]], p), Mod(y[off + ca[3]], p)];
                for (int c = 0; c < 4; c++)
                {
                    if (!hasPiv[c] || v[c] == 0) continue;
                    int f = v[c];
                    for (int j = c; j < 4; j++) v[j] = Mod(v[j] - f * rref[4 * c + j], p);
                }
                for (int c = 0; c < 4; c++)
                {
                    if (v[c] == 0) continue;
                    int inv = Reciprocal(v[c], p);
                    for (int j = c; j < 4; j++) rref[4 * c + j] = v[j] * inv % p;
                    hasPiv[c] = true;
                    rk++;
                    break;
                }
            }
            int miss = 0;
            for (int h = 0; h < 4; h++)
                if (!hasPiv[h]) missingCoordsOut[miss++] = ca[h];
            return miss;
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

        // Restore FullFeasible (>=64 matrix-rank sums, (16,16,16) spans) without zeroing the recruited 2x2x2 block(s)
        // or disturbing any protected exact <2, 2, 2> block coordinates.
        private static void RestoreRankSumsOutsideBlock(int[] y, int p, int blockId, ulong protectedProducts, Random rng) =>
            RestoreRankSumsOutsideBlocks(y, p, [blockId], [], protectedProducts, rng);

        private static void RestoreRankSumsOutsideBlocks(int[] y, int p, ReadOnlySpan<int> targetBlocks,
            ReadOnlySpan<int> protectedExactBlocks, ulong protectedProducts, Random rng)
        {
            int n = y.Length / Width;
            Span<bool> inTarget = stackalloc bool[16];
            Span<bool> inExact = stackalloc bool[16];
            Span<bool> hasCol = stackalloc bool[16];
            for (int a = 0; a < 3; a++)
            {
                inTarget.Clear();
                inExact.Clear();
                for (int ti = 0; ti < targetBlocks.Length; ti++)
                {
                    int tb = targetBlocks[ti];
                    if ((uint)tb >= 216) continue;
                    var ca = BlockCoords216[tb][a];
                    for (int h = 0; h < 4; h++) inTarget[ca[h]] = true;
                }
                for (int ei = 0; ei < protectedExactBlocks.Length; ei++)
                {
                    int eb = protectedExactBlocks[ei];
                    if ((uint)eb >= 216) continue;
                    var ca = BlockCoords216[eb][a];
                    for (int h = 0; h < 4; h++) inExact[ca[h]] = true;
                }

                // First ensure global 16D leg span = 16 using unlocked coordinates outside protected exact blocks.
                hasCol.Clear();
                int legRk = LegColumnPivots(y, a, p, hasCol);
                if (legRk < 16)
                {
                    for (int col = 0; col < 16; col++)
                    {
                        if (hasCol[col] || inExact[col]) continue;
                        for (int t = n - 1; t >= 0; t--)
                        {
                            if (inTarget[col] && ((protectedProducts >> t) & 1UL) != 0) continue;
                            int pos = Width * t + 16 * a + col;
                            int oldV = y[pos];
                            y[pos] = (oldV + 1) % p;
                            if (y[pos] == 0) y[pos] = 1;
                            if (LegRank(y, a, p) > legRk)
                            {
                                legRk++;
                                break;
                            }
                            y[pos] = oldV;
                        }
                    }
                }

                int sum = AxisMatrixRankSum(y, a, p);
                if (sum >= 64) continue;

                int[] order = Enumerable.Range(0, n).ToArray();
                rng.Shuffle(order);
                foreach (int t in order)
                {
                    if (sum >= 64) break;
                    int off = Width * t + 16 * a;
                    int rkBefore = MatrixRank4x4(y.AsSpan(off, 16), p);
                    if (rkBefore >= 2) continue;
                    // Pick an off-exact (and off-target for protectedProducts) coordinate that increases 4x4 matrix rank.
                    for (int c = 0; c < 16; c++)
                    {
                        if (inExact[c]) continue;
                        if (inTarget[c] && ((protectedProducts >> t) & 1UL) != 0) continue;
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

        // Build one nonlinearly recruited seed for a deficient <2, 2, 2> block (either < 7 active products
        // or failing the 4D local leg-span / 16D local paired-rank check), simultaneously opening missing legs
        // and missing 4D subspace directions while returning the recruited product mask + spillover window.
        internal static bool TryCreateBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed, bool strassenMode,
            out int[] workX, out int blockId, out bool unappliedFrame, out ulong recruitedBlockMask, out int[] windowIds)
        {
            var rng = new Random(seed);
            int[] res0 = FieldResidual(sourceX, p);
            var sub = Evaluate216(sourceX, p, basisInv48, res0);
            bool spanOnlyMode = sub.DeficientBlocks == 0 || sub.MinActive >= 7;
            if (spanOnlyMode && sub.SpanDeficientBlocks == 0 && sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
            {
                bool cleanOrig = basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48) && (seed & 3) == 0;
                int[] cleanBase = cleanOrig ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
                int[]? cleanBasis = cleanOrig ? null : basisInv48;
                if (TryCompensatedCleanSwapPolish(cleanBase, p, cleanBasis, maxSteps: 24, rng, out int[] cleanPolished))
                    cleanBase = cleanPolished;
                int[] cRes = FieldResidual(cleanBase, p);
                int wClean = Math.Min(24, cleanBase.Length / Width);
                workX = cleanBase;
                blockId = 0;
                unappliedFrame = cleanOrig;
                recruitedBlockMask = 0;
                windowIds = SelectQuotientWindow(cleanBase, cRes, p, wClean, rng, out _);
                return windowIds.Length > 0;
            }

            bool wantOrig = spanOnlyMode ? sub.WorstSpanFromOriginalFrame : sub.WorstFromOriginalFrame;
            unappliedFrame = wantOrig && basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48);
            int[] baseX = unappliedFrame ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
            int[] baseRes = unappliedFrame ? FieldResidual(baseX, p) : res0;
            if (unappliedFrame)
                sub = Evaluate216SingleFrame(baseX, baseRes, fromOriginalFrame: false, p: p);

            if (spanOnlyMode && sub.SpanDeficientBlocks == 0)
            {
                // All 216 blocks already pass >=7 activity and 4D local spans: directly open zero coordinates
                // increasing deficient 16D paired ranks and >=8 local 2x2 matrix-rank sums in a private buffer,
                // then polish before returning an unlocked-target window.
                int[]? evalBasis = unappliedFrame ? null : basisInv48;
                bool enforceSums = strassenMode || sub.PairedDeficientBlocks == 0;
                if (!TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, [], enforceSums, 20, 36, rng,
                        out int[] yPair, out ulong pairEdited) &&
                    !TryApplyWitnessCoupledEscape(baseX, p, evalBasis, [], rng, out yPair, out int escProd))
                {
                    workX = sourceX;
                    blockId = 0;
                    unappliedFrame = false;
                    recruitedBlockMask = 0;
                    windowIds = [];
                    return false;
                }
                else if (pairEdited == 0 && !yPair.AsSpan().SequenceEqual(baseX))
                {
                    for (int t = 0; t < baseX.Length / Width; t++)
                        if (!yPair.AsSpan(Width * t, Width).SequenceEqual(baseX.AsSpan(Width * t, Width)))
                            pairEdited |= 1UL << t;
                }
                blockId = sub.WorstSpanBlock >= 0 ? sub.WorstSpanBlock : 0;
                int nPair = yPair.Length / Width;
                int[] pairRes = FieldResidual(yPair, p);
                int pairWinW = Math.Min(24, nPair);
                int[] pairQuot = SelectQuotientWindow(yPair, pairRes, p, pairWinW, rng, out _);
                var pairWinSet = new HashSet<int>(pairWinW);
                for (ulong b = pairEdited; b != 0 && pairWinSet.Count < Math.Min(12, pairWinW); b &= b - 1)
                    pairWinSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in pairQuot)
                {
                    if (pairWinSet.Count >= pairWinW) break;
                    pairWinSet.Add(t);
                }
                for (int t = 0; t < nPair && pairWinSet.Count < pairWinW; t++) pairWinSet.Add(t);
                workX = yPair;
                recruitedBlockMask = 0; // Keep repaired block editable for linear error cancellation while accept guards deficits.
                windowIds = [.. pairWinSet];
                return true;
            }

            if (spanOnlyMode)
            {
                if (sub.WorstSpanBlock < 0)
                {
                    workX = sourceX;
                    blockId = 0;
                    unappliedFrame = false;
                    recruitedBlockMask = 0;
                    windowIds = [];
                    return false;
                }
                blockId = sub.WorstSpanBlock;
                int nSpan = baseX.Length / Width;
                int[] ySpan = baseX.ToArray();
                ulong spanActive = sub.WorstSpanActiveMask;
                ulong redundantActive = spanActive & ~sub.WorstSpanCoLoopsMask;
                var coordsSpan = BlockCoords216[blockId];
                ulong spanTeam = spanActive;

                if (strassenMode && rng.Next(2) == 0)
                {
                    // Replace up to 7 active products (preferring redundant non-co-loops first) with a full-span gauged Strassen block.
                    var scheme = BuildGaugedStrassen2x2(blockId, p, rng);
                    var teamList = new List<int>(8);
                    for (ulong b = redundantActive; b != 0 && teamList.Count < 7; b &= b - 1)
                        teamList.Add(BitOperations.TrailingZeroCount(b));
                    for (ulong b = spanActive & ~redundantActive; b != 0 && teamList.Count < 7; b &= b - 1)
                        teamList.Add(BitOperations.TrailingZeroCount(b));
                    for (int sj = 0; sj < Math.Min(7, teamList.Count); sj++)
                    {
                        int t = teamList[sj];
                        for (int a = 0; a < 3; a++)
                            foreach (int c in coordsSpan[a])
                                ySpan[Width * t + 16 * a + c] = scheme[sj][16 * a + c];
                    }
                }
                else
                {
                    // Directly inject missing 4D basis coordinates onto redundant active products or newly opened outside donors,
                    // while leaving non-intersecting already-exact blocks undisturbed.
                    ulong exactTouchMask = 0;
                    for (int eb = 0; eb < 216; eb++)
                    {
                        if (eb == blockId) continue;
                        var ebc = BlockCoords216[eb];
                        bool isExact = true;
                        for (int i0 = 0; i0 < 4 && isExact; i0++)
                            for (int i1 = 0; i1 < 4 && isExact; i1++)
                                for (int i2 = 0; i2 < 4; i2++)
                                    if (baseRes[(ebc[0][i0] << 8) | (ebc[1][i1] << 4) | ebc[2][i2]] != 0) { isExact = false; break; }
                        if (!isExact) continue;
                        for (int t = 0; t < nSpan; t++)
                        {
                            bool actE = true;
                            for (int a = 0; a < 3; a++)
                            {
                                int off = Width * t + 16 * a;
                                if (ySpan[off + ebc[a][0]] == 0 && ySpan[off + ebc[a][1]] == 0 &&
                                    ySpan[off + ebc[a][2]] == 0 && ySpan[off + ebc[a][3]] == 0)
                                { actE = false; break; }
                            }
                            if (actE) exactTouchMask |= 1UL << t;
                        }
                    }

                    Span<int> missCoords = stackalloc int[4];
                    ulong used = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        int mCnt = MissingLocalBasisCoords(ySpan, p, blockId, a, spanTeam, missCoords);
                        for (int mi = 0; mi < mCnt; mi++)
                        {
                            int targetCoord = missCoords[mi];
                            // Prefer redundant active products not touching exact blocks, then outside donors not touching exact blocks.
                            ulong pref1 = redundantActive & ~used & ~exactTouchMask;
                            ulong pref2 = (~spanTeam & ((1UL << nSpan) - 1)) & ~used & ~exactTouchMask;
                            ulong pref3 = (redundantActive | (~spanTeam & ((1UL << nSpan) - 1))) & ~used;
                            ulong pool = pref1 != 0 ? pref1 : pref2 != 0 ? pref2 : pref3;
                            if (pool == 0) break;
                            int pick = rng.Next(BitOperations.PopCount(pool));
                            int chosen = -1;
                            for (ulong bits = pool; bits != 0; bits &= bits - 1)
                                if (pick-- == 0) { chosen = BitOperations.TrailingZeroCount(bits); break; }
                            if (chosen < 0) break;

                            ySpan[Width * chosen + 16 * a + targetCoord] = rng.Next(1, p);
                            for (int oa = 0; oa < 3; oa++)
                            {
                                if (oa == a) continue;
                                var ca = coordsSpan[oa];
                                int off = Width * chosen + 16 * oa;
                                if (ySpan[off + ca[0]] == 0 && ySpan[off + ca[1]] == 0 &&
                                    ySpan[off + ca[2]] == 0 && ySpan[off + ca[3]] == 0)
                                {
                                    int idx1 = rng.Next(4);
                                    ySpan[off + ca[idx1]] = rng.Next(1, p);
                                    if (rng.Next(2) == 0) ySpan[off + ca[idx1 ^ 3]] = rng.Next(1, p);
                                }
                            }
                            used |= 1UL << chosen;
                            spanTeam |= 1UL << chosen;
                        }
                    }
                    // If paired rank was deficient while 4D spans were already 4, perturb one redundant active product's 2x2 slice diagonally.
                    if (used == 0)
                    {
                        ulong pool = redundantActive != 0 ? redundantActive : spanActive;
                        if (pool != 0)
                        {
                            int pick = rng.Next(BitOperations.PopCount(pool));
                            int chosen = 0;
                            for (ulong bits = pool; bits != 0; bits &= bits - 1)
                                if (pick-- == 0) { chosen = BitOperations.TrailingZeroCount(bits); break; }
                            for (int a = 0; a < 3; a++)
                            {
                                var ca = coordsSpan[a];
                                int cIdx = rng.Next(4);
                                ySpan[Width * chosen + 16 * a + ca[cIdx]] = (ySpan[Width * chosen + 16 * a + ca[cIdx]] + rng.Next(1, p)) % p;
                            }
                        }
                    }
                }

                RestoreRankSumsOutsideBlock(ySpan, p, blockId, spanTeam, rng);
                int[] spanRes = FieldResidual(ySpan, p);
                int spanWinW = Math.Min(24, nSpan);
                int[] spanQuot = SelectQuotientWindow(ySpan, spanRes, p, spanWinW, rng, out _);
                var spanWinSet = new HashSet<int>(spanWinW);
                for (ulong b = spanTeam; b != 0 && spanWinSet.Count < Math.Min(12, spanWinW); b &= b - 1)
                    spanWinSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in spanQuot)
                {
                    if (spanWinSet.Count >= spanWinW) break;
                    spanWinSet.Add(t);
                }
                for (int t = 0; t < nSpan && spanWinSet.Count < spanWinW; t++) spanWinSet.Add(t);
                workX = ySpan;
                recruitedBlockMask = spanTeam;
                windowIds = [.. spanWinSet];
                return true;
            }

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

        // Simultaneous multi-block nonlinear reconstruction & exact-block-preserving intersecting repair:
        // recruits shared outside donors across 2-3 intersecting defective <2, 2, 2> blocks (and actively melts
        // frozen partial-identity cores when detected) while protecting already-exact <2, 2, 2> blocks.
        internal static bool TryCreateMultiBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed,
            out int[] workX, out int[] targetBlocks, out int[] protectedExactBlocks,
            out bool unappliedFrame, out ulong recruitedMask, out int[] windowIds)
        {
            var rng = new Random(seed);
            int[] res0 = FieldResidual(sourceX, p);
            var sub = Evaluate216(sourceX, p, basisInv48, res0);
            int n0 = sourceX.Length / Width;
            if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
            {
                bool cleanOrig = basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48) && (seed & 3) == 0;
                int[] cleanBase = cleanOrig ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
                int[]? cleanBasis = cleanOrig ? null : basisInv48;
                int initCleanErr = (cleanOrig ? FieldResidual(cleanBase, p) : res0).Count(v => v != 0);
                bool movedClean = TryCompensatedCleanSwapPolish(cleanBase, p, cleanBasis, maxSteps: 28, rng, out int[] swappedClean);
                int swappedErr = movedClean ? FieldResidual(swappedClean, p).Count(v => v != 0) : initCleanErr;
                int[] nlWin = [];
                // Preserve strict 0/0/0/0 error reductions from compensated polish immediately instead of overwriting
                // them with an uphill nonlinear step; when at a swap plateau, alternate 50/50 between unperturbed
                // 4-pass 24-product 0/0/0/0-guarded CUDA descent and low-collateral 2-4 product nonlinear witness repair.
                if (swappedErr >= initCleanErr && (seed & 1) == 1 &&
                    TryMultiProductNonlinearRepair(movedClean ? swappedClean : cleanBase, p, cleanBasis, [], rng,
                        out int[] nlClean, out _, out nlWin, out _, out _))
                {
                    swappedClean = nlClean;
                    movedClean = true;
                }
                int[] outClean = movedClean ? swappedClean : cleanBase;
                if (nlWin.Length == 0)
                {
                    int[] cRes = FieldResidual(outClean, p);
                    int wClean = Math.Min(24, n0);
                    nlWin = SelectQuotientWindow(outClean, cRes, p, wClean, rng, out _);
                }
                workX = outClean;
                targetBlocks = [0, 215];
                protectedExactBlocks = [];
                unappliedFrame = cleanOrig;
                recruitedMask = 0;
                windowIds = nlWin;
                return nlWin.Length > 0;
            }

            // Simultaneous 4-criterion lower-rank structural optimizer (activity + 4D span + 16D paired rank + >=8 local rank sums):
            // allows lower ranks (40..45) to improve all four local laws jointly in a private buffer with compensated 2-coordinate swaps.
            if (n0 <= 45 && (seed & 1) == 1 &&
                (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48)) &&
                TrySimultaneousFourLawGrowAndSwap(sourceX, p, basisInv48, maxGrowSteps: 28, maxSwapSteps: 24, rng,
                    out int[] jointFourX, out ulong jointEditMask))
            {
                int[] jfRes = FieldResidual(jointFourX, p);
                int jfWinW = Math.Min(24, n0);
                int[] jfQuot = SelectQuotientWindow(jointFourX, jfRes, p, jfWinW, rng, out _);
                var jfSet = new HashSet<int>(jfWinW);
                for (ulong b = jointEditMask; b != 0 && jfSet.Count < Math.Min(12, jfWinW); b &= b - 1)
                    jfSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in jfQuot)
                {
                    if (jfSet.Count >= jfWinW) break;
                    jfSet.Add(t);
                }
                for (int t = 0; t < n0 && jfSet.Count < jfWinW; t++) jfSet.Add(t);
                int pBlk = sub.DeficientBlocks > 0 ? Math.Max(0, sub.WorstBlock) : Math.Max(0, sub.WorstSpanBlock);
                int sBlk = (pBlk + 1) % 216;
                workX = jointFourX;
                targetBlocks = [pBlk, sBlk];
                protectedExactBlocks = [];
                unappliedFrame = false;
                recruitedMask = 0;
                windowIds = [.. jfSet];
                return true;
            }

            bool wantOrig = (sub.DeficientBlocks > 0 ? sub.WorstFromOriginalFrame : sub.WorstSpanFromOriginalFrame) &&
                basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48);
            unappliedFrame = wantOrig;
            int[] baseX = wantOrig ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
            int[] baseRes = wantOrig ? FieldResidual(baseX, p) : res0;
            if (wantOrig)
                sub = Evaluate216SingleFrame(baseX, baseRes, fromOriginalFrame: false, p: p);

            int n = baseX.Length / Width;
            int primaryBlock = sub.DeficientBlocks > 0 ? sub.WorstBlock : sub.WorstSpanBlock;
            if (primaryBlock < 0) primaryBlock = 0;
            var (pm0, pm1, pm2) = BlockMaskTriples216[primaryBlock];

            // Partition all 216 blocks into exact blocks and defective blocks, finding defective neighbors sharing >=1 leg submatrix
            // (or coordinate overlap / fallback defective blocks when >= 2 defective blocks exist).
            var exactList = new List<int>(64);
            var defectiveNeighbors = new List<(int BlockId, int SharedSubmatrices, int SharedCoords, int DeficitScore)>(64);
            var activeMasks216 = new ulong[216];
            Span<int> invLocal = stackalloc int[p];
            for (int v = 1; v < p; v++) invLocal[v] = Reciprocal(v, p);
            Span<int> actBuf = stackalloc int[64];
            Span<int> pairBuf = stackalloc int[16 * 64];

            for (int b = 0; b < 216; b++)
            {
                var bc = BlockCoords216[b];
                ulong act = 0;
                int ac = 0;
                for (int t = 0; t < n; t++)
                {
                    bool ok = true;
                    for (int a = 0; a < 3; a++)
                    {
                        int off = Width * t + 16 * a;
                        if (baseX[off + bc[a][0]] == 0 && baseX[off + bc[a][1]] == 0 &&
                            baseX[off + bc[a][2]] == 0 && baseX[off + bc[a][3]] == 0)
                        { ok = false; break; }
                    }
                    if (ok) { act |= 1UL << t; actBuf[ac++] = t; }
                }
                activeMasks216[b] = act;

                bool isExact = true;
                for (int i0 = 0; i0 < 4 && isExact; i0++)
                    for (int i1 = 0; i1 < 4 && isExact; i1++)
                        for (int i2 = 0; i2 < 4; i2++)
                            if (baseRes[(bc[0][i0] << 8) | (bc[1][i1] << 4) | bc[2][i2]] != 0) { isExact = false; break; }
                if (isExact)
                {
                    exactList.Add(b);
                    continue;
                }
                if (b == primaryBlock) continue;
                int cnt = ac;
                bool spanOk = cnt >= 7 && BlockHasFullLocalSpan(baseX, p, b);
                bool pairedOk = cnt >= 7;
                if (pairedOk)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                        var cb = bc[bAx];
                        var cc = bc[cAx];
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int offB = Width * actBuf[idx] + 16 * bAx;
                            int offC = Width * actBuf[idx] + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(baseX[offB + cb[j]], p);
                                int rBase = (4 * j) * ac + idx;
                                pairBuf[rBase] = bv * Mod(baseX[offC + cc[0]], p) % p;
                                pairBuf[rBase + ac] = bv * Mod(baseX[offC + cc[1]], p) % p;
                                pairBuf[rBase + 2 * ac] = bv * Mod(baseX[offC + cc[2]], p) % p;
                                pairBuf[rBase + 3 * ac] = bv * Mod(baseX[offC + cc[3]], p) % p;
                            }
                        }
                        if (PairedRankCap7WithCoLoops(pairBuf.Slice(0, 16 * ac), ac, p, invLocal, actBuf.Slice(0, ac), out _) < 7)
                        {
                            pairedOk = false;
                            break;
                        }
                    }
                }
                bool rankSumOk = cnt >= 7;
                if (rankSumOk)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = bc[a];
                        int sigma = 0;
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int off = Width * actBuf[idx] + 16 * a;
                            int det2 = (Mod(baseX[off + ca[0]], p) * Mod(baseX[off + ca[3]], p) -
                                Mod(baseX[off + ca[1]], p) * Mod(baseX[off + ca[2]], p)) % p;
                            sigma += det2 == 0 ? 1 : 2;
                        }
                        if (sigma < 8) { rankSumOk = false; break; }
                    }
                }
                if (cnt < 7 || !spanOk || !pairedOk || !rankSumOk)
                {
                    var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                    int sharedSub = (bm0 == pm0 ? 1 : 0) + (bm1 == pm1 ? 1 : 0) + (bm2 == pm2 ? 1 : 0);
                    int sharedCoord = BitOperations.PopCount((uint)(SubmatrixMasks36[bm0] & SubmatrixMasks36[pm0])) +
                        BitOperations.PopCount((uint)(SubmatrixMasks36[bm1] & SubmatrixMasks36[pm1])) +
                        BitOperations.PopCount((uint)(SubmatrixMasks36[bm2] & SubmatrixMasks36[pm2]));
                    int defScore = 16 * Math.Max(0, 7 - cnt) + (spanOk ? 0 : 6) + (pairedOk ? 0 : 3) + (rankSumOk ? 0 : 2);
                    defectiveNeighbors.Add((b, sharedSub, sharedCoord, defScore));
                }
            }

            // When only 1 block remains defective solely on paired-rank or local-rank-sum (all 216 blocks pass activity & span),
            // pair primaryBlock with an intersecting inexact neighbor so multi-block paired/rank-sum repair can still run.
            if (defectiveNeighbors.Count == 0 && sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0)
            {
                for (int b = 0; b < 216; b++)
                {
                    if (b == primaryBlock || exactList.Contains(b)) continue;
                    var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                    int sharedSub = (bm0 == pm0 ? 1 : 0) + (bm1 == pm1 ? 1 : 0) + (bm2 == pm2 ? 1 : 0);
                    if (sharedSub > 0)
                    {
                        defectiveNeighbors.Add((b, sharedSub, 4 * sharedSub, 1));
                        break;
                    }
                }
            }

            // Genuinely multi-block mode requires at least 2 defective blocks; single-defective-block candidates route to single-block recruitment.
            if (defectiveNeighbors.Count == 0)
            {
                workX = sourceX;
                targetBlocks = [];
                protectedExactBlocks = [];
                unappliedFrame = false;
                recruitedMask = 0;
                windowIds = [];
                return false;
            }

            var orderedNeighbors = defectiveNeighbors
                .OrderByDescending(x => x.SharedSubmatrices)
                .ThenByDescending(x => x.SharedCoords)
                .ThenByDescending(x => x.DeficitScore + rng.Next(5))
                .ToList();

            var keptExact = new List<int>(8);
            void CollectDisjointExact(List<int> targets)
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
                        if (keptExact.Count >= 4) break;
                    }
                }
            }

            // Pick 2 to 3 intersecting defective targets; when the parent already has exact <2,2,2> blocks,
            // avoid adding a 3rd target (or conflicting 2nd target) whose submatrix union leaves zero disjoint exact blocks.
            var chosenTargets = new List<int>(3) { primaryBlock };
            foreach (var nb in orderedNeighbors.Take(2))
                chosenTargets.Add(nb.BlockId);
            CollectDisjointExact(chosenTargets);
            if (exactList.Count > 0 && keptExact.Count == 0)
            {
                if (chosenTargets.Count == 3)
                {
                    chosenTargets.RemoveAt(2);
                    CollectDisjointExact(chosenTargets);
                }
                if (keptExact.Count == 0)
                {
                    foreach (var nb in orderedNeighbors)
                    {
                        chosenTargets.Clear();
                        chosenTargets.Add(primaryBlock);
                        chosenTargets.Add(nb.BlockId);
                        CollectDisjointExact(chosenTargets);
                        if (keptExact.Count > 0) break;
                    }
                    if (keptExact.Count == 0)
                    {
                        chosenTargets.Clear();
                        chosenTargets.Add(primaryBlock);
                        chosenTargets.Add(orderedNeighbors[0].BlockId);
                    }
                }
            }

            int[] exactTouch = new int[n];
            foreach (int eb in exactList)
                for (ulong bits = activeMasks216[eb]; bits != 0; bits &= bits - 1)
                    exactTouch[BitOperations.TrailingZeroCount(bits)]++;

            // Prioritize frozen-core products if stuck on a 42-product partial-identity core, while minimizing exact-block disruption.
            var (frozenCore, frozenNeed) = DetectPartialAncestorConstraint(baseX, p, null);
            int[] y = baseX.ToArray();
            ulong teamMask = 0;
            Span<int> missCoords = stackalloc int[4];

            foreach (int tb in chosenTargets)
            {
                var coords = BlockCoords216[tb];
                ulong curAct = 0;
                for (int t = 0; t < n; t++)
                {
                    bool ok = true;
                    for (int a = 0; a < 3; a++)
                    {
                        int off = Width * t + 16 * a;
                        if (y[off + coords[a][0]] == 0 && y[off + coords[a][1]] == 0 &&
                            y[off + coords[a][2]] == 0 && y[off + coords[a][3]] == 0)
                        { ok = false; break; }
                    }
                    if (ok) curAct |= 1UL << t;
                }

                int deficit = Math.Max(0, 7 - BitOperations.PopCount(curAct));
                int[] donorOrder = Enumerable.Range(0, n)
                    .Where(t => ((curAct >> t) & 1UL) == 0)
                    .OrderByDescending(t =>
                    {
                        int legsOnTb = 0;
                        for (int a = 0; a < 3; a++)
                        {
                            int off = Width * t + 16 * a;
                            if (y[off + coords[a][0]] != 0 || y[off + coords[a][1]] != 0 ||
                                y[off + coords[a][2]] != 0 || y[off + coords[a][3]] != 0)
                                legsOnTb++;
                        }
                        int coreBonus = frozenNeed > 0 && ((frozenCore >> t) & 1UL) != 0 ? 18 : 0;
                        int sharedTeamBonus = ((teamMask >> t) & 1UL) != 0 ? 14 : 0;
                        return 12 * legsOnTb + coreBonus + sharedTeamBonus - 6 * exactTouch[t] + rng.Next(9);
                    })
                    .ToArray();

                int recruited = 0;
                for (int di = 0; di < donorOrder.Length && recruited < deficit; di++)
                {
                    int t = donorOrder[di];
                    for (int a = 0; a < 3; a++)
                    {
                        int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                        int off = Width * t + 16 * a;
                        bool hasLeg = y[off + coords[a][0]] != 0 || y[off + coords[a][1]] != 0 ||
                            y[off + coords[a][2]] != 0 || y[off + coords[a][3]] != 0;
                        if (!hasLeg)
                        {
                            int cOpen = mCnt > 0 ? missCoords[0] : coords[a][rng.Next(4)];
                            y[off + cOpen] = rng.Next(1, p);
                            int cDiag = coords[a][(Array.IndexOf(coords[a], cOpen) ^ 3) & 3];
                            if (rng.Next(2) == 0) y[off + cDiag] = rng.Next(1, p);
                        }
                    }
                    curAct |= 1UL << t;
                    teamMask |= 1UL << t;
                    recruited++;
                }

                // Restore full 4D local span across all 3 legs of tb.
                for (int a = 0; a < 3; a++)
                {
                    int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                    for (int mi = 0; mi < mCnt; mi++)
                    {
                        int cMiss = missCoords[mi];
                        int chosen = donorOrder.FirstOrDefault(t => ((teamMask >> t) & 1UL) == 0, -1);
                        if (chosen < 0)
                        {
                            // Fall back to least-exact-touching active product on tb.
                            int bestAct = -1, bestEt = int.MaxValue;
                            for (ulong bits = curAct; bits != 0; bits &= bits - 1)
                            {
                                int candT = BitOperations.TrailingZeroCount(bits);
                                if (exactTouch[candT] < bestEt) { bestEt = exactTouch[candT]; bestAct = candT; }
                            }
                            chosen = bestAct;
                        }
                        if (chosen < 0) break;
                        y[Width * chosen + 16 * a + cMiss] = rng.Next(1, p);
                        for (int oa = 0; oa < 3; oa++)
                        {
                            if (oa == a) continue;
                            int off = Width * chosen + 16 * oa;
                            if (y[off + coords[oa][0]] == 0 && y[off + coords[oa][1]] == 0 &&
                                y[off + coords[oa][2]] == 0 && y[off + coords[oa][3]] == 0)
                            {
                                y[off + coords[oa][rng.Next(4)]] = rng.Next(1, p);
                            }
                        }
                        curAct |= 1UL << chosen;
                        teamMask |= 1UL << chosen;
                    }
                }
                teamMask |= curAct;
            }

            // Re-verify all chosenTargets simultaneously: if modifying a shared submatrix on a later target
            // collapsed an earlier target's 4D leg span, restore the missing basis vector on a product not needed
            // as a sole pivot on the other target blocks (never touching keptExact coordinates, which are disjoint).
            int[] targetArr = [.. chosenTargets];
            int[] keptArr = [.. keptExact];

            // Fast path for candidates already passing all 216 activity and 4D span checks (such as the R46 span-passing frontier):
            // directly open zero coordinates reducing deficient 16D paired-column ranks and >=8 local 2x2 matrix-rank sums
            // in a private working buffer (allowing temporary residual excursions above BlockErrorCeiling before constrained descent),
            // optionally followed by a coupled 2-leg Jacobian-witness escape, while keeping target blocks unlocked for GPU sweeps.
            if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0)
            {
                int[]? evalBasis = wantOrig ? null : basisInv48;
                bool enforceSums = (seed & 3) != 0 || sub.PairedDeficientBlocks == 0;
                bool openedAny = TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, keptArr, enforceSums,
                    maxOpenSteps: 20, maxPolishSteps: 36, rng, out int[] yPaired, out ulong editedProds);
                if (!openedAny && keptArr.Length > 0)
                {
                    // Retry without exact-block locks and filter keptArr afterward if disjoint locks blocked every opening.
                    openedAny = TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, [], enforceSums,
                        maxOpenSteps: 20, maxPolishSteps: 36, rng, out yPaired, out editedProds);
                    if (openedAny)
                        keptArr = keptArr.Where(eb => BlocksAreExact(yPaired, p, [eb])).ToArray();
                }
                if ((seed & 1) == 1 || !openedAny)
                {
                    if (TryMultiProductNonlinearRepair(openedAny ? yPaired : baseX, p, evalBasis, keptArr, rng,
                        out int[] yMultiNl, out ulong nlProds, out _, out _, out _))
                    {
                        yPaired = yMultiNl;
                        editedProds |= nlProds;
                        openedAny = true;
                    }
                    else if (TryApplyWitnessCoupledEscape(openedAny ? yPaired : baseX, p, evalBasis, keptArr, rng,
                        out int[] yEsc, out int escProd))
                    {
                        yPaired = yEsc;
                        editedProds |= 1UL << escProd;
                        openedAny = true;
                    }
                }
                if (openedAny)
                {
                    var postSub = Evaluate216(yPaired, p, evalBasis);
                    if (postSub.DeficientBlocks == 0 && postSub.SpanDeficientBlocks == 0 &&
                        postSub.PairedDeficientBlocks == 0 && postSub.LocalRankSumDeficientBlocks == 0 &&
                        TryCompensatedCleanSwapPolish(yPaired, p, evalBasis, maxSteps: 20, rng, out int[] ySwapped))
                    {
                        yPaired = ySwapped;
                    }
                }
                if (!openedAny || yPaired.AsSpan().SequenceEqual(baseX))
                {
                    workX = sourceX;
                    targetBlocks = [];
                    protectedExactBlocks = [];
                    unappliedFrame = false;
                    recruitedMask = 0;
                    windowIds = [];
                    return false;
                }
                if (keptArr.Length > 0 && !BlocksAreExact(yPaired, p, keptArr))
                    keptArr = keptArr.Where(eb => BlocksAreExact(yPaired, p, [eb])).ToArray();

                int[] pairSpillRes = FieldResidual(yPaired, p);
                int pairWinW = Math.Min(24, n);
                int[] pairQuotWin = SelectQuotientWindow(yPaired, pairSpillRes, p, pairWinW, rng, out _);
                var pairWinSet = new HashSet<int>(pairWinW);
                for (ulong b = editedProds; b != 0 && pairWinSet.Count < Math.Min(14, pairWinW); b &= b - 1)
                    pairWinSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in pairQuotWin)
                {
                    if (pairWinSet.Count >= pairWinW) break;
                    pairWinSet.Add(t);
                }
                for (int t = 0; t < n && pairWinSet.Count < pairWinW; t++) pairWinSet.Add(t);

                workX = yPaired;
                targetBlocks = targetArr;
                protectedExactBlocks = keptArr;
                recruitedMask = 0; // Lock only protectedExactBlocks so GPU linear sweeps can optimize target-block entries.
                windowIds = [.. pairWinSet];
                return true;
            }

            RestoreRankSumsOutsideBlocks(y, p, targetArr, keptArr, teamMask, rng);
            Span<int> tbActProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> oProds = stackalloc int[64];
            for (int pass = 0; pass < 3; pass++)
            {
                bool allTargetsFull = true;
                foreach (int tb in targetArr)
                {
                    if (BlockHasFullLocalSpan(y, p, tb)) continue;
                    allTargetsFull = false;
                    var coords = BlockCoords216[tb];
                    ulong curAct = 0;
                    int tbAc = 0;
                    for (int t = 0; t < n; t++)
                    {
                        bool ok = true;
                        for (int a = 0; a < 3; a++)
                        {
                            int off = Width * t + 16 * a;
                            if (y[off + coords[a][0]] == 0 && y[off + coords[a][1]] == 0 &&
                                y[off + coords[a][2]] == 0 && y[off + coords[a][3]] == 0)
                            { ok = false; break; }
                        }
                        if (ok) { curAct |= 1UL << t; tbActProds[tbAc++] = t; }
                    }
                    for (int a = 0; a < 3; a++)
                    {
                        int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                        if (mCnt == 0) continue;
                        ulong coLoopsUnion = 0;
                        foreach (int otherTb in targetArr)
                        {
                            var oca = BlockCoords216[otherTb][a];
                            int oAc = 0;
                            for (int t = 0; t < n; t++)
                            {
                                bool ok = true;
                                for (int oa = 0; oa < 3; oa++)
                                {
                                    int off = Width * t + 16 * oa;
                                    var ocb = BlockCoords216[otherTb][oa];
                                    if (y[off + ocb[0]] == 0 && y[off + ocb[1]] == 0 &&
                                        y[off + ocb[2]] == 0 && y[off + ocb[3]] == 0)
                                    { ok = false; break; }
                                }
                                if (ok) oProds[oAc++] = t;
                            }
                            if (oAc == 0) continue;
                            for (int idx = 0; idx < oAc; idx++)
                            {
                                int off = Width * oProds[idx] + 16 * a;
                                legMat[idx] = Mod(y[off + oca[0]], p);
                                legMat[oAc + idx] = Mod(y[off + oca[1]], p);
                                legMat[2 * oAc + idx] = Mod(y[off + oca[2]], p);
                                legMat[3 * oAc + idx] = Mod(y[off + oca[3]], p);
                            }
                            Rank4WithCoLoops(legMat.Slice(0, 4 * oAc), oAc, p, invLocal, oProds.Slice(0, oAc), out ulong cl);
                            coLoopsUnion |= cl;
                        }
                        for (int mi = 0; mi < mCnt; mi++)
                        {
                            int cMiss = missCoords[mi];
                            ulong safeAct = curAct & ~coLoopsUnion;
                            ulong safeOut = (~curAct & ((1UL << n) - 1)) & ~coLoopsUnion;
                            ulong pool = safeAct != 0 ? safeAct : safeOut != 0 ? safeOut : (~coLoopsUnion & ((1UL << n) - 1));
                            if (pool == 0) break;
                            int chosen = BitOperations.TrailingZeroCount(pool);
                            y[Width * chosen + 16 * a + cMiss] = (y[Width * chosen + 16 * a + cMiss] + 1) % p;
                            if (y[Width * chosen + 16 * a + cMiss] == 0) y[Width * chosen + 16 * a + cMiss] = 1;
                            for (int oa = 0; oa < 3; oa++)
                            {
                                if (oa == a) continue;
                                int off = Width * chosen + 16 * oa;
                                if (y[off + coords[oa][0]] == 0 && y[off + coords[oa][1]] == 0 &&
                                    y[off + coords[oa][2]] == 0 && y[off + coords[oa][3]] == 0)
                                    y[off + coords[oa][0]] = 1;
                            }
                            curAct |= 1UL << chosen;
                            teamMask |= 1UL << chosen;
                            coLoopsUnion |= 1UL << chosen;
                        }
                    }
                }
                if (allTargetsFull) break;
            }

            if (!FullFeasible(y, p))
                RestoreRankSumsOutsideBlocks(y, p, targetArr, keptArr, teamMask, rng);
            if (!targetArr.All(tb => ActiveProductsOnBlock(y, tb) >= 7 && BlockHasFullLocalSpan(y, p, tb)))
            {
                workX = sourceX;
                targetBlocks = [];
                protectedExactBlocks = [];
                unappliedFrame = false;
                recruitedMask = 0;
                windowIds = [];
                return false;
            }
            if (keptArr.Length > 0 && !BlocksAreExact(y, p, keptArr))
                keptArr = keptArr.Where(eb => BlocksAreExact(y, p, [eb])).ToArray();

            int[] spillRes = FieldResidual(y, p);
            int winWidth = Math.Min(24, n);
            int[] quotWin = SelectQuotientWindow(y, spillRes, p, winWidth, rng, out _);
            var winSet = new HashSet<int>(winWidth);
            for (ulong b = teamMask; b != 0 && winSet.Count < Math.Min(16, winWidth); b &= b - 1)
                winSet.Add(BitOperations.TrailingZeroCount(b));
            if (frozenNeed > 0)
            {
                for (ulong b = frozenCore & ~teamMask; b != 0 && winSet.Count < Math.Min(18, winWidth); b &= b - 1)
                {
                    int t = BitOperations.TrailingZeroCount(b);
                    if (rng.Next(3) == 0) winSet.Add(t);
                }
            }
            foreach (int t in quotWin)
            {
                if (winSet.Count >= winWidth) break;
                winSet.Add(t);
            }
            for (int t = 0; t < n && winSet.Count < winWidth; t++) winSet.Add(t);

            workX = y;
            targetBlocks = targetArr;
            protectedExactBlocks = keptArr;
            recruitedMask = teamMask;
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

        // Summed 16D paired-column rank deficit (7 - rho_{b,a}) plus optional >=8 local 2x2 matrix-rank-sum deficit
        // across all 3 modes of a single <2, 2, 2> block.
        internal static int BlockPairedAndRankSumDeficit(ReadOnlySpan<int> x, int p, int block, bool includeRankSums, ReadOnlySpan<int> inv)
        {
            Span<int> active = stackalloc int[64];
            Span<int> mat = stackalloc int[1024];
            Span<int> sr = stackalloc int[3];
            sr.Clear();
            var coords = BlockCoords216[block];
            int n = x.Length / Width;
            int m = 0;
            for (int t = 0; t < n; t++)
            {
                int a = 0;
                for (; a < 3; a++)
                {
                    int h = Width * t + 16 * a;
                    var bc = coords[a];
                    if (x[h + bc[0]] == 0 && x[h + bc[1]] == 0 && x[h + bc[2]] == 0 && x[h + bc[3]] == 0)
                        break;
                }
                if (a < 3) continue;
                active[m++] = t;
                if (includeRankSums)
                {
                    for (a = 0; a < 3; a++)
                    {
                        int h = Width * t + 16 * a;
                        var bc = coords[a];
                        int det2 = (Mod(x[h + bc[0]], p) * Mod(x[h + bc[3]], p) -
                            Mod(x[h + bc[1]], p) * Mod(x[h + bc[2]], p)) % p;
                        sr[a] += det2 == 0 ? 1 : 2;
                    }
                }
            }
            if (m < 7) return 21 + 3 * (7 - m);
            int dr = 0;
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                var cb = coords[b];
                var cc = coords[c];
                for (int i = 0; i < m; i++)
                {
                    int offB = Width * active[i] + 16 * b, offC = Width * active[i] + 16 * c;
                    for (int j = 0; j < 4; j++)
                    {
                        int bv = Mod(x[offB + cb[j]], p);
                        int rBase = (4 * j) * m + i;
                        mat[rBase] = bv * Mod(x[offC + cc[0]], p) % p;
                        mat[rBase + m] = bv * Mod(x[offC + cc[1]], p) % p;
                        mat[rBase + 2 * m] = bv * Mod(x[offC + cc[2]], p) % p;
                        mat[rBase + 3 * m] = bv * Mod(x[offC + cc[3]], p) % p;
                    }
                }
                dr += 7 - PairedRankCap7WithCoLoops(mat.Slice(0, 16 * m), m, p, inv, active.Slice(0, m), out _);
                if (includeRankSums) dr += Math.Max(0, 8 - sr[a]);
            }
            return dr;
        }

        // Exact O(16^2) incremental tensor-error change when x[coordIdx] is replaced by newVal (mod p).
        internal static int SingleCoordErrorDelta(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> res, int coordIdx, int newVal)
        {
            int oldVal = Mod(x[coordIdx], p);
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0) return 0;
            int a = coordIdx % Width / 16, i = coordIdx % 16, baseT = coordIdx / Width * Width;
            int offB = baseT + 16 * ((a + 1) % 3), offC = baseT + 16 * ((a + 2) % 3);
            int effect = 0;
            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0) continue;
                int u = bv * diff % p;
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0) continue;
                    int e = Mod(res[Index47(a, i, (j << 4) | k)], p);
                    effect += e == 0 ? 1 : (e - u * cv) % p == 0 ? -1 : 0;
                }
            }
            return effect;
        }

        internal static void ApplySingleCoordResidualDelta(ReadOnlySpan<int> x, int p, Span<int> res, int coordIdx, int oldVal, int newVal)
        {
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0) return;
            int a = coordIdx % Width / 16, i = coordIdx % 16, baseT = coordIdx / Width * Width;
            int offB = baseT + 16 * ((a + 1) % 3), offC = baseT + 16 * ((a + 2) % 3);
            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0) continue;
                int u = bv * diff % p;
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0) continue;
                    int idx = Index47(a, i, (j << 4) | k);
                    res[idx] = Mod(res[idx] - u * cv, p);
                }
            }
        }

        // Direct nonlinear opener + private-buffer constrained descent for candidates whose 216 <2,2,2> blocks
        // pass activity (>=7) and 4D local spans (=4) yet fail 16D paired-column ranks (>=7) or >=8 local 2x2 rank sums.
        // Operates in a private buffer so transient residual increases above BlockErrorCeiling can descend before archiving.
        internal static bool TryOpenPairedAndRankSumDeficits(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks,
            bool includeRankSums, int maxOpenSteps, int maxPolishSteps, Random rng,
            out int[] repairedX, out ulong editedProdsMask)
        {
            repairedX = baseX;
            editedProdsMask = 0;
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0) return false;

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            for (int ei = 0; ei < lockedExactBlocks.Length; ei++)
            {
                int eb = lockedExactBlocks[ei];
                if ((uint)eb >= 216) continue;
                var ebc = BlockCoords216[eb];
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 4; h++)
                        lockedCol48[16 * a + ebc[a][h]] = true;
            }

            Evaluate216FastGate(baseX, p, evalBasis, out int initDef, out int initSpan);
            int[] y = baseX.ToArray();
            var badList = new List<int>(32);
            var candIds = new HashSet<int>();
            var edits = new List<(double Score, int Delta, int Id, int Val)>(256);
            bool anyChanged = false;

            for (int it = 0; it < maxOpenSteps; it++)
            {
                badList.Clear();
                int totalNeed = 0;
                for (int b = 0; b < 216; b++)
                {
                    int nd = BlockPairedAndRankSumDeficit(y, p, b, includeRankSums, inv);
                    if (nd > 0)
                    {
                        badList.Add(b);
                        totalNeed += nd;
                    }
                }
                if (badList.Count == 0) break;

                int[] res = FieldResidual(y, p);
                candIds.Clear();
                foreach (int b in badList)
                {
                    var bc = BlockCoords216[b];
                    for (int a = 0; a < 3; a++)
                    {
                        int l = (a + 1) % 3, r = (a + 2) % 3;
                        var cl = bc[l];
                        var cr = bc[r];
                        var ca = bc[a];
                        for (int h = 0; h < y.Length; h += Width)
                        {
                            if (y[h + 16 * l + cl[0]] == 0 && y[h + 16 * l + cl[1]] == 0 &&
                                y[h + 16 * l + cl[2]] == 0 && y[h + 16 * l + cl[3]] == 0)
                                continue;
                            if (y[h + 16 * r + cr[0]] == 0 && y[h + 16 * r + cr[1]] == 0 &&
                                y[h + 16 * r + cr[2]] == 0 && y[h + 16 * r + cr[3]] == 0)
                                continue;
                            for (int hi = 0; hi < 4; hi++)
                            {
                                int col48 = 16 * a + ca[hi];
                                if (!lockedCol48[col48] && y[h + col48] == 0)
                                    candIds.Add(h + col48);
                            }
                        }
                    }
                }
                if (candIds.Count == 0) break;

                edits.Clear();
                foreach (int id in candIds)
                {
                    for (int v = 1; v < p; v++)
                    {
                        int de = SingleCoordErrorDelta(y, p, res, id, v);
                        if (de > 28) continue;
                        y[id] = v;
                        int remOnBad = 0;
                        foreach (int b in badList)
                            remOnBad += BlockPairedAndRankSumDeficit(y, p, b, includeRankSums, inv);
                        y[id] = 0;
                        int gain = totalNeed - remOnBad;
                        if (gain > 0)
                            edits.Add(((de + 0.5 + 0.12 * rng.NextDouble()) / gain, de, id, v));
                    }
                }
                if (edits.Count == 0) break;
                edits.Sort();

                bool stepAccepted = false;
                foreach (var e in edits)
                {
                    int[] nextY = y.ToArray();
                    nextY[e.Id] = e.Val;
                    if (!FullFeasible(nextY, p)) continue;
                    Evaluate216FastGate(nextY, p, evalBasis, out int dOut, out int sOut);
                    if (dOut > initDef || sOut > initSpan) continue;
                    int nextNeed = 0;
                    for (int b = 0; b < 216; b++)
                        nextNeed += BlockPairedAndRankSumDeficit(nextY, p, b, includeRankSums, inv);
                    if (nextNeed >= totalNeed) continue;
                    y = nextY;
                    editedProdsMask |= 1UL << (e.Id / Width);
                    anyChanged = true;
                    stepAccepted = true;
                    break;
                }
                if (!stepAccepted) break;
            }

            if (!anyChanged) return false;

            // Private-buffer constrained single-coordinate descent: recover from transient residual increases
            // while holding the improved activity, 4D span, 16D paired-rank, and local rank-sum counts non-regressing.
            var curSub = Evaluate216(y, p, evalBasis);
            int capDef = curSub.DeficientBlocks;
            int capSpan = curSub.SpanDeficientBlocks;
            int capPaired = curSub.PairedDeficientBlocks;
            int capRankSum = curSub.LocalRankSumDeficientBlocks;
            var polishMoves = new List<(int De, int Tie, int Id, int Val)>(128);

            for (int it = 0; it < maxPolishSteps; it++)
            {
                int[] res = FieldResidual(y, p);
                polishMoves.Clear();
                for (int id = 0; id < y.Length; id++)
                {
                    if (lockedCol48[id % Width]) continue;
                    int curV = y[id];
                    for (int v = 0; v < p; v++)
                    {
                        if (v == curV) continue;
                        int de = SingleCoordErrorDelta(y, p, res, id, v);
                        if (de < 0) polishMoves.Add((de, rng.Next(8), id, v));
                    }
                }
                if (polishMoves.Count == 0) break;
                polishMoves.Sort();

                bool polished = false;
                foreach (var mv in polishMoves)
                {
                    int[] nextY = y.ToArray();
                    nextY[mv.Id] = mv.Val;
                    if (!FullFeasible(nextY, p)) continue;
                    Evaluate216FastGate(nextY, p, evalBasis, out int dOut, out int sOut);
                    if (dOut > capDef || sOut > capSpan) continue;
                    var nextSub = Evaluate216(nextY, p, evalBasis);
                    if (nextSub.PairedDeficientBlocks > capPaired) continue;
                    if (includeRankSums && nextSub.LocalRankSumDeficientBlocks > capRankSum) continue;
                    y = nextY;
                    capDef = nextSub.DeficientBlocks;
                    capSpan = nextSub.SpanDeficientBlocks;
                    capPaired = nextSub.PairedDeficientBlocks;
                    capRankSum = nextSub.LocalRankSumDeficientBlocks;
                    editedProdsMask |= 1UL << (mv.Id / Width);
                    polished = true;
                    break;
                }
                if (!polished) break;
            }

            repairedX = y;
            return true;
        }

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
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0) return false;

            int[] res = FieldResidual(baseX, p);
            var wit = GetJacobianObstructionWitness(baseX, p, res);
            if (!wit.Obstructed || wit.Witness.Length == 0) return false;

            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            for (int ei = 0; ei < lockedExactBlocks.Length; ei++)
            {
                int eb = lockedExactBlocks[ei];
                if ((uint)eb >= 216) continue;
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
                    if (v2 != 0) qBuf[tOff + (u0 << 4) + u1] = (qBuf[tOff + (u0 << 4) + u1] + weight * v2) % p;
                    int v0 = Mod(baseX[baseT + u0], p);
                    if (v0 != 0) qBuf[tOff + 256 + (u1 << 4) + u2] = (qBuf[tOff + 256 + (u1 << 4) + u2] + weight * v0) % p;
                    int v1 = Mod(baseX[baseT + 16 + u1], p);
                    if (v1 != 0) qBuf[tOff + 512 + (u2 << 4) + u0] = (qBuf[tOff + 512 + (u2 << 4) + u0] + weight * v1) % p;
                }
            }

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            Span<int> legNnz = stackalloc int[n * 3];
            legNnz.Clear();
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                {
                    int cnt = 0;
                    for (int c = 0; c < 16; c++) if (Mod(baseX[Width * t + 16 * a + c], p) != 0) cnt++;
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
                        if (lockedCol48[16 * a + ca]) continue;
                        for (int cb = 0; cb < 16; cb++)
                        {
                            if (lockedCol48[16 * b + cb]) continue;
                            int qv = qBuf[tOff + 256 * pair + (ca << 4) + cb];
                            if (qv == 0) continue;
                            int est = legNnz[3 * t + c] * (1 + legNnz[3 * t + a] + legNnz[3 * t + b]);
                            proposals.Add((est, rng.Next(16), t, pair, ca, cb, qv));
                        }
                    }
                }
            }
            if (proposals.Count == 0) return false;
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
                if (!FullFeasible(cand, p)) continue;
                Evaluate216FastGate(cand, p, evalBasis, out int dOut, out int sOut);
                if (dOut > initSub.DeficientBlocks || sOut > initSub.SpanDeficientBlocks) continue;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Count(v => v != 0);
                if (cErr > initErr + 24) continue;
                var cSub = Evaluate216(cand, p, evalBasis, cRes);
                if (cSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks) continue;
                if (lockedExactBlocks.Length > 0 && !BlocksAreExact(cand, p, lockedExactBlocks, cRes)) continue;
                if (cErr < bestErr)
                {
                    bestErr = cErr;
                    bestCand = cand;
                    bestProd = pr.Prod;
                    if (cErr <= initErr + 4) break;
                }
            }

            if (bestCand == null) return false;
            escapedX = bestCand;
            escapedProd = bestProd;
            return true;
        }

        internal enum NonlinearRepairOutcome
        {
            Failed = 0,
            StrictFullCover = 1,
            PartialExploratory = 2,
        }

        internal readonly record struct NonlinearCoverageMetrics(
            int InvisibleErrors,
            int ColdErrors,
            int SelectedSupportCovered,
            int ActualContribCovered,
            int ExactCoeffCleared,
            int HomogeneousQuiet = 0,
            HomogeneousCheck FullCheck = default,
            bool AdaptiveTried = false,
            bool AdaptiveKept = false);

        internal static int TargetNonlinearProductWidth(int rank, int coverMin, Random rng, bool initClean = false, bool allowPartialCover = false)
        {
            if (initClean && coverMin == 0)
                return Math.Clamp(2 + rng.Next(3), 2, Math.Min(rank, 4));
            int band = rank >= 46
                ? 2 + rng.Next(3)
                : rank == 45
                    ? 3 + rng.Next(3)
                    : rank >= 42
                        ? 4 + rng.Next(3)
                        : 6 + rng.Next(3);
            int maxCap = allowPartialCover
                ? Math.Max(2, Math.Min(rank - 10, 8))
                : Math.Max(2, Math.Min(rank - 8, 16));
            return Math.Clamp(Math.Max(band, coverMin), 2, maxCap);
        }

        internal static int TargetLinearHelperWidth(int rank, Random rng) =>
            Math.Min(rank, rank >= 45 ? 12 + 4 * rng.Next(3) : 16 + 4 * rng.Next(3));

        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds,
            out int witnessesCleared, out bool stillObstructed) =>
            TryMultiProductNonlinearRepair(baseX, p, evalBasis, lockedExactBlocks, rng,
                out escapedX, out nonlinearMask, out helperWindowIds, out _,
                out _, out witnessesCleared, out stillObstructed, out _,
                out _, out _, strictSingleLegHelpers: true, allowPartialCover: false);

        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds, out int[] helperAxes,
            out int beforeHelperWitnessesCleared, out int witnessesCleared, out bool stillObstructed,
            out (int Cell, int Weight)[][] baseWitnesses, bool strictSingleLegHelpers = true) =>
            TryMultiProductNonlinearRepair(baseX, p, evalBasis, lockedExactBlocks, rng,
                out escapedX, out nonlinearMask, out helperWindowIds, out helperAxes,
                out beforeHelperWitnessesCleared, out witnessesCleared, out stillObstructed,
                out baseWitnesses, out _, out _, strictSingleLegHelpers, allowPartialCover: !strictSingleLegHelpers);

        // Simultaneous coordinate-aware multi-product two-leg nonlinear repair across distinct support-cover-selected products:
        // partitions original invisible residual cells across chosen cover slots, tests both non-fixed leg orientations per slot,
        // selects compatible spill-minimizing multi-coordinate first-leg deltas so every assigned invisible cell is genuinely
        // activated on all three legs, solves W^T (R(x) - sum_{t in S_2} Delta A_t x Delta B_t x C_t) = 0 (mod p) jointly while
        // setting free required second-leg coordinates to exact invisible-cell cancelling values, projects first-order collateral
        // on disjoint single-leg helpers S_1 (S_1 \cap S_2 = empty), and distinguishes StrictFullCover from PartialExploratory.
        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds, out int[] helperAxes,
            out int beforeHelperWitnessesCleared, out int witnessesCleared, out bool stillObstructed,
            out (int Cell, int Weight)[][] baseWitnesses, out NonlinearRepairOutcome outcome,
            out NonlinearCoverageMetrics coverageMetrics, bool strictSingleLegHelpers = true, bool allowPartialCover = false)
        {
            escapedX = baseX;
            nonlinearMask = 0;
            helperWindowIds = [];
            helperAxes = [];
            beforeHelperWitnessesCleared = 0;
            witnessesCleared = 0;
            stillObstructed = true;
            baseWitnesses = [];
            outcome = NonlinearRepairOutcome.Failed;
            coverageMetrics = default;
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0) return false;

            int n = baseX.Length / Width;
            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            for (int ei = 0; ei < lockedExactBlocks.Length; ei++)
            {
                int eb = lockedExactBlocks[ei];
                if ((uint)eb >= 216) continue;
                var ebc = BlockCoords216[eb];
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 4; h++)
                        lockedCol48[16 * a + ebc[a][h]] = true;
            }

            int[] res = FieldResidual(baseX, p);
            var mw = GetMultiWitnessObstructionBasis(baseX, p, maxWitnesses: 20, res);
            int m = mw.Witnesses.Length;
            baseWitnesses = mw.Witnesses;
            if (mw.NormalWeight == 0 || m == 0)
            {
                stillObstructed = false;
                return false;
            }

            var initSub = Evaluate216(baseX, p, evalBasis, res);
            bool initClean = initSub.DeficientBlocks == 0 && initSub.SpanDeficientBlocks == 0 &&
                initSub.PairedDeficientBlocks == 0 && initSub.LocalRankSumDeficientBlocks == 0;
            var initCover = ComputeNonlinearSupportCover(baseX, p, res);
            int[] invCells = initCover.InvisibleCells ?? [];
            int invCount = invCells.Length;
            coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, 0, 0, 0);

            // By Proposition 1(2), any cold residual coordinate (0 nonzero legs on every product) cannot be closed
            // by a 2-leg + 1-leg helper decomposition; strict full-cover calls explicitly fail rather than claiming coverage.
            if (!allowPartialCover && (initCover.ColdErrors > 0 || !initCover.IsExact || invCount != initCover.InvisibleErrors))
                return false;

            int targetK = TargetNonlinearProductWidth(n, initCover.SelectedCover.Length, rng, initClean, allowPartialCover);
            var chosen = new List<(int Prod, int FixedAxis, bool RequiredCover, UInt128 LegalMask)>(targetK);
            ulong usedProds = 0;
            UInt128 coveredInvisible = UInt128.Zero;

            foreach (var (prod, fixedAx) in initCover.SelectedCover)
            {
                if (chosen.Count >= targetK) break;
                if (((usedProds >> prod) & 1UL) != 0) continue;
                int a1 = (fixedAx + 1) % 3, a2 = (fixedAx + 2) % 3;
                bool hasFreeA1 = false, hasFreeA2 = false;
                for (int c = 0; c < 16; c++)
                {
                    if (!lockedCol48[16 * a1 + c]) hasFreeA1 = true;
                    if (!lockedCol48[16 * a2 + c]) hasFreeA2 = true;
                }
                if (!hasFreeA1 || !hasFreeA2) continue;

                UInt128 rawMask = initCover.SlotSupportMasks != null ? initCover.SlotSupportMasks[3 * prod + fixedAx] : UInt128.Zero;
                UInt128 legalMask = UInt128.Zero;
                int sh1 = 8 - 4 * a1, sh2 = 8 - 4 * a2;
                for (UInt128 z = rawMask; z != UInt128.Zero; z &= z - 1)
                {
                    int b = (int)UInt128.TrailingZeroCount(z);
                    if ((uint)b >= (uint)invCount) continue;
                    int cell = invCells[b];
                    if (!lockedCol48[16 * a1 + ((cell >> sh1) & 15)] && !lockedCol48[16 * a2 + ((cell >> sh2) & 15)])
                        legalMask |= UInt128.One << b;
                }
                chosen.Add((prod, fixedAx, true, legalMask));
                usedProds |= 1UL << prod;
                coveredInvisible |= legalMask;
            }
            int reqCoverSlots = chosen.Count;
            int selectedSupportCovered = (int)UInt128.PopCount(coveredInvisible);
            bool fullCoverSelected = initCover.ColdErrors == 0 &&
                (initCover.AllInvisibleMask == UInt128.Zero || coveredInvisible == initCover.AllInvisibleMask);
            if (!allowPartialCover && !fullCoverSelected)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered, 0, 0);
                return false;
            }

            // Score remaining (product, fixedAxis) pairs against the multi-witness basis W^T to fill extra nonlinear slots.
            int[] slotWitnessHits = new int[3 * n];
            for (int q = 0; q < m; q++)
            {
                var wq = mw.Witnesses[q];
                for (int t = 0; t < n; t++)
                {
                    if (((usedProds >> t) & 1UL) != 0) continue;
                    int baseT = Width * t;
                    bool hit0 = false, hit1 = false, hit2 = false;
                    for (int wi = 0; wi < wq.Length; wi++)
                    {
                        int cell = wq[wi].Cell;
                        if (!hit0 && Mod(baseX[baseT + (cell >> 8)], p) != 0) hit0 = true;
                        if (!hit1 && Mod(baseX[baseT + 16 + ((cell >> 4) & 15)], p) != 0) hit1 = true;
                        if (!hit2 && Mod(baseX[baseT + 32 + (cell & 15)], p) != 0) hit2 = true;
                        if (hit0 && hit1 && hit2) break;
                    }
                    if (hit0) slotWitnessHits[3 * t]++;
                    if (hit1) slotWitnessHits[3 * t + 1]++;
                    if (hit2) slotWitnessHits[3 * t + 2]++;
                }
            }

            int[] legNnzAll = new int[3 * n];
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a, cnt = 0;
                    for (int c = 0; c < 16; c++)
                        if (Mod(baseX[off + c], p) != 0) cnt++;
                    legNnzAll[3 * t + a] = cnt;
                }

            var (ancMask, ancNeed) = DetectPartialAncestorConstraint(baseX, p, evalBasis);
            while (chosen.Count < targetK)
            {
                int bestT = -1, bestFixed = -1, bestSc = int.MinValue;
                for (int t = 0; t < n; t++)
                {
                    if (((usedProds >> t) & 1UL) != 0) continue;
                    int ancBonus = ancNeed > 0 && ((ancMask >> t) & 1UL) != 0 ? 12 : 0;
                    for (int fAx = 0; fAx < 3; fAx++)
                    {
                        int hits = slotWitnessHits[3 * t + fAx];
                        if (hits <= 0) continue;
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        bool ok1 = false, ok2 = false;
                        for (int c = 0; c < 16; c++)
                        {
                            if (!lockedCol48[16 * a1 + c]) ok1 = true;
                            if (!lockedCol48[16 * a2 + c]) ok2 = true;
                        }
                        if (!ok1 || !ok2) continue;
                        int spillPen = legNnzAll[3 * t + fAx] * (1 + Math.Min(legNnzAll[3 * t + a1], legNnzAll[3 * t + a2]));
                        int sc = 16 * hits + ancBonus - spillPen + rng.Next(8);
                        if (sc > bestSc) { bestSc = sc; bestT = t; bestFixed = fAx; }
                    }
                }
                if (bestT < 0) break;
                chosen.Add((bestT, bestFixed, false, UInt128.Zero));
                usedProds |= 1UL << bestT;
            }

            int k = chosen.Count;
            if (k == 0) return false;

            // Partition covered invisible cells disjointly across required cover slots 0..reqCoverSlots-1
            // so shared cells reuse already-opened coordinates on low-density products rather than duplicating spill.
            var assignedInvCells = new List<int>[k];
            for (int sl = 0; sl < k; sl++) assignedInvCells[sl] = new List<int>(8);
            if (reqCoverSlots > 0 && coveredInvisible != UInt128.Zero)
            {
                ushort[] opened1 = new ushort[reqCoverSlots];
                ushort[] opened2 = new ushort[reqCoverSlots];
                var pendingBits = new List<(int Deg, int Bit)>(invCount);
                for (int b = 0; b < invCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    if ((coveredInvisible & bit) == UInt128.Zero) continue;
                    int deg = 0, sole = -1;
                    for (int sl = 0; sl < reqCoverSlots; sl++)
                        if ((chosen[sl].LegalMask & bit) != UInt128.Zero) { deg++; sole = sl; }
                    if (deg == 1 && sole >= 0)
                    {
                        int cell = invCells[b], fAx = chosen[sole].FixedAxis;
                        int sh1 = 8 - 4 * ((fAx + 1) % 3), sh2 = 8 - 4 * ((fAx + 2) % 3);
                        opened1[sole] |= (ushort)(1 << ((cell >> sh1) & 15));
                        opened2[sole] |= (ushort)(1 << ((cell >> sh2) & 15));
                        assignedInvCells[sole].Add(cell);
                    }
                    else if (deg > 1)
                    {
                        pendingBits.Add((deg, b));
                    }
                }
                pendingBits.Sort();
                foreach (var (_, b) in pendingBits)
                {
                    UInt128 bit = UInt128.One << b;
                    int cell = invCells[b];
                    int bestSl = -1, bestCost = int.MaxValue;
                    for (int sl = 0; sl < reqCoverSlots; sl++)
                    {
                        if ((chosen[sl].LegalMask & bit) == UInt128.Zero) continue;
                        int t = chosen[sl].Prod, fAx = chosen[sl].FixedAxis;
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        int c1 = (cell >> (8 - 4 * a1)) & 15, c2 = (cell >> (8 - 4 * a2)) & 15;
                        int newC1 = ((opened1[sl] >> c1) & 1) == 0 ? 1 : 0;
                        int newC2 = ((opened2[sl] >> c2) & 1) == 0 ? 1 : 0;
                        int cost = legNnzAll[3 * t + fAx] * (newC1 * (1 + legNnzAll[3 * t + a2]) + newC2 * (1 + legNnzAll[3 * t + a1])) +
                            2 * assignedInvCells[sl].Count;
                        if (cost < bestCost) { bestCost = cost; bestSl = sl; }
                    }
                    if (bestSl >= 0)
                    {
                        int fAx = chosen[bestSl].FixedAxis;
                        int sh1 = 8 - 4 * ((fAx + 1) % 3), sh2 = 8 - 4 * ((fAx + 2) % 3);
                        opened1[bestSl] |= (ushort)(1 << ((cell >> sh1) & 15));
                        opened2[bestSl] |= (ushort)(1 << ((cell >> sh2) & 15));
                        assignedInvCells[bestSl].Add(cell);
                    }
                }
            }

            // In live exploratory mode (allowPartialCover) on high-invisible-count states, alternate full coordinate melts
            // with bounded 2-cell-per-slot low-collateral partial melts so 3-pass linear CUDA descent can recover directly.
            bool boundedLivePartial = allowPartialCover && invCount >= 10 && rng.Next(2) == 1;
            if (boundedLivePartial)
            {
                for (int sl = 0; sl < reqCoverSlots; sl++)
                {
                    if (assignedInvCells[sl].Count > 2)
                        assignedInvCells[sl].RemoveRange(2, assignedInvCells[sl].Count - 2);
                }
            }

            int[] errCells = new int[res.Count(v => v != 0)];
            {
                int ep = 0;
                for (int u = 0; u < 4096; u++)
                    if (Mod(res[u], p) != 0) errCells[ep++] = u;
            }

            // Precompute witness coupling matrices and required coordinate masks for BOTH orientations ori in {0, 1} per slot:
            // ori == 0: first leg a = (f+1)%3, second leg b = (f+2)%3; ori == 1: first leg a = (f+2)%3, second leg b = (f+1)%3.
            var homWits = mw.HomogeneousGuards ?? [];
            int mHom = homWits.Length;
            int guardCapacity = mHom + HomogeneousQuotient.MaxFeedback;
            int[] coupling = new int[2 * k * m * 256];
            int[] homCoupling = new int[2 * k * guardCapacity * 256];
            var activeCaPerSlotOri = new int[2 * k][];
            var preferredCaPerSlotOri = new int[2 * k][];
            ushort[] reqCaMaskOri = new ushort[2 * k];
            ushort[] reqCbMaskOri = new ushort[2 * k];
            ushort[] resHitCbOri = new ushort[2 * k];
            int[] slotSpillCostOri = new int[2 * k];
            int[] preferredOri = new int[k];

            for (int sl = 0; sl < k; sl++)
            {
                var (t, fAx, _, _) = chosen[sl];
                var uList = assignedInvCells[sl];
                for (int ori = 0; ori < 2; ori++)
                {
                    int ko = 2 * sl + ori;
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                    int offF = Width * t + 16 * fAx;
                    ushort rCa = 0, rCb = 0;
                    for (int ui = 0; ui < uList.Count; ui++)
                    {
                        int cell = uList[ui];
                        rCa |= (ushort)(1 << ((cell >> shA) & 15));
                        rCb |= (ushort)(1 << ((cell >> shB) & 15));
                    }
                    reqCaMaskOri[ko] = rCa;
                    reqCbMaskOri[ko] = rCb;

                    int nnzA = legNnzAll[3 * t + aAx], nnzB = legNnzAll[3 * t + bAx], nnzF = legNnzAll[3 * t + fAx];
                    int nCa = Math.Max(1, BitOperations.PopCount(rCa));
                    int nCb = Math.Max(1, BitOperations.PopCount(rCb));
                    slotSpillCostOri[ko] = nnzF * (nCa * nnzB + nnzA * nCb + nCa * nCb);

                    int koBase = ko * m * 256;
                    ushort caMask = rCa;
                    for (int q = 0; q < m; q++)
                    {
                        var wq = mw.Witnesses[q];
                        int qBase = koBase + q * 256;
                        for (int wi = 0; wi < wq.Length; wi++)
                        {
                            var (cell, weight) = wq[wi];
                            int cv = Mod(baseX[offF + ((cell >> shF) & 15)], p);
                            if (cv == 0) continue;
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15;
                            if (lockedCol48[16 * aAx + ca] || lockedCol48[16 * bAx + cb]) continue;
                            int idx = qBase + (ca << 4) + cb;
                            coupling[idx] = (coupling[idx] + weight * cv) % p;
                        }
                        for (int ca = 0; ca < 16; ca++)
                        {
                            if (lockedCol48[16 * aAx + ca]) continue;
                            for (int cb = 0; cb < 16; cb++)
                                if (coupling[qBase + (ca << 4) + cb] != 0) { caMask |= (ushort)(1 << ca); break; }
                        }
                    }

                    ushort resCaMask = 0, resCbMask = rCb;
                    for (int ei = 0; ei < errCells.Length; ei++)
                    {
                        int cell = errCells[ei];
                        if (Mod(baseX[offF + ((cell >> shF) & 15)], p) == 0) continue;
                        int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15;
                        if (!lockedCol48[16 * aAx + ca] && (caMask & (1 << ca)) != 0)
                            resCaMask |= (ushort)(1 << ca);
                        if (!lockedCol48[16 * bAx + cb])
                            resCbMask |= (ushort)(1 << cb);
                    }
                    resHitCbOri[ko] = resCbMask;

                    var caList = new List<int>(16);
                    var prefList = new List<int>(16);
                    for (int c = 0; c < 16; c++)
                    {
                        if ((caMask & (1 << c)) != 0)
                        {
                            caList.Add(c);
                            if ((resCaMask & (1 << c)) != 0) prefList.Add(c);
                        }
                    }
                    if (caList.Count == 0)
                    {
                        for (int c = 0; c < 16; c++)
                            if (!lockedCol48[16 * aAx + c]) caList.Add(c);
                    }
                    activeCaPerSlotOri[ko] = [.. caList];
                    preferredCaPerSlotOri[ko] = prefList.Count > 0 ? [.. prefList] : activeCaPerSlotOri[ko];
                }
                preferredOri[sl] = slotSpillCostOri[2 * sl + 1] < slotSpillCostOri[2 * sl] ? 1 : 0;
            }

            void AddGuard(int hq, (int Cell, int Weight)[] guard, ReadOnlySpan<bool> locks)
            {
                for (int ko = 0; ko < 2 * k; ko++)
                {
                    var (t, fAx, _, _) = chosen[ko / 2];
                    int aAx = (fAx + 1 + ko % 2) % 3, bAx = (fAx + 2 - ko % 2) % 3;
                    int hBase = (ko * guardCapacity + hq) * 256;
                    foreach (var (cell, weight) in guard)
                    {
                        int cf = (cell >> (8 - 4 * fAx)) & 15;
                        int cv = Mod(baseX[t * Width + 16 * fAx + cf], p);
                        if (cv == 0) continue;
                        int ca = (cell >> (8 - 4 * aAx)) & 15, cb = (cell >> (8 - 4 * bAx)) & 15;
                        if (locks[16 * aAx + ca] || locks[16 * bAx + cb]) continue;
                        int idx = hBase + (ca << 4) + cb;
                        homCoupling[idx] = (homCoupling[idx] + weight * cv) % p;
                    }
                }
            }
            for (int hi = 0; hi < mHom; hi++) AddGuard(hi, homWits[hi], lockedCol48);

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            Span<int> cbAnchorCa = stackalloc int[16];
            Span<int> cbAnchorRatio = stackalloc int[16];

            int colsB = 16 * k;
            int strideG = colsB + 1;
            int maxRowsG = m + guardCapacity;
            int[] matG = new int[maxRowsG * strideG];
            int[] pivColG = new int[maxRowsG];
            int[] homRowWork = new int[strideG];
            bool[] isPivCol = new bool[colsB];
            bool[] isReqCbCol = new bool[colsB];
            int[] exactTargetDb = new int[colsB];
            int[] curOri = new int[k];
            int[] deltaA = new int[16 * k];
            int[] deltaB = new int[colsB];

            int initErr = errCells.Length;
            int primaryMSolve = initClean
                ? Math.Min(m, Math.Max(2, k))
                : Math.Min(m, Math.Max(Math.Max(4, reqCoverSlots), k + 1));
            bool checkFullSub = initClean || initSub.PairedDeficientBlocks <= 8;
            int[]? bestCand = null;
            int[]? bestRes = null;
            ulong bestUsedMask = 0;
            int bestCleared = -1;
            int bestCold = int.MaxValue;
            int bestInv = int.MaxValue;
            int bestErr = int.MaxValue;
            bool bestFullCover = false;
            int bestActualContrib = -1;
            int bestExactCleared = -1;
            HomogeneousQuotient? quotient = null;
            HomogeneousCheck bestCheck = default;
            bool adaptiveTried = false, adaptiveKept = false;

            // Exact zero-cell linear spill scorer for setting deltaA[ca] = daVal on slot (t, aAx, bAx, fAx).
            int ScoreFirstLegLinearSpill(int prod, int aAx, int bAx, int fAx, int ca, int daVal)
            {
                int offB = Width * prod + 16 * bAx, offF = Width * prod + 16 * fAx;
                int spill = 0;
                for (int jb = 0; jb < 16; jb++)
                {
                    int bv = Mod(baseX[offB + jb], p);
                    if (bv == 0) continue;
                    int dab = daVal * bv % p;
                    for (int kf = 0; kf < 16; kf++)
                    {
                        int fv = Mod(baseX[offF + kf], p);
                        if (fv == 0) continue;
                        int idx = aAx switch
                        {
                            0 => bAx == 1 ? (ca << 8) | (jb << 4) | kf : (ca << 8) | (kf << 4) | jb,
                            1 => bAx == 2 ? (kf << 8) | (ca << 4) | jb : (jb << 8) | (ca << 4) | kf,
                            _ => bAx == 0 ? (jb << 8) | (kf << 4) | ca : (kf << 8) | (jb << 4) | ca,
                        };
                        int rv = Mod(res[idx], p);
                        if (rv == 0) spill += 2;
                        else if ((rv - dab * fv) % p == 0) spill -= 3;
                    }
                }
                return spill;
            }

            for (int trial = 0; trial < 14; trial++)
            {
                int mSolve = trial >= 10 && bestCand == null ? Math.Min(m, Math.Max(2, reqCoverSlots)) : primaryMSolve;
                int errCap = (!allowPartialCover && trial >= 10 && !bestFullCover)
                    ? 4096
                    : initErr + 64 * Math.Max(mSolve, k) + 128;

                Array.Clear(deltaA, 0, deltaA.Length);
                Array.Clear(isReqCbCol, 0, colsB);
                Array.Clear(exactTargetDb, 0, colsB);

                for (int sl = 0; sl < k; sl++)
                {
                    var (t, fAx, _, _) = chosen[sl];
                    int ori = (trial >= 4 && ((trial + sl) & 1) == 1) ? (1 - preferredOri[sl]) : preferredOri[sl];
                    curOri[sl] = ori;
                    int ko = 2 * sl + ori;
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                    int offA = Width * t + 16 * aAx, offF = Width * t + 16 * fAx;
                    ushort rCa = reqCaMaskOri[ko];

                    if (rCa != 0)
                    {
                        var uList = assignedInvCells[sl];
                        // Open EVERY required first-leg coordinate in rCa, propagating exact ratios across shared cb fibres
                        // when two assigned invisible cells share cb so a single deltaB[cb] can cancel both simultaneously.
                        cbAnchorCa.Fill(-1);
                        cbAnchorRatio.Clear();
                        for (int ui = 0; ui < uList.Count; ui++)
                        {
                            int cell = uList[ui];
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15, cf = (cell >> shF) & 15;
                            int fv = Mod(baseX[offF + cf], p);
                            if (fv == 0) continue;
                            int rhsOverF = Mod(res[cell], p) * inv[fv] % p;
                            if (rhsOverF == 0) continue;
                            if (cbAnchorCa[cb] < 0)
                            {
                                cbAnchorCa[cb] = ca;
                                cbAnchorRatio[cb] = rhsOverF;
                            }
                            else if (deltaA[16 * sl + ca] == 0 && cbAnchorCa[cb] != ca && deltaA[16 * sl + cbAnchorCa[cb]] != 0)
                            {
                                int baseDa = deltaA[16 * sl + cbAnchorCa[cb]];
                                int linkedDa = baseDa * rhsOverF % p * inv[cbAnchorRatio[cb]] % p;
                                if (linkedDa != 0 && Mod(baseX[offA + ca] + linkedDa, p) != 0)
                                    deltaA[16 * sl + ca] = linkedDa;
                            }
                        }

                        for (int ca = 0; ca < 16; ca++)
                        {
                            if (((rCa >> ca) & 1) == 0 || deltaA[16 * sl + ca] != 0) continue;
                            int curVal = Mod(baseX[offA + ca], p);
                            int bestDa = 0, bestSp = int.MaxValue;
                            for (int dTry = 1; dTry < p; dTry++)
                            {
                                int da = 1 + (dTry - 1 + trial + sl) % (p - 1);
                                if ((curVal + da) % p == 0) continue;
                                int sp = ScoreFirstLegLinearSpill(t, aAx, bAx, fAx, ca, da) + (trial > 0 ? rng.Next(3) : 0);
                                if (sp < bestSp) { bestSp = sp; bestDa = da; }
                            }
                            deltaA[16 * sl + ca] = bestDa != 0 ? bestDa : DrawNonCancellingDelta(curVal, p, rng);

                            // Propagate newly chosen anchor coordinate to any linked ca sharing a cb fibre.
                            for (int ui = 0; ui < uList.Count; ui++)
                            {
                                int cell = uList[ui];
                                int uCa = (cell >> shA) & 15, uCb = (cell >> shB) & 15, uCf = (cell >> shF) & 15;
                                if (cbAnchorCa[uCb] != ca || uCa == ca || deltaA[16 * sl + uCa] != 0) continue;
                                int fv = Mod(baseX[offF + uCf], p);
                                if (fv == 0) continue;
                                int rhsOverF = Mod(res[cell], p) * inv[fv] % p;
                                int linkedDa = deltaA[16 * sl + ca] * rhsOverF % p * inv[cbAnchorRatio[uCb]] % p;
                                if (linkedDa != 0 && Mod(baseX[offA + uCa] + linkedDa, p) != 0)
                                    deltaA[16 * sl + uCa] = linkedDa;
                            }
                        }

                        // Record required second-leg columns and exact invisible-cell cancelling target values for deltaB.
                        for (int ui = 0; ui < uList.Count; ui++)
                        {
                            int cell = uList[ui];
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15, cf = (cell >> shF) & 15;
                            int col = 16 * sl + cb;
                            isReqCbCol[col] = true;
                            if (exactTargetDb[col] == 0)
                            {
                                int effA = Mod(baseX[offA + ca] + deltaA[16 * sl + ca], p);
                                int fv = Mod(baseX[offF + cf], p);
                                if (effA != 0 && fv != 0)
                                    exactTargetDb[col] = Mod(res[cell], p) * inv[effA * fv % p] % p;
                            }
                        }
                        for (int cb = 0; cb < 16; cb++)
                            if (isReqCbCol[16 * sl + cb] && exactTargetDb[16 * sl + cb] == 0)
                                exactTargetDb[16 * sl + cb] = 1;
                    }
                    else
                    {
                        var caOpts = trial < 10 ? preferredCaPerSlotOri[ko] : activeCaPerSlotOri[ko];
                        if (caOpts.Length == 0) continue;
                        int bestC1 = caOpts[0], bestDa = 1, bestSp = int.MaxValue;
                        int sampleCnt = Math.Min(caOpts.Length, 6);
                        for (int si = 0; si < sampleCnt; si++)
                        {
                            int candC = caOpts[(si + trial + sl) % caOpts.Length];
                            int curVal = Mod(baseX[offA + candC], p);
                            int da = DrawNonCancellingDelta(curVal, p, rng);
                            int sp = (curVal == 0 ? 0 : 4) + ScoreFirstLegLinearSpill(t, aAx, bAx, fAx, candC, da);
                            if (sp < bestSp) { bestSp = sp; bestC1 = candC; bestDa = da; }
                        }
                        deltaA[16 * sl + bestC1] = bestDa;
                    }
                }

                Array.Clear(matG, 0, m * strideG);
                for (int q = 0; q < m; q++)
                {
                    int rowOff = q * strideG;
                    matG[rowOff + colsB] = 1;
                    for (int sl = 0; sl < k; sl++)
                    {
                        int ori = curOri[sl];
                        int ko = 2 * sl + ori;
                        int fAx = chosen[sl].FixedAxis;
                        int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                        int qBase = (ko * m + q) * 256;
                        for (int cb = 0; cb < 16; cb++)
                        {
                            if (lockedCol48[16 * bAx + cb]) continue;
                            int sum = 0;
                            for (int ca = 0; ca < 16; ca++)
                            {
                                int da = deltaA[16 * sl + ca];
                                if (da != 0) sum += coupling[qBase + (ca << 4) + cb] * da;
                            }
                            matG[rowOff + 16 * sl + cb] = sum % p;
                        }
                    }
                }

                // Order columns so non-isReqCbCol zero-baseX columns serve as witness pivots first, leaving
                // required invisible-cell columns isReqCbCol free to take their exact cancelling values exactTargetDb!
                int[] colOrder = Enumerable.Range(0, colsB)
                    .OrderBy(col =>
                    {
                        int sl = col / 16, cb = col % 16;
                        int ori = curOri[sl];
                        int ko = 2 * sl + ori;
                        int fAx = chosen[sl].FixedAxis;
                        int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                        bool isZeroB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + cb], p) == 0;
                        bool hitsRes = ((resHitCbOri[ko] >> cb) & 1) != 0;
                        int tier = !isReqCbCol[col] && isZeroB
                            ? (hitsRes ? 0 : 1)
                            : isReqCbCol[col]
                                ? 2
                                : 3;
                        return (tier << 20) + (slotSpillCostOri[ko] << 8) + (((cb + trial) & 15) << 4) + sl;
                    })
                    .ToArray();

                int rkG = 0;
                Array.Clear(isPivCol, 0, colsB);
                for (int ci = 0; ci < colsB && rkG < mSolve; ci++)
                {
                    int col = colOrder[ci];
                    int piv = rkG;
                    while (piv < m && matG[piv * strideG + col] == 0) piv++;
                    if (piv == m) continue;
                    if (piv != rkG)
                        for (int j = 0; j <= colsB; j++)
                            (matG[rkG * strideG + j], matG[piv * strideG + j]) = (matG[piv * strideG + j], matG[rkG * strideG + j]);
                    int sc = inv[matG[rkG * strideG + col]];
                    for (int j = 0; j <= colsB; j++)
                        matG[rkG * strideG + j] = matG[rkG * strideG + j] * sc % p;
                    for (int r = 0; r < m; r++)
                    {
                        if (r == rkG) continue;
                        int f = matG[r * strideG + col];
                        if (f == 0) continue;
                        int mult = p - f;
                        for (int j = 0; j <= colsB; j++)
                            matG[r * strideG + j] = (matG[r * strideG + j] + mult * matG[rkG * strideG + j]) % p;
                    }
                    pivColG[rkG] = col;
                    isPivCol[col] = true;
                    rkG++;
                }
                if (rkG == 0) continue;

                // Append consistent homogeneous cokernel equations u^T Delta_quad = 0 (mod p) for u in K_0 = ker(J^T) \cap R_0^\perp
                // using spare non-isReqCbCol pivots so clearing active witnesses W stops exciting new cokernel obstructions.
                bool adaptivePivot = false;
                if (mHom > 0)
                {
                    int reqCbCount = 0;
                    for (int c = 0; c < colsB; c++)
                        if (isReqCbCol[c]) reqCbCount++;
                    int homBudget = Math.Max(0, Math.Min(mHom, colsB - reqCbCount - rkG - 2));
                    for (int hi = 0; hi < mHom && homBudget > 0; hi++)
                    {
                        int added = mHom - homWits.Length;
                        int hq = hi < added ? homWits.Length + hi : (hi - added + 3 * trial) % homWits.Length;
                        if (hi < added) adaptiveTried = true;
                        Array.Clear(homRowWork, 0, strideG);
                        for (int sl = 0; sl < k; sl++)
                        {
                            int ori = curOri[sl];
                            int ko = 2 * sl + ori;
                            int fAx = chosen[sl].FixedAxis;
                            int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                            int hBase = (ko * guardCapacity + hq) * 256;
                            for (int cb = 0; cb < 16; cb++)
                            {
                                if (lockedCol48[16 * bAx + cb]) continue;
                                int sum = 0;
                                for (int ca = 0; ca < 16; ca++)
                                {
                                    int da = deltaA[16 * sl + ca];
                                    if (da != 0) sum += homCoupling[hBase + (ca << 4) + cb] * da;
                                }
                                homRowWork[16 * sl + cb] = sum % p;
                            }
                        }
                        for (int r = 0; r < rkG; r++)
                        {
                            int pc = pivColG[r];
                            int f = homRowWork[pc];
                            if (f == 0) continue;
                            int mult = p - f;
                            int rOff = r * strideG;
                            for (int j = 0; j <= colsB; j++)
                                homRowWork[j] = (homRowWork[j] + mult * matG[rOff + j]) % p;
                        }
                        int hPivCol = -1;
                        for (int ci = 0; ci < colsB; ci++)
                        {
                            int col = colOrder[ci];
                            if (!isPivCol[col] && !isReqCbCol[col] && homRowWork[col] != 0)
                            {
                                hPivCol = col;
                                break;
                            }
                        }
                        if (hPivCol < 0) continue;
                        if (hi < added) adaptivePivot = true;
                        int hSc = inv[homRowWork[hPivCol]];
                        int dstOff = rkG * strideG;
                        for (int j = 0; j <= colsB; j++)
                            matG[dstOff + j] = homRowWork[j] * hSc % p;
                        for (int r = 0; r < rkG; r++)
                        {
                            int rOff = r * strideG;
                            int f = matG[rOff + hPivCol];
                            if (f == 0) continue;
                            int mult = p - f;
                            for (int j = 0; j <= colsB; j++)
                                matG[rOff + j] = (matG[rOff + j] + mult * matG[dstOff + j]) % p;
                        }
                        pivColG[rkG] = hPivCol;
                        isPivCol[hPivCol] = true;
                        rkG++;
                        homBudget--;
                    }
                }

                Array.Clear(deltaB, 0, colsB);
                for (int r = 0; r < rkG; r++)
                    deltaB[pivColG[r]] = matG[r * strideG + colsB];

                // Step A: Assign every free required invisible-cell column (isReqCbCol && !isPivCol) to its exact
                // invisible-cell cancelling target scalar exactTargetDb[col] != 0, adjusting pivots via RREF nullspace
                // so all rkG witness equations remain identically satisfied!
                for (int col = 0; col < colsB; col++)
                {
                    if (!isReqCbCol[col] || isPivCol[col]) continue;
                    int sl = col / 16, cb = col % 16;
                    int fAx = chosen[sl].FixedAxis;
                    int bAx = curOri[sl] == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int curB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + cb], p);
                    int v = exactTargetDb[col];
                    if (v == 0 || (curB + v) % p == 0)
                        v = DrawNonCancellingDelta(curB, p, rng);
                    deltaB[col] = v;
                    for (int r = 0; r < rkG; r++)
                    {
                        int coeff = matG[r * strideG + col];
                        if (coeff != 0)
                            deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - v * coeff, p);
                    }
                }

                // Step B: If any required invisible-cell column (isReqCbCol && isPivCol) landed on a witness pivot
                // and currently vanishes in baseX + deltaB, activate it via an auxiliary non-isReqCbCol free column
                // (or by shifting a free required column to another nonzero scalar) without zeroing any other required column.
                for (int rPiv = 0; rPiv < rkG; rPiv++)
                {
                    int pCol = pivColG[rPiv];
                    if (!isReqCbCol[pCol]) continue;
                    int pSl = pCol / 16, pCb = pCol % 16;
                    int pFAx = chosen[pSl].FixedAxis;
                    int pBAx = curOri[pSl] == 0 ? (pFAx + 2) % 3 : (pFAx + 1) % 3;
                    int baseValP = Mod(baseX[Width * chosen[pSl].Prod + 16 * pBAx + pCb], p);
                    if ((baseValP + deltaB[pCol]) % p != 0) continue;

                    bool fixedPivot = false;
                    for (int passAux = 0; passAux < 2 && !fixedPivot; passAux++)
                    {
                        for (int auxCol = 0; auxCol < colsB && !fixedPivot; auxCol++)
                        {
                            if (isPivCol[auxCol]) continue;
                            if (passAux == 0 && isReqCbCol[auxCol]) continue;
                            if (passAux == 1 && !isReqCbCol[auxCol]) continue;
                            if (matG[rPiv * strideG + auxCol] == 0) continue;
                            int aSl = auxCol / 16, aCb = auxCol % 16;
                            int aFAx = chosen[aSl].FixedAxis;
                            int aBAx = curOri[aSl] == 0 ? (aFAx + 2) % 3 : (aFAx + 1) % 3;
                            if (lockedCol48[16 * aBAx + aCb]) continue;
                            int baseAux = Mod(baseX[Width * chosen[aSl].Prod + 16 * aBAx + aCb], p);

                            for (int dVal = 1; dVal < p; dVal++)
                            {
                                int newAux = (deltaB[auxCol] + dVal) % p;
                                if (isReqCbCol[auxCol] && (newAux == 0 || (baseAux + newAux) % p == 0)) continue;
                                bool safe = true;
                                for (int r = 0; r < rkG; r++)
                                {
                                    int cR = matG[r * strideG + auxCol];
                                    if (cR == 0) continue;
                                    int oCol = pivColG[r];
                                    if (!isReqCbCol[oCol]) continue;
                                    int oSl = oCol / 16, oCb = oCol % 16;
                                    int oFAx = chosen[oSl].FixedAxis;
                                    int oBAx = curOri[oSl] == 0 ? (oFAx + 2) % 3 : (oFAx + 1) % 3;
                                    int oBase = Mod(baseX[Width * chosen[oSl].Prod + 16 * oBAx + oCb], p);
                                    int oNew = Mod(deltaB[oCol] - dVal * cR, p);
                                    if (oNew == 0 || (oBase + oNew) % p == 0) { safe = false; break; }
                                }
                                if (safe)
                                {
                                    deltaB[auxCol] = newAux;
                                    for (int r = 0; r < rkG; r++)
                                    {
                                        int cR = matG[r * strideG + auxCol];
                                        if (cR != 0) deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - dVal * cR, p);
                                    }
                                    fixedPivot = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                // Step C: Also ensure any required cover slot whose assignedInvCells was empty still moves two legs.
                for (int sl = 0; sl < reqCoverSlots; sl++)
                {
                    bool hasSlotB = false;
                    for (int c = 0; c < 16; c++)
                        if (deltaB[16 * sl + c] != 0) { hasSlotB = true; break; }
                    if (hasSlotB) continue;
                    int fAx = chosen[sl].FixedAxis;
                    int bAx = curOri[sl] == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    for (int cb = 0; cb < 16; cb++)
                    {
                        int freeCol = 16 * sl + ((cb + trial) & 15);
                        if (isPivCol[freeCol] || lockedCol48[16 * bAx + (freeCol & 15)]) continue;
                        int baseB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + (freeCol & 15)], p);
                        for (int v = 1; v < p; v++)
                        {
                            if ((baseB + v) % p == 0) continue;
                            bool safe = true;
                            for (int r = 0; r < rkG; r++)
                            {
                                int cR = matG[r * strideG + freeCol];
                                if (cR == 0 || !isReqCbCol[pivColG[r]]) continue;
                                int oCol = pivColG[r];
                                int oSl = oCol / 16, oCb = oCol % 16;
                                int oFAx = chosen[oSl].FixedAxis;
                                int oBAx = curOri[oSl] == 0 ? (oFAx + 2) % 3 : (oFAx + 1) % 3;
                                int oBase = Mod(baseX[Width * chosen[oSl].Prod + 16 * oBAx + oCb], p);
                                int oNew = Mod(deltaB[oCol] - v * cR, p);
                                if (oNew == 0 || (oBase + oNew) % p == 0) { safe = false; break; }
                            }
                            if (safe)
                            {
                                deltaB[freeCol] = v;
                                for (int r = 0; r < rkG; r++)
                                    if (matG[r * strideG + freeCol] != 0)
                                        deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - v * matG[r * strideG + freeCol], p);
                                break;
                            }
                        }
                        break;
                    }
                }

                int[] cand = baseX.ToArray();
                ulong activeNlMask = 0;
                for (int sl = 0; sl < k; sl++)
                {
                    bool hasDa = false, hasDb = false;
                    for (int c = 0; c < 16; c++)
                    {
                        if (deltaA[16 * sl + c] != 0) hasDa = true;
                        if (deltaB[16 * sl + c] != 0) hasDb = true;
                    }
                    // Include product t in nonlinearMask iff BOTH non-fixed legs genuinely change relative to baseX.
                    if (!hasDa || !hasDb) continue;
                    var (t, fAx, _, _) = chosen[sl];
                    int ori = curOri[sl];
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int offA = Width * t + 16 * aAx, offB = Width * t + 16 * bAx;
                    for (int c = 0; c < 16; c++)
                    {
                        int da = deltaA[16 * sl + c], db = deltaB[16 * sl + c];
                        if (da != 0) cand[offA + c] = (Mod(cand[offA + c], p) + da) % p;
                        if (db != 0) cand[offB + c] = (Mod(cand[offB + c], p) + db) % p;
                    }
                    if (!baseX.AsSpan(offA, 16).SequenceEqual(cand.AsSpan(offA, 16)) &&
                        !baseX.AsSpan(offB, 16).SequenceEqual(cand.AsSpan(offB, 16)))
                    {
                        activeNlMask |= 1UL << t;
                    }
                }
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Count(v => v != 0);
                if (cErr > errCap) continue;
                if (cErr != 0)
                {
                    if (activeNlMask == 0 || !FullFeasible(cand, p)) continue;
                    Evaluate216FastGate(cand, p, evalBasis, out int dOut, out int sOut);
                    if (dOut > initSub.DeficientBlocks || sOut > initSub.SpanDeficientBlocks) continue;
                }
                if (checkFullSub && cErr != 0)
                {
                    var cSub = Evaluate216(cand, p, evalBasis, cRes);
                    if (cSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks) continue;
                    if (initClean && cSub.LocalRankSumDeficientBlocks > 0) continue;
                }
                if (lockedExactBlocks.Length > 0 && !BlocksAreExact(cand, p, lockedExactBlocks, cRes)) continue;

                CountOriginalInvisibleCoverage(cand, p, cRes, invCells, out int actualContrib, out int exactCleared);
                bool candComplete = initCover.ColdErrors == 0 && invCount == initCover.InvisibleErrors &&
                    actualContrib == initCover.InvisibleErrors;

                int cleared = CountAnnihilatedWitnesses(mw.Witnesses, cRes, p);
                quotient ??= ParentReduction(mw, baseX, res);
                var check = quotient.Check(cRes);
                CountInvisibleAndColdFast(cand, p, cRes, out int invNow, out int coldNow);

                // The discrepancy count depends on the pivot order. Prefer actual
                // linear compatibility, then trade two discrepancies for one error.
                int Score(int errors, int invisible, int active, int exact, HomogeneousCheck test) =>
                    2 * (errors + 8 * invisible - 6 * active - 6 * exact - (active >= mSolve ? 8 : 0)) + test.Violations;
                bool better = cErr == 0 || bestCand == null ||
                    (candComplete != bestFullCover
                        ? candComplete
                        : actualContrib != bestActualContrib && !candComplete
                            ? actualContrib > bestActualContrib
                            : check.LinearCompatible != bestCheck.LinearCompatible
                                ? check.LinearCompatible
                            : coldNow != bestCold
                                ? coldNow < bestCold
                                : Score(cErr, invNow, cleared, exactCleared, check) <
                                    Score(bestErr, bestInv, bestCleared, bestExactCleared, bestCheck));
                if (better)
                {
                    bestCand = cand;
                    bestRes = cRes;
                    bestUsedMask = activeNlMask;
                    bestCleared = cleared;
                    bestCold = coldNow;
                    bestInv = invNow;
                    bestErr = cErr;
                    bestFullCover = candComplete;
                    bestActualContrib = actualContrib;
                    bestExactCleared = exactCleared;
                    bestCheck = check;
                    adaptiveKept = adaptivePivot;
                    if (cErr == 0 || (check.Quiet && candComplete && cleared >= mSolve && invNow == 0 && cErr <= initErr + 4))
                        break;
                    // Add a single batch of violated constraints. Later trials use the same
                    // products and solve these rows first within the spare pivot budget.
                    if (!check.Quiet && mHom == homWits.Length && trial < 13)
                    {
                        List<(int Cell, int Weight)[]> cuts = [];
                        quotient.Check(cRes, cuts);
                        foreach (var cut in cuts) AddGuard(mHom++, cut, lockedCol48);
                    }
                }
            }

            if (bestCand == null || bestRes == null || bestUsedMask == 0)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered, 0, 0);
                return false;
            }
            if (!allowPartialCover && !bestFullCover)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered,
                    Math.Max(0, bestActualContrib), Math.Max(0, bestExactCleared));
                return false;
            }

            nonlinearMask = bestUsedMask;
            beforeHelperWitnessesCleared = Math.Max(0, bestCleared);

            // Enforce S_1 \cap S_2 == empty strictly: helperWindowIds never includes any product in nonlinearMask!
            int maxDisjointHelpers = n - BitOperations.PopCount(nonlinearMask);
            int helperW = Math.Min(maxDisjointHelpers, TargetLinearHelperWidth(n, rng));
            int[] quotHelpers = SelectQuotientWindow(bestCand, bestRes, p, Math.Min(n, helperW + BitOperations.PopCount(nonlinearMask)), rng, out _);
            var hList = new List<int>(helperW);
            foreach (int t in quotHelpers)
            {
                if (((nonlinearMask >> t) & 1UL) == 0 && !hList.Contains(t))
                {
                    hList.Add(t);
                    if (hList.Count >= helperW) break;
                }
            }
            for (int t = 0; t < n && hList.Count < helperW; t++)
            {
                if (((nonlinearMask >> t) & 1UL) == 0 && !hList.Contains(t))
                    hList.Add(t);
            }
            helperWindowIds = [.. hList];

            // Fast first-order 1-coordinate projection across disjoint linear helpers S_1:
            // when strictSingleLegHelpers is true, each helper product t in S_1 is locked to AT MOST ONE leg across all steps
            // (and that exact leg is returned in helperAxes for CUDA Pass 0), preserving Theorem 1's W^T R(x) = 0 invariant identically.
            int[] lockedHelperAxis = new int[helperWindowIds.Length];
            Array.Fill(lockedHelperAxis, -1);
            for (int step = 0; step < 8 && bestErr > 0; step++)
            {
                int bestHi = -1, bestId = -1, bestVal = -1, bestDe = 0;
                for (int hi = 0; hi < helperWindowIds.Length; hi++)
                {
                    int t = helperWindowIds[hi];
                    int baseT = Width * t;
                    int fixedAx = strictSingleLegHelpers ? lockedHelperAxis[hi] : -1;
                    int hStart = fixedAx >= 0 ? 16 * fixedAx : 0;
                    int hEnd = fixedAx >= 0 ? 16 * fixedAx + 16 : Width;
                    for (int h = hStart; h < hEnd; h++)
                    {
                        if (lockedCol48[h]) continue;
                        int curV = Mod(bestCand[baseT + h], p);
                        for (int nv = 0; nv < p; nv++)
                        {
                            if (nv == curV) continue;
                            if (initClean && nv == 0 && curV != 0) continue;
                            int de = SingleCoordErrorDelta(bestCand, p, bestRes, baseT + h, nv);
                            if (de < bestDe) { bestDe = de; bestHi = hi; bestId = baseT + h; bestVal = nv; }
                        }
                    }
                }
                if (bestId < 0) break;
                int prevV = bestCand[bestId];
                bestCand[bestId] = bestVal;
                bool okProj = FullFeasible(bestCand, p);
                if (okProj)
                {
                    Evaluate216FastGate(bestCand, p, evalBasis, out int dP, out int sP);
                    if (dP > initSub.DeficientBlocks || sP > initSub.SpanDeficientBlocks) okProj = false;
                }
                if (okProj && checkFullSub)
                {
                    var pSub = Evaluate216(bestCand, p, evalBasis);
                    if (pSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks ||
                        (initClean && pSub.LocalRankSumDeficientBlocks > 0))
                        okProj = false;
                }
                if (!okProj)
                {
                    bestCand[bestId] = prevV;
                    break;
                }
                ApplySingleCoordResidualDelta(bestCand, p, bestRes, bestId, prevV, bestVal);
                bestErr += bestDe;
                if (strictSingleLegHelpers && lockedHelperAxis[bestHi] < 0)
                    lockedHelperAxis[bestHi] = bestId % Width / 16;
            }

            // Re-verify final coordinate-level coverage and witness clearance directly on the returned state bestCand / bestRes!
            CountOriginalInvisibleCoverage(bestCand, p, bestRes, invCells, out int finalActualContrib, out int finalExactCleared);
            int finalHomQuiet = CountAnnihilatedWitnesses(homWits, bestRes, p);
            bool finalComplete = initCover.ColdErrors == 0 && invCount == initCover.InvisibleErrors &&
                finalActualContrib == initCover.InvisibleErrors;
            coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered,
                finalActualContrib, finalExactCleared, finalHomQuiet, quotient!.Check(bestRes), adaptiveTried, adaptiveKept);
            if (!allowPartialCover && !finalComplete)
            {
                escapedX = baseX;
                nonlinearMask = 0;
                helperWindowIds = [];
                helperAxes = [];
                beforeHelperWitnessesCleared = 0;
                witnessesCleared = 0;
                outcome = NonlinearRepairOutcome.Failed;
                return false;
            }

            helperAxes = helperWindowIds.Length > 0
                ? SelectBlockAwareJointAxes(bestCand, p, helperWindowIds, null, rng)
                : [];
            for (int hi = 0; hi < lockedHelperAxis.Length; hi++)
                if (lockedHelperAxis[hi] >= 0)
                    helperAxes[hi] = lockedHelperAxis[hi];

            escapedX = bestCand;
            witnessesCleared = CountAnnihilatedWitnesses(mw.Witnesses, bestRes, p);
            stillObstructed = GetJacobianObstructionWitness(bestCand, p, bestRes).Obstructed;
            outcome = finalComplete ? NonlinearRepairOutcome.StrictFullCover : NonlinearRepairOutcome.PartialExploratory;
            return true;

            static int DrawNonCancellingDelta(int curValModP, int prime, Random random)
            {
                if (curValModP == 0 || prime <= 2) return 1 + random.Next(prime - 1);
                int cancel = prime - curValModP;
                int raw = 1 + random.Next(prime - 2);
                return raw >= cancel ? raw + 1 : raw;
            }

            static void CountOriginalInvisibleCoverage(int[] candX, int prime, int[] candRes, int[] origInvCells,
                out int actualContributing, out int exactCoeffZero)
            {
                int nProd = candX.Length / Width;
                actualContributing = 0;
                exactCoeffZero = 0;
                for (int i = 0; i < origInvCells.Length; i++)
                {
                    int u = origInvCells[i];
                    if (Mod(candRes[u], prime) == 0) exactCoeffZero++;
                    int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                    for (int t = 0; t < nProd; t++)
                    {
                        int bt = Width * t;
                        if (Mod(candX[bt + u0], prime) != 0 &&
                            Mod(candX[bt + 16 + u1], prime) != 0 &&
                            Mod(candX[bt + 32 + u2], prime) != 0)
                        {
                            actualContributing++;
                            break;
                        }
                    }
                }
            }

            static void CountInvisibleAndColdFast(int[] x, int prime, int[] residual, out int invisibleCount, out int coldCount)
            {
                int nProd = x.Length / Width;
                invisibleCount = 0;
                coldCount = 0;
                for (int cell = 0; cell < 4096; cell++)
                {
                    if (Mod(residual[cell], prime) == 0) continue;
                    int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                    int maxActive = 0;
                    for (int t = 0; t < nProd; t++)
                    {
                        int baseT = Width * t;
                        int cnt = (Mod(x[baseT + i0], prime) != 0 ? 1 : 0) +
                                  (Mod(x[baseT + 16 + i1], prime) != 0 ? 1 : 0) +
                                  (Mod(x[baseT + 32 + i2], prime) != 0 ? 1 : 0);
                        if (cnt > maxActive)
                        {
                            maxActive = cnt;
                            if (maxActive >= 2) break;
                        }
                    }
                    if (maxActive <= 1)
                    {
                        invisibleCount++;
                        if (maxActive == 0) coldCount++;
                    }
                }
            }
        }

        internal static int CountAnnihilatedWitnesses((int Cell, int Weight)[][] witnesses, ReadOnlySpan<int> residual, int p)
        {
            if (witnesses.Length == 0 || residual.Length < 4096 || p < 2) return 0;
            int cleared = 0;
            for (int q = 0; q < witnesses.Length; q++)
            {
                int dot = 0;
                var wq = witnesses[q];
                for (int wi = 0; wi < wq.Length; wi++)
                    dot += wq[wi].Weight * Mod(residual[wq[wi].Cell], p);
                if (dot % p == 0) cleared++;
            }
            return cleared;
        }

        private static int[][]? s_coordToBlocks216;
        private static bool[][]? s_coordBlockLookup216;
        private static int[][] CoordToBlocks216 => s_coordToBlocks216 ??= BuildCoordToBlocks216();
        private static bool[][] CoordBlockLookup216 => s_coordBlockLookup216 ??= BuildCoordBlockLookup216();

        private static int[][] BuildCoordToBlocks216()
        {
            var res = new int[Width][];
            for (int h = 0; h < Width; h++)
            {
                int a = h / 16, c = h % 16;
                var list = new List<int>(54);
                for (int b = 0; b < 216; b++)
                    if (Array.IndexOf(BlockCoords216[b][a], c) >= 0)
                        list.Add(b);
                res[h] = [.. list];
            }
            return res;
        }

        private static bool[][] BuildCoordBlockLookup216()
        {
            var res = new bool[Width][];
            for (int h = 0; h < Width; h++)
            {
                var map = new bool[216];
                foreach (int b in CoordToBlocks216[h]) map[b] = true;
                res[h] = map;
            }
            return res;
        }

        // Joint four-law deficit score on a single <2, 2, 2> block b (0 iff activity >= 7, 4D spans == 4,
        // 16D paired-column ranks >= 7, and local 2x2 matrix-rank sums >= 8 on all three orientations).
        internal static int BlockNeed4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv)
        {
            var b = BlockCoords216[blockId];
            Span<int> active = stackalloc int[64];
            Span<int> actIds = stackalloc int[64];
            Span<int> mat = stackalloc int[16 * 64];
            int m = 0;
            for (int offT = 0; offT < x.Length; offT += Width)
            {
                int a = 0;
                for (; a < 3; a++)
                {
                    var q = b[a];
                    int h = offT + 16 * a;
                    if ((Mod(x[h + q[0]], p) | Mod(x[h + q[1]], p) | Mod(x[h + q[2]], p) | Mod(x[h + q[3]], p)) == 0)
                        break;
                }
                if (a == 3)
                {
                    active[m] = offT;
                    actIds[m] = offT / Width;
                    m++;
                }
            }
            int need = 4 * Math.Max(0, 7 - m);
            if (m == 0) return need + 3 * (8 + 12 + 7);
            var actSlice = actIds.Slice(0, m);
            for (int a = 0; a < 3; a++)
            {
                var q = b[a];
                int srank = 0;
                for (int i = 0; i < m; i++)
                {
                    int h = active[i] + 16 * a;
                    int c0 = Mod(x[h + q[0]], p), c1 = Mod(x[h + q[1]], p), c2 = Mod(x[h + q[2]], p), c3 = Mod(x[h + q[3]], p);
                    mat[i] = c0;
                    mat[m + i] = c1;
                    mat[2 * m + i] = c2;
                    mat[3 * m + i] = c3;
                    srank += (c0 * c3 - c1 * c2) % p == 0 ? 1 : 2;
                }
                need += Math.Max(0, 8 - srank) + 3 * (4 - Rank4WithCoLoops(mat.Slice(0, 4 * m), m, p, inv, actSlice, out _));

                int u = (a + 1) % 3, v = (a + 2) % 3;
                var bu = b[u];
                var bv = b[v];
                for (int i = 0; i < m; i++)
                {
                    int offU = active[i] + 16 * u, offV = active[i] + 16 * v;
                    for (int k = 0; k < 16; k++)
                        mat[k * m + i] = Mod(x[offU + bu[k >> 2]], p) * Mod(x[offV + bv[k & 3]], p) % p;
                }
                need += 7 - PairedRankCap7WithCoLoops(mat.Slice(0, 16 * m), m, p, inv, actSlice, out _);
            }
            return need;
        }

        // Fast early-exit boolean 4-law check on a single <2, 2, 2> block b (true iff BlockNeed4Law(x, p, blockId, inv) == 0),
        // avoiding co-loop back-substitution and immediately rejecting on activity < 7, local rank sum < 8, 4D span < 4, or paired rank < 7.
        internal static bool IsBlockClean4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv)
        {
            var b = BlockCoords216[blockId];
            Span<int> active = stackalloc int[64];
            int m = 0;
            for (int offT = 0; offT < x.Length; offT += Width)
            {
                int a = 0;
                for (; a < 3; a++)
                {
                    var q = b[a];
                    int h = offT + 16 * a;
                    if ((Mod(x[h + q[0]], p) | Mod(x[h + q[1]], p) | Mod(x[h + q[2]], p) | Mod(x[h + q[3]], p)) == 0)
                        break;
                }
                if (a == 3) active[m++] = offT;
            }
            if (m < 7) return false;

            Span<int> mat = stackalloc int[16 * 64];
            for (int a = 0; a < 3; a++)
            {
                var q = b[a];
                int srank = 0;
                for (int i = 0; i < m; i++)
                {
                    int h = active[i] + 16 * a;
                    int c0 = Mod(x[h + q[0]], p), c1 = Mod(x[h + q[1]], p), c2 = Mod(x[h + q[2]], p), c3 = Mod(x[h + q[3]], p);
                    mat[i] = c0;
                    mat[m + i] = c1;
                    mat[2 * m + i] = c2;
                    mat[3 * m + i] = c3;
                    srank += (c0 * c3 - c1 * c2) % p == 0 ? 1 : 2;
                }
                if (srank < 8 || !Rank4IsFull(mat.Slice(0, 4 * m), m, p, inv))
                    return false;
            }

            for (int a = 0; a < 3; a++)
            {
                int u = (a + 1) % 3, v = (a + 2) % 3;
                var bu = b[u];
                var bv = b[v];
                for (int i = 0; i < m; i++)
                {
                    int offU = active[i] + 16 * u, offV = active[i] + 16 * v;
                    for (int r = 0; r < 4; r++)
                    {
                        int vu = Mod(x[offU + bu[r]], p);
                        int rowBase = (4 * r) * m + i;
                        mat[rowBase] = vu * Mod(x[offV + bv[0]], p) % p;
                        mat[rowBase + m] = vu * Mod(x[offV + bv[1]], p) % p;
                        mat[rowBase + 2 * m] = vu * Mod(x[offV + bv[2]], p) % p;
                        mat[rowBase + 3 * m] = vu * Mod(x[offV + bv[3]], p) % p;
                    }
                }
                if (!PairedRankAtLeast7(mat.Slice(0, 16 * m), m, p, inv))
                    return false;
            }
            return true;

            static bool Rank4IsFull(Span<int> mat4, int cols, int mod, ReadOnlySpan<int> rec)
            {
                int rk = 0;
                for (int c = 0; c < cols; c++)
                {
                    if (cols - c < 4 - rk) return false;
                    int piv = rk;
                    while (piv < 4 && mat4[piv * cols + c] == 0) piv++;
                    if (piv == 4) continue;
                    if (rk == 3) return true;
                    if (piv != rk)
                        for (int j = c; j < cols; j++) (mat4[rk * cols + j], mat4[piv * cols + j]) = (mat4[piv * cols + j], mat4[rk * cols + j]);
                    int scale = rec[mat4[rk * cols + c]];
                    for (int j = c + 1; j < cols; j++) mat4[rk * cols + j] = mat4[rk * cols + j] * scale % mod;
                    for (int i = rk + 1; i < 4; i++)
                    {
                        int f = mat4[i * cols + c];
                        if (f == 0) continue;
                        int mult = mod - f;
                        for (int j = c + 1; j < cols; j++) mat4[i * cols + j] = (mat4[i * cols + j] + mult * mat4[rk * cols + j]) % mod;
                    }
                    rk++;
                }
                return false;
            }

            static bool PairedRankAtLeast7(Span<int> mat16, int cols, int mod, ReadOnlySpan<int> rec)
            {
                int rk = 0;
                for (int c = 0; c < cols; c++)
                {
                    if (cols - c < 7 - rk) return false;
                    int piv = rk;
                    while (piv < 16 && mat16[piv * cols + c] == 0) piv++;
                    if (piv == 16) continue;
                    if (rk == 6) return true;
                    if (piv != rk)
                        for (int j = c; j < cols; j++) (mat16[rk * cols + j], mat16[piv * cols + j]) = (mat16[piv * cols + j], mat16[rk * cols + j]);
                    int scale = rec[mat16[rk * cols + c]];
                    for (int j = c + 1; j < cols; j++) mat16[rk * cols + j] = mat16[rk * cols + j] * scale % mod;
                    for (int i = rk + 1; i < 16; i++)
                    {
                        int f = mat16[i * cols + c];
                        if (f == 0) continue;
                        int mult = mod - f;
                        for (int j = c + 1; j < cols; j++) mat16[i * cols + j] = (mat16[i * cols + j] + mult * mat16[rk * cols + j]) % mod;
                    }
                    rk++;
                }
                return false;
            }
        }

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
                    for (int v = 1; v < p; v++)
                    {
                        int d = SingleCoordErrorDelta(y, p, res, j, v);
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
                        for (int v = 0; v < p; v++)
                        {
                            if (v == curV) continue;
                            int de = SingleCoordErrorDelta(y, p, res, j, v);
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

        private static bool IsDualFrameClean4Law(int[] x, int p, int[]? evalBasis)
        {
            if (evalBasis is not { Length: 48 } || IsIdentityFrame48(evalBasis)) return true;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            int[] orig = UnapplyBasisFrame(x, evalBasis, p);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(orig, p, b, inv))
                    return false;
            return true;
        }

        // Exhaustive standalone single-coordinate descent + bounded sparsity-preferring non-reversing plateau walk
        // strictly preserving FullFeasible and all four local <2, 2, 2> laws across both frames on an immutable snapshot.
        internal static bool PolishCleanRecordCpu(
            int[] snapshotX, int p, int[]? evalBasis, int seed,
            out int[] improvedX, out int improvedErrors,
            int maxDescentSteps = 48, int maxPlateauSteps = 36)
        {
            improvedX = snapshotX;
            if (p < 2 || snapshotX.Length == 0 || snapshotX.Length % Width != 0)
            {
                improvedErrors = 4097;
                return false;
            }
            bool hasDual = evalBasis is { Length: 48 } && !IsIdentityFrame48(evalBasis);
            int[] inv = new int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(snapshotX, p, b, inv))
                {
                    improvedErrors = FieldResidual(snapshotX, p).Count(v => v != 0);
                    return false;
                }
            if (hasDual && !IsDualFrameClean4Law(snapshotX, p, evalBasis))
            {
                improvedErrors = FieldResidual(snapshotX, p).Count(v => v != 0);
                return false;
            }

            int[] y = snapshotX.ToArray();
            int[] res = FieldResidual(y, p);
            int startErr = res.Count(v => v != 0);
            int curErr = startErr;
            int bestErr = startErr;
            int[] bestSnap = snapshotX;
            var rng = new Random(seed);

            bool CandidatePreservesClean(int[] cand, int changedPos)
            {
                var jBlocks = CoordToBlocks216[changedPos % Width];
                for (int bi = 0; bi < jBlocks.Length; bi++)
                    if (!IsBlockClean4Law(cand, p, jBlocks[bi], inv))
                        return false;
                if (!FullFeasible(cand, p)) return false;
                return !hasDual || IsDualFrameClean4Law(cand, p, evalBasis);
            }

            int RunStrictSingleCoordDescent(int maxSteps)
            {
                var moves = new List<(int De, int ZeroPref, int Pos, int Val)>(256);
                int accepted = 0;
                for (int step = 0; step < maxSteps && curErr > 0; step++)
                {
                    moves.Clear();
                    for (int j = 0; j < y.Length; j++)
                    {
                        int curV = y[j];
                        for (int v = 0; v < p; v++)
                        {
                            if (v == curV) continue;
                            int de = SingleCoordErrorDelta(y, p, res, j, v);
                            if (de < 0) moves.Add((de, v == 0 ? 0 : 1, j, v));
                        }
                    }
                    if (moves.Count == 0) break;
                    moves.Sort();

                    bool stepOk = false;
                    for (int mi = 0; mi < moves.Count; mi++)
                    {
                        var (de, _, pos, val) = moves[mi];
                        int prev = y[pos];
                        y[pos] = val;
                        if (CandidatePreservesClean(y, pos))
                        {
                            ApplySingleCoordResidualDelta(y, p, res, pos, prev, val);
                            curErr += de;
                            accepted++;
                            stepOk = true;
                            if (curErr < bestErr)
                            {
                                bestErr = curErr;
                                bestSnap = y.ToArray();
                            }
                            break;
                        }
                        y[pos] = prev;
                    }
                    if (!stepOk) break;
                }
                return accepted;
            }

            RunStrictSingleCoordDescent(maxDescentSteps);

            // Bounded non-reversing equal-or-better (de <= 0) sparsity-preferring walk to escape scalar local plateaus.
            if (maxPlateauSteps > 0 && curErr > 0)
            {
                var plateauMoves = new List<(int De, int ZeroPref, int Tie, int Pos, int Val)>(512);
                int lastPos = -1;
                for (int pStep = 0; pStep < maxPlateauSteps && curErr > 0; pStep++)
                {
                    plateauMoves.Clear();
                    for (int j = 0; j < y.Length; j++)
                    {
                        if (j == lastPos) continue;
                        int curV = y[j];
                        for (int v = 0; v < p; v++)
                        {
                            if (v == curV) continue;
                            int de = SingleCoordErrorDelta(y, p, res, j, v);
                            if (de <= 0) plateauMoves.Add((de, v == 0 ? 0 : 1, rng.Next(), j, v));
                        }
                    }
                    if (plateauMoves.Count == 0) break;
                    plateauMoves.Sort();

                    bool moved = false;
                    int cap = Math.Min(plateauMoves.Count, hasDual ? 96 : 256);
                    for (int mi = 0; mi < cap; mi++)
                    {
                        var (de, _, _, pos, val) = plateauMoves[mi];
                        int prev = y[pos];
                        y[pos] = val;
                        if (CandidatePreservesClean(y, pos))
                        {
                            ApplySingleCoordResidualDelta(y, p, res, pos, prev, val);
                            curErr += de;
                            lastPos = pos;
                            moved = true;
                            if (curErr < bestErr)
                            {
                                bestErr = curErr;
                                bestSnap = y.ToArray();
                                RunStrictSingleCoordDescent(16);
                            }
                            break;
                        }
                        y[pos] = prev;
                    }
                    if (!moved) break;
                }
            }

            // Stage 2: Exact Delta P == 0 proportional-leg GL_2(F_p) two-product shears + residual-targeted same-product
            // two-leg quadratic clean moves to escape 1-coordinate clean local minima (e.g. R46=39, R45=60, R42=76, R43=105).
            if (curErr > 0)
            {
                int nProd = y.Length / Width;
                var propPairs = new List<(int T1, int T2, int Ax, int Lambda)>(32);
                for (int a = 0; a < 3; a++)
                {
                    for (int t1 = 0; t1 < nProd; t1++)
                    {
                        int off1 = Width * t1 + 16 * a;
                        int firstNz = -1;
                        for (int c = 0; c < 16; c++)
                            if (y[off1 + c] != 0) { firstNz = c; break; }
                        if (firstNz < 0) continue;
                        for (int t2 = t1 + 1; t2 < nProd; t2++)
                        {
                            int off2 = Width * t2 + 16 * a;
                            int v2 = y[off2 + firstNz];
                            if (v2 == 0) continue;
                            int lam = y[off1 + firstNz] * inv[v2] % p;
                            bool prop = true;
                            for (int c = 0; c < 16; c++)
                                if (y[off2 + c] * lam % p != y[off1 + c]) { prop = false; break; }
                            if (prop) propPairs.Add((t1, t2, a, lam));
                        }
                    }
                }

                if (propPairs.Count > 0)
                {
                    int startIdx = rng.Next(propPairs.Count);
                    int shearTried = 0;
                    Span<int> saveB = stackalloc int[16];
                    Span<int> saveC = stackalloc int[16];
                    for (int pi = 0; pi < propPairs.Count && shearTried < 10 && curErr > 0; pi++)
                    {
                        var (t1, t2, a, lam) = propPairs[(startIdx + pi) % propPairs.Count];
                        int offA1 = Width * t1 + 16 * a, offA2 = Width * t2 + 16 * a;
                        bool anyNzA = false, stillProp = true;
                        for (int c = 0; c < 16; c++)
                        {
                            if (y[offA1 + c] != 0) anyNzA = true;
                            if (y[offA2 + c] * lam % p != y[offA1 + c]) { stillProp = false; break; }
                        }
                        if (!anyNzA || !stillProp) continue;
                        int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                        int offB1 = Width * t1 + 16 * bAx, offB2 = Width * t2 + 16 * bAx;
                        int offC1 = Width * t1 + 16 * cAx, offC2 = Width * t2 + 16 * cAx;
                        y.AsSpan(offB1, 16).CopyTo(saveB);
                        y.AsSpan(offC2, 16).CopyTo(saveC);

                        bool acceptedShear = false;
                        for (int sTry = 1; sTry < p; sTry++)
                        {
                            int s = 1 + (sTry - 1 + pi) % (p - 1);
                            int sLam = s * lam % p;
                            int nnzDelta = 0;
                            for (int c = 0; c < 16; c++)
                            {
                                int nb1 = (saveB[c] + s * y[offB2 + c]) % p;
                                int nc2 = Mod(saveC[c] - sLam * y[offC1 + c], p);
                                if (nb1 == 0 && saveB[c] != 0) nnzDelta--;
                                else if (nb1 != 0 && saveB[c] == 0) nnzDelta++;
                                if (nc2 == 0 && saveC[c] != 0) nnzDelta--;
                                else if (nc2 != 0 && saveC[c] == 0) nnzDelta++;
                                y[offB1 + c] = nb1;
                                y[offC2 + c] = nc2;
                            }
                            if (nnzDelta > 2)
                            {
                                saveB.CopyTo(y.AsSpan(offB1, 16));
                                saveC.CopyTo(y.AsSpan(offC2, 16));
                                continue;
                            }
                            shearTried++;
                            bool cleanOk = FullFeasible(y, p);
                            for (int b = 0; cleanOk && b < 216; b++)
                                if (!IsBlockClean4Law(y, p, b, inv)) cleanOk = false;
                            if (cleanOk && hasDual && !IsDualFrameClean4Law(y, p, evalBasis))
                                cleanOk = false;
                            if (cleanOk)
                            {
                                // Exact GL_2 shear leaves tensor P and residual res identically unchanged!
                                acceptedShear = true;
                                RunStrictSingleCoordDescent(20);
                                break;
                            }
                            saveB.CopyTo(y.AsSpan(offB1, 16));
                            saveC.CopyTo(y.AsSpan(offC2, 16));
                        }
                        if (acceptedShear && curErr < bestErr)
                        {
                            bestErr = curErr;
                            bestSnap = y.ToArray();
                        }
                    }
                }

                // Residual-targeted same-product two-leg quadratic clean moves:
                var errIds = new List<int>(curErr);
                for (int u = 0; u < 4096; u++)
                    if (res[u] != 0) errIds.Add(u);
                int eCheck = Math.Min(errIds.Count, hasDual ? 10 : 20);
                int eOffset = errIds.Count > 0 ? rng.Next(errIds.Count) : 0;
                for (int ei = 0; ei < eCheck && curErr > 0; ei++)
                {
                    int cell = errIds[(eOffset + ei) % errIds.Count];
                    if (res[cell] == 0) continue;
                    int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                    bool quadImproved = false;
                    for (int t = 0; t < nProd && !quadImproved; t++)
                    {
                        for (int fAx = 0; fAx < 3 && !quadImproved; fAx++)
                        {
                            int cf = fAx == 0 ? i0 : fAx == 1 ? i1 : i2;
                            if (y[Width * t + 16 * fAx + cf] == 0) continue;
                            int aAx = (fAx + 1) % 3, bAx = (fAx + 2) % 3;
                            int ca = aAx == 0 ? i0 : aAx == 1 ? i1 : i2;
                            int cb = bAx == 0 ? i0 : bAx == 1 ? i1 : i2;
                            int posA = Width * t + 16 * aAx + ca;
                            int posB = Width * t + 16 * bAx + cb;
                            int origA = y[posA], origB = y[posB];

                            for (int vA = 1; vA < p && !quadImproved; vA++)
                            {
                                if (vA == origA) continue;
                                int deA = SingleCoordErrorDelta(y, p, res, posA, vA);
                                if (deA > 4) continue;
                                y[posA] = vA;
                                ApplySingleCoordResidualDelta(y, p, res, posA, origA, vA);

                                int bestVb = -1, bestDeTotal = 0;
                                for (int vB = 1; vB < p; vB++)
                                {
                                    if (vB == origB) continue;
                                    int deTot = deA + SingleCoordErrorDelta(y, p, res, posB, vB);
                                    if (deTot < bestDeTotal) { bestDeTotal = deTot; bestVb = vB; }
                                }
                                if (bestVb >= 0)
                                {
                                    y[posB] = bestVb;
                                    bool ok2 = CandidatePreservesClean(y, posA);
                                    if (ok2)
                                    {
                                        var bBlocks = CoordToBlocks216[posB % Width];
                                        for (int bi = 0; bi < bBlocks.Length; bi++)
                                            if (!IsBlockClean4Law(y, p, bBlocks[bi], inv)) { ok2 = false; break; }
                                    }
                                    if (ok2)
                                    {
                                        ApplySingleCoordResidualDelta(y, p, res, posB, origB, bestVb);
                                        curErr += bestDeTotal;
                                        quadImproved = true;
                                        if (curErr < bestErr)
                                        {
                                            bestErr = curErr;
                                            bestSnap = y.ToArray();
                                        }
                                        RunStrictSingleCoordDescent(16);
                                        break;
                                    }
                                    y[posB] = origB;
                                }
                                ApplySingleCoordResidualDelta(y, p, res, posA, vA, origA);
                                y[posA] = origA;
                            }
                        }
                    }
                }
            }

            int[] swapStart = !ReferenceEquals(bestSnap, snapshotX) ? bestSnap : snapshotX;
            if (TryCompensatedCleanSwapPolish(swapStart, p, evalBasis, maxSteps: 14, rng, out int[] swapBest))
            {
                int swErr = FieldResidual(swapBest, p).Count(v => v != 0);
                if (swErr < bestErr)
                {
                    bestErr = swErr;
                    bestSnap = swapBest;
                }
            }

            if (!ReferenceEquals(bestSnap, snapshotX))
            {
                int exactBestErr = FieldResidual(bestSnap, p).Count(v => v != 0);
                if (exactBestErr != bestErr)
                    throw new InvalidDataException($"PolishCleanRecordCpu residual drift ({exactBestErr} != {bestErr})");
            }
            improvedX = bestSnap;
            improvedErrors = bestErr;
            return bestErr < startErr && !ReferenceEquals(bestSnap, snapshotX);
        }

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

        // Breaks the 0 x 0 bilinear alternating-least-squares saddle on Screen-viable exact windows:
        // opens minimal 2x2 rank-2 diagonal entries on the non-editable vanishing restricted legs of 1-leg/0-leg window donors
        // so Pass 0's single-leg Jacobian has nonzero columns inside deficient <2, 2, 2> blocks.
        internal static bool TrySeedExactWindowDonors(
            int[] x, int p, ReadOnlySpan<int> ids, ReadOnlySpan<int> axes, Random rng, out int[] seededX)
        {
            seededX = x.ToArray();
            int n = seededX.Length / Width;
            if (n == 0 || ids.Length == 0 || p < 2) return false;

            Span<int> slotOf = stackalloc int[64];
            slotOf.Slice(0, n).Fill(-1);
            for (int k = 0; k < ids.Length; k++)
                if ((uint)ids[k] < (uint)n) slotOf[ids[k]] = k;

            bool anyChanged = false;
            for (int pass = 0; pass < 3; pass++)
            {
                bool passSeeded = false;
                for (int b = 0; b < 216; b++)
                {
                    var bc = BlockCoords216[b];
                    int mc = 0;
                    for (int t = 0; t < n; t++)
                    {
                        bool h0 = false, h1 = false, h2 = false;
                        for (int c = 0; c < 4; c++)
                        {
                            if (Mod(seededX[Width * t + bc[0][c]], p) != 0) h0 = true;
                            if (Mod(seededX[Width * t + 16 + bc[1][c]], p) != 0) h1 = true;
                            if (Mod(seededX[Width * t + 32 + bc[2][c]], p) != 0) h2 = true;
                        }
                        int k = slotOf[t];
                        if (k < 0)
                        {
                            if (h0 && h1 && h2) mc++;
                        }
                        else
                        {
                            int e = axes[k];
                            bool frozenOk = e switch { 0 => h1 && h2, 1 => h2 && h0, _ => h0 && h1 };
                            if (frozenOk) mc++;
                        }
                    }
                    if (mc >= 7) continue;

                    int need = 7 - mc;
                    for (int tier = 1; tier >= 0 && need > 0; tier--)
                    {
                        for (int k = 0; k < ids.Length && need > 0; k++)
                        {
                            int t = ids[k];
                            int e = axes[k];
                            int f1 = (e + 1) % 3, f2 = (e + 2) % 3;
                            bool hf1 = false, hf2 = false;
                            for (int c = 0; c < 4; c++)
                            {
                                if (Mod(seededX[Width * t + 16 * f1 + bc[f1][c]], p) != 0) hf1 = true;
                                if (Mod(seededX[Width * t + 16 * f2 + bc[f2][c]], p) != 0) hf2 = true;
                            }
                            if (hf1 && hf2) continue;
                            int haveFrozen = (hf1 ? 1 : 0) + (hf2 ? 1 : 0);
                            if (haveFrozen != tier) continue;
                            if (!hf1)
                            {
                                seededX[Width * t + 16 * f1 + bc[f1][0]] = 1 + rng.Next(p - 1);
                                seededX[Width * t + 16 * f1 + bc[f1][3]] = 1 + rng.Next(p - 1);
                            }
                            if (!hf2)
                            {
                                seededX[Width * t + 16 * f2 + bc[f2][0]] = 1 + rng.Next(p - 1);
                                seededX[Width * t + 16 * f2 + bc[f2][3]] = 1 + rng.Next(p - 1);
                            }
                            need--;
                            passSeeded = true;
                            anyChanged = true;
                        }
                    }
                }
                if (!passSeeded) break;
            }

            if (!anyChanged) return false;
            if (!FullFeasible(seededX, p))
                (seededX, _, _) = AbsorbAndRefill(seededX, p);
            return FullFeasible(seededX, p);
        }

        // Exact full-window 4096 x (16*w) sparse L*U linear solver over F_p:
        // guarantees exact 0-error closure whenever R(x) lies in the full window Jacobian column space
        // (fixing 47-column subminor blindness) and accepts strict full-window tangential error drops.
        internal static bool TrySolveExactWindowLinearClosure(
            int[] x, int p, ReadOnlySpan<int> starts, ReadOnlySpan<int> axes, int[]?[][]? blocks,
            Func<int[], bool>? accept, out int[] solvedX, out int solvedErrors) =>
            TrySolveExactWindowLinearClosure(x, p, starts, axes, blocks, accept, out solvedX, out solvedErrors, out _);

        internal static bool TrySolveExactWindowLinearClosure(
            int[] x, int p, ReadOnlySpan<int> starts, ReadOnlySpan<int> axes, int[]?[][]? blocks,
            Func<int[], bool>? accept, out int[] solvedX, out int solvedErrors, out bool linearConsistent)
        {
            solvedX = x;
            solvedErrors = -1;
            linearConsistent = false;
            int w = starts.Length;
            int cols = 16 * w;
            if (w == 0 || cols > 384 || p is < 2 or > 15) return false;

            Span<byte> inv = stackalloc byte[16];
            for (int v = 1; v < p; v++) inv[v] = (byte)Reciprocal(v, p);
            Span<byte> modP = stackalloc byte[256];
            for (int u = 0; u < 256; u++) modP[u] = (byte)(u % p);

            var rowsL = new ushort[]?[4096];
            short[] pivRankAtCell = new short[4096];
            Array.Fill(pivRankAtCell, (short)-1);
            int[] pivCol = new int[cols];
            int strideU = cols + 1;
            byte[] upperU = new byte[cols * strideU];
            byte[] work = new byte[4096];
            int rk = 0;

            for (int j = 0; j < cols; j++)
            {
                int slot = j / 16, rem = j % 16;
                int start = starts[slot], axis = axes[slot], col = 16 * axis + rem;
                int[]? image = blocks?[slot]?[col];
                if (image is { Length: 0 }) continue; // Locked coordinate

                Array.Clear(work, 0, 4096);
                int minCell = 4096, maxCell = -1;
                if (image == null)
                {
                    int b = (axis + 1) % 3, c = (axis + 2) % 3;
                    int offB = start + 16 * b, offC = start + 16 * c;
                    int shA = 8 - 4 * axis, shB = 8 - 4 * b, shC = 8 - 4 * c;
                    int cellA = rem << shA;
                    for (int jj = 0; jj < 16; jj++)
                    {
                        int bv = Mod(x[offB + jj], p);
                        if (bv == 0) continue;
                        int cellAB = cellA | (jj << shB);
                        for (int kk = 0; kk < 16; kk++)
                        {
                            int cv = Mod(x[offC + kk], p);
                            if (cv == 0) continue;
                            int cell = cellAB | (kk << shC);
                            work[cell] = modP[work[cell] + bv * cv];
                            if (cell < minCell) minCell = cell;
                            if (cell > maxCell) maxCell = cell;
                        }
                    }
                }
                else
                {
                    for (int u = 0; u < image.Length; u++)
                    {
                        int scale = Mod(image[u], p);
                        if (scale == 0) continue;
                        int mode = u % Width / 16;
                        int tOff = start + u / Width * Width;
                        int b = (mode + 1) % 3, c = (mode + 2) % 3;
                        int offB = tOff + 16 * b, offC = tOff + 16 * c;
                        for (int jj = 0; jj < 16; jj++)
                        {
                            int bv = Mod(x[offB + jj], p);
                            if (bv == 0) continue;
                            for (int kk = 0; kk < 16; kk++)
                            {
                                int cv = Mod(x[offC + kk], p);
                                if (cv == 0) continue;
                                int cell = Index47(mode, u % 16, 16 * jj + kk);
                                work[cell] = (byte)((work[cell] + scale * bv * cv) % p);
                                if (cell < minCell) minCell = cell;
                                if (cell > maxCell) maxCell = cell;
                            }
                        }
                    }
                }
                if (minCell > maxCell) continue;

                for (int cur = minCell; cur <= maxCell; cur++)
                {
                    byte f = work[cur];
                    if (f == 0) continue;
                    var pivRow = rowsL[cur];
                    if (pivRow == null)
                    {
                        int r = rk++;
                        pivRankAtCell[cur] = (short)r;
                        pivCol[r] = j;
                        upperU[r * strideU + j] = f;
                        byte sc = inv[f];
                        int nnz = 1;
                        for (int m = cur + 1; m <= maxCell; m++)
                            if (work[m] != 0) nnz++;
                        var packed = new ushort[nnz];
                        packed[0] = (ushort)((cur << 4) | 1);
                        int pos = 1;
                        for (int m = cur + 1; m <= maxCell; m++)
                        {
                            byte wm = work[m];
                            if (wm != 0) packed[pos++] = (ushort)((m << 4) | modP[wm * sc]);
                        }
                        rowsL[cur] = packed;
                        break;
                    }
                    else
                    {
                        int r = pivRankAtCell[cur];
                        upperU[r * strideU + j] = f;
                        int mult = p - f;
                        work[cur] = 0;
                        for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                        {
                            ushort pk = pivRow[rIdx];
                            int colCell = pk >> 4;
                            work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                            if (colCell > maxCell) maxCell = colCell;
                        }
                    }
                }
            }

            if (rk == 0) return false;

            int[] res = FieldResidual(x, p);
            Array.Clear(work, 0, 4096);
            int initErr = 0, rMin = 4096, rMax = -1;
            for (int u = 0; u < 4096; u++)
            {
                int rv = Mod(res[u], p);
                if (rv != 0)
                {
                    work[u] = (byte)rv;
                    initErr++;
                    if (u < rMin) rMin = u;
                    if (u > rMax) rMax = u;
                }
            }
            if (initErr == 0) { linearConsistent = true; solvedErrors = 0; return true; }

            int remNormal = 0;
            for (int cur = rMin; cur <= rMax; cur++)
            {
                byte f = work[cur];
                if (f == 0) continue;
                var pivRow = rowsL[cur];
                if (pivRow == null)
                {
                    remNormal++;
                    continue;
                }
                int r = pivRankAtCell[cur];
                upperU[r * strideU + cols] = f;
                int mult = p - f;
                work[cur] = 0;
                for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                {
                    ushort pk = pivRow[rIdx];
                    int colCell = pk >> 4;
                    work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                    if (colCell > rMax) rMax = colCell;
                }
            }

            linearConsistent = remNormal == 0;
            if (remNormal >= initErr) return false;

            Span<byte> delta = stackalloc byte[cols];
            delta.Clear();
            for (int r = rk - 1; r >= 0; r--)
            {
                int rowOff = r * strideU;
                int rhsVal = upperU[rowOff + cols];
                for (int s = r + 1; s < rk; s++)
                {
                    int pc = pivCol[s];
                    int dv = delta[pc];
                    if (dv != 0) rhsVal += (p - upperU[rowOff + pc]) * dv;
                }
                int pcSelf = pivCol[r];
                delta[pcSelf] = modP[(rhsVal % p) * inv[upperU[rowOff + pcSelf]]];
            }

            int[] cand = x.ToArray();
            for (int j = 0; j < cols; j++)
            {
                int v = delta[j];
                if (v == 0) continue;
                int slot = j / 16, rem = j % 16;
                int start = starts[slot], col = 16 * axes[slot] + rem;
                int[]? image = blocks?[slot]?[col];
                if (image == null) cand[start + col] = (Mod(cand[start + col], p) + v) % p;
                else
                {
                    for (int u = 0; u < image.Length; u++)
                        cand[start + u] = (Mod(cand[start + u], p) + v * Mod(image[u], p)) % p;
                }
            }

            int actualErr = FieldResidual(cand, p).Count(v => v != 0);
            if (actualErr != remNormal)
                throw new InvalidDataException($"Exact window LU replay mismatch ({actualErr} != {remNormal})");
            if (actualErr > 0 && (!HasProducts(cand) || accept?.Invoke(cand) == false))
                return false;

            solvedX = cand;
            solvedErrors = actualErr;
            return true;
        }
    }
}
