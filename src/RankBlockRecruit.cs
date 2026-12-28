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
                workX = sourceX;
                blockId = 0;
                unappliedFrame = false;
                recruitedBlockMask = 0;
                windowIds = [];
                return false;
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
            if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
            {
                workX = sourceX;
                targetBlocks = [];
                protectedExactBlocks = [];
                unappliedFrame = false;
                recruitedMask = 0;
                windowIds = [];
                return false;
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
                    if (TryApplyWitnessCoupledEscape(openedAny ? yPaired : baseX, p, evalBasis, keptArr, rng,
                        out int[] yEsc, out int escProd))
                    {
                        yPaired = yEsc;
                        editedProds |= 1UL << escProd;
                        openedAny = true;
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
    }
}
