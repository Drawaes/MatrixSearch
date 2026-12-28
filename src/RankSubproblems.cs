using System.Numerics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        // 216 coordinate-pair restrictions (I, J, K) in C(4, 2)^3 mapping T_4 to <2, 2, 2>.
        // Over every field F:
        // (1) Winograd (1971): |A_b(P)| >= 7 active products on each of the 216 blocks;
        // (2) Local 4D conciseness: dim span{u_{b,r}^{(a)} : r in A_b(P)} = 4 on all 3 legs,
        //     with ||Pi_b(T_4 - P)||_0 >= 2 * (4 - min_a s_{b,a}(P)) and 27 disjoint 8-block partition floors;
        // (3) Local 16D paired-column Winograd rank: rk{u_{b,r}^{(b)} x u_{b,r}^{(c)} : r in A_b(P)} >= 7,
        //     yielding monotone co-loop matroid replacement covers |S \ C_{b,a}(P)| >= 7 - rho_{b,a}(P)
        //     and |S \ L_{b,a}(P)| >= 4 - s_{b,a}(P).
        internal static readonly int[][] IndexPairs2x2 =
        [
            [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
        ];

        // The 3 partitions of {0, 1, 2, 3} into two complementary 2-element index pairs:
        // ({0,1}, {2,3}) -> (0, 5), ({0,2}, {1,3}) -> (1, 4), ({0,3}, {1,2}) -> (2, 3).
        private static readonly int[][] DisjointPairSplits3 =
        [
            [0, 5], [1, 4], [2, 3]
        ];

        internal static readonly ushort[] SubmatrixMasks36 = BuildSubmatrixMasks36();
        internal static readonly (int M0, int M1, int M2)[] BlockMaskTriples216 = BuildBlockTriples216();
        internal static readonly int[][][] BlockCoords216 = BuildBlockCoords216();

        private static ushort[] BuildSubmatrixMasks36()
        {
            var masks = new ushort[36];
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                {
                    ushort m = 0;
                    foreach (int i in IndexPairs2x2[r])
                        foreach (int j in IndexPairs2x2[c])
                            m |= (ushort)(1 << (4 * i + j));
                    masks[6 * r + c] = m;
                }
            return masks;
        }

        private static (int M0, int M1, int M2)[] BuildBlockTriples216()
        {
            var triples = new (int, int, int)[216];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                        triples[idx++] = (6 * i + j, 6 * j + k, 6 * k + i);
            return triples;
        }

        private static int[][][] BuildBlockCoords216()
        {
            var blocks = new int[216][][];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                    {
                        blocks[idx++] =
                        [
                            RectCoords(IndexPairs2x2[i], IndexPairs2x2[j]),
                            RectCoords(IndexPairs2x2[j], IndexPairs2x2[k]),
                            RectCoords(IndexPairs2x2[k], IndexPairs2x2[i]),
                        ];
                    }
            return blocks;

            static int[] RectCoords(int[] rows, int[] cols)
            {
                int[] res = new int[4];
                int pos = 0;
                foreach (int r in rows)
                    foreach (int c in cols)
                        res[pos++] = 4 * r + c;
                return res;
            }
        }

        internal readonly record struct SubproblemSummary(
            int MinActive,
            int DeficientBlocks,
            int TotalDeficit,
            int WorstBlock,
            bool WorstFromOriginalFrame,
            ulong WorstActiveMask,
            ulong WorstTwoLegDonors,
            ulong WorstOneLegDonors,
            ulong WorstZeroLegDonors,
            ulong[] DeficientActiveMasks,
            int[] DeficientBlockIds,
            int SpanDeficientBlocks = 0,
            int SpanTotalDeficit = 0,
            int PairedDeficientBlocks = 0,
            int ExactBlocks = 0,
            int PartitionErrorFloor = 0,
            int WorstSpanBlock = -1,
            bool WorstSpanFromOriginalFrame = false,
            ulong WorstSpanActiveMask = 0,
            ulong WorstSpanCoLoopsMask = 0,
            int MaxCoLoopNeed = 0,
            (ulong CoLoopMask, byte NeedOutside)[]? CoLoopCovers = null,
            int StructuralPartitionFloor = 0,
            int OrigPartitionErrorFloor = 0);

        internal static int[] IdentityFrame48()
        {
            int[] f = new int[48];
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    f[16 * a + 5 * i] = 1;
            return f;
        }

        internal static bool IsIdentityFrame48(int[]? frame)
        {
            if (frame is not { Length: 48 }) return true;
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        if (frame[16 * a + 4 * i + j] != (i == j ? 1 : 0)) return false;
            return true;
        }

        private static void Invert4x4Mod(ReadOnlySpan<int> mat, Span<int> invOut, int p)
        {
            Span<int> aug = stackalloc int[32];
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++) aug[8 * i + j] = Mod(mat[4 * i + j], p);
                aug[8 * i + 4 + i] = 1;
            }
            for (int col = 0; col < 4; col++)
            {
                int piv = col;
                while (piv < 4 && aug[8 * piv + col] == 0) piv++;
                if (piv == 4)
                {
                    invOut.Clear();
                    for (int d = 0; d < 4; d++) invOut[5 * d] = 1;
                    return;
                }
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
                    invOut[4 * i + j] = aug[8 * i + 4 + j];
        }

        // Map sheared factors y back to original unsheared coordinates via
        // L_a^{orig} = H_a * L_a * H_{(a+1)%3}^{-1}, where H_a = M_a^{-1} is stored in basisInv48.
        internal static int[] UnapplyBasisFrame(ReadOnlySpan<int> y, int[] basisInv48, int p)
        {
            if (IsIdentityFrame48(basisInv48)) return y.ToArray();
            Span<int> hForward = stackalloc int[48];
            for (int a = 0; a < 3; a++)
                Invert4x4Mod(basisInv48.AsSpan(16 * a, 16), hForward.Slice(16 * a, 16), p);

            int[] orig = new int[y.Length];
            Span<int> tmp = stackalloc int[16];
            for (int t = 0; t < y.Length; t += Width)
            {
                for (int a = 0; a < 3; a++)
                {
                    var hLeft = basisInv48.AsSpan(16 * a, 16);
                    var hRight = hForward.Slice(16 * ((a + 1) % 3), 16);
                    var mat = y.Slice(t + 16 * a, 16);
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++) s += hLeft[4 * i + k] * mat[4 * k + j];
                            tmp[4 * i + j] = s % p;
                        }
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++) s += tmp[4 * i + k] * hRight[4 * k + j];
                            orig[t + 16 * a + 4 * i + j] = s % p;
                        }
                }
            }
            return orig;
        }

        // Fast 4-row RREF over F_p returning rank in [0, 4] and co-loop product bitmask.
        private static int Rank4WithCoLoops(Span<int> mat, int cols, int p, ReadOnlySpan<int> inv, ReadOnlySpan<int> colProds, out ulong coLoops)
        {
            coLoops = 0;
            if (cols == 0) return 0;
            Span<int> pivCol = stackalloc int[4];
            int rk = 0;
            for (int c = 0; c < cols && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && mat[piv * cols + c] == 0) piv++;
                if (piv == 4) continue;
                if (piv != rk)
                    for (int j = c; j < cols; j++) (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
                int scale = inv[mat[rk * cols + c]];
                mat[rk * cols + c] = 1;
                for (int j = c + 1; j < cols; j++) mat[rk * cols + j] = mat[rk * cols + j] * scale % p;
                for (int i = 0; i < 4; i++)
                {
                    if (i == rk) continue;
                    int f = mat[i * cols + c];
                    if (f == 0) continue;
                    mat[i * cols + c] = 0;
                    int mult = p - f;
                    for (int j = c + 1; j < cols; j++) mat[i * cols + j] = (mat[i * cols + j] + mult * mat[rk * cols + j]) % p;
                }
                pivCol[rk++] = c;
            }
            for (int r = 0; r < rk; r++)
            {
                int w = 0;
                int rowOff = r * cols;
                for (int j = pivCol[r]; j < cols; j++)
                    if (mat[rowOff + j] != 0 && ++w > 1) break;
                if (w == 1) coLoops |= 1UL << colProds[pivCol[r]];
            }
            return rk;
        }

        // Fast 16-row paired-slice RREF over F_p with early stop once rank reaches 7 (Winograd threshold).
        // Whenever rank < 7, completes full RREF back-substitution on the <=6 pivot rows to extract exact co-loops.
        private static int PairedRankCap7WithCoLoops(Span<int> mat, int cols, int p, ReadOnlySpan<int> inv, ReadOnlySpan<int> colProds, out ulong coLoops)
        {
            coLoops = 0;
            if (cols == 0) return 0;
            Span<int> pivCol = stackalloc int[7];
            int rk = 0;
            for (int c = 0; c < cols; c++)
            {
                int piv = rk;
                while (piv < 16 && mat[piv * cols + c] == 0) piv++;
                if (piv == 16) continue;
                if (rk == 6) return 7; // Guaranteed >= 7; not paired-deficient and emits no cover constraint.
                if (piv != rk)
                    for (int j = c; j < cols; j++) (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
                int scale = inv[mat[rk * cols + c]];
                mat[rk * cols + c] = 1;
                for (int j = c + 1; j < cols; j++) mat[rk * cols + j] = mat[rk * cols + j] * scale % p;
                for (int i = rk + 1; i < 16; i++)
                {
                    int f = mat[i * cols + c];
                    if (f == 0) continue;
                    mat[i * cols + c] = 0;
                    int mult = p - f;
                    for (int j = c + 1; j < cols; j++) mat[i * cols + j] = (mat[i * cols + j] + mult * mat[rk * cols + j]) % p;
                }
                pivCol[rk++] = c;
            }
            // Rank is < 7: back-substitute upper triangle on the <=6 pivot rows to identify weight-1 co-loops.
            for (int r = rk - 1; r > 0; r--)
            {
                int pc = pivCol[r];
                for (int i = 0; i < r; i++)
                {
                    int f = mat[i * cols + pc];
                    if (f == 0) continue;
                    mat[i * cols + pc] = 0;
                    int mult = p - f;
                    for (int j = pc + 1; j < cols; j++) mat[i * cols + j] = (mat[i * cols + j] + mult * mat[r * cols + j]) % p;
                }
            }
            for (int r = 0; r < rk; r++)
            {
                int w = 0;
                int rowOff = r * cols;
                for (int j = pivCol[r]; j < cols; j++)
                    if (mat[rowOff + j] != 0 && ++w > 1) break;
                if (w == 1) coLoops |= 1UL << colProds[pivCol[r]];
            }
            return rk;
        }

        // Zero-allocation fast gate for hot JointBatchStep / BlockRecruit candidate acceptance checks.
        internal static void Evaluate216FastGate(ReadOnlySpan<int> x, int p, int[]? basisInv48,
            out int defBlocks, out int spanDefBlocks)
        {
            Evaluate216FastSingle(x, p, out defBlocks, out spanDefBlocks);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                int[] orig = UnapplyBasisFrame(x, basisInv48, p);
                Evaluate216FastSingle(orig, p, out int origDef, out int origSpanDef);
                if (origDef > defBlocks) defBlocks = origDef;
                if (origSpanDef > spanDefBlocks) spanDefBlocks = origSpanDef;
            }

            static void Evaluate216FastSingle(ReadOnlySpan<int> cand, int mod, out int actDefOut, out int spanDefOut)
            {
                int n = cand.Length / Width;
                Span<ulong> legSubActive = stackalloc ulong[3 * 36];
                legSubActive.Clear();
                for (int t = 0; t < n; t++)
                {
                    ulong bit = 1UL << t;
                    for (int a = 0; a < 3; a++)
                    {
                        ushort nz = 0;
                        int baseOff = Width * t + 16 * a;
                        for (int c = 0; c < 16; c++)
                            if (cand[baseOff + c] != 0) nz |= (ushort)(1 << c);
                        if (nz == 0) continue;
                        int legBase = 36 * a;
                        for (int m = 0; m < 36; m++)
                            if ((nz & SubmatrixMasks36[m]) != 0) legSubActive[legBase + m] |= bit;
                    }
                }
                Span<int> inv = stackalloc int[Math.Max(2, mod)];
                if (mod >= 2)
                    for (int v = 1; v < mod; v++) inv[v] = Reciprocal(v, mod);

                Span<int> actProds = stackalloc int[64];
                Span<int> legMat = stackalloc int[4 * 64];
                int actDef = 0, spanDef = 0;
                for (int b = 0; b < 216; b++)
                {
                    var (m0, m1, m2) = BlockMaskTriples216[b];
                    ulong active = legSubActive[m0] & legSubActive[36 + m1] & legSubActive[72 + m2];
                    int count = BitOperations.PopCount(active);
                    if (count < 7) actDef++;
                    if (mod < 2) continue;
                    if (count < 4) { spanDef++; continue; }
                    int ac = 0;
                    for (ulong bits = active; bits != 0; bits &= bits - 1)
                        actProds[ac++] = BitOperations.TrailingZeroCount(bits);
                    var bc = BlockCoords216[b];
                    bool blockSpanFail = false;
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = bc[a];
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int off = Width * actProds[idx] + 16 * a;
                            legMat[idx] = Mod(cand[off + ca[0]], mod);
                            legMat[ac + idx] = Mod(cand[off + ca[1]], mod);
                            legMat[2 * ac + idx] = Mod(cand[off + ca[2]], mod);
                            legMat[3 * ac + idx] = Mod(cand[off + ca[3]], mod);
                        }
                        if (Rank4WithCoLoops(legMat.Slice(0, 4 * ac), ac, mod, inv, actProds.Slice(0, ac), out _) < 4)
                        {
                            blockSpanFail = true;
                            break;
                        }
                    }
                    if (blockSpanFail) spanDef++;
                }
                actDefOut = actDef;
                spanDefOut = spanDef;
            }
        }

        // Count how many of the 216 <2, 2, 2> blocks compute T_2 with zero error in the given residual.
        internal static int CountExactBlocksFromResidual(ReadOnlySpan<int> residual)
        {
            if (residual.Length < 4096) return 0;
            int exact = 0;
            Span<int> v4 = stackalloc int[4];
            for (int b = 0; b < 216; b++)
            {
                var bc = BlockCoords216[b];
                bool ok = true;
                for (int i0 = 0; i0 < 4 && ok; i0++)
                {
                    int u0 = bc[0][i0] << 8;
                    for (int i1 = 0; i1 < 4 && ok; i1++)
                    {
                        int u01 = u0 | (bc[1][i1] << 4);
                        for (int i2 = 0; i2 < 4; i2++)
                            if (residual[u01 | bc[2][i2]] != 0) { ok = false; break; }
                    }
                }
                if (ok) exact++;
            }
            return exact;
        }

        internal static bool BlocksAreExact(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> blockIds, ReadOnlySpan<int> precomputedResidual = default)
        {
            if (blockIds.IsEmpty) return true;
            int n = x.Length / Width;
            Span<int> act = stackalloc int[64];
            for (int bi = 0; bi < blockIds.Length; bi++)
            {
                int b = blockIds[bi];
                if ((uint)b >= 216) continue;
                var bc = BlockCoords216[b];
                if (!precomputedResidual.IsEmpty)
                {
                    for (int i0 = 0; i0 < 4; i0++)
                    {
                        int u0 = bc[0][i0] << 8;
                        for (int i1 = 0; i1 < 4; i1++)
                        {
                            int u01 = u0 | (bc[1][i1] << 4);
                            for (int i2 = 0; i2 < 4; i2++)
                                if (precomputedResidual[u01 | bc[2][i2]] != 0) return false;
                        }
                    }
                    continue;
                }

                int ac = 0;
                for (int t = 0; t < n; t++)
                {
                    bool ok = true;
                    for (int a = 0; a < 3; a++)
                    {
                        int off = Width * t + 16 * a;
                        var ca = bc[a];
                        if (x[off + ca[0]] == 0 && x[off + ca[1]] == 0 && x[off + ca[2]] == 0 && x[off + ca[3]] == 0)
                        { ok = false; break; }
                    }
                    if (ok) act[ac++] = t;
                }
                if (ac < 7) return false;
                for (int i0 = 0; i0 < 4; i0++)
                {
                    int c0 = bc[0][i0];
                    for (int i1 = 0; i1 < 4; i1++)
                    {
                        int c1 = bc[1][i1];
                        for (int i2 = 0; i2 < 4; i2++)
                        {
                            int c2 = bc[2][i2];
                            int want = (c0 & 3) == (c1 >> 2) && (c1 & 3) == (c2 >> 2) && (c2 & 3) == (c0 >> 2) ? 1 : 0;
                            int got = 0;
                            for (int idx = 0; idx < ac; idx++)
                            {
                                int t = act[idx];
                                int v0 = x[Width * t + c0];
                                if (v0 == 0) continue;
                                int v1 = x[Width * t + 16 + c1];
                                if (v1 == 0) continue;
                                int v2 = x[Width * t + 32 + c2];
                                if (v2 == 0) continue;
                                got += v0 * v1 % p * v2;
                            }
                            if (Mod(want - got, p) != 0) return false;
                        }
                    }
                }
            }
            return true;
        }

        // Exact one-pass necessary condition for a single-leg GPU PrepareJoint solve (x, p, starts, axes, blocks):
        // accounts for frozen products outside `starts`, the two frozen legs on every editable product in `starts`,
        // and per-coordinate locks in `blocks` across all 216 <2, 2, 2> subproblems (activity >= 7, 4D leg spans = 4,
        // and 16D paired-column Winograd ranks >= 7). Applies strictly to that single pass (subsequent passes rotate axes).
        internal static bool CanCloseAll216InOnePass(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> starts,
            ReadOnlySpan<int> axes, int[]?[][]? blocks, out int obstructedBlocks)
        {
            obstructedBlocks = 0;
            int n = x.Length / Width;
            if (n == 0 || p < 2) return true;
            Span<int> editSlot = stackalloc int[64];
            editSlot.Slice(0, n).Fill(-1);
            for (int k = 0; k < starts.Length; k++)
            {
                int t = starts[k] / Width;
                if ((uint)t < (uint)n) editSlot[t] = k;
            }

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);

            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            legSubActive.Clear();
            for (int t = 0; t < n; t++)
            {
                ulong bit = 1UL << t;
                for (int a = 0; a < 3; a++)
                {
                    ushort nz = 0;
                    int baseOff = Width * t + 16 * a;
                    for (int c = 0; c < 16; c++)
                        if (Mod(x[baseOff + c], p) != 0) nz |= (ushort)(1 << c);
                    if (nz == 0) continue;
                    int legBase = 36 * a;
                    for (int m = 0; m < 36; m++)
                        if ((nz & SubmatrixMasks36[m]) != 0) legSubActive[legBase + m] |= bit;
                }
            }

            Span<int> maxProds = stackalloc int[64];
            Span<sbyte> prodEditAxis = stackalloc sbyte[64];
            Span<byte> prodFreeMask = stackalloc byte[64];
            Span<int> basis4 = stackalloc int[16];
            Span<bool> piv4 = stackalloc bool[4];
            Span<int> basis16 = stackalloc int[7 * 16];
            Span<int> pivCol16 = stackalloc int[7];
            Span<int> row16 = stackalloc int[16];

            static byte ComputeFreeMask4(int[]?[]? slotBlock, int axis, int[] ca)
            {
                if (slotBlock == null) return 0xF;
                byte mask = 0;
                for (int j = 0; j < 16; j++)
                {
                    int col = 16 * axis + j;
                    int[]? img = col < slotBlock.Length ? slotBlock[col] : null;
                    if (img == null)
                    {
                        for (int h = 0; h < 4; h++)
                            if (ca[h] == j) mask |= (byte)(1 << h);
                    }
                    else if (img.Length > 0)
                    {
                        for (int h = 0; h < 4; h++)
                        {
                            int u = 16 * axis + ca[h];
                            if (u < img.Length && img[u] != 0) mask |= (byte)(1 << h);
                        }
                    }
                }
                return mask;
            }

            static bool Insert4(Span<int> v, Span<int> rref, Span<bool> hasPiv, ref int rk, int mod, ReadOnlySpan<int> invTbl)
            {
                for (int c = 0; c < 4; c++)
                {
                    if (!hasPiv[c] || v[c] == 0) continue;
                    int f = v[c];
                    for (int j = c; j < 4; j++) v[j] = Mod(v[j] - f * rref[4 * c + j], mod);
                }
                for (int c = 0; c < 4; c++)
                {
                    if (v[c] == 0) continue;
                    int scale = invTbl[v[c]];
                    for (int j = c; j < 4; j++) rref[4 * c + j] = v[j] * scale % mod;
                    hasPiv[c] = true;
                    rk++;
                    return true;
                }
                return false;
            }

            static void Insert16Cap7(Span<int> v, Span<int> basis, Span<int> pivCols, ref int rk, int mod, ReadOnlySpan<int> invTbl)
            {
                if (rk >= 7) return;
                for (int r = 0; r < rk; r++)
                {
                    int pc = pivCols[r];
                    int f = v[pc];
                    if (f == 0) continue;
                    int bOff = 16 * r;
                    for (int j = pc; j < 16; j++) v[j] = Mod(v[j] - f * basis[bOff + j], mod);
                }
                for (int c = 0; c < 16; c++)
                {
                    if (v[c] == 0) continue;
                    if (rk == 6) { rk = 7; return; }
                    int scale = invTbl[v[c]];
                    int dst = 16 * rk;
                    basis.Slice(dst, 16).Clear();
                    for (int j = c; j < 16; j++) basis[dst + j] = v[j] * scale % mod;
                    pivCols[rk++] = c;
                    return;
                }
            }

            Span<int> v4 = stackalloc int[4];
            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                var bc = BlockCoords216[b];
                int mc = 0;
                for (int t = 0; t < n; t++)
                {
                    ulong bit = 1UL << t;
                    bool h0 = (l0 & bit) != 0, h1 = (l1 & bit) != 0, h2 = (l2 & bit) != 0;
                    int k = editSlot[t];
                    if (k < 0)
                    {
                        if (h0 && h1 && h2)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                        continue;
                    }
                    int e = axes[k];
                    bool frozenOk = e switch
                    {
                        0 => h1 && h2,
                        1 => h2 && h0,
                        _ => h0 && h1,
                    };
                    if (!frozenOk) continue;
                    byte fm = ComputeFreeMask4(blocks?[k], e, bc[e]);
                    if (fm == 0)
                    {
                        bool he = e == 0 ? h0 : e == 1 ? h1 : h2;
                        if (he)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                    }
                    else
                    {
                        maxProds[mc] = t;
                        prodEditAxis[mc] = (sbyte)e;
                        prodFreeMask[mc] = fm;
                        mc++;
                    }
                }

                if (mc < 7)
                {
                    obstructedBlocks++;
                    continue;
                }

                bool blockBlocked = false;
                for (int a = 0; a < 3 && !blockBlocked; a++)
                {
                    // (1) One-pass 4D local leg span check on mode a.
                    basis4.Clear();
                    piv4.Clear();
                    int fixedSpanRk = 0;
                    int editOnA = 0;
                    var ca = bc[a];
                    for (int idx = 0; idx < mc; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            editOnA++;
                            continue;
                        }
                        if (fixedSpanRk < 4)
                        {
                            int off = Width * maxProds[idx] + 16 * a;
                            v4[0] = Mod(x[off + ca[0]], p);
                            v4[1] = Mod(x[off + ca[1]], p);
                            v4[2] = Mod(x[off + ca[2]], p);
                            v4[3] = Mod(x[off + ca[3]], p);
                            Insert4(v4, basis4, piv4, ref fixedSpanRk, p, inv);
                        }
                    }
                    if (fixedSpanRk + editOnA < 4)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedSpanRk < 4)
                    {
                        int reachSpanRk = fixedSpanRk;
                        for (int idx = 0; idx < mc && reachSpanRk < 4; idx++)
                        {
                            if (prodEditAxis[idx] != a) continue;
                            int off = Width * maxProds[idx] + 16 * a;
                            v4[0] = Mod(x[off + ca[0]], p);
                            v4[1] = Mod(x[off + ca[1]], p);
                            v4[2] = Mod(x[off + ca[2]], p);
                            v4[3] = Mod(x[off + ca[3]], p);
                            Insert4(v4, basis4, piv4, ref reachSpanRk, p, inv);
                            byte fm = prodFreeMask[idx];
                            for (int h = 0; h < 4 && reachSpanRk < 4; h++)
                            {
                                if ((fm & (1 << h)) == 0) continue;
                                v4.Clear();
                                v4[h] = 1;
                                Insert4(v4, basis4, piv4, ref reachSpanRk, p, inv);
                            }
                        }
                        if (reachSpanRk < 4)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }

                    // (2) One-pass 16D paired-column Winograd rank check on mode a (pairing bAx and cAx).
                    int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                    var cb = bc[bAx];
                    var cc = bc[cAx];
                    int fixedPairRk = 0;
                    int editPairCount = 0;
                    for (int idx = 0; idx < mc; idx++)
                    {
                        sbyte ea = prodEditAxis[idx];
                        if (ea == bAx || ea == cAx)
                        {
                            editPairCount++;
                            continue;
                        }
                        if (fixedPairRk < 7)
                        {
                            int t = maxProds[idx];
                            int offB = Width * t + 16 * bAx, offC = Width * t + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(x[offB + cb[j]], p);
                                for (int k = 0; k < 4; k++)
                                    row16[4 * j + k] = bv * Mod(x[offC + cc[k]], p) % p;
                            }
                            Insert16Cap7(row16, basis16, pivCol16, ref fixedPairRk, p, inv);
                        }
                    }
                    if (fixedPairRk + editPairCount < 7)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedPairRk < 7)
                    {
                        int reachPairRk = fixedPairRk;
                        for (int idx = 0; idx < mc && reachPairRk < 7; idx++)
                        {
                            sbyte ea = prodEditAxis[idx];
                            if (ea != bAx && ea != cAx) continue;
                            int t = maxProds[idx];
                            int offB = Width * t + 16 * bAx, offC = Width * t + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(x[offB + cb[j]], p);
                                for (int k = 0; k < 4; k++)
                                    row16[4 * j + k] = bv * Mod(x[offC + cc[k]], p) % p;
                            }
                            Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                            byte fm = prodFreeMask[idx];
                            if (ea == bAx)
                            {
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0) continue;
                                    row16.Clear();
                                    for (int k = 0; k < 4; k++)
                                        row16[4 * h + k] = Mod(x[offC + cc[k]], p);
                                    Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                                }
                            }
                            else
                            {
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0) continue;
                                    row16.Clear();
                                    for (int j = 0; j < 4; j++)
                                        row16[4 * j + h] = Mod(x[offB + cb[j]], p);
                                    Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                                }
                            }
                        }
                        if (reachPairRk < 7)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }
                }

                if (blockBlocked) obstructedBlocks++;
            }

            return obstructedBlocks == 0;
        }

        // Editable-leg-aware initial axis selector for GPU PrepareJoint passes:
        // directs Pass-0 editable legs onto the missing third leg of 2-leg donors on activity-deficient blocks,
        // onto rank-deficient legs of 4D-span-deficient blocks, and onto the two paired legs (never the frozen-pair mode)
        // of redundant active products on 16D-paired-rank-deficient blocks.
        internal static int[] SelectBlockAwareJointAxes(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> winIds,
            int[]?[][]? blocks, Random rng)
        {
            int w = winIds.Length;
            int[] axes = new int[w];
            int n = x.Length / Width;
            if (w == 0 || n == 0 || p < 2)
            {
                for (int k = 0; k < w; k++) axes[k] = rng.Next(3);
                return axes;
            }

            Span<int> slotOf = stackalloc int[64];
            slotOf.Slice(0, n).Fill(-1);
            for (int k = 0; k < w; k++)
                if ((uint)winIds[k] < (uint)n) slotOf[winIds[k]] = k;

            Span<int> scores = stackalloc int[3 * w];
            scores.Clear();
            for (int k = 0; k < w; k++)
                for (int a = 0; a < 3; a++)
                    scores[3 * k + a] = rng.Next(5);

            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            legSubActive.Clear();
            for (int t = 0; t < n; t++)
            {
                ulong bit = 1UL << t;
                for (int a = 0; a < 3; a++)
                {
                    ushort nz = 0;
                    int baseOff = Width * t + 16 * a;
                    for (int c = 0; c < 16; c++)
                        if (Mod(x[baseOff + c], p) != 0) nz |= (ushort)(1 << c);
                    if (nz == 0) continue;
                    int legBase = 36 * a;
                    for (int m = 0; m < 36; m++)
                        if ((nz & SubmatrixMasks36[m]) != 0) legSubActive[legBase + m] |= bit;
                }
            }

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            Span<int> actProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> pairMat = stackalloc int[16 * 64];

            static bool HasUnlockedBlockCoord(int[]?[]? slotBlock, int axis, int[] ca)
            {
                if (slotBlock == null) return true;
                foreach (int c in ca)
                {
                    int col = 16 * axis + c;
                    if (col >= slotBlock.Length || slotBlock[col] == null || slotBlock[col]!.Length > 0)
                        return true;
                }
                return false;
            }

            Span<int> v4 = stackalloc int[4];
            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                var bc = BlockCoords216[b];

                if (count < 7)
                {
                    int def = 7 - count;
                    // Reward opening the missing leg on 2-leg donors inside winIds.
                    ulong miss0 = (l1 & l2) & ~l0;
                    ulong miss1 = (l0 & l2) & ~l1;
                    ulong miss2 = (l0 & l1) & ~l2;
                    for (ulong bits = miss0; bits != 0; bits &= bits - 1)
                    {
                        int k = slotOf[BitOperations.TrailingZeroCount(bits)];
                        if (k >= 0 && HasUnlockedBlockCoord(blocks?[k], 0, bc[0])) scores[3 * k] += 24 * def;
                    }
                    for (ulong bits = miss1; bits != 0; bits &= bits - 1)
                    {
                        int k = slotOf[BitOperations.TrailingZeroCount(bits)];
                        if (k >= 0 && HasUnlockedBlockCoord(blocks?[k], 1, bc[1])) scores[3 * k + 1] += 24 * def;
                    }
                    for (ulong bits = miss2; bits != 0; bits &= bits - 1)
                    {
                        int k = slotOf[BitOperations.TrailingZeroCount(bits)];
                        if (k >= 0 && HasUnlockedBlockCoord(blocks?[k], 2, bc[2])) scores[3 * k + 2] += 24 * def;
                    }
                }

                if (count == 0) continue;
                int ac = 0;
                for (ulong bits = active; bits != 0; bits &= bits - 1)
                    actProds[ac++] = BitOperations.TrailingZeroCount(bits);

                for (int a = 0; a < 3; a++)
                {
                    var ca = bc[a];
                    for (int idx = 0; idx < ac; idx++)
                    {
                        int off = Width * actProds[idx] + 16 * a;
                        legMat[idx] = Mod(x[off + ca[0]], p);
                        legMat[ac + idx] = Mod(x[off + ca[1]], p);
                        legMat[2 * ac + idx] = Mod(x[off + ca[2]], p);
                        legMat[3 * ac + idx] = Mod(x[off + ca[3]], p);
                    }
                    int sRk = Rank4WithCoLoops(legMat.Slice(0, 4 * ac), ac, p, inv, actProds.Slice(0, ac), out ulong sCoLoops);
                    if (sRk < 4)
                    {
                        int bonus = 10 * (4 - sRk);
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int t = actProds[idx];
                            int k = slotOf[t];
                            if (k < 0 || !HasUnlockedBlockCoord(blocks?[k], a, ca)) continue;
                            bool isCoLoop = ((sCoLoops >> t) & 1UL) != 0;
                            scores[3 * k + a] += isCoLoop ? bonus / 2 : bonus;
                        }
                    }

                    int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                    var cb = bc[bAx];
                    var cc = bc[cAx];
                    for (int idx = 0; idx < ac; idx++)
                    {
                        int offB = Width * actProds[idx] + 16 * bAx;
                        int offC = Width * actProds[idx] + 16 * cAx;
                        for (int j = 0; j < 4; j++)
                        {
                            int bv = Mod(x[offB + cb[j]], p);
                            int rowBase = (4 * j) * ac + idx;
                            pairMat[rowBase] = bv * Mod(x[offC + cc[0]], p) % p;
                            pairMat[rowBase + ac] = bv * Mod(x[offC + cc[1]], p) % p;
                            pairMat[rowBase + 2 * ac] = bv * Mod(x[offC + cc[2]], p) % p;
                            pairMat[rowBase + 3 * ac] = bv * Mod(x[offC + cc[3]], p) % p;
                        }
                    }
                    int pRk = PairedRankCap7WithCoLoops(pairMat.Slice(0, 16 * ac), ac, p, inv, actProds.Slice(0, ac), out ulong pCoLoops);
                    if (pRk < 7)
                    {
                        int bonus = 8 * (7 - pRk);
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int t = actProds[idx];
                            int k = slotOf[t];
                            if (k < 0) continue;
                            bool isCoLoop = ((pCoLoops >> t) & 1UL) != 0;
                            int wBonus = isCoLoop ? bonus / 2 : bonus;
                            if (HasUnlockedBlockCoord(blocks?[k], bAx, cb)) scores[3 * k + bAx] += wBonus;
                            if (HasUnlockedBlockCoord(blocks?[k], cAx, cc)) scores[3 * k + cAx] += wBonus;
                        }
                    }
                }
            }

            for (int k = 0; k < w; k++)
            {
                int s0 = scores[3 * k], s1 = scores[3 * k + 1], s2 = scores[3 * k + 2];
                axes[k] = s0 >= s1 && s0 >= s2 ? 0 : (s1 >= s2 ? 1 : 2);
            }
            return axes;
        }

        internal static SubproblemSummary Evaluate216SingleFrame(ReadOnlySpan<int> x, ReadOnlySpan<int> residual,
            bool fromOriginalFrame = false, int p = 0)
        {
            int n = x.Length / Width;
            ulong fullMask = n >= 64 ? ulong.MaxValue : (1UL << n) - 1;
            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            legSubActive.Clear();

            for (int t = 0; t < n; t++)
            {
                ulong bit = 1UL << t;
                for (int a = 0; a < 3; a++)
                {
                    ushort nz = 0;
                    int baseOff = Width * t + 16 * a;
                    for (int c = 0; c < 16; c++)
                        if (x[baseOff + c] != 0) nz |= (ushort)(1 << c);
                    if (nz == 0) continue;
                    int legBase = 36 * a;
                    for (int m = 0; m < 36; m++)
                        if ((nz & SubmatrixMasks36[m]) != 0) legSubActive[legBase + m] |= bit;
                }
            }

            Span<int> inv = stackalloc int[Math.Max(2, p)];
            if (p >= 2)
                for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);

            int minActive = n + 1;
            int deficientBlocks = 0;
            int totalDeficit = 0;
            int spanDeficientBlocks = 0;
            int spanTotalDeficit = 0;
            int pairedDeficientBlocks = 0;
            int exactBlocks = 0;
            int worstBlock = 0;
            int worstResHits = -1;
            ulong worstActive = 0, worstTwo = 0, worstOne = 0, worstZero = 0;

            int worstSpanBlock = -1;
            int worstSpanScore = int.MaxValue;
            ulong worstSpanActive = 0, worstSpanCoLoops = 0;
            int maxCoLoopNeed = 0;

            var defMasks = new List<ulong>(16);
            var defIds = new List<int>(16);
            Dictionary<ulong, byte>? coLoopNeeds = p >= 2 ? new(32) : null;

            Span<int> blockMinSpan = stackalloc int[216];
            Span<int> blockMinPaired = stackalloc int[216];
            Span<byte> blockInexact = stackalloc byte[216];
            Span<int> actProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> pairMat = stackalloc int[16 * 64];

            void AddCover(ulong coLoopMask, int need)
            {
                if (need <= 0) return;
                if (need > maxCoLoopNeed) maxCoLoopNeed = need;
                if (coLoopNeeds == null) return;
                byte nb = (byte)need;
                if (!coLoopNeeds.TryGetValue(coLoopMask, out byte cur) || nb > cur)
                    coLoopNeeds[coLoopMask] = nb;
            }

            Span<int> v4 = stackalloc int[4];
            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                if (count < 7)
                {
                    deficientBlocks++;
                    int actNeed = 7 - count;
                    totalDeficit += actNeed;
                    defMasks.Add(active);
                    defIds.Add(b);
                    AddCover(active, actNeed);
                }

                int resHits = 0;
                if (!residual.IsEmpty)
                {
                    var bc = BlockCoords216[b];
                    for (int i0 = 0; i0 < 4; i0++)
                    {
                        int u0 = bc[0][i0] << 8;
                        for (int i1 = 0; i1 < 4; i1++)
                        {
                            int u01 = u0 | (bc[1][i1] << 4);
                            for (int i2 = 0; i2 < 4; i2++)
                                if (residual[u01 | bc[2][i2]] != 0) resHits++;
                        }
                    }
                    if (resHits == 0) exactBlocks++;
                    else blockInexact[b] = 1;
                }
                else if (count < 7)
                {
                    blockInexact[b] = 1;
                }

                if (p >= 2)
                {
                    int ac = 0;
                    for (ulong bits = active; bits != 0; bits &= bits - 1)
                        actProds[ac++] = BitOperations.TrailingZeroCount(bits);
                    var bc = BlockCoords216[b];
                    int minS = 4;
                    int minP = 7;
                    ulong spanDefCoLoopUnion = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = bc[a];
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int off = Width * actProds[idx] + 16 * a;
                            legMat[idx] = Mod(x[off + ca[0]], p);
                            legMat[ac + idx] = Mod(x[off + ca[1]], p);
                            legMat[2 * ac + idx] = Mod(x[off + ca[2]], p);
                            legMat[3 * ac + idx] = Mod(x[off + ca[3]], p);
                        }
                        int sRk = Rank4WithCoLoops(legMat.Slice(0, 4 * ac), ac, p, inv, actProds.Slice(0, ac), out ulong sCoLoops);
                        if (sRk < 4)
                        {
                            spanTotalDeficit += 4 - sRk;
                            AddCover(sCoLoops, 4 - sRk);
                            spanDefCoLoopUnion |= sCoLoops;
                        }
                        if (sRk < minS) minS = sRk;

                        int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                        var cb = bc[bAx];
                        var cc = bc[cAx];
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int offB = Width * actProds[idx] + 16 * bAx;
                            int offC = Width * actProds[idx] + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(x[offB + cb[j]], p);
                                int rowBase = (4 * j) * ac + idx;
                                pairMat[rowBase] = bv * Mod(x[offC + cc[0]], p) % p;
                                pairMat[rowBase + ac] = bv * Mod(x[offC + cc[1]], p) % p;
                                pairMat[rowBase + 2 * ac] = bv * Mod(x[offC + cc[2]], p) % p;
                                pairMat[rowBase + 3 * ac] = bv * Mod(x[offC + cc[3]], p) % p;
                            }
                        }
                        int pRk = PairedRankCap7WithCoLoops(pairMat.Slice(0, 16 * ac), ac, p, inv, actProds.Slice(0, ac), out ulong pCoLoops);
                        if (pRk < 7)
                        {
                            AddCover(pCoLoops, 7 - pRk);
                            if (sRk == 4) spanDefCoLoopUnion |= pCoLoops;
                            if (pRk < minP) minP = pRk;
                        }
                    }
                    blockMinSpan[b] = minS;
                    blockMinPaired[b] = minP;
                    if (minS < 4) { spanDeficientBlocks++; if (residual.IsEmpty) blockInexact[b] = 1; }
                    if (minP < 7) { pairedDeficientBlocks++; if (residual.IsEmpty) blockInexact[b] = 1; }
                    if (minS < 4 || minP < 7)
                    {
                        int sc = 64 * minS + 8 * minP + count - resHits;
                        if (sc < worstSpanScore)
                        {
                            worstSpanScore = sc;
                            worstSpanBlock = b;
                            worstSpanActive = active;
                            worstSpanCoLoops = spanDefCoLoopUnion;
                        }
                    }
                }
                else
                {
                    blockMinSpan[b] = 4;
                    blockMinPaired[b] = Math.Min(7, count);
                }

                if (count < minActive || (count == minActive && resHits > worstResHits))
                {
                    minActive = count;
                    worstResHits = resHits;
                    worstBlock = b;
                    worstActive = active;
                    worstTwo = ((l0 & l1) | (l0 & l2) | (l1 & l2)) & ~active;
                    worstOne = (l0 ^ l1 ^ l2) & ~active;
                    worstZero = fullMask & ~(l0 | l1 | l2);
                }
            }

            int partitionFloor = 0;
            int structuralPartitionFloor = 0;
            for (int pi = 0; pi < 3; pi++)
                for (int pj = 0; pj < 3; pj++)
                    for (int pk = 0; pk < 3; pk++)
                    {
                        int sumLb = 0;
                        int sumStruct = 0;
                        foreach (int ii in DisjointPairSplits3[pi])
                            foreach (int jj in DisjointPairSplits3[pj])
                                foreach (int kk in DisjointPairSplits3[pk])
                                {
                                    int b = 36 * ii + 6 * jj + kk;
                                    int structLb = Math.Max(2 * (4 - blockMinSpan[b]), 7 - blockMinPaired[b]);
                                    sumStruct += structLb;
                                    sumLb += Math.Max(blockInexact[b], structLb);
                                }
                        if (sumLb > partitionFloor) partitionFloor = sumLb;
                        if (sumStruct > structuralPartitionFloor) structuralPartitionFloor = sumStruct;
                    }

            (ulong CoLoopMask, byte NeedOutside)[]? coversArr = null;
            if (coLoopNeeds is { Count: > 0 })
            {
                coversArr = new (ulong, byte)[coLoopNeeds.Count];
                int ci = 0;
                foreach (var kv in coLoopNeeds)
                    coversArr[ci++] = (kv.Key, kv.Value);
            }

            return new(
                minActive,
                deficientBlocks,
                totalDeficit,
                worstBlock,
                fromOriginalFrame,
                worstActive,
                worstTwo,
                worstOne,
                worstZero,
                [.. defMasks],
                [.. defIds],
                spanDeficientBlocks,
                spanTotalDeficit,
                pairedDeficientBlocks,
                exactBlocks,
                partitionFloor,
                worstSpanBlock,
                fromOriginalFrame,
                worstSpanActive,
                worstSpanCoLoops,
                maxCoLoopNeed,
                coversArr,
                structuralPartitionFloor,
                partitionFloor);
        }

        internal static SubproblemSummary Evaluate216(ReadOnlySpan<int> x, int p, int[]? basisInv48 = null, ReadOnlySpan<int> residual = default)
        {
            var cur = Evaluate216SingleFrame(x, residual, fromOriginalFrame: false, p: p);
            if (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48))
                return cur;
            int[] origX = UnapplyBasisFrame(x, basisInv48, p);
            int[] origRes = residual.IsEmpty ? [] : FieldResidual(origX, p);
            var orig = Evaluate216SingleFrame(origX, origRes, fromOriginalFrame: true, p: p);

            // Merge co-loop cover inequalities across both frames (product index t is invariant under basis change!).
            (ulong CoLoopMask, byte NeedOutside)[]? mergedCovers = cur.CoLoopCovers;
            if (orig.CoLoopCovers is { Length: > 0 })
            {
                var map = new Dictionary<ulong, byte>((cur.CoLoopCovers?.Length ?? 0) + orig.CoLoopCovers.Length);
                if (cur.CoLoopCovers != null)
                    foreach (var (m, need) in cur.CoLoopCovers) map[m] = need;
                foreach (var (m, need) in orig.CoLoopCovers)
                    if (!map.TryGetValue(m, out byte prev) || need > prev) map[m] = need;
                mergedCovers = new (ulong, byte)[map.Count];
                int pos = 0;
                foreach (var kv in map) mergedCovers[pos++] = (kv.Key, kv.Value);
            }

            bool pickOrigSpan = orig.SpanDeficientBlocks > cur.SpanDeficientBlocks ||
                (orig.SpanDeficientBlocks == cur.SpanDeficientBlocks && orig.PairedDeficientBlocks > cur.PairedDeficientBlocks);
            int mergedWorstSpanBlock = pickOrigSpan && orig.WorstSpanBlock >= 0 ? orig.WorstSpanBlock : cur.WorstSpanBlock;
            bool mergedWorstSpanOrig = pickOrigSpan && orig.WorstSpanBlock >= 0;
            ulong mergedWorstSpanActive = mergedWorstSpanOrig ? orig.WorstSpanActiveMask : cur.WorstSpanActiveMask;
            ulong mergedWorstSpanCoLoops = mergedWorstSpanOrig ? orig.WorstSpanCoLoopsMask : cur.WorstSpanCoLoopsMask;

            if (orig.DeficientBlocks == 0 && cur.DeficientBlocks == 0)
            {
                return cur with
                {
                    MinActive = Math.Min(cur.MinActive, orig.MinActive),
                    SpanDeficientBlocks = Math.Max(cur.SpanDeficientBlocks, orig.SpanDeficientBlocks),
                    SpanTotalDeficit = Math.Max(cur.SpanTotalDeficit, orig.SpanTotalDeficit),
                    PairedDeficientBlocks = Math.Max(cur.PairedDeficientBlocks, orig.PairedDeficientBlocks),
                    ExactBlocks = cur.ExactBlocks,
                    PartitionErrorFloor = cur.PartitionErrorFloor,
                    StructuralPartitionFloor = cur.StructuralPartitionFloor,
                    OrigPartitionErrorFloor = orig.PartitionErrorFloor,
                    WorstSpanBlock = mergedWorstSpanBlock,
                    WorstSpanFromOriginalFrame = mergedWorstSpanOrig,
                    WorstSpanActiveMask = mergedWorstSpanActive,
                    WorstSpanCoLoopsMask = mergedWorstSpanCoLoops,
                    MaxCoLoopNeed = Math.Max(cur.MaxCoLoopNeed, orig.MaxCoLoopNeed),
                    CoLoopCovers = mergedCovers,
                };
            }

            var mergedMasks = new List<ulong>(cur.DeficientActiveMasks.Length + orig.DeficientActiveMasks.Length);
            var mergedIds = new List<int>(cur.DeficientBlockIds.Length + orig.DeficientBlockIds.Length);
            var seenMasks = new HashSet<ulong>();
            for (int i = 0; i < cur.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(cur.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(cur.DeficientActiveMasks[i]);
                    mergedIds.Add(cur.DeficientBlockIds[i]);
                }
            for (int i = 0; i < orig.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(orig.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(orig.DeficientActiveMasks[i]);
                    mergedIds.Add(-1 - orig.DeficientBlockIds[i]);
                }

            bool pickOrigWorst = orig.MinActive < cur.MinActive ||
                (orig.MinActive == cur.MinActive && orig.TotalDeficit > cur.TotalDeficit);
            var chosen = pickOrigWorst ? orig : cur;
            return chosen with
            {
                MinActive = Math.Min(cur.MinActive, orig.MinActive),
                DeficientBlocks = Math.Max(cur.DeficientBlocks, orig.DeficientBlocks),
                TotalDeficit = Math.Max(cur.TotalDeficit, orig.TotalDeficit),
                DeficientActiveMasks = [.. mergedMasks],
                DeficientBlockIds = [.. mergedIds],
                SpanDeficientBlocks = Math.Max(cur.SpanDeficientBlocks, orig.SpanDeficientBlocks),
                SpanTotalDeficit = Math.Max(cur.SpanTotalDeficit, orig.SpanTotalDeficit),
                PairedDeficientBlocks = Math.Max(cur.PairedDeficientBlocks, orig.PairedDeficientBlocks),
                ExactBlocks = cur.ExactBlocks,
                PartitionErrorFloor = cur.PartitionErrorFloor,
                StructuralPartitionFloor = cur.StructuralPartitionFloor,
                OrigPartitionErrorFloor = orig.PartitionErrorFloor,
                WorstSpanBlock = mergedWorstSpanBlock,
                WorstSpanFromOriginalFrame = mergedWorstSpanOrig,
                WorstSpanActiveMask = mergedWorstSpanActive,
                WorstSpanCoLoopsMask = mergedWorstSpanCoLoops,
                MaxCoLoopNeed = Math.Max(cur.MaxCoLoopNeed, orig.MaxCoLoopNeed),
                CoLoopCovers = mergedCovers,
            };
        }

        // Necessary condition for an exact single-step replacement on windowMask:
        // |windowMask \ A_b| >= 7 - |A_b|.
        internal static bool Violates216BlockCover(ReadOnlySpan<ulong> deficientActiveMasks, ulong windowMask)
        {
            for (int i = 0; i < deficientActiveMasks.Length; i++)
            {
                ulong a = deficientActiveMasks[i];
                int needOutside = 7 - BitOperations.PopCount(a);
                if (needOutside > 0 && BitOperations.PopCount(windowMask & ~a) < needOutside)
                    return true;
            }
            return false;
        }

        // Stronger co-loop matroid replacement cover across all 216 <2, 2, 2> subproblems:
        // enforces |S \ C_{b,a}(P)| >= 7 - rho_{b,a}(P) and |S \ L_{b,a}(P)| >= 4 - s_{b,a}(P)
        // in addition to |S \ A_b(P)| >= 7 - |A_b(P)|, remaining valid when |A_b(P)| >= 7.
        internal static bool Violates216CoLoopCover(ReadOnlySpan<(ulong CoLoopMask, byte NeedOutside)> covers, ulong windowMask)
        {
            for (int i = 0; i < covers.Length; i++)
            {
                var (coLoops, need) = covers[i];
                if (BitOperations.PopCount(windowMask & ~coLoops) < need)
                    return true;
            }
            return false;
        }

        // Theorem 4 partial-identity ancestor distance constraint:
        // Protected F7 Split & Skew require >= 11 changed products over F_7 (Theorem 4(2));
        // Prime lane F7 Skew (F_7) & Prime lane F11 Split (F_11) require >= 10 changed products (Theorem 4(1)).
        private sealed record PartialAncestorRef(int P, int RequiredChangesFrom47, Dictionary<string, int> CanonicalCounts);

        private static readonly Lazy<PartialAncestorRef[]> PartialAncestorRefs = new(LoadPartialAncestorRefs);

        private static string CanonicalProductKey(ReadOnlySpan<int> prod48, int p)
        {
            Span<byte> buf = stackalloc byte[49];
            int totalScale = 1;
            for (int a = 0; a < 3; a++)
            {
                var leg = prod48.Slice(16 * a, 16);
                int first = -1;
                for (int i = 0; i < 16; i++)
                {
                    if (Mod(leg[i], p) != 0) { first = i; break; }
                }
                if (first < 0) return "";
                int fv = Mod(leg[first], p);
                totalScale = totalScale * fv % p;
                int inv = Reciprocal(fv, p);
                for (int i = 0; i < 16; i++)
                    buf[16 * a + i] = (byte)(Mod(leg[i], p) * inv % p);
            }
            buf[48] = (byte)totalScale;
            return Convert.ToHexString(buf);
        }

        private static PartialAncestorRef[] LoadPartialAncestorRefs()
        {
            if (!File.Exists("fixtures/partial.json")) return [];
            using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
            var raw = doc.RootElement.EnumerateArray().Select(row =>
                row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray()).ToArray();
            if (raw.Length < 4) return [];

            var specs = new (int Idx, int P, int Req)[]
            {
                (0, 7, 11),  // Protected F7 Split: Theorem 4(2) >= 11
                (1, 7, 11),  // Protected F7 Skew:  Theorem 4(2) >= 11
                (2, 7, 10),  // Prime lane F7 Skew: Theorem 4(1) >= 10
                (3, 11, 10), // Prime lane F11 Split: Theorem 4(1) >= 10
            };
            var list = new List<PartialAncestorRef>(specs.Length);
            foreach (var (idx, p, req) in specs)
            {
                var counts = new Dictionary<string, int>(47, StringComparer.Ordinal);
                int[] terms = raw[idx];
                for (int t = 0; t < terms.Length; t += Width)
                {
                    string key = CanonicalProductKey(terms.AsSpan(t, Width), p);
                    if (key.Length > 0)
                        counts[key] = counts.GetValueOrDefault(key) + 1;
                }
                list.Add(new(p, req, counts));
            }
            return [.. list];
        }

        // Returns (UnchangedCoreMask, MinCoreDropsRequired) where every exact repair window S
        // must satisfy PopCount(S & UnchangedCoreMask) >= MinCoreDropsRequired.
        internal static (ulong CoreMask, int MinCoreDrops) DetectPartialAncestorConstraint(
            ReadOnlySpan<int> x, int p, int[]? basisInv48 = null)
        {
            if (p is not (7 or 11)) return (0UL, 0);
            var refs = PartialAncestorRefs.Value;
            if (refs.Length == 0) return (0UL, 0);

            var (m1, d1) = CheckFrame(x, p, refs);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                int[] orig = UnapplyBasisFrame(x, basisInv48, p);
                var (m2, d2) = CheckFrame(orig, p, refs);
                if (d2 > d1) return (m2, d2);
            }
            return (m1, d1);

            static (ulong Mask, int Need) CheckFrame(ReadOnlySpan<int> cand, int prime, PartialAncestorRef[] allRefs)
            {
                int n = cand.Length / Width;
                ulong bestMask = 0;
                int bestNeed = 0;
                var keys = new string[n];
                for (int t = 0; t < n; t++)
                    keys[t] = CanonicalProductKey(cand.Slice(Width * t, Width), prime);

                foreach (var r in allRefs)
                {
                    if (r.P != prime) continue;
                    var rem = new Dictionary<string, int>(r.CanonicalCounts, StringComparer.Ordinal);
                    ulong matched = 0;
                    int shared = 0;
                    for (int t = 0; t < n; t++)
                    {
                        string k = keys[t];
                        if (k.Length > 0 && rem.TryGetValue(k, out int c) && c > 0)
                        {
                            rem[k] = c - 1;
                            matched |= 1UL << t;
                            shared++;
                        }
                    }
                    int maxRetainable = 47 - r.RequiredChangesFrom47;
                    int needDrops = shared - maxRetainable;
                    if (needDrops > bestNeed)
                    {
                        bestNeed = needDrops;
                        bestMask = matched;
                    }
                }
                return (bestMask, bestNeed);
            }
        }
    }
}
