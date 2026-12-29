using System.Numerics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    internal sealed partial class LiveState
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

        // Transpose the term supports once. Each 2x2 restriction is the union of
        // its four coordinate masks, shared across all six choices of the third index.
        private static void FillSubmatrixActivity(ReadOnlySpan<int> x, Span<ulong> activity, int p) =>
            FillSubmatrixActivity(ReducedCoordinates(x, p), activity, stackalloc ulong[Width]);

        private static void FillSubmatrixActivity(ReadOnlySpan<int> x, Span<ulong> activity, Span<ulong> support)
        {
            support.Clear();
            for (int t = 0; t < x.Length / Width; t++)
            {
                ulong bit = 1UL << t;
                for (int c = 0; c < Width; c++)
                {
                    int value = x[Width * t + c];
                    if (value != 0) support[c] |= bit;
                }
            }
            for (int m = 0; m < SubmatrixMasks36.Length; m++)
            {
                ulong u = 0, v = 0, w = 0;
                for (int bits = SubmatrixMasks36[m]; bits != 0; bits &= bits - 1)
                {
                    int c = BitOperations.TrailingZeroCount(bits);
                    u |= support[c];
                    v |= support[16 + c];
                    w |= support[32 + c];
                }
                activity[m] = u;
                activity[36 + m] = v;
                activity[72 + m] = w;
            }
        }

        private static ReadOnlySpan<int> ReducedCoordinates(ReadOnlySpan<int> x, int p, scoped Span<ulong> support = default)
        {
            if (p < 2 || !x.ContainsAnyExceptInRange(0, p - 1)) return x;
            // A noncanonical value may be zero modulo p. Skip support-only proofs in that case.
            support.Clear();
            int[] reduced = new int[x.Length];
            for (int i = 0; i < reduced.Length; i++) reduced[i] = Mod(x[i], p);
            return reduced;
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
            int OrigPartitionErrorFloor = 0,
            int LocalRankSumDeficientBlocks = 0);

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
            int[] orig = new int[y.Length];
            if (IsIdentityFrame48(basisInv48)) y.CopyTo(orig);
            else RestoreOriginalFrame(y, basisInv48, p, orig);
            return orig;
        }

        private static void RestoreOriginalFrame(ReadOnlySpan<int> y, int[] basisInv48, int p, Span<int> orig)
        {
            Span<int> hForward = stackalloc int[48];
            for (int a = 0; a < 3; a++)
                Invert4x4Mod(basisInv48.AsSpan(16 * a, 16), hForward.Slice(16 * a, 16), p);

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

        // Each row with a new nonzero column extends a triangular minor. This only
        // certifies independence. Inconclusive masks fall back to field elimination.
        private static bool HasFourIndependentRows(ReadOnlySpan<ulong> support, int[] coords, ulong active)
        {
            ulong available = active;
            foreach (int c in coords)
            {
                ulong row = support[c];
                if ((row & available) == 0) return false;
                available &= ~row;
            }
            return true;
        }

        private static bool HasSevenIndependentPairs(ReadOnlySpan<ulong> left, ReadOnlySpan<ulong> right,
            int[] leftCoords, int[] rightCoords, ulong available)
        {
            int rank = 0;
            foreach (int i in leftCoords)
            {
                ulong row = left[i] & available;
                if (row == 0) continue;
                foreach (int j in rightCoords)
                {
                    ulong fresh = row & right[j];
                    if (fresh == 0) continue;
                    if (++rank == 7) return true;
                    available &= ~fresh;
                    row &= ~fresh;
                }
            }
            return false;
        }

        private static int RestrictedLegRank(ReadOnlySpan<int> x, int p, int axis, int[] coords,
            ulong active, ReadOnlySpan<int> products, ReadOnlySpan<ulong> support, ReadOnlySpan<int> inv,
            Span<int> matrix, out ulong coLoops)
        {
            coLoops = 0;
            if (HasFourIndependentRows(support[(16 * axis)..], coords, active)) return 4;
            int n = products.Length;
            for (int i = 0; i < n; i++)
            {
                int off = Width * products[i] + 16 * axis;
                matrix[i] = x[off + coords[0]];
                matrix[n + i] = x[off + coords[1]];
                matrix[2 * n + i] = x[off + coords[2]];
                matrix[3 * n + i] = x[off + coords[3]];
            }
            return Rank4WithCoLoops(matrix[..(4 * n)], n, p, inv, products, out coLoops);
        }

        private static int RestrictedPairedRank(ReadOnlySpan<int> x, int p, int axis, int[][] coords,
            ulong active, ReadOnlySpan<int> products, ReadOnlySpan<ulong> support, ReadOnlySpan<int> inv,
            Span<int> matrix, out ulong coLoops)
        {
            int b = (axis + 1) % 3, c = (axis + 2) % 3;
            int[] left = coords[b], right = coords[c];
            coLoops = 0;
            if (products.Length >= 7 &&
                HasSevenIndependentPairs(support[(16 * b)..], support[(16 * c)..], left, right, active))
                return 7;

            // Nine columns usually settle a dense block. A deficient prefix needs
            // the complete matrix to get both the true rank and all co-loops.
            int n = products.Length > 12 ? 9 : products.Length;
            while (true)
            {
                for (int i = 0; i < n; i++)
                {
                    int offB = Width * products[i] + 16 * b;
                    int offC = Width * products[i] + 16 * c;
                    for (int j = 0; j < 4; j++)
                    {
                        int v = x[offB + left[j]];
                        int row = 4 * j * n + i;
                        matrix[row] = v * x[offC + right[0]] % p;
                        matrix[row + n] = v * x[offC + right[1]] % p;
                        matrix[row + 2 * n] = v * x[offC + right[2]] % p;
                        matrix[row + 3 * n] = v * x[offC + right[3]] % p;
                    }
                }
                int rank = PairedRankCap7WithCoLoops(matrix[..(16 * n)], n, p, inv, products[..n], out coLoops);
                if (rank == 7 || n == products.Length) return rank;
                n = products.Length;
            }
        }

        // Every active term contributes at least one. Only smaller supports
        // can miss the local rank-sum threshold of eight.
        private static ulong RestrictedRankTwoMask(ReadOnlySpan<int> x, int p, int axis, int[] coords,
            ReadOnlySpan<int> products)
        {
            ulong result = 0;
            foreach (int t in products)
            {
                int off = Width * t + axis * 16;
                int det = x[off + coords[0]] * x[off + coords[3]] - x[off + coords[1]] * x[off + coords[2]];
                if (det % p != 0) result |= 1UL << t;
            }
            return result;
        }

        // Zero-allocation fast gate for hot JointBatchStep / BlockRecruit candidate acceptance checks.
        internal static void Evaluate216FastGate(ReadOnlySpan<int> x, int p, int[]? basisInv48,
            out int defBlocks, out int spanDefBlocks)
        {
            Evaluate216FastSingle(x, p, out defBlocks, out spanDefBlocks);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                Span<int> orig = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
                RestoreOriginalFrame(x, basisInv48, p, orig);
                Evaluate216FastSingle(orig, p, out int origDef, out int origSpanDef);
                if (origDef > defBlocks) defBlocks = origDef;
                if (origSpanDef > spanDefBlocks) spanDefBlocks = origSpanDef;
            }

            static void Evaluate216FastSingle(ReadOnlySpan<int> cand, int mod, out int actDefOut, out int spanDefOut)
            {
                int n = cand.Length / Width;
                Span<ulong> legSubActive = stackalloc ulong[3 * 36];
                Span<ulong> support = stackalloc ulong[Width];
                FillSubmatrixActivity(cand, legSubActive, support);
                cand = ReducedCoordinates(cand, mod, support);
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
                        if (RestrictedLegRank(cand, mod, a, bc[a], active, actProds[..ac], support, inv, legMat, out _) < 4)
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
            FillSubmatrixActivity(x, legSubActive, p);

            Span<int> maxProds = stackalloc int[64];
            Span<sbyte> prodEditAxis = stackalloc sbyte[64];
            Span<byte> prodFreeMask = stackalloc byte[64];
            Span<int> basis4 = stackalloc int[16];
            Span<bool> piv4 = stackalloc bool[4];
            Span<int> v4 = stackalloc int[4];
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

                    // (3) One-pass local 2x2 cross-flattening matrix-rank-sum >= 8 check on mode a.
                    int maxSigma = 0;
                    for (int idx = 0; idx < mc && maxSigma < 8; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            maxSigma += 2;
                            continue;
                        }
                        int off = Width * maxProds[idx] + 16 * a;
                        int det2 = (Mod(x[off + ca[0]], p) * Mod(x[off + ca[3]], p) -
                            Mod(x[off + ca[1]], p) * Mod(x[off + ca[2]], p)) % p;
                        maxSigma += det2 == 0 ? 1 : 2;
                    }
                    if (maxSigma < 8)
                    {
                        blockBlocked = true;
                        break;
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
            Span<ulong> support = stackalloc ulong[Width];
            x = ReducedCoordinates(x, p);
            FillSubmatrixActivity(x, legSubActive, support);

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
                    ulong rank2ActiveMask = ac < 8 ? RestrictedRankTwoMask(x, p, a, ca, actProds[..ac]) : 0;
                    int sigma = ac + BitOperations.PopCount(rank2ActiveMask);
                    if (sigma < 8)
                    {
                        int sigBonus = 6 * (8 - sigma);
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int t = actProds[idx];
                            int k = slotOf[t];
                            if (k < 0 || !HasUnlockedBlockCoord(blocks?[k], a, ca)) continue;
                            if ((rank2ActiveMask & (1UL << t)) == 0) scores[3 * k + a] += sigBonus;
                        }
                    }
                    int sRk = RestrictedLegRank(x, p, a, ca, active, actProds[..ac], support, inv, legMat, out ulong sCoLoops);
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
                    int pRk = RestrictedPairedRank(x, p, a, bc, active, actProds[..ac], support, inv, pairMat, out ulong pCoLoops);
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
            Span<ulong> support = stackalloc ulong[Width];
            FillSubmatrixActivity(x, legSubActive, support);
            x = ReducedCoordinates(x, p, support);

            Span<int> inv = stackalloc int[Math.Max(2, p)];
            if (p >= 2)
                for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);

            int minActive = n + 1;
            int deficientBlocks = 0;
            int totalDeficit = 0;
            int spanDeficientBlocks = 0;
            int spanTotalDeficit = 0;
            int pairedDeficientBlocks = 0;
            int localRankSumDeficientBlocks = 0;
            int exactBlocks = 0;
            int worstBlock = 0;
            int worstResHits = -1;
            ulong worstActive = 0, worstTwo = 0, worstOne = 0, worstZero = 0;

            int worstSpanBlock = -1;
            int worstSpanScore = int.MaxValue;
            ulong worstSpanActive = 0, worstSpanCoLoops = 0;
            int maxCoLoopNeed = 0;

            Span<ulong> defMasks = stackalloc ulong[216];
            Span<int> defIds = stackalloc int[216];
            Dictionary<ulong, byte>? coLoopNeeds = null;

            Span<int> blockMinSpan = stackalloc int[216];
            Span<int> blockMinPaired = stackalloc int[216];
            Span<int> blockMinRankSum = stackalloc int[216];
            Span<byte> blockInexact = stackalloc byte[216];
            blockInexact.Clear();
            Span<int> actProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> pairMat = stackalloc int[16 * 64];

            void AddCover(ulong coLoopMask, int need)
            {
                if (need <= 0) return;
                if (need > maxCoLoopNeed) maxCoLoopNeed = need;
                if (p < 2) return;
                coLoopNeeds ??= new Dictionary<ulong, byte>();
                byte nb = (byte)need;
                if (!coLoopNeeds.TryGetValue(coLoopMask, out byte cur) || nb > cur)
                    coLoopNeeds[coLoopMask] = nb;
            }

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                if (count < 7)
                {
                    defMasks[deficientBlocks] = active;
                    defIds[deficientBlocks++] = b;
                    int actNeed = 7 - count;
                    totalDeficit += actNeed;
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
                    int minSig = 8;
                    ulong spanDefCoLoopUnion = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = bc[a];
                        ulong rank2ActiveMask = ac < 8 ? RestrictedRankTwoMask(x, p, a, ca, actProds[..ac]) : 0;
                        int sigma = ac + BitOperations.PopCount(rank2ActiveMask);
                        if (sigma < 8)
                        {
                            // Post-edit local rank sum <= sigma + |S \cap A_b^(1)| + 2|S \ A_b| <= sigma + 2|S \ A_b^(2)|,
                            // hence |S \ A_b^(2,a)| >= ceil((8 - sigma) / 2).
                            AddCover(rank2ActiveMask, (8 - sigma + 1) / 2);
                            if (sigma < minSig) minSig = sigma;
                        }
                        int sRk = RestrictedLegRank(x, p, a, ca, active, actProds[..ac], support, inv, legMat, out ulong sCoLoops);
                        if (sRk < 4)
                        {
                            spanTotalDeficit += 4 - sRk;
                            AddCover(sCoLoops, 4 - sRk);
                            spanDefCoLoopUnion |= sCoLoops;
                        }
                        if (sRk < minS) minS = sRk;

                        int pRk = RestrictedPairedRank(x, p, a, bc, active, actProds[..ac], support, inv, pairMat, out ulong pCoLoops);
                        if (pRk < 7)
                        {
                            AddCover(pCoLoops, 7 - pRk);
                            if (sRk == 4) spanDefCoLoopUnion |= pCoLoops;
                            if (pRk < minP) minP = pRk;
                        }
                    }
                    blockMinSpan[b] = minS;
                    blockMinPaired[b] = minP;
                    blockMinRankSum[b] = minSig;
                    if (minS < 4) { spanDeficientBlocks++; if (residual.IsEmpty) blockInexact[b] = 1; }
                    if (minP < 7) { pairedDeficientBlocks++; if (residual.IsEmpty) blockInexact[b] = 1; }
                    if (minSig < 8) { localRankSumDeficientBlocks++; if (residual.IsEmpty) blockInexact[b] = 1; }
                    if (minS < 4 || minP < 7 || minSig < 8)
                    {
                        int sc = 512 * minS + 64 * minP + 8 * minSig + count - resHits;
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
                    blockMinRankSum[b] = Math.Min(8, 2 * count);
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
                                    int structLb = Math.Max(2 * (4 - blockMinSpan[b]),
                                        Math.Max(7 - blockMinPaired[b], 8 - blockMinRankSum[b]));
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
                defMasks[..deficientBlocks].ToArray(),
                defIds[..deficientBlocks].ToArray(),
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
                partitionFloor,
                localRankSumDeficientBlocks);
        }

        internal static SubproblemSummary Evaluate216(ReadOnlySpan<int> x, int p, int[]? basisInv48 = null, ReadOnlySpan<int> residual = default)
        {
            var cur = Evaluate216SingleFrame(x, residual, fromOriginalFrame: false, p: p);
            if (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48))
                return cur;
            Span<int> origX = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
            RestoreOriginalFrame(x, basisInv48, p, origX);
            Span<int> origRes = residual.IsEmpty ? [] : stackalloc int[4096];
            if (!residual.IsEmpty) FieldResidual(origX, p, origRes);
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
                (orig.SpanDeficientBlocks == cur.SpanDeficientBlocks && (orig.PairedDeficientBlocks > cur.PairedDeficientBlocks ||
                    (orig.PairedDeficientBlocks == cur.PairedDeficientBlocks && orig.LocalRankSumDeficientBlocks > cur.LocalRankSumDeficientBlocks)));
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
                    LocalRankSumDeficientBlocks = Math.Max(cur.LocalRankSumDeficientBlocks, orig.LocalRankSumDeficientBlocks),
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
                LocalRankSumDeficientBlocks = Math.Max(cur.LocalRankSumDeficientBlocks, orig.LocalRankSumDeficientBlocks),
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

        // Full 4096 x (48*R) factor-Jacobian first-order solvability check and sparse left-null witness w:
        // when rk([J | T_4 - P]) = rk(J) + 1 over F_p, returns w != 0 satisfying w^T J = 0 and w^T (T_4 - P) = 1 (mod p),
        // certifying that no single-leg-per-product update (even across all R products with no locks) can close P in one pass.
        internal sealed record JacobianWitnessProfile(
            ulong ContentHash,
            int P,
            int RankJ,
            bool Obstructed,
            (int Cell, int Weight)[] Witness,
            int NormalWeight = 0);

        // Multi-witness normal-bundle basis W^T in F_p^{m x 4096} extracted from non-pivot coordinates B^c = {0..4095} \ B
        // of RREF(J(x)^T): satisfies W^T J(x) = 0, W^T (T_4 - P(x)) = (1, ..., 1)^T (mod p), with m <= NormalWeight <= dim coker J(x)
        // linearly independent rows ordered by ascending support weight. Here NormalWeight = h_elim(P) is the Hamming weight of the
        // pivot-reduced elimination remainder (satisfying |I_1(P)| <= d_N(P) <= min(||R_0||_0, h_elim(P)), with h_elim(P) = 0 <=> d_N(P) = 0).
        internal sealed record MultiWitnessProfile(
            ulong ContentHash,
            int P,
            int RankJ,
            int NormalWeight,
            int InvisibleWitnessCount,
            (int Cell, int Weight)[][] Witnesses,
            (int Cell, int Weight)[][]? HomogeneousGuards = null)
        {
            // Keep the sparse rows reusable without pinning every elimination in the witness cache.
            internal WeakReference<HomogeneousQuotient>? Reduction { get; init; }
        }

        // Exact distinct-product two-leg fixed-support set-cover profile for linearly invisible residual coordinates
        // (cells u = (i, j, k) with R_u != 0 where every product vanishes on at least two of (i, j, k), forcing e_u^T J(x) = 0).
        // Enforces at most one fixed axis per distinct product (Proposition 1(3)); when the node budget expires before closing
        // the optimality gap, IsExact is false, LowerBound <= UpperBound bracket kappa_2(P), and TwoLegCoverSize equals LowerBound.
        internal readonly record struct NonlinearCoverProfile(
            int InvisibleErrors,
            int ColdErrors,
            int TargetInvisibleErrors,
            int TwoLegCoverSize,
            int MaxSingleLegTouch,
            (int Product, int FixedAxis)[] SelectedCover,
            int[] ColdCells,
            bool IsExact = true,
            int LowerBound = 0,
            int UpperBound = 0,
            int RelaxedLowerBound = 0,
            UInt128 AllInvisibleMask = default,
            UInt128[]? SlotSupportMasks = null,
            int[]? InvisibleCells = null);

        // Bitmask O(216) check of Proposition 4: counts <2, 2, 2> blocks b where |A_b^{(3)}(P)| + |A_b^{(2)}(P)| < 7,
        // proving no single-leg-per-product pass (even editing all R products simultaneously) can reach 7 active products on b.
        internal static int CountOnePassUnreachableBlocks(ReadOnlySpan<int> x, int p)
        {
            int n = x.Length / Width;
            if (n == 0 || p < 2) return 0;
            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            FillSubmatrixActivity(x, legSubActive, p);

            int unreachable = 0;
            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong ge2 = (l0 & l1) | (l0 & l2) | (l1 & l2);
                if (BitOperations.PopCount(ge2) < 7)
                    unreachable++;
            }
            return unreachable;
        }

        // Computes linearly invisible residual counts, cold (0-leg) residual coordinates, and the exact minimum
        // fixed-leg support cover (branch-and-bound over UInt128 up to 128 invisible coordinates) required for any
        // simultaneous update modifying at most two legs per product to touch every non-cold invisible residual entry.
        internal static NonlinearCoverProfile ComputeNonlinearSupportCover(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> residual)
        {
            int n = x.Length / Width;
            if (n == 0 || p < 2 || residual.Length < 4096)
                return new(0, 0, 0, 0, 0, [], []);

            int invisible = 0, cold = 0, targetInv = 0, bitCount = 0;
            var coldCells = new List<int>(8);
            var invCells = new List<int>(32);
            var sets = new UInt128[3 * n];
            int[] legNnz = new int[3 * n];
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a, cnt = 0;
                    for (int c = 0; c < 16; c++)
                        if (Mod(x[off + c], p) != 0) cnt++;
                    legNnz[3 * t + a] = cnt;
                }
            int[] slotSpillCost = new int[3 * n];
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                    slotSpillCost[3 * t + a] = legNnz[3 * t + a] * (1 + legNnz[3 * t + ((a + 1) % 3)] + legNnz[3 * t + ((a + 2) % 3)]);

            for (int u = 0; u < 4096; u++)
            {
                if (Mod(residual[u], p) == 0) continue;
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                int bestLegs = 0;
                for (int t = 0; t < n; t++)
                {
                    int baseT = Width * t;
                    int c = (Mod(x[baseT + u0], p) != 0 ? 1 : 0) +
                        (Mod(x[baseT + 16 + u1], p) != 0 ? 1 : 0) +
                        (Mod(x[baseT + 32 + u2], p) != 0 ? 1 : 0);
                    if (c > bestLegs)
                    {
                        bestLegs = c;
                        if (bestLegs >= 2) break;
                    }
                }
                if (bestLegs >= 2) continue;

                invisible++;
                bool isTarget = (u0 & 3) == ((u1 >> 2) & 3) &&
                    (u1 & 3) == ((u2 >> 2) & 3) &&
                    (u2 & 3) == ((u0 >> 2) & 3);
                if (isTarget) targetInv++;

                if (bestLegs == 0)
                {
                    cold++;
                    coldCells.Add(u);
                    continue;
                }

                if (bitCount < 128)
                {
                    invCells.Add(u);
                    UInt128 bit = UInt128.One << bitCount++;
                    for (int t = 0; t < n; t++)
                    {
                        int baseT = Width * t;
                        if (Mod(x[baseT + u0], p) != 0) sets[3 * t] |= bit;
                        if (Mod(x[baseT + 16 + u1], p) != 0) sets[3 * t + 1] |= bit;
                        if (Mod(x[baseT + 32 + u2], p) != 0) sets[3 * t + 2] |= bit;
                    }
                }
            }

            int maxTouch = 0;
            for (int s = 0; s < sets.Length; s++)
            {
                int pop = (int)UInt128.PopCount(sets[s]);
                if (pop > maxTouch) maxTouch = pop;
            }

            if (bitCount == 0)
                return new(invisible, cold, targetInv, 0, maxTouch, [], [.. coldCells],
                    IsExact: true, LowerBound: 0, UpperBound: 0, RelaxedLowerBound: 0,
                    AllInvisibleMask: UInt128.Zero, SlotSupportMasks: sets, InvisibleCells: []);

            UInt128 allBits = bitCount == 128 ? UInt128.MaxValue : (UInt128.One << bitCount) - 1;

            // Step 1: Prune dominated axes ONLY within the SAME product t (same ownership bit 1UL << t),
            // keeping all distinct product owners so cross-product ownership constraints are never relaxed.
            var candidates = new List<(UInt128 Mask, int Slot, int Prod, int Axis, int Pop)>(sets.Length);
            for (int t = 0; t < n; t++)
            {
                for (int a = 0; a < 3; a++)
                {
                    UInt128 ma = sets[3 * t + a];
                    if (ma == UInt128.Zero) continue;
                    bool sameProdDominated = false;
                    for (int b = 0; b < 3; b++)
                    {
                        if (b == a) continue;
                        UInt128 mb = sets[3 * t + b];
                        if ((ma & mb) == ma && (mb != ma || b < a))
                        {
                            sameProdDominated = true;
                            break;
                        }
                    }
                    if (!sameProdDominated)
                        candidates.Add((ma, 3 * t + a, t, a, (int)UInt128.PopCount(ma)));
                }
            }
            candidates.Sort((a, b) =>
            {
                int cmp = b.Pop.CompareTo(a.Pop);
                if (cmp != 0) return cmp;
                int spCmp = slotSpillCost[a.Slot].CompareTo(slotSpillCost[b.Slot]);
                return spCmp != 0 ? spCmp : a.Slot.CompareTo(b.Slot);
            });

            // Step 2: Compute a valid distinct-product greedy upper bound first (breaking equal-gain ties by minimum leg-density spill).
            var greedyPick = new List<int>(8);
            ulong greedyUsed = 0;
            UInt128 remGreedy = allBits;
            while (remGreedy != UInt128.Zero)
            {
                int bestIdx = -1, bestGain = 0, bestCost = int.MaxValue;
                for (int i = 0; i < candidates.Count; i++)
                {
                    if ((greedyUsed & (1UL << candidates[i].Prod)) != 0) continue;
                    int g = (int)UInt128.PopCount(candidates[i].Mask & remGreedy);
                    int sc = slotSpillCost[candidates[i].Slot];
                    if (g > bestGain || (g == bestGain && g > 0 && sc < bestCost))
                    {
                        bestGain = g;
                        bestCost = sc;
                        bestIdx = i;
                    }
                }
                if (bestIdx < 0) break;
                greedyPick.Add(candidates[bestIdx].Slot);
                greedyUsed |= 1UL << candidates[bestIdx].Prod;
                remGreedy &= ~candidates[bestIdx].Mask;
            }
            bool greedyCoveredAll = remGreedy == UInt128.Zero;

            // Step 3: Compute the fast relaxed set-cover lower bound (ignoring product-uniqueness) and test
            // whether the relaxed cover admits a direct distinct-product owner assignment via bipartite matching.
            int maxPopGlobal = candidates.Count > 0 ? candidates[0].Pop : 1;
            int relaxedLb = (bitCount + maxPopGlobal - 1) / maxPopGlobal;
            bool relaxedExact = true;
            UInt128[]? relaxedSolutionMasks = null;
            {
                var relMaximal = new List<(UInt128 Mask, int Pop)>(candidates.Count);
                for (int i = 0; i < candidates.Count; i++)
                {
                    UInt128 mi = candidates[i].Mask;
                    bool dom = false;
                    for (int j = 0; j < candidates.Count; j++)
                    {
                        if (i == j) continue;
                        UInt128 mj = candidates[j].Mask;
                        if ((mi & mj) == mi && (mj != mi || j < i)) { dom = true; break; }
                    }
                    if (!dom) relMaximal.Add((mi, candidates[i].Pop));
                }
                relMaximal.Sort((a, b) => b.Pop.CompareTo(a.Pop));
                var relByBit = new int[bitCount][];
                for (int b = 0; b < bitCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    var list = new List<int>(8);
                    for (int i = 0; i < relMaximal.Count; i++)
                        if ((relMaximal[i].Mask & bit) != UInt128.Zero) list.Add(i);
                    relByBit[b] = [.. list];
                }
                int relCap = greedyCoveredAll ? greedyPick.Count : n;
                var relSeen = new HashSet<(UInt128, int)>(1024);
                var relChosen = new UInt128[Math.Max(1, relCap + 1)];
                int relNodes = 0;
                const int maxRelNodes = 16384;
                bool relBudgetHit = false;

                bool FindRelaxed(UInt128 rem, int left, int depth)
                {
                    if (rem == UInt128.Zero) return true;
                    if (left <= 0 || (int)UInt128.PopCount(rem) > left * maxPopGlobal) return false;
                    if (relNodes >= maxRelNodes) { relBudgetHit = true; return false; }
                    if (!relSeen.Add((rem, left))) return false;
                    relNodes++;

                    int pivBit = (int)UInt128.TrailingZeroCount(rem);
                    int pivDeg = relByBit[pivBit].Length;
                    if (pivDeg > 1)
                    {
                        for (UInt128 z = rem & (rem - 1); z != UInt128.Zero; z &= z - 1)
                        {
                            int b = (int)UInt128.TrailingZeroCount(z);
                            int d = relByBit[b].Length;
                            if (d < pivDeg) { pivBit = b; pivDeg = d; if (pivDeg <= 1) break; }
                        }
                    }
                    if (pivDeg == 0) return false;
                    foreach (int idx in relByBit[pivBit])
                    {
                        relChosen[depth] = relMaximal[idx].Mask;
                        if (FindRelaxed(rem & ~relMaximal[idx].Mask, left - 1, depth + 1)) return true;
                    }
                    return false;
                }

                for (int k = relaxedLb; k <= relCap; k++)
                {
                    relSeen.Clear();
                    relBudgetHit = false;
                    if (FindRelaxed(allBits, k, 0))
                    {
                        relaxedLb = k;
                        relaxedSolutionMasks = relChosen[..k].ToArray();
                        break;
                    }
                    if (relBudgetHit)
                    {
                        relaxedExact = false;
                        break;
                    }
                    relaxedLb = k + 1;
                }
            }

            int lowerBound = Math.Max(1, relaxedLb);
            int upperBound = greedyCoveredAll ? greedyPick.Count : n + 1;
            int[] bestPick = greedyCoveredAll ? [.. greedyPick] : [];

            // Fast Hall-matching lift: check if the relaxed optimum masks already admit pairwise-distinct product owners.
            if (relaxedExact && relaxedSolutionMasks is { Length: > 0 } relMasks && relMasks.Length < upperBound)
            {
                int rk = relMasks.Length;
                var ownersPerMask = new int[rk][];
                bool allHaveOwners = true;
                for (int q = 0; q < rk; q++)
                {
                    UInt128 targetM = relMasks[q];
                    var oList = new List<int>(4);
                    for (int i = 0; i < candidates.Count; i++)
                        if ((candidates[i].Mask & targetM) == targetM)
                            oList.Add(i);
                    if (oList.Count == 0) { allHaveOwners = false; break; }
                    oList.Sort((i1, i2) => slotSpillCost[candidates[i1].Slot].CompareTo(slotSpillCost[candidates[i2].Slot]));
                    ownersPerMask[q] = [.. oList];
                }
                if (allHaveOwners)
                {
                    int[] orderQ = Enumerable.Range(0, rk).OrderBy(q => ownersPerMask[q].Length).ToArray();
                    int[] assignedSlot = new int[rk];
                    bool MatchOwners(int pos, ulong used)
                    {
                        if (pos == rk) return true;
                        int q = orderQ[pos];
                        foreach (int candIdx in ownersPerMask[q])
                        {
                            ulong pBit = 1UL << candidates[candIdx].Prod;
                            if ((used & pBit) != 0) continue;
                            assignedSlot[q] = candidates[candIdx].Slot;
                            if (MatchOwners(pos + 1, used | pBit)) return true;
                        }
                        return false;
                    }
                    if (MatchOwners(0, 0))
                    {
                        bestPick = assignedSlot;
                        upperBound = rk;
                        lowerBound = rk;
                    }
                }
            }

            // Step 4: Iterative-deepening exact distinct-product search with (rem, usedProductsMask, left) memoization
            // and explicit budget-exhaustion tracking so an unfinished search never overstates LowerBound.
            bool isExact = lowerBound == upperBound;
            if (!isExact && lowerBound < upperBound)
            {
                var byBit = new int[bitCount][];
                for (int b = 0; b < bitCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    var list = new List<int>(8);
                    for (int i = 0; i < candidates.Count; i++)
                        if ((candidates[i].Mask & bit) != UInt128.Zero)
                            list.Add(i);
                    byBit[b] = [.. list];
                }

                const int maxNodes = 65536;
                int totalNodes = 0;
                var seenStates = new HashSet<(UInt128 Rem, ulong Used, int Left)>(4096);
                int[] curPick = new int[Math.Min(n, upperBound)];

                for (int target = lowerBound; target < upperBound && target <= n; target++)
                {
                    seenStates.Clear();
                    bool budgetHit = false;

                    bool SearchDistinct(UInt128 rem, ulong used, int left, int depth)
                    {
                        if (rem == UInt128.Zero) return true;
                        if (left <= 0) return false;

                        int maxAvailPop = 0;
                        for (int i = 0; i < candidates.Count; i++)
                        {
                            if ((used & (1UL << candidates[i].Prod)) == 0)
                            {
                                maxAvailPop = candidates[i].Pop; // candidates is sorted by descending Pop!
                                break;
                            }
                        }
                        if (maxAvailPop == 0 || (int)UInt128.PopCount(rem) > left * maxAvailPop)
                            return false;

                        if (totalNodes >= maxNodes)
                        {
                            budgetHit = true;
                            return false;
                        }
                        if (!seenStates.Add((rem, used, left)))
                            return false;
                        totalNodes++;

                        // Choose the uncovered bit with the fewest currently unused covering options.
                        int pivotBit = -1, pivotDeg = int.MaxValue;
                        for (UInt128 z = rem; z != UInt128.Zero; z &= z - 1)
                        {
                            int b = (int)UInt128.TrailingZeroCount(z);
                            var bOpts = byBit[b];
                            int deg = 0;
                            for (int i = 0; i < bOpts.Length; i++)
                                if ((used & (1UL << candidates[bOpts[i]].Prod)) == 0) deg++;
                            if (deg < pivotDeg)
                            {
                                pivotBit = b;
                                pivotDeg = deg;
                                if (pivotDeg <= 1) break;
                            }
                        }
                        if (pivotDeg == 0 || pivotBit < 0) return false;

                        var opts = byBit[pivotBit];
                        var triedTransitions = opts.Length > 3 ? new HashSet<(UInt128, ulong)>(opts.Length) : null;
                        for (int k = 0; k < opts.Length; k++)
                        {
                            int idx = opts[k];
                            ulong prodBit = 1UL << candidates[idx].Prod;
                            if ((used & prodBit) != 0) continue;
                            UInt128 nextRem = rem & ~candidates[idx].Mask;
                            if (triedTransitions != null && !triedTransitions.Add((nextRem, prodBit)))
                                continue;
                            curPick[depth] = candidates[idx].Slot;
                            if (SearchDistinct(nextRem, used | prodBit, left - 1, depth + 1))
                                return true;
                            if (budgetHit) return false;
                        }
                        return false;
                    }

                    if (SearchDistinct(allBits, 0, target, 0))
                    {
                        bestPick = curPick[..target].ToArray();
                        upperBound = target;
                        lowerBound = target;
                        isExact = true;
                        break;
                    }
                    if (budgetHit)
                    {
                        isExact = false;
                        break;
                    }
                    lowerBound = target + 1;
                }
                if (lowerBound == upperBound)
                    isExact = true;
            }

            var selected = new (int Product, int FixedAxis)[bestPick.Length];
            for (int i = 0; i < bestPick.Length; i++)
                selected[i] = (bestPick[i] / 3, bestPick[i] % 3);

            return new(invisible, cold, targetInv, lowerBound, maxTouch, selected, [.. coldCells],
                IsExact: isExact, LowerBound: lowerBound, UpperBound: upperBound,
                RelaxedLowerBound: Math.Min(relaxedLb, lowerBound),
                AllInvisibleMask: allBits, SlotSupportMasks: sets, InvisibleCells: [.. invCells]);
        }

        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<int[], JacobianWitnessProfile> ArrayWitnessCache = new();
        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<int[], MultiWitnessProfile> ArrayMultiWitnessCache = new();
        private static readonly object WitnessDictLock = new();
        private static readonly Dictionary<ulong, JacobianWitnessProfile> HashWitnessCache = new(256);
        private static readonly Dictionary<ulong, MultiWitnessProfile> HashMultiWitnessCache = new(256);

        internal static JacobianWitnessProfile GetJacobianObstructionWitness(int[] x, int p, int[]? precomputedResidual = null)
        {
            if (p is < 2 or > 15 || x.Length == 0 || x.Length % Width != 0)
                return new(0, p, 0, false, [], 0);
            if (ArrayWitnessCache.TryGetValue(x, out var cached) && cached.P == p)
                return cached;

            ulong hash = 14695981039346656037UL ^ ((ulong)p << 32) ^ (ulong)x.Length;
            for (int i = 0; i < x.Length; i++)
                hash = unchecked((hash ^ (ulong)(uint)Mod(x[i], p)) * 1099511628211UL);

            lock (WitnessDictLock)
            {
                if (HashWitnessCache.TryGetValue(hash, out var byHash) && byHash.P == p)
                {
                    ArrayWitnessCache.AddOrUpdate(x, byHash);
                    return byHash;
                }
            }

            var builtMulti = ComputeMultiWitnessObstructionCore(x, p, hash, maxWitnesses: 24, precomputedResidual);
            var single = builtMulti.NormalWeight == 0 || builtMulti.Witnesses.Length == 0
                ? new JacobianWitnessProfile(hash, p, builtMulti.RankJ, false, [], 0)
                : new JacobianWitnessProfile(hash, p, builtMulti.RankJ, true, builtMulti.Witnesses[0], builtMulti.NormalWeight);

            ArrayWitnessCache.AddOrUpdate(x, single);
            ArrayMultiWitnessCache.AddOrUpdate(x, builtMulti);
            lock (WitnessDictLock)
            {
                if (HashWitnessCache.Count >= 512) HashWitnessCache.Clear();
                if (HashMultiWitnessCache.Count >= 512) HashMultiWitnessCache.Clear();
                HashWitnessCache[hash] = single;
                HashMultiWitnessCache[hash] = builtMulti;
            }
            return single;
        }

        internal static MultiWitnessProfile GetMultiWitnessObstructionBasis(int[] x, int p, int maxWitnesses = 24, int[]? precomputedResidual = null)
        {
            if (p is < 2 or > 15 || x.Length == 0 || x.Length % Width != 0)
                return new(0, p, 0, 0, 0, []);
            int capW = Math.Max(1, maxWitnesses);
            if (ArrayMultiWitnessCache.TryGetValue(x, out var cached) && cached.P == p &&
                (cached.Witnesses.Length >= capW || cached.Witnesses.Length == cached.NormalWeight))
                return cached.Witnesses.Length > capW ? cached with { Witnesses = cached.Witnesses[..capW] } : cached;

            ulong hash = 14695981039346656037UL ^ ((ulong)p << 32) ^ (ulong)x.Length;
            for (int i = 0; i < x.Length; i++)
                hash = unchecked((hash ^ (ulong)(uint)Mod(x[i], p)) * 1099511628211UL);

            lock (WitnessDictLock)
            {
                if (HashMultiWitnessCache.TryGetValue(hash, out var byHash) && byHash.P == p &&
                    (byHash.Witnesses.Length >= capW || byHash.Witnesses.Length == byHash.NormalWeight))
                {
                    ArrayMultiWitnessCache.AddOrUpdate(x, byHash);
                    return byHash.Witnesses.Length > capW ? byHash with { Witnesses = byHash.Witnesses[..capW] } : byHash;
                }
            }

            var built = ComputeMultiWitnessObstructionCore(x, p, hash, Math.Max(24, capW), precomputedResidual);
            ArrayMultiWitnessCache.AddOrUpdate(x, built);
            if (built.Witnesses.Length > 0 || built.NormalWeight == 0)
            {
                var single = built.NormalWeight == 0
                    ? new JacobianWitnessProfile(hash, p, built.RankJ, false, [], 0)
                    : new JacobianWitnessProfile(hash, p, built.RankJ, true, built.Witnesses[0], built.NormalWeight);
                ArrayWitnessCache.AddOrUpdate(x, single);
                lock (WitnessDictLock)
                {
                    if (HashWitnessCache.Count >= 512) HashWitnessCache.Clear();
                    if (HashMultiWitnessCache.Count >= 512) HashMultiWitnessCache.Clear();
                    HashWitnessCache[hash] = single;
                    HashMultiWitnessCache[hash] = built;
                }
            }
            return built.Witnesses.Length > capW ? built with { Witnesses = built.Witnesses[..capW] } : built;
        }

        // Sparse Jacobian rows often have gaps of 256 cells. Skip each zero
        // run while retaining the ascending pivot order used by back substitution.
        private static ushort[] PackJacobianPivot(ReadOnlySpan<byte> row, int start, int scale, ReadOnlySpan<byte> modP)
        {
            var packed = new ushort[row.Length - row.Count((byte)0)];
            int index = 0;
            for (int offset = 0; offset < row.Length;)
            {
                int next = row[offset..].IndexOfAnyExcept((byte)0);
                if (next < 0) break;
                offset += next;
                packed[index++] = (ushort)(((start + offset) << 4) | modP[row[offset] * scale]);
                offset++;
            }
            return packed;
        }

        private static MultiWitnessProfile ComputeMultiWitnessObstructionCore(int[] x, int p, ulong hash, int maxWitnesses, int[]? precomputedResidual) =>
            ComputeMultiWitnessObstructionCore(x, p, hash, maxWitnesses, precomputedResidual, out _);

        private static MultiWitnessProfile ComputeMultiWitnessObstructionCore(int[] x, int p, ulong hash, int maxWitnesses,
            int[]? precomputedResidual, out HomogeneousQuotient? quotient)
        {
            quotient = null;
            int n = x.Length / Width;
            Span<byte> inv = stackalloc byte[16];
            for (int v = 1; v < p; v++) inv[v] = (byte)Reciprocal(v, p);
            Span<byte> modP = stackalloc byte[256];
            for (int u = 0; u < 256; u++) modP[u] = (byte)(u % p);

            var rows = new ushort[]?[4096];
            byte[] rowTouched = new byte[4096];
            byte[] work = new byte[4096];
            int rkJ = 0;

            for (int t = 0; t < n; t++)
            {
                int baseT = Width * t;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int offB = baseT + 16 * b, offC = baseT + 16 * c;
                    int shA = 8 - 4 * a, shB = 8 - 4 * b, shC = 8 - 4 * c;
                    for (int i = 0; i < 16; i++)
                    {
                        Array.Clear(work, 0, 4096);
                        int minCell = 4096, maxCell = -1;
                        int cellA = i << shA;
                        for (int j = 0; j < 16; j++)
                        {
                            int bv = Mod(x[offB + j], p);
                            if (bv == 0) continue;
                            int cellAB = cellA | (j << shB);
                            for (int k = 0; k < 16; k++)
                            {
                                int cv = Mod(x[offC + k], p);
                                if (cv == 0) continue;
                                int cell = cellAB | (k << shC);
                                rowTouched[cell] = 1;
                                work[cell] = modP[work[cell] + bv * cv];
                                if (cell < minCell) minCell = cell;
                                if (cell > maxCell) maxCell = cell;
                            }
                        }
                        if (minCell > maxCell) continue;

                        for (int cur = minCell; cur <= maxCell; cur++)
                        {
                            int next = work.AsSpan(cur, maxCell - cur + 1).IndexOfAnyExcept((byte)0);
                            if (next < 0) break;
                            cur += next;
                            byte f = work[cur];
                            var pivRow = rows[cur];
                            if (pivRow == null)
                            {
                                rows[cur] = PackJacobianPivot(work.AsSpan(cur, maxCell - cur + 1), cur, inv[f], modP);
                                rkJ++;
                                break;
                            }
                            else
                            {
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
                }
            }

            int[] res = precomputedResidual ?? FieldResidual(x, p);
            Array.Clear(work, 0, 4096);
            int rMin = 4096, rMax = -1;
            for (int u = 0; u < 4096; u++)
            {
                int rv = Mod(res[u], p);
                if (rv != 0)
                {
                    work[u] = (byte)rv;
                    if (u < rMin) rMin = u;
                    if (u > rMax) rMax = u;
                }
            }
            if (rMin > rMax)
                return new(hash, p, rkJ, 0, 0, []);

            // Reduce T_4 - P(x) across ALL pivot rows of J(x) to extract the complete normal-bundle
            // obstruction vector R_perp in F_p^{4096} / im(J(x)) without halting at the first pivot gap.
            var normalPivots = new List<(int Cell, byte Val, bool IsZeroRow)>(32);
            for (int cur = rMin; cur <= rMax; cur++)
            {
                byte f = work[cur];
                if (f == 0) continue;
                var pivRow = rows[cur];
                if (pivRow == null)
                {
                    normalPivots.Add((cur, f, rowTouched[cur] == 0));
                    continue;
                }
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

            int normalWeight = normalPivots.Count;
            if (normalWeight == 0)
                return new(hash, p, rkJ, 0, 0, []);

            // Order normal pivots so weight-1 zero-Jacobian-row (invisible) obstructions come first,
            // followed by low-index normal pivots (which have the fewest preceding pivot rows and sparsest back-substitutions).
            normalPivots.Sort((a, b) =>
            {
                int cmp = b.IsZeroRow.CompareTo(a.IsZeroRow);
                return cmp != 0 ? cmp : a.Cell.CompareTo(b.Cell);
            });

            int invCount = 0;
            for (int i = 0; i < normalPivots.Count; i++)
                if (normalPivots[i].IsZeroRow) invCount++;

            int extractCap = Math.Min(normalWeight, Math.Max(maxWitnesses, Math.Min(normalWeight, invCount + 16)));
            int backSubPool = Math.Min(normalWeight, Math.Max(extractCap, Math.Min(40, extractCap + 12)));
            var builtList = new List<(int WeightLen, int Order, (int Cell, int Weight)[] Vec)>(backSubPool);
            byte[] wVec = new byte[4096];

            for (int idx = 0; idx < backSubPool; idx++)
            {
                var (uCell, uVal, isZeroRow) = normalPivots[idx];
                if (isZeroRow)
                {
                    builtList.Add((1, idx, [(uCell, (int)inv[uVal])]));
                    continue;
                }

                Array.Clear(wVec, 0, uCell + 1);
                wVec[uCell] = inv[uVal];
                int wCount = 1;
                for (int k = uCell - 1; k >= 0; k--)
                {
                    var pivRow = rows[k];
                    if (pivRow == null) continue;
                    int dot = 0;
                    for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                    {
                        ushort pk = pivRow[rIdx];
                        int colCell = pk >> 4;
                        if (colCell <= uCell && wVec[colCell] != 0)
                            dot += (pk & 15) * wVec[colCell];
                    }
                    int wk = Mod(-dot, p);
                    if (wk != 0)
                    {
                        wVec[k] = (byte)wk;
                        wCount++;
                    }
                }

                var witness = new (int Cell, int Weight)[wCount];
                int wPos = 0;
                for (int k = 0; k <= uCell; k++)
                    if (wVec[k] != 0)
                        witness[wPos++] = (k, wVec[k]);
                builtList.Add((wCount, idx, witness));
            }

            builtList.Sort((a, b) =>
            {
                int cmp = a.WeightLen.CompareTo(b.WeightLen);
                return cmp != 0 ? cmp : a.Order.CompareTo(b.Order);
            });

            int take = Math.Min(maxWitnesses, builtList.Count);
            var outWitnesses = new (int Cell, int Weight)[take][];
            for (int i = 0; i < take; i++)
                outWitnesses[i] = builtList[i].Vec;

            // Also extract up to 24 sparse homogeneous cokernel guards u in ker(J(x)^T) \cap R_0^\perp
            // (non-pivot cells u in B^c \ supp(r_elim)), prioritizing target monomials and zero-Jacobian-row
            // cells so multi-product quadratic updates avoid exciting new cokernel obstructions in K_0.
            var isInhomNormal = new bool[4096];
            for (int i = 0; i < normalPivots.Count; i++)
                isInhomNormal[normalPivots[i].Cell] = true;

            var homCandidates = new List<(int Tier, int Cell)>(36);
            int tier0Cnt = 0, tier1Cnt = 0, tier2Cnt = 0;
            for (int u = 0; u < 4096; u++)
            {
                if (rows[u] != null || isInhomNormal[u]) continue;
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                bool isTgt = (u0 & 3) == ((u1 >> 2) & 3) && (u1 & 3) == ((u2 >> 2) & 3) && (u2 & 3) == ((u0 >> 2) & 3);
                if (isTgt && tier0Cnt < 12)
                {
                    homCandidates.Add((0, u));
                    tier0Cnt++;
                }
                else if (rowTouched[u] == 0 && tier1Cnt < 10)
                {
                    homCandidates.Add((1, u));
                    tier1Cnt++;
                }
                else if (rowTouched[u] != 0 && tier2Cnt < 18)
                {
                    homCandidates.Add((2, u));
                    tier2Cnt++;
                }
                if (tier0Cnt >= 12 && tier1Cnt >= 10 && tier2Cnt >= 18) break;
            }

            var homList = new List<(int Tier, int WeightLen, int Order, (int Cell, int Weight)[] Vec)>(homCandidates.Count);
            for (int idx = 0; idx < homCandidates.Count; idx++)
            {
                var (tier, uCell) = homCandidates[idx];
                if (rowTouched[uCell] == 0)
                {
                    homList.Add((tier, 1, idx, [(uCell, 1)]));
                    continue;
                }
                Array.Clear(wVec, 0, uCell + 1);
                wVec[uCell] = 1;
                int wCount = 1;
                for (int k = uCell - 1; k >= 0; k--)
                {
                    var pivRow = rows[k];
                    if (pivRow == null) continue;
                    int dot = 0;
                    for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                    {
                        ushort pk = pivRow[rIdx];
                        int colCell = pk >> 4;
                        if (colCell <= uCell && wVec[colCell] != 0)
                            dot += (pk & 15) * wVec[colCell];
                    }
                    int wk = Mod(-dot, p);
                    if (wk != 0)
                    {
                        wVec[k] = (byte)wk;
                        wCount++;
                    }
                }
                var guard = new (int Cell, int Weight)[wCount];
                int gPos = 0;
                for (int k = 0; k <= uCell; k++)
                    if (wVec[k] != 0)
                        guard[gPos++] = (k, wVec[k]);
                homList.Add((tier, wCount, idx, guard));
            }

            homList.Sort((a, b) =>
            {
                int cmp = a.WeightLen.CompareTo(b.WeightLen);
                if (cmp != 0) return cmp;
                cmp = a.Tier.CompareTo(b.Tier);
                return cmp != 0 ? cmp : a.Order.CompareTo(b.Order);
            });
            int takeHom = Math.Min(24, homList.Count);
            var outHomogeneous = new (int Cell, int Weight)[takeHom][];
            for (int i = 0; i < takeHom; i++)
                outHomogeneous[i] = homList[i].Vec;

            quotient = new HomogeneousQuotient(p, rows, work);
            return new(hash, p, rkJ, normalWeight, invCount, outWitnesses, outHomogeneous) { Reduction = new(quotient) };
        }
    }
}
