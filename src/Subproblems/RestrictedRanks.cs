using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Fast 4-row RREF over F_p returning rank in [0, 4] and co-loop product bitmask.
        private static int Rank4WithCoLoops(Span<int> mat, int cols, int p, ReadOnlySpan<int> inv, ReadOnlySpan<int> colProds, out ulong coLoops)
        {
            coLoops = 0;
            if (cols == 0)
                return 0;
            Span<int> pivCol = stackalloc int[4];
            int rk = 0;
            for (int c = 0; c < cols && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && mat[piv * cols + c] == 0)
                    piv++;
                if (piv == 4)
                    continue;
                if (piv != rk)
                    for (int j = c; j < cols; j++)
                        (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
                int scale = inv[mat[rk * cols + c]];
                mat[rk * cols + c] = 1;
                for (int j = c + 1; j < cols; j++)
                    mat[rk * cols + j] = mat[rk * cols + j] * scale % p;
                for (int i = 0; i < 4; i++)
                {
                    if (i == rk)
                        continue;
                    int f = mat[i * cols + c];
                    if (f == 0)
                        continue;
                    mat[i * cols + c] = 0;
                    int mult = p - f;
                    for (int j = c + 1; j < cols; j++)
                        mat[i * cols + j] = (mat[i * cols + j] + mult * mat[rk * cols + j]) % p;
                }
                pivCol[rk++] = c;
            }
            for (int r = 0; r < rk; r++)
            {
                int w = 0;
                int rowOff = r * cols;
                for (int j = pivCol[r]; j < cols; j++)
                    if (mat[rowOff + j] != 0 && ++w > 1)
                        break;
                if (w == 1)
                    coLoops |= 1UL << colProds[pivCol[r]];
            }
            return rk;
        }

        // Fast 16-row paired-slice RREF over F_p with early stop once rank reaches 7 (Winograd threshold).
        // Whenever rank < 7, completes full RREF back-substitution on the <=6 pivot rows to extract exact co-loops.
        private static int PairedRankCap7WithCoLoops(Span<int> mat, int cols, int p, ReadOnlySpan<int> inv, ReadOnlySpan<int> colProds, out ulong coLoops)
        {
            coLoops = 0;
            if (cols == 0)
                return 0;
            Span<int> pivCol = stackalloc int[7];
            int rk = 0;
            for (int c = 0; c < cols; c++)
            {
                int piv = rk;
                while (piv < 16 && mat[piv * cols + c] == 0)
                    piv++;
                if (piv == 16)
                    continue;
                if (rk == 6)
                    return 7; // Guaranteed >= 7; not paired-deficient and emits no cover constraint.
                if (piv != rk)
                    for (int j = c; j < cols; j++)
                        (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
                int scale = inv[mat[rk * cols + c]];
                mat[rk * cols + c] = 1;
                for (int j = c + 1; j < cols; j++)
                    mat[rk * cols + j] = mat[rk * cols + j] * scale % p;
                for (int i = rk + 1; i < 16; i++)
                {
                    int f = mat[i * cols + c];
                    if (f == 0)
                        continue;
                    mat[i * cols + c] = 0;
                    int mult = p - f;
                    for (int j = c + 1; j < cols; j++)
                        mat[i * cols + j] = (mat[i * cols + j] + mult * mat[rk * cols + j]) % p;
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
                    if (f == 0)
                        continue;
                    mat[i * cols + pc] = 0;
                    int mult = p - f;
                    for (int j = pc + 1; j < cols; j++)
                        mat[i * cols + j] = (mat[i * cols + j] + mult * mat[r * cols + j]) % p;
                }
            }
            for (int r = 0; r < rk; r++)
            {
                int w = 0;
                int rowOff = r * cols;
                for (int j = pivCol[r]; j < cols; j++)
                    if (mat[rowOff + j] != 0 && ++w > 1)
                        break;
                if (w == 1)
                    coLoops |= 1UL << colProds[pivCol[r]];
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
                if ((row & available) == 0)
                    return false;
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
                if (row == 0)
                    continue;
                foreach (int j in rightCoords)
                {
                    ulong fresh = row & right[j];
                    if (fresh == 0)
                        continue;
                    if (++rank == 7)
                        return true;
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
            if (HasFourIndependentRows(support[(16 * axis)..], coords, active))
                return 4;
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
                if (rank == 7 || n == products.Length)
                    return rank;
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
                if (det % p != 0)
                    result |= 1UL << t;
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
                if (origDef > defBlocks)
                    defBlocks = origDef;
                if (origSpanDef > spanDefBlocks)
                    spanDefBlocks = origSpanDef;
            }

            static void Evaluate216FastSingle(ReadOnlySpan<int> cand, int mod, out int actDefOut, out int spanDefOut)
            {
                int n = cand.Length / Width;
                Span<ulong> legSubActive = stackalloc ulong[3 * 36];
                Span<ulong> support = stackalloc ulong[Width];
                cand = ReducedCoordinates(cand, mod);
                FillSubmatrixActivity(cand, legSubActive, support);
                Span<int> inv = stackalloc int[Math.Max(2, mod)];
                if (mod >= 2)
                    for (int v = 1; v < mod; v++)
                        inv[v] = Reciprocal(v, mod);

                Span<int> actProds = stackalloc int[64];
                Span<int> legMat = stackalloc int[4 * 64];
                int actDef = 0, spanDef = 0;
                for (int b = 0; b < 216; b++)
                {
                    var (m0, m1, m2) = BlockMaskTriples216[b];
                    ulong active = legSubActive[m0] & legSubActive[36 + m1] & legSubActive[72 + m2];
                    int count = BitOperations.PopCount(active);
                    if (count < 7)
                        actDef++;
                    if (mod < 2)
                        continue;
                    if (count < 4)
                    {
                        spanDef++;
                        continue;
                    }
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
                    if (blockSpanFail)
                        spanDef++;
                }
                actDefOut = actDef;
                spanDefOut = spanDef;
            }
        }
    }
}
