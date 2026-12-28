internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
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
    }
}
