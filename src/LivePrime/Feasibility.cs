internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        internal static int MatrixRank4x4(ReadOnlySpan<int> m16, int p)
        {
            Span<int> m = stackalloc int[16];
            m16.CopyTo(m);
            int rk = 0;
            for (int c = 0; c < 4 && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && m[4 * piv + c] == 0) piv++;
                if (piv == 4) continue;
                if (piv != rk)
                    for (int j = c; j < 4; j++) (m[4 * rk + j], m[4 * piv + j]) = (m[4 * piv + j], m[4 * rk + j]);
                int pivotVal = m[4 * rk + c];
                for (int i = rk + 1; i < 4; i++)
                {
                    int v = m[4 * i + c];
                    if (v == 0) continue;
                    for (int j = c + 1; j < 4; j++)
                        m[4 * i + j] = Mod(m[4 * i + j] * pivotVal - v * m[4 * rk + j], p);
                    m[4 * i + c] = 0;
                }
                rk++;
            }
            return rk;
        }

        internal static int AxisMatrixRankSum(ReadOnlySpan<int> x, int axis, int p)
        {
            int sum = 0;
            for (int off = 16 * axis; off < x.Length; off += Width)
                sum += MatrixRank4x4(x.Slice(off, 16), p);
            return sum;
        }

        internal static int[] MatrixRankSums(int[] x, int p) =>
            [AxisMatrixRankSum(x, 0, p), AxisMatrixRankSum(x, 1, p), AxisMatrixRankSum(x, 2, p)];

        internal static int MinMatrixRankSum(int[] x, int p) =>
            Math.Min(AxisMatrixRankSum(x, 0, p), Math.Min(AxisMatrixRankSum(x, 1, p), AxisMatrixRankSum(x, 2, p)));

        private static readonly ushort[][] CrossMap4096 = BuildCrossMap4096();

        private static ushort[][] BuildCrossMap4096()
        {
            var maps = new ushort[3][];
            Span<int> coords = stackalloc int[3];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                var map = new ushort[4096];
                for (int u = 0; u < 4096; u++)
                {
                    coords[0] = u >> 8;
                    coords[1] = (u >> 4) & 15;
                    coords[2] = u & 15;
                    int ia = coords[a], ib = coords[b], ic = coords[c];
                    int row64 = 16 * (ia >> 2) + ib;
                    int col64 = 16 * (ic & 3) + 4 * (ia & 3) + (ic >> 2);
                    map[u] = (ushort)(row64 * 64 + col64);
                }
                maps[a] = map;
            }
            return maps;
        }

        [ThreadStatic]
        private static byte[]? tlsCrossByteMat;

        // Exact 64x64 Strassen cross-flattenings Psi_a(P): T_4 maps to I_64 and
        // each rank-1 product maps to a 64x64 matrix of rank rk_{4x4}(L_r^{(a)}),
        // yielding ||R||_0 >= 64 - min_a rk_{64x64}(Psi_a(P)) >= 64 - min_a sum_r rk(L_r^{(a)}).
        internal static int[] CrossFlatteningRanks(int[] x, int p, int[]? residual = null)
        {
            int[] res = residual ?? FieldResidual(x, p);
            int[] ranks = new int[3];
            if (p <= 15)
            {
                byte[] bMat = tlsCrossByteMat ??= new byte[64 * 64];
                Span<byte> inv = stackalloc byte[16];
                Span<byte> modP = stackalloc byte[256];
                for (int v = 1; v < p; v++) inv[v] = (byte)Reciprocal(v, p);
                int maxProd = p * p;
                for (int v = 0; v < maxProd; v++) modP[v] = (byte)(v % p);

                for (int a = 0; a < 3; a++)
                {
                    Array.Clear(bMat, 0, 4096);
                    for (int d = 0; d < 64; d++) bMat[d * 65] = 1;
                    var map = CrossMap4096[a];
                    for (int u = 0; u < 4096; u++)
                    {
                        int ru = res[u];
                        if (ru == 0) continue;
                        int pos = map[u];
                        bMat[pos] = (byte)Mod(bMat[pos] - ru, p);
                    }
                    int rk = 0;
                    for (int col = 0; col < 64 && rk < 64; col++)
                    {
                        int piv = rk;
                        while (piv < 64 && bMat[piv * 64 + col] == 0) piv++;
                        if (piv == 64) continue;
                        int rkOff = rk * 64;
                        if (piv != rk)
                        {
                            int pivOff = piv * 64;
                            for (int j = col; j < 64; j++) (bMat[rkOff + j], bMat[pivOff + j]) = (bMat[pivOff + j], bMat[rkOff + j]);
                        }
                        byte scale = inv[bMat[rkOff + col]];
                        bMat[rkOff + col] = 1;
                        for (int j = col + 1; j < 64; j++)
                        {
                            byte v = bMat[rkOff + j];
                            if (v != 0) bMat[rkOff + j] = modP[v * scale];
                        }
                        for (int i = rk + 1; i < 64; i++)
                        {
                            int iOff = i * 64;
                            byte f = bMat[iOff + col];
                            if (f == 0) continue;
                            bMat[iOff + col] = 0;
                            int mult = p - f;
                            for (int j = col + 1; j < 64; j++)
                            {
                                byte pv = bMat[rkOff + j];
                                if (pv != 0) bMat[iOff + j] = modP[bMat[iOff + j] + mult * pv];
                            }
                        }
                        rk++;
                    }
                    ranks[a] = rk;
                }
                return ranks;
            }

            int[] mat = new int[64 * 64];
            for (int a = 0; a < 3; a++)
            {
                Array.Clear(mat);
                for (int d = 0; d < 64; d++) mat[d * 65] = 1;
                var map = CrossMap4096[a];
                for (int u = 0; u < 4096; u++)
                {
                    int ru = res[u];
                    if (ru == 0) continue;
                    int pos = map[u];
                    mat[pos] = Mod(mat[pos] - ru, p);
                }
                int rk = 0;
                for (int col = 0; col < 64 && rk < 64; col++)
                {
                    int piv = rk;
                    while (piv < 64 && mat[piv * 64 + col] == 0) piv++;
                    if (piv == 64) continue;
                    if (piv != rk)
                        for (int j = col; j < 64; j++) (mat[rk * 64 + j], mat[piv * 64 + j]) = (mat[piv * 64 + j], mat[rk * 64 + j]);
                    int inv = Reciprocal(mat[rk * 64 + col], p);
                    for (int j = col; j < 64; j++) mat[rk * 64 + j] = mat[rk * 64 + j] * inv % p;
                    for (int i = rk + 1; i < 64; i++)
                    {
                        int f = mat[i * 64 + col];
                        if (f == 0) continue;
                        for (int j = col; j < 64; j++) mat[i * 64 + j] = Mod(mat[i * 64 + j] - f * mat[rk * 64 + j], p);
                    }
                    rk++;
                }
                ranks[a] = rk;
            }
            return ranks;
        }

        // Check cheap 4x4 matrix-rank sums (~2 us) and 47x16 leg spans (~12 us)
        // before running early-exit upper-triangular 256xR paired-rank elimination.
        internal static bool FullFeasible(int[] x, int p) =>
            x.Length >= 40 * Width && x.Length % Width == 0 && HasProducts(x) &&
            MinMatrixRankSum(x, p) >= 64 &&
            LegRank(x, 0, p) == 16 && LegRank(x, 1, p) == 16 && LegRank(x, 2, p) == 16 &&
            FullPairedRanks(x, p);

        internal static int LegColumnPivots(ReadOnlySpan<int> x, int axis, int p, Span<bool> hasCol)
        {
            int n = x.Length / Width;
            Span<int> a = n <= 64 ? stackalloc int[n * 16] : new int[n * 16];
            for (int t = 0; t < n; t++)
                x.Slice(Width * t + 16 * axis, 16).CopyTo(a[(16 * t)..]);
            int rk = 0;
            for (int c = 0; c < 16 && rk < n; c++)
            {
                int piv = rk;
                while (piv < n && a[16 * piv + c] == 0) piv++;
                if (piv == n) continue;
                if (piv != rk)
                    for (int j = c; j < 16; j++) (a[16 * rk + j], a[16 * piv + j]) = (a[16 * piv + j], a[16 * rk + j]);
                int inv = Reciprocal(a[16 * rk + c], p);
                // We only need pivot positions. Earlier pivot rows cannot affect future pivots.
                if (inv != 1)
                    for (int j = c + 1; j < 16; j++) a[16 * rk + j] = a[16 * rk + j] * inv % p;
                for (int i = rk + 1; i < n; i++)
                {
                    int f = a[16 * i + c];
                    if (f == 0) continue;
                    for (int j = c + 1; j < 16; j++) a[16 * i + j] = Mod(a[16 * i + j] - f * a[16 * rk + j], p);
                }
                hasCol[c] = true;
                rk++;
            }
            return rk;
        }

        internal static int LegRank(ReadOnlySpan<int> x, int axis, int p)
        {
            Span<bool> cols = stackalloc bool[16];
            return LegColumnPivots(x, axis, p, cols);
        }

        internal static int[] LegSpans(int[] x, int p) =>
            [LegRank(x, 0, p), LegRank(x, 1, p), LegRank(x, 2, p)];

        internal static int[] PairedRanks(int[] x, int p)
        {
            int n = x.Length / Width;
            int[] ranks = new int[3];
            int[] m = new int[256 * n];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                Array.Clear(m);
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[Width * t + 16 * b + j];
                        if (bj == 0) continue;
                        for (int k = 0; k < 16; k++)
                            m[(16 * j + k) * n + t] = bj * x[Width * t + 16 * c + k] % p;
                    }
                int rk = 0;
                for (int col = 0; col < n && rk < 256; col++)
                {
                    int piv = rk;
                    while (piv < 256 && m[piv * n + col] == 0) piv++;
                    if (piv == 256) continue;
                    if (piv != rk)
                        for (int j = col; j < n; j++) (m[rk * n + j], m[piv * n + j]) = (m[piv * n + j], m[rk * n + j]);
                    int inv = Reciprocal(m[rk * n + col], p);
                    for (int j = col + 1; j < n; j++) m[rk * n + j] = m[rk * n + j] * inv % p;
                    for (int i = rk + 1; i < 256; i++)
                    {
                        int f = m[i * n + col];
                        if (f == 0) continue;
                        for (int j = col + 1; j < n; j++) m[i * n + j] = Mod(m[i * n + j] - f * m[rk * n + j], p);
                    }
                    rk++;
                }
                ranks[a] = rk;
            }
            return ranks;
        }

        [ThreadStatic]
        private static byte[]? tlsPairedBasis;

        internal static bool HasProductsOnAxis(ReadOnlySpan<int> x, int axis, int p)
        {
            for (int off = 16 * axis; off < x.Length; off += Width)
            {
                bool any = false;
                for (int c = 0; c < 16; c++)
                    if (Mod(x[off + c], p) != 0) { any = true; break; }
                if (!any) return false;
            }
            return true;
        }

        internal static bool FullPairedRanks(int[] x, int p) =>
            FullPairedRanksCore(x, p, skipMode: -1);

        internal static bool FullPairedRanksSkippingMode(int[] x, int skipMode, int p) =>
            FullPairedRanksCore(x, p, skipMode);

        private static bool FullPairedRanksCore(int[] x, int p, int skipMode)
        {
            int n = x.Length / Width;
            if (n > 64 || p > 15) return FullPairedRanksGeneral(x, p, skipMode);
            byte[] basis = tlsPairedBasis ??= new byte[64 * 256];
            Span<byte> row = stackalloc byte[256];
            Span<int> pivCol = stackalloc int[64];
            Span<int> maxCol = stackalloc int[64];
            Span<byte> inv = stackalloc byte[16];
            Span<byte> modP = stackalloc byte[256];
            for (int v = 1; v < p; v++) inv[v] = (byte)Reciprocal(v, p);
            int pSq = p * p;
            for (int u = 0; u < pSq; u++) modP[u] = (byte)(u % p);

            for (int a = 0; a < 3; a++)
            {
                if (a == skipMode) continue;
                int b = 16 * ((a + 1) % 3), c = 16 * ((a + 2) % 3);
                for (int t = 0; t < n; t++)
                {
                    row.Clear();
                    int baseT = Width * t;
                    bool any = false;
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[baseT + b + j];
                        if (bj == 0) continue;
                        int rowOff = j << 4;
                        for (int k = 0; k < 16; k++)
                        {
                            int ck = x[baseT + c + k];
                            if (ck == 0) continue;
                            int prod = modP[bj * ck];
                            if (prod != 0) { row[rowOff | k] = (byte)prod; any = true; }
                        }
                    }
                    if (!any) return false;
                    for (int q = 0; q < t; q++)
                    {
                        int pc = pivCol[q];
                        int f = row[pc];
                        if (f == 0) continue;
                        int mult = p - f;
                        int bOff = q << 8;
                        int hi = maxCol[q];
                        for (int col = pc; col <= hi; col++)
                            row[col] = modP[row[col] + mult * basis[bOff + col]];
                    }
                    int np = row.IndexOfAnyExcept((byte)0);
                    if (np < 0) return false;
                    pivCol[t] = np;
                    if (t + 1 < n)
                    {
                        int last = row.LastIndexOfAnyExcept((byte)0);
                        maxCol[t] = last;
                        int scale = inv[row[np]];
                        int dst = t << 8;
                        Array.Clear(basis, dst + np, last - np + 1);
                        basis[dst + np] = 1;
                        for (int col = np + 1; col <= last; col++)
                        {
                            int rv = row[col];
                            if (rv != 0) basis[dst + col] = modP[rv * scale];
                        }
                    }
                }
            }
            return true;
        }

        private static bool FullPairedRanksGeneral(int[] x, int p, int skipMode = -1)
        {
            int n = x.Length / Width;
            int[] m = new int[256 * n];
            for (int a = 0; a < 3; a++)
            {
                if (a == skipMode) continue;
                int b = (a + 1) % 3, c = (a + 2) % 3;
                Array.Clear(m);
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[Width * t + 16 * b + j];
                        if (bj == 0) continue;
                        for (int k = 0; k < 16; k++)
                            m[(16 * j + k) * n + t] = bj * x[Width * t + 16 * c + k] % p;
                    }
                for (int col = 0; col < n; col++)
                {
                    int piv = col;
                    while (piv < 256 && m[piv * n + col] == 0) piv++;
                    if (piv == 256) return false;
                    if (piv != col)
                        for (int j = col; j < n; j++) (m[col * n + j], m[piv * n + j]) = (m[piv * n + j], m[col * n + j]);
                    int inv = Reciprocal(m[col * n + col], p);
                    for (int j = col + 1; j < n; j++) m[col * n + j] = m[col * n + j] * inv % p;
                    for (int i = col + 1; i < 256; i++)
                    {
                        int f = m[i * n + col];
                        if (f == 0) continue;
                        for (int j = col + 1; j < n; j++) m[i * n + j] = Mod(m[i * n + j] - f * m[col * n + j], p);
                    }
                }
            }
            return true;
        }

        internal static bool FullStructure(int[] x, int p)
        {
            if (x.Length < 40 * Width || x.Length % Width != 0 || !HasProducts(x)) return false;
            if (LegRank(x, 0, p) != 16 || LegRank(x, 1, p) != 16 || LegRank(x, 2, p) != 16) return false;
            return FullPairedRanks(x, p);
        }
    }
}
