internal static unsafe partial class RankGpu
{
    [ThreadStatic]
    private static int[]? tlsJointSum;
    [ThreadStatic]
    private static int[]? tlsJointTouched;

    internal sealed record JointPrepared(int[] X, int P, int[] Starts, int[] Axes, int[][]? Images,
        int[]?[][]? Blocks, int Cols, int Trials, uint Seed, int[] Offsets, int[] Terms, byte[] Rhs,
        Func<int[], bool>? Accept, int MaxDistinct = 24, int ScoreCeiling = int.MaxValue);

    internal static JointPrepared PrepareJoint(int[] x, int p, int[] starts, int[] axes, int[][]? images,
        int seed, int trials, int[]?[][]? blocks = null, Func<int[], bool>? accept = null, int maxDistinct = 24,
        int[]? knownSparseSupport = null, int scoreCeiling = int.MaxValue)
    {
        int n = 16 * starts.Length;
        int[] offsets = new int[n + 1];
        byte[] rhs;
        if (knownSparseSupport != null)
        {
            rhs = new byte[4096];
            foreach (int h in knownSparseSupport) rhs[h >> 8] = (byte)(h & 255);
        }
        else
        {
            rhs = Array.ConvertAll(FieldResidual(x, p), v => (byte)v);
        }
        if (images == null && blocks == null)
        {
            Span<int> invTable = stackalloc int[Math.Max(16, p)];
            for (int v = 1; v < p; v++) invTable[v] = Reciprocal(v, p);
            int m = starts.Length;
            Span<int> pairCounts = stackalloc int[m];
            int totalPairs = 0;
            for (int k = 0; k < m; k++)
            {
                int start = starts[k], mode = axes[k];
                int b = start + 16 * ((mode + 1) % 3), c = start + 16 * ((mode + 2) % 3);
                int nzB = 0, nzC = 0;
                for (int u = 0; u < 16; u++)
                {
                    if (Mod(x[b + u], p) != 0) nzB++;
                    if (Mod(x[c + u], p) != 0) nzC++;
                }
                pairCounts[k] = nzB * nzC;
                totalPairs += nzB * nzC;
            }
            int[] terms = new int[totalPairs * 16];
            Span<int> pairH = stackalloc int[256];
            Span<int> pairVal = stackalloc int[256];
            int cur = 0;
            for (int k = 0; k < m; k++)
            {
                int start = starts[k], mode = axes[k];
                int b = start + 16 * ((mode + 1) % 3), c = start + 16 * ((mode + 2) % 3);
                int pc = 0;
                if (mode == 1)
                {
                    // For mode 1, Index47(1, i, 16*v + w) = (w << 8) | (i << 4) | v is strictly increasing in (w, v).
                    for (int w = 0; w < 16; w++)
                    {
                        int cw = Mod(x[c + w], p);
                        if (cw == 0) continue;
                        for (int v = 0; v < 16; v++)
                        {
                            int bv = Mod(x[b + v], p);
                            if (bv == 0) continue;
                            int prod = bv * cw % p;
                            pairH[pc] = (w << 8) | v;
                            pairVal[pc] = (prod << 4) | invTable[prod];
                            pc++;
                        }
                    }
                    for (int i = 0; i < 16; i++)
                    {
                        int iMid = i << 4;
                        for (int q = 0; q < pc; q++)
                            terms[cur++] = ((pairH[q] | iMid) << 8) | pairVal[q];
                        offsets[16 * k + i + 1] = cur;
                    }
                }
                else
                {
                    // For modes 0 and 2, Index47(mode, i, h) is strictly increasing in h = 16*v + w.
                    for (int v = 0; v < 16; v++)
                    {
                        int bv = Mod(x[b + v], p);
                        if (bv == 0) continue;
                        for (int w = 0; w < 16; w++)
                        {
                            int cw = Mod(x[c + w], p);
                            if (cw == 0) continue;
                            int prod = bv * cw % p;
                            pairH[pc] = (v << 4) | w;
                            pairVal[pc] = (prod << 4) | invTable[prod];
                            pc++;
                        }
                    }
                    for (int i = 0; i < 16; i++)
                    {
                        if (mode == 0)
                        {
                            int iHigh = i << 8;
                            for (int q = 0; q < pc; q++)
                                terms[cur++] = ((iHigh | pairH[q]) << 8) | pairVal[q];
                        }
                        else
                        {
                            for (int q = 0; q < pc; q++)
                                terms[cur++] = (((pairH[q] << 4) | i) << 8) | pairVal[q];
                        }
                        offsets[16 * k + i + 1] = cur;
                    }
                }
            }
            return new(x, p, starts, axes, null, null, n, trials, (uint)seed, offsets, terms, rhs, accept, maxDistinct, scoreCeiling);
        }

        int[] sum = tlsJointSum ??= new int[4096];
        int[] touched = tlsJointTouched ??= new int[4096];
        Span<int> invLookup = stackalloc int[Math.Max(16, p)];
        for (int v = 1; v < p; v++) invLookup[v] = Reciprocal(v, p);
        var nz = new List<int>(n * 16);
        for (int j = 0; j < n; j++)
        {
            int start = starts[j / 16], axis = axes[j / 16], col = axis * 16 + j % 16, count = 0;
            int[]? image = (blocks?[j / 16] ?? images)?[col];
            int span = image?.Length ?? Width;
            for (int u = 0; u < span; u++)
            {
                int scale = image?[u] ?? (u == col ? 1 : 0);
                if (scale == 0) continue;
                // S3 sends this leg to a different mode in each image.
                int mode = u % Width / 16;
                int t = start + u / Width * Width;
                int b = t + 16 * ((mode + 1) % 3), c = t + 16 * ((mode + 2) % 3);
                for (int v = 0; v < 16; v++) if (x[b + v] != 0)
                    for (int w = 0; w < 16; w++) if (x[c + w] != 0)
                    {
                        int id = Index47(mode, u % 16, 16 * v + w);
                        if (sum[id] == 0) touched[count++] = id;
                        sum[id] += scale * x[b + v] * x[c + w];
                    }
            }
            Array.Sort(touched, 0, count);
            for (int h = 0; h < count; h++)
            {
                int id = touched[h], v = sum[id] % p;
                if (v != 0) nz.Add((id << 8) | (v << 4) | invLookup[v]);
                sum[id] = 0;
            }
            offsets[j + 1] = nz.Count;
        }
        return new(x, p, starts, axes, images, blocks, n, trials, (uint)seed, offsets, [.. nz], rhs, accept, maxDistinct, scoreCeiling);
    }
}
