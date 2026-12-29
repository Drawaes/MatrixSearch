internal static partial class RankLineCover
{
    // If the slice dimension d equals the product budget, an exact
    // solution gives a basis of d simple slices. Their coordinate squares
    // (Veronese vectors) are independent and annihilated by every minor.
    // Stop when the minor span has codimension strictly smaller than d.
    internal static bool Quadratic(Case q)
    {
        if (q.Limit != 1)
            return false;
        var data = q.Packed;
        int p = q.P, d = data[0], b = data[1], c = data[2], size = b * c;
        int stop = d * (d - 1) / 2 + 1;
        if (b * (b - 1) * c * (c - 1) / 4 < stop)
            return false;
        int width = d * (d + 1) / 2;
        Span<int> vectors = stackalloc int[size * d];
        Span<int> active = stackalloc int[size];
        for (int h = 0; h < size; h++)
        {
            int mask = 0;
            for (int i = 0; i < d; i++)
            {
                int v = data[4 + i * size + h];
                vectors[h * d + i] = v;
                if (v != 0)
                    mask |= 1 << i;
            }
            active[h] = mask;
        }
        Span<int> pivots = stackalloc int[width];
        pivots.Clear();
        Span<int> basis = stackalloc int[width * width];
        Span<int> row = stackalloc int[width];
        int rank = 0;
        for (int i = 1; i < b; i++)
            for (int k = 0; k < i; k++)
                for (int j = 1; j < c; j++)
                    for (int l = 0; l < j; l++)
                    {
                        int a = i * c + j, r = k * c + l, s = i * c + l, t = k * c + j;
                        if ((active[a] == 0 || active[r] == 0) && (active[s] == 0 || active[t] == 0))
                            continue;
                        row.Clear();
                        Accumulate(vectors, active[a], active[r], a * d, r * d, 1, row);
                        Accumulate(vectors, active[s], active[t], s * d, t * d, p - 1, row);
                        for (int u = 0; u < width; u++)
                        {
                            int z = row[u] % p;
                            if (z == 0)
                                continue;
                            int off = u * width;
                            if (pivots[u] != 0)
                            {
                                int count = pivots[u] - 1;
                                for (int h = 0; h < count; h++)
                                {
                                    int v = basis[off + h];
                                    row[v >> 3] += (p - z) * (v & 7);
                                }
                                continue;
                            }
                            if (++rank == stop)
                                return true;
                            int inv = 1;
                            while (z * inv % p != 1)
                                inv++;
                            int len = 0;
                            for (int h = u + 1; h < width; h++)
                            {
                                int v = row[h] * inv % p;
                                if (v != 0)
                                    basis[off + len++] = (h << 3) | v;
                            }
                            pivots[u] = len + 1;
                            break;
                        }
                    }
        return false;
    }
    internal static void TestQuadratic(int p)
    {
        var rng = new Random(579 + p);
        int n = p == 7 ? 7 : 8;
        for (int trial = 0; trial < 8; trial++)
        {
            int[] e = new int[4096];
            for (int t = 0; t < n; t++)
            {
                var x = Enumerable.Range(0, 48).Select(_ => rng.Next(p)).ToArray();
                for (int j = 0; j < 4096; j++)
                    e[j] = (e[j] + x[j / 256] * x[16 + j / 16 % 16] * x[32 + j % 16]) % p;
            }
            if (Prepare(e, p, n) is not { } q || q.Limit != 1 || Quadratic(q))
                throw new Exception("Simple slice basis excluded");
        }
        var dense = new int[4096];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < n; k++)
                    dense[i * 256 + j * 16 + k] = rng.Next(p);
        if (Prepare(dense, p, n) is not { } bad || !Quadratic(bad))
            throw new Exception("Quadratic obstruction missed");
        // Repeat the same input, vary its residual, then mutate a factor.
        // Independent nonzero residual columns must survive preparation.
        var f = new int[6 * 48];
        for (int i = 0; i < 6; i++)
            for (int a = 0; a < 3; a++)
                f[48 * i + 16 * a + i] = 1;
        var r = new int[4096];
        r[273 * 6] = r[273 * 7] = 1;
        var prepared = PrepareCut(f, r, p);
        if (!prepared.Independent || prepared.Initial.Any(u => u.Length != 2))
            throw new Exception("Lost residual dimension");
        for (int pass = 0; pass < 2; pass++)
        {
            var scan = Scan(f, r, p, 1, 6);
            if (!scan.Independent || !scan.Done || scan.Nodes != 0)
                throw new Exception("Residual cache");
        }
        r[273 * 7] = 0;
        if (Scan(f, r, p, 1, 6).Nodes != 6)
            throw new Exception("Residual mutation");
        f.AsSpan(0, 48).CopyTo(f.AsSpan(48, 48));
        if (Scan(f, r, p, 1, 6).Independent)
            throw new Exception("Input mutation");
    }

    private static void Accumulate(ReadOnlySpan<int> data, int x, int y, int a, int b, int scale, Span<int> row)
    {
        for (; x != 0; x &= x - 1)
        {
            int i = System.Numerics.BitOperations.TrailingZeroCount((uint)x);
            int u = data[a + i] * scale;
            for (int m = y; m != 0; m &= m - 1)
            {
                int j = System.Numerics.BitOperations.TrailingZeroCount((uint)m);
                int k = Math.Max(i, j);
                row[k * (k + 1) / 2 + Math.Min(i, j)] += u * data[b + j];
            }
        }
    }
}
