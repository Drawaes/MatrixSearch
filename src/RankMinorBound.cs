internal static class RankMinorBound
{
    // For pairs b_i c_i^T the 2-minors of a linear combination are
    // linear in v_i v_j. Certify that only the original lines are simple
    // by proving full column rank of (b_i ^ b_j) tensor (c_i ^ c_j).
    internal static bool Rigid(int[] f, int p, int axis)
    {
        if (f.Length % 48 != 0 || f.Length < 96 || f.Length > 52 * 48 || p is not (3 or 5 or 7) || axis is < 0 or > 2 ||
            f.Any(x => (uint)x >= p))
            throw new ArgumentException();
        int n = f.Length / 48, d = n * (n - 1) / 2;
        if (Enumerable.Range(0, n).Any(t => f.AsSpan(t * 48 + 16 * axis, 16).IndexOfAnyExcept(0) < 0))
            return false;
        var basis = new int[d][];
        var r = new int[d];
        var buf = new List<int>();
        int[][] Wedges(int a)
        {
            var rows = new int[120][];
            for (int i = 1; i < 16; i++)
                for (int j = 0; j < i; j++)
                {
                    var list = new List<int>();
                    for (int t = 1; t < n; t++)
                        for (int u = 0; u < t; u++)
                        {
                            int s = t * 48 + 16 * a, k = u * 48 + 16 * a;
                            int w = (p * p + f[s + i] * f[k + j] - f[s + j] * f[k + i]) % p;
                            if (w != 0)
                                list.Add((t * (t - 1) / 2 + u) * 8 + w);
                        }
                    rows[i * (i - 1) / 2 + j] = list.ToArray();
                }
            return rows;
        }
        var left = Wedges((axis + 1) % 3);
        var right = Wedges((axis + 2) % 3);
        var order = new List<(int Cost, int I, int J)>();
        for (int i = 0; i < 120; i++)
            for (int j = 0; j < 120; j++)
            {
                int cost = left[i].Length * right[j].Length;
                if (cost > 0)
                    order.Add((cost, i, j));
            }
        order.Sort();
        int rank = 0;
        foreach (var (_, i, j) in order)
        {
            var a = left[i];
            var b = right[j];
            int x = 0, y = 0, first = d, last = -1;
            while (x < a.Length && y < b.Length)
            {
                int h = a[x] >> 3, k = b[y] >> 3;
                if (h < k)
                {
                    x++;
                    continue;
                }
                if (k < h)
                {
                    y++;
                    continue;
                }
                r[h] = (a[x++] & 7) * (b[y++] & 7) % p;
                if (first == d)
                    first = h;
                last = h;
            }
            for (int h = first; h <= last; h++)
            {
                int m = r[h] % p;
                if (m == 0)
                    continue;
                if (basis[h] is { } v)
                {
                    for (int w = 0; w < v.Length; w++)
                    {
                        int z = v[w];
                        r[z >> 3] += (p - m) * (z & 7);
                    }
                    if (v.Length != 0)
                        last = Math.Max(last, v[^1] >> 3);
                    continue;
                }
                int inv = 1;
                while (inv * m % p != 1)
                    inv++;
                buf.Clear();
                for (int k = h + 1; k <= last; k++)
                {
                    int z = r[k] * inv % p;
                    if (z != 0)
                        buf.Add(k * 8 + z);
                }
                basis[h] = buf.ToArray();
                if (++rank == d)
                    return true;
                break;
            }
            if (last >= 0)
                Array.Clear(r, first, last - first + 1);
        }
        return false;
    }
    internal static int Certificate(int[] f, int p)
    {
        int mask = 0;
        for (int a = 0; a < 3; a++)
            if (Rigid(f, p, a))
                mask |= 1 << a;
        return mask;
    }
}
