internal static class RankSparseBatch
{
    internal sealed record Shift(int Axis, int[] Vector, int[] Word, int[] Nonzero, int[] Support);
    internal sealed record Pair(Shift A, Shift B, int[] Cross, int Cost);

    internal static List<Shift> Words(byte[] f, int p, int passes, Random rng)
    {
        var shifts = new List<Shift>();
        int[] inv = new int[p];
        for (int i = 1; i < p; i++)
            for (int j = 1; j < p; j++)
                if (i * j % p == 1)
                    inv[i] = j;
        var keys = new HashSet<string>();
        for (int a = 0; a < 3; a++)
        {
            var rows = new int[47][];
            for (int t = 0; t < 47; t++)
            {
                var v = rows[t] = new int[303];
                int b = t * 48 + 16 * ((a + 1) % 3), c = t * 48 + 16 * ((a + 2) % 3);
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        v[i * 16 + j] = f[b + i] * f[c + j] % p;
                v[256 + t] = 1;
            }
            int[] cols = Enumerable.Range(0, 256).Where(i => rows.Any(v => v[i] != 0)).ToArray();
            for (int pass = 0; pass < passes; pass++)
            {
                var set = rows.Select(v => v.ToArray()).ToArray();
                rng.Shuffle(cols);
                int done = 0;
                foreach (int i in cols)
                {
                    int j = done;
                    while (j < 47 && set[j][i] == 0)
                        j++;
                    if (j == 47)
                        continue;
                    (set[done], set[j]) = (set[j], set[done]);
                    var u = set[done];
                    int k = inv[u[i]];
                    if (k != 1)
                        for (int l = 0; l < 303; l++)
                            u[l] = k * u[l] % p;
                    for (int h = 0; h < 47; h++)
                        if (h != done && set[h][i] != 0)
                        {
                            var v = set[h];
                            int d = p - v[i];
                            for (int l = 0; l < 303; l++)
                                if (u[l] != 0)
                                    v[l] = (v[l] + d * u[l]) % p;
                        }
                    if (++done == 47)
                        break;
                }
                if (done != 47)
                    continue;
                foreach (var r in set)
                {
                    var nz = Enumerable.Range(0, 256).Where(j => r[j] != 0).ToArray();
                    if (nz.Length > 6)
                        continue;
                    var support = Enumerable.Range(0, 47).Where(j => r[256 + j] != 0).ToArray();
                    if (support.Length < 2)
                        continue;
                    int d = inv[r[nz[0]]];
                    string key = a + string.Concat(support.Select(j => (char)(j * p + d * r[256 + j] % p)));
                    if (keys.Add(key))
                        shifts.Add(new(a, r[256..], r[..256], nz, support));
                }
            }
        }
        return shifts;
    }

    internal static Pair[] Build(byte[] f, int p, int passes, Random rng)
    {
        var words = Words(f, p, passes, rng);
        var pairs = new List<Pair>();
        foreach (var a in words)
            foreach (var b in words)
            {
                if ((a.Axis + 1) % 3 != b.Axis || a.Support.Length + b.Support.Length < 14)
                    continue;
                int common = 0;
                foreach (int i in a.Support)
                    if (b.Vector[i] != 0)
                        common++;
                if (common < 2 || a.Support.Length + b.Support.Length - common < 12)
                    continue;
                int[] cross = new int[16];
                foreach (int i in a.Support)
                    if (b.Vector[i] != 0)
                    {
                        int z = a.Vector[i] * b.Vector[i] % p, start = i * 48 + 16 * ((a.Axis + 2) % 3);
                        for (int j = 0; j < 16; j++)
                            cross[j] += z * f[start + j];
                    }
                int cost = a.Nonzero.Length + b.Nonzero.Length;
                for (int i = 0; i < 16; i++)
                    if ((cross[i] %= p) != 0)
                        cost++;
                if (cost <= 16)
                    pairs.Add(new(a, b, cross, cost));
            }
        return pairs.OrderBy(t => t.Cost).Take(128).ToArray();
    }

    internal static int Apply(Span<byte> x, Pair pair, int p, int i, int j, int u, int v, int[] residual)
    {
        var a = pair.A;
        var b = pair.B;
        int sa = 1 << (8 - 4 * a.Axis), sb = 1 << (8 - 4 * b.Axis), sc = 1 << (8 - 4 * ((b.Axis + 1) % 3));
        Span<int> touched = stackalloc int[28];
        Span<int> change = stackalloc int[28];
        int count = 0;
        foreach (int nz in a.Nonzero)
        {
            touched[count] = i * sa + (nz / 16) * sb + (nz % 16) * sc;
            change[count++] = u * a.Word[nz];
        }
        foreach (int nz in b.Nonzero)
        {
            touched[count] = j * sb + (nz / 16) * sc + (nz % 16) * sa;
            change[count++] = v * b.Word[nz];
        }
        for (int k = 0; k < 16; k++)
            if (pair.Cross[k] != 0)
            {
                touched[count] = i * sa + j * sb + k * sc;
                change[count++] = u * v * pair.Cross[k];
            }
        int delta = 0;
        for (int k = 0; k < count; k++)
        {
            int q = touched[k];
            if (q < 0)
                continue;
            int d = change[k];
            for (int l = k + 1; l < count; l++)
                if (touched[l] == q)
                {
                    d += change[l];
                    touched[l] = -1;
                }
            d %= p;
            if (d != 0)
                delta += residual[q] == 0 ? 1 : residual[q] == d ? -1 : 0;
        }
        if (!x.IsEmpty)
        {
            foreach (int t in a.Support)
            {
                int h = 48 * t + 16 * a.Axis + i;
                x[h] = (byte)((x[h] + u * a.Vector[t]) % p);
            }
            foreach (int t in b.Support)
            {
                int h = 48 * t + 16 * b.Axis + j;
                x[h] = (byte)((x[h] + v * b.Vector[t]) % p);
            }
        }
        return delta;
    }

    internal static int Draw(Span<byte> x, Pair[] menu, int p, int[] error, int[] wrong, Random rng)
    {
        int best = int.MaxValue, idx = 0, i = 0, j = 0, u = 1, v = 1;
        for (int iter = 0; iter < 32; iter++)
        {
            int pos = rng.Next(menu.Length);
            var pair = menu[pos];
            int q = wrong[rng.Next(wrong.Length)];
            int r = (iter % 3 == 0) ? rng.Next(16) : q >> (8 - 4 * pair.A.Axis) & 15;
            int s = (iter % 3 == 1) ? rng.Next(16) : q >> (8 - 4 * pair.B.Axis) & 15;
            int a = rng.Next(1, p), b = rng.Next(1, p);
            int cost = Apply(default, pair, p, r, s, a, b, error);
            if (cost < best)
            {
                best = cost;
                idx = pos;
                i = r;
                j = s;
                u = a;
                v = b;
            }
        }
        return Apply(x, menu[idx], p, i, j, u, v, error);
    }

    // Compare full weighted products, independent of order or reciprocal scalings.
    internal static bool Far(byte[] source, ReadOnlySpan<byte> state, int p)
    {
        static string Key(ReadOnlySpan<byte> x, int p)
        {
            Span<char> z = stackalloc char[49];
            int scale = 1;
            for (int i = 0; i < 48; i += 16)
            {
                int h = i;
                while (h < i + 16 && x[h] == 0)
                    h++;
                if (h == i + 16)
                    return "";
                int inv = 1;
                while (x[h] * inv % p != 1)
                    inv++;
                scale = scale * x[h] % p;
                for (int j = i; j < i + 16; j++)
                    z[j] = (char)(inv * x[j] % p);
            }
            z[48] = (char)scale;
            return new string(z);
        }
        var old = new HashSet<string>();
        var next = new HashSet<string>();
        for (int i = 0; i < 2256; i += 48)
        {
            old.Add(Key(source.AsSpan(i, 48), p));
            if (!next.Add(Key(state.Slice(i, 48), p)))
                return false;
        }
        return !next.Contains("") && next.Count(v => !old.Contains(v)) >= 12;
    }
}
