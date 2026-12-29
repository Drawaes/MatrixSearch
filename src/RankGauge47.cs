internal static class RankGauge47
{
    // A row operation on one leg and the inverse column operation on the previous leg preserve tr(ABC).
    internal static void Shift(int[] x, int p, int a, int i, int j, int k)
    {
        int c = (a + 2) % 3;
        for (int off = 0; off < x.Length; off += 48)
            for (int l = 0; l < 4; l++)
            {
                int d = off + a * 16 + 4 * i + l;
                x[d] = (x[d] + k * x[d + 4 * (j - i)]) % p;
                d = off + c * 16 + 4 * l + j;
                x[d] = (x[d] + (p - k) * x[d + i - j]) % p;
            }
    }
    internal static int[] Error(int[] f, int p)
    {
        int[] e = new int[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    e[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
        for (int off = 0; off < f.Length; off += 48)
            for (int i = 0; i < 16; i++)
                if (f[off + i] != 0)
                    for (int j = 0; j < 16; j++)
                        if (f[off + 16 + j] != 0)
                        {
                            int w = f[off + i] * f[off + 16 + j];
                            for (int k = 0; k < 16; k++)
                                e[256 * i + 16 * j + k] -= w * f[off + 32 + k];
                        }
        return Array.ConvertAll(e, v => (v % p + p) % p);
    }
    private static int[] Apply(int[] e, int p, int a, int i, int j, int k)
    {
        int sa = 1 << (10 - 4 * a), sc = 1 << (8 - 4 * ((a + 2) % 3));
        var y = e.ToArray();
        for (int m = 0; m < 4096; m++)
            if ((m / sa & 3) == i)
                y[m] = (y[m] + k * y[m + (j - i) * sa]) % p;
        for (int m = 0; m < 4096; m++)
            if ((m / sc & 3) == j)
                y[m] = (y[m] + (p - k) * y[m + (i - j) * sc]) % p;
        return y;
    }
    private static int Delta(int[] e, int p, int a, int i, int j, int k, int[] nz)
    {
        int sa = 1 << (10 - 4 * a), sc = 1 << (8 - 4 * ((a + 2) % 3));
        int delta = 0;
        foreach (int m in nz)
        {
            // One source per changed destination. Skip collisions in the simultaneous corner.
            int r = m / sa & 3, c = m / sc & 3;
            if (r == j && c != j)
            {
                int to = m + (i - j) * sa;
                delta += (e[to] == 0 ? 1 : 0) - ((e[to] + k * e[m]) % p == 0 ? 1 : 0);
            }
            if (c == i && r != i)
            {
                int to = m + (j - i) * sc;
                delta += (e[to] == 0 ? 1 : 0) - ((e[to] + (p - k) * e[m]) % p == 0 ? 1 : 0);
            }
        }
        for (int k1 = 0; k1 < 4; k1++)
            for (int k2 = 0; k2 < 4; k2++)
                for (int k3 = 0; k3 < 16; k3++)
                {
                    int to = (4 * i + k1) * (sa / 4) + (4 * k2 + j) * sc + (k3 << (8 - 4 * ((a + 1) % 3)));
                    int x = e[to] + k * e[to + (j - i) * sa] + (p - k) * e[to + (i - j) * sc] + k * (p - k) * e[to + (j - i) * (sa - sc)];
                    delta += (e[to] == 0 ? 1 : 0) - (x % p == 0 ? 1 : 0);
                }
        return delta;
    }
    internal static int[] Reduce(int[] f, int p, Random rng, int budget, bool sparse, out int count, int[]? track = null)
    {
        var q = f.ToArray();
        var e = Error(q, p);
        int previous = e.Count(v => v != 0);
        count = 0;
        for (int turn = 0; turn < budget; turn++)
        {
            int[] nz = Enumerable.Range(0, e.Length).Where(i => e[i] != 0).ToArray();
            int best = 0, nb = 0;
            var act = (a: 0, i: 0, j: 0, k: 0);
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        if (i != j)
                            for (int k = 1; k < p; k++)
                            {
                                int gain = -Delta(e, p, a, i, j, k, nz) * 4096;
                                if (sparse && gain + 376 >= best)
                                {
                                    for (int t = 0; t < q.Length; t += 48)
                                        for (int m = 0; m < 4; m++)
                                        {
                                            int d = t + 16 * a + 4 * i + m;
                                            gain += (q[d] != 0 ? 1 : 0) - ((q[d] + k * q[d + (j - i) * 4]) % p == 0 ? 0 : 1);
                                            int b = t + 16 * ((a + 2) % 3) + 4 * m + j;
                                            gain += (q[b] != 0 ? 1 : 0) - ((q[b] + (p - k) * q[b + i - j]) % p == 0 ? 0 : 1);
                                        }
                                }
                                if (gain > best)
                                {
                                    nb = 0;
                                    best = gain;
                                }
                                if (gain == best && gain > 0 && rng.Next(++nb) == 0)
                                    act = (a, i, j, k);
                            }
            if (best == 0)
                break;
            Shift(q, p, act.a, act.i, act.j, act.k);
            if (track != null)
                Shift(track, p, act.a, act.i, act.j, act.k);
            previous += Delta(e, p, act.a, act.i, act.j, act.k, nz);
            e = Apply(e, p, act.a, act.i, act.j, act.k);
            count++;
        }
        if (previous != e.Count(v => v != 0) || !Error(q, p).SequenceEqual(e))
            throw new Exception("gauge mismatch");
        return q;
    }
}
