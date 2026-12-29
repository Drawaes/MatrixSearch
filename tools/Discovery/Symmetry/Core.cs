using System.Diagnostics;

// Necessary rank-two core test. All arithmetic is mod 3 on small integers.
// Quotient by change of plane basis and scalar C, retaining even nonsplit Gram types.
static class Core
{
    sealed record Term(int[] W, int[] C, int M, int Tau);
    static int S(int g, int k) => Model.Sign(g, k);
    static int[] Digits(int value, int n)
    {
        int[] x = new int[n];
        for (int i = 0; i < n; i++)
        { x[i] = value % 3; value /= 3; }
        return x;
    }
    // Gram of (W,C) and the g-translate of (V,D), up to an overall sign.
    static int Rank(int[] w, int[] c, int[] v, int[] d, int g, int shift)
    {
        int a = 0, b = 0, e = 0, f = 0;
        for (int i = 0; i < 4; i++)
        {
            int p = 0, q = 0, r = 0, s = 0;
            for (int j = 0; j < 4; j++)
            {
                int x = S(g, j) * d[4 * i + j], y = S(g, j) * c[4 * (i ^ shift) + j];
                p += x * w[j];
                q += x * w[j + 4];
                r += y * v[j];
                s += y * v[j + 4];
            }
            int u = S(g, i) * S(shift, i);
            a += u * p * r;
            b += u * p * s;
            e += u * q * r;
            f += u * q * s;
        }
        return (a * f - b * e) % 3 != 0 ? 2 : (a % 3 | b % 3 | e % 3 | f % 3) == 0 ? 0 : 1;
    }
    static int Compare(int[] w, int[] c, int p, int q, int g)
    {
        for (int j = 0; j < 8; j++)
            if (w[j] != 0 && S(g, (j % 4) ^ (j < 4 ? p : q)) < 0)
                return w[j] == 1 ? -1 : 1;
        int parity = 0;
        for (int j = 0; j < 16; j++)
            if (c[j] != 0)
            {
                int s = S(g, j / 4 ^ j % 4);
                if (parity == 0)
                    parity = s;
                if (parity != s)
                    return c[j] == c.First(x => x != 0) ? -1 : 1;
            }
        return 0;
    }
    static List<Term> Enumerate(int shift)
    {
        List<Term> result = [];
        int planes = 0, raw = 0;
        for (int p = 0; p < 4; p++)
            for (int q = p + 1; q < 4; q++)
            {
                int[] free = Enumerable.Range(0, 4).Where(i => i != p && i != q).ToArray();
                int[] pos = Enumerable.Range(0, 8).Where(i => i % 4 > (i < 4 ? p : q) && i % 4 != q).ToArray();
                for (int z = 0; z < (int)Math.Pow(3, pos.Length); z++)
                {
                    int[] w = new int[8];
                    w[p] = w[q + 4] = 1;
                    int[] x = Digits(z, pos.Length);
                    for (int i = 0; i < x.Length; i++)
                        w[pos[i]] = x[i];
                    planes++;
                    for (int code = 1; code < 6561; code++)
                    {
                        int[] y = Digits(code, 8);
                        if (y.First(i => i != 0) != 1)
                            continue;
                        bool full = false;
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < i; j++)
                                full |= (y[i] * y[j + 4] - y[j] * y[i + 4]) % 3 != 0;
                        if (!full)
                            continue;
                        raw++;
                        int[] c = new int[16];
                        for (int j = 0; j < 4; j++)
                            for (int i = 0; i < 4; i++)
                            {
                                int d = i == p ? -w[free[0]] * y[j] - w[free[1]] * y[j + 4] :
                                      i == q ? -w[free[0] + 4] * y[j] - w[free[1] + 4] * y[j + 4] : i == free[0] ? y[j] : y[j + 4];
                                c[4 * (i ^ shift) + j] = (30 + S(shift, i) * d) % 3;
                            }
                        bool rep = true;
                        int h = 0;
                        for (int g = 1; g < 4; g++)
                        {
                            int cmp = Compare(w, c, p, q, g);
                            if (cmp > 0 || (cmp == 0 && h != 0))
                            { rep = false; break; }
                            if (cmp == 0)
                                h = g;
                        }
                        if (!rep)
                            continue;
                        int tau = -1;
                        for (int g = 0; g < 4; g++)
                        {
                            if (h != 0 && (g ^ h) < g)
                                continue;
                            int rank = Rank(w, c, w, c, g, shift);
                            if (rank == 1 || rank == 2 && tau != -1)
                            { rep = false; break; }
                            if (rank == 2)
                                tau = g;
                        }
                        if (rep)
                            result.Add(new(w, c, h == 0 ? 4 : 2, tau));
                    }
                }
            }
        if (planes != 130 || raw != 405600)
            throw new Exception("plane count");
        return result;
    }
    static bool Compatible(Term a, Term b, int shift, bool paired = false)
    {
        int pairs = 0;
        for (int g = 0; g < 4; g++)
        {
            int rank = Rank(a.W, a.C, b.W, b.C, g, shift);
            if (rank == 1 || rank == 2 && !paired)
                return false;
            if (rank == 2)
                pairs++;
        }
        return pairs == (paired ? 1 : 0);
    }
    public static void Run()
    {
        foreach (int d in new[] { 0, 3 })
        {
            var timer = Stopwatch.StartNew();
            var states = Enumerate(d);
            var small = states.Where(t => t.M == 2 && (d == 0 ? t.Tau == 0 : t.Tau > 0)).ToArray();
            var large = states.Where(t => t.M == 4 && (d == 0 ? t.Tau == 0 : t.Tau > 0)).ToArray();
            var optional = states.Where(t => t.M == 4 && t.Tau == -1).ToArray();
            Console.WriteLine($"shift={d} planes=130 projectiveRankTwo=405600 short={small.Length} intra={large.Length} external={optional.Length}");
            long edges = 0, triples = 0, cores = 0;
            foreach (var a in small)
            {
                var adj = large.Where(b => Compatible(a, b, d)).ToArray();
                edges += adj.Length;
                for (int i = 0; i < adj.Length; i++)
                    for (int j = 0; j < i; j++)
                    {
                        if (!Compatible(adj[i], adj[j], d))
                            continue;
                        for (int k = 0; k < j; k++)
                            if (Compatible(adj[i], adj[k], d) && Compatible(adj[j], adj[k], d))
                                triples++;
                    }
                if (adj.Length == 0)
                    continue;
                var candidates = optional.Where(c => Compatible(a, c, d)).ToArray();
                foreach (var b in adj)
                {
                    var c = candidates.Where(t => Compatible(t, b, d)).ToArray();
                    for (int i = 0; i < c.Length; i++)
                        for (int j = 0; j < i; j++)
                            if (Compatible(c[i], c[j], d, true))
                                cores++;
                }
            }
            Console.WriteLine($"shortIntraEdges={edges} threeIntraCores={triples} externalPairCores={cores} ms={timer.Elapsed.TotalMilliseconds:F2}");
        }
    }
}

