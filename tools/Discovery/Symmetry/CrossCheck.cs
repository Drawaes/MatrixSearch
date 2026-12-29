using System.Diagnostics;
using System.Numerics;

// Independent F3 enumeration using projective lines and explicit 64-coordinate
// signed bitsets. No echelon charts or factored Gram contractions.
static class CrossCheck
{
    readonly record struct Bits(ulong P, ulong N)
    {
        public int Dot(Bits b) => BitOperations.PopCount((P & b.P) | (N & b.N)) - BitOperations.PopCount((P & b.N) | (N & b.P));
    }
    sealed record Orbit(Bits[] V, Bits[] J, int M, int Tau);
    static int[] Decode(int code) => Enumerable.Range(0, 4).Select(j => code / (int)Math.Pow(3, j) % 3).Select(x => x == 2 ? -1 : x).ToArray();
    static int Sign(int g, int i) => ((g & 1) * (i & 1) + (g >> 1) * (i >> 1)) % 2 == 0 ? 1 : -1;
    static int Key(int[] x)
    {
        int a = 0, b = 0;
        for (int i = x.Length - 1; i >= 0; i--)
        {
            a = a * 3 + (3 + x[i] % 3) % 3;
            b = b * 3 + (3 - x[i] % 3) % 3;
        }
        return Math.Min(a, b);
    }
    static int Rank(Bits[] a, Bits[] b, int j)
    {
        int x = a[0].Dot(b[j]), y = a[0].Dot(b[j + 1]), z = a[1].Dot(b[j]), w = a[1].Dot(b[j + 1]);
        if ((x * w - y * z) % 3 != 0)
            return 2;
        return x % 3 == 0 && y % 3 == 0 && z % 3 == 0 && w % 3 == 0 ? 0 : 1;
    }
    static List<Orbit> Generate(int shift)
    {
        var vec = Enumerable.Range(1, 80).Select(Decode).ToArray();
        var lines = vec.DistinctBy(Key).ToArray();
        int planes = 0, raw = 0;
        List<Orbit> result = [];
        int[] c = new int[16], cg = new int[16];
        Bits[] v = new Bits[8], dual = new Bits[8];
        for (int i = 0; i < 40; i++)
            for (int j = i + 1; j < 40; j++)
            {
                var w = new[] { lines[i], lines[j] };
                var plane = lines.Where(x => Enumerable.Range(-1, 3).Any(a => Enumerable.Range(-1, 3).Any(b =>
                    Enumerable.Range(0, 4).All(l => (a * w[0][l] + b * w[1][l] - x[l]) % 3 == 0)))).ToArray();
                if (plane[0] != w[0] || plane[1] != w[1])
                    continue;
                planes++;
                var perp = lines.Where(y => w.All(x => Enumerable.Range(0, 4).Sum(l => x[l] * y[l ^ shift] * Sign(shift, l)) % 3 == 0)).ToArray();
                long[] id = new long[4];
                for (int g = 0; g < 4; g++)
                    foreach (int key in plane.Select(x => Key(x.Select((a, l) => a * Sign(g, l)).ToArray())).Order())
                        id[g] = 100 * id[g] + key;
                foreach (var y in lines)
                    foreach (var z in vec)
                    {
                        if (Key(z) == Key(y))
                            continue;
                        raw++;
                        for (int l = 0; l < 16; l++)
                            c[l] = (perp[0][l / 4] * y[l % 4] + perp[1][l / 4] * z[l % 4] + 4) % 3 - 1;
                        int ck = Key(c), mask = 1;
                        bool keep = true;
                        for (int g = 1; g < 4; g++)
                        {
                            for (int l = 0; l < 16; l++)
                                cg[l] = Sign(g, l / 4) * Sign(g, l % 4) * c[l];
                            int q = Key(cg);
                            if (id[g] < id[0] || id[g] == id[0] && q < ck)
                            { keep = false; break; }
                            if (id[g] == id[0] && q == ck)
                                mask |= 1 << g;
                        }
                        if (!keep || mask == 15)
                            continue;
                        int tau = -1;
                        for (int g = 0; g < 4; g++)
                        {
                            for (int m = 0; m < 2; m++)
                            {
                                ulong p = 0, n = 0, r = 0, s = 0;
                                for (int l = 0; l < 64; l++)
                                {
                                    int a = l / 16, b = l / 4 % 4, k = l % 4;
                                    int x = w[m][b] * c[4 * k + a] * Sign(g, a) * Sign(g, b) * Sign(g, k);
                                    if (x > 0)
                                        p |= 1UL << l;
                                    if (x < 0)
                                        n |= 1UL << l;
                                    int t = b * 16 + a * 4 + (k ^ shift);
                                    if (x * Sign(shift, k) > 0)
                                        r |= 1UL << t;
                                    if (x * Sign(shift, k) < 0)
                                        s |= 1UL << t;
                                }
                                v[2 * g + m] = new(p, n);
                                dual[2 * g + m] = new(r, s);
                            }
                            int rank = Rank(v, dual, 2 * g);
                            if (rank == 1 || rank == 2 && tau >= 0 && (mask & (1 << (g ^ tau))) == 0)
                            { keep = false; break; }
                            if (rank == 2 && tau < 0)
                                tau = g;
                        }
                        if (keep)
                            result.Add(new(v[..2], dual.ToArray(), mask == 1 ? 4 : 2, tau));
                    }
            }
        if (planes != 130 || raw != 405600)
            throw new Exception("independent enumeration");
        return result;
    }
    static bool Edge(Orbit x, Orbit y, bool pair = false)
    {
        int sum = 0;
        for (int i = 0; i < 8; i += 2)
        {
            int r = Rank(x.V, y.J, i);
            if (r == 1)
                return false;
            sum += r;
        }
        return sum == (pair ? 2 : 0);
    }
    public static void Run()
    {
        foreach (int d in new[] { 0, 3 })
        {
            var timer = Stopwatch.StartNew();
            var all = Generate(d);
            var a = all.Where(x => x.M == 2 && (d == 0 ? x.Tau == 0 : x.Tau > 0)).ToArray();
            var b = all.Where(x => x.M == 4 && (d == 0 ? x.Tau == 0 : x.Tau > 0)).ToArray();
            var c = all.Where(x => x.M == 4 && x.Tau < 0).ToArray();
            long edges = 0, core = 0, alt = 0;
            foreach (var y in b)
            {
                var aa = a.Where(x => Edge(y, x)).ToArray();
                edges += aa.Length;
                foreach (var x in aa)
                {
                    var cc = c.Where(z => Edge(z, y) && Edge(z, x)).ToArray();
                    foreach (var z in cc)
                        core += cc.Count(t => Edge(t, z, true));
                    var bb = b.Where(z => Edge(z, y) && Edge(z, x)).ToArray();
                    foreach (var z in bb)
                        alt += bb.Count(t => Edge(t, z));
                }
            }
            Console.WriteLine($"shift={d} short={a.Length} intra={b.Length} external={c.Length} edges={edges} threeIntra={alt / 6} externalPair={core / 2} ms={timer.Elapsed.TotalMilliseconds:F2}");
        }
    }
}
