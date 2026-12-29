using System.Diagnostics;
using System.Numerics;
using System.Text.Json;

static class Screen
{
    // Normalize each projective vector independently. Enumerate possible
    // pivot numerators and choose the least squared complex ratio error.
    static Q[] Fit(Complex[] v, int limit)
    {
        Complex pivot = v.MaxBy(x => x.Magnitude);
        if (pivot == 0)
            throw new Exception("zero leg");
        Complex root = new(-0.5 * Q.E, Math.Sqrt(1 - 0.25 * Q.E));
        var values = v.Select(x => x / pivot).ToArray();
        Q[] best = new Q[16], tmp = new Q[16];
        double min = double.PositiveInfinity;
        for (int a = 0; a <= 2 * limit; a++)
            for (int b = 0; b <= 2 * limit; b++)
            {
                Q d = new(a, b);
                // Representatives up to units: 0 <= arg d < pi/2 or pi/3.
                if (a == 0 || (Q.E == 1 && b >= a) || d.Norm > limit * limit)
                    continue;
                double loss = 0;
                for (int i = 0; i < 16; i++)
                {
                    var z = values[i] * (a + root * b);
                    int center = (int)Math.Round(z.Imaginary / root.Imaginary);
                    double cost = double.PositiveInfinity;
                    for (int y = center - Q.E; y <= center + Q.E; y++)
                    {
                        int x = (int)Math.Round(z.Real - root.Real * y);
                        var diff = z - (x + root * y);
                        double err = diff.Real * diff.Real + diff.Imaginary * diff.Imaginary;
                        if (err < cost)
                        { tmp[i] = new Q(x, y); cost = err; }
                    }
                    loss += cost;
                }
                if (loss / d.Norm < min)
                {
                    min = loss / d.Norm;
                    tmp.CopyTo(best, 0);
                }
            }
        return best;
    }

    static (int design, int augmented) Ranks(Leg[][] t, int l, int p, int root)
    {
        int[][] basis = new int[256][];
        int rank = 0;
        void Push(int[] row)
        {
            for (int i = 0; i < 256; i++)
            {
                int a = row[i];
                if (a == 0)
                    continue;
                if (basis[i] is not { } b)
                {
                    int inv = 1;
                    while (inv * a % p != 1)
                        inv++;
                    for (int j = i; j < 256; j++)
                        row[j] = row[j] * inv % p;
                    basis[i] = row;
                    rank++;
                    return;
                }
                for (int j = i; j < 256; j++)
                    row[j] = (row[j] + (p - a) * b[j]) % p;
            }
        }
        foreach (var term in t)
        {
            var x = term[l].V;
            var y = term[(l + 1) % 3].V;
            int[] row = new int[256];
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    row[16 * i + j] = x[i].Eval(root, p) * y[j].Eval(root, p) % p;
            Push(row);
        }
        int design = rank;
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 4; k++)
            {
                int[] row = new int[256];
                for (int j = 0; j < 4; j++)
                    row[16 * (4 * i + j) + 4 * j + k] = 1;
                Push(row);
            }
        return (design, rank);
    }

    public static void Run(string dir)
    {
        using var log = new StreamWriter(Path.Combine(dir, "screen.csv"));
        log.WriteLine("input,rank,ring,limit,pair,nonRealLegs,p,root,design,augmented,distinctPairs");
        var clock = Stopwatch.StartNew();
        foreach (string ring in new[] { "Gaussian", "Eisenstein" })
        {
            Q.E = ring == "Gaussian" ? 0 : 1;
            int count = 0, ruledOut = 0, controls = 0;
            void Test(string name, int limit, Leg[][] t, int expect)
            {
                for (int l = 0; l < 3; l++)
                {
                    int nr = t.Sum(s => (s[l].NonReal ? 1 : 0) + (s[(l + 1) % 3].NonReal ? 1 : 0));
                    List<Leg[]> distinct = [];
                    int m = (l + 1) % 3;
                    foreach (var term in t)
                        if (!distinct.Any(s => s[l].Parallel(term[l]) && s[m].Parallel(term[m])))
                            distinct.Add(term);
                    bool excluded = false;
                    foreach (int p in new[] { 277, 313 })
                        for (int r = 1; r < p; r++)
                        {
                            if ((r * r + Q.E * r + 1) % p != 0)
                                continue;
                            var (d, a) = Ranks(t, l, p, r);
                            log.WriteLine($"{name},{t.Length},{ring},{limit},{new[] { "AB", "BC", "CA" }[l]},{nr},{p},{r},{d},{a},{distinct.Count}");
                            excluded |= a > distinct.Count;
                            if (expect == 1 && (a != d || d != 48))
                                throw new Exception("positive control");
                        }
                    if (expect == 0)
                    {
                        count++;
                        if (excluded)
                            ruledOut++;
                        else
                            Console.WriteLine($"unresolved {name} {limit} {ring} {l}");
                    }
                    else
                    {
                        if (expect < 0 && !excluded)
                            throw new Exception("negative control");
                        controls++;
                    }
                }
            }
            Leg[][] known = Tensor.Family(Q.Z);
            Tensor.Require(known);
            var z = new Complex(-0.5 * Q.E, Math.Sqrt(1 - 0.25 * Q.E));
            var noisy = known.Select(s => s.Select(x => new Leg(Fit(x.V.Select((q, i) =>
                (q.A + q.B * z) * new Complex(0.73, 0.43) + new Complex(i, -i) * 1e-9).ToArray(), 16))).ToArray()).ToArray();
            for (int i = 0; i < 48; i++)
                for (int l = 0; l < 3; l++)
                    if (!noisy[i][l].Parallel(known[i][l]))
                        throw new Exception("noisy leg");
            Test("control", 16, noisy, 1);
            Test("drop", 16, noisy[..47], -1);
            foreach (string path in Directory.GetFiles("results/discovery-audit/Complex/deep", "*.json").Order(StringComparer.Ordinal))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(path));
                var f = doc.RootElement;
                var a = f.GetProperty("real").Deserialize<double[]>()!;
                var b = f.GetProperty("imaginary").Deserialize<double[]>()!;
                if (a.Length != 48 * f.GetProperty("rank").GetInt32() || b.Length != a.Length)
                    throw new Exception();
                var x = a.Zip(b, (r, i) => new Complex(r, i)).Chunk(16).ToArray();
                foreach (int limit in new[] { 1, 2, 3, 4, 6, 8, 12, 16 })
                    Test(Path.GetFileNameWithoutExtension(path), limit, x.Select(v => new Leg(Fit(v, limit))).Chunk(3).ToArray(), 0);
            }
            Console.WriteLine($"{ring} {ruledOut}/{count} pair fits excluded, {controls} controls, cumulative {clock.ElapsedMilliseconds} ms");
        }
    }
}
