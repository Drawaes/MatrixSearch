using System.Text.Json;
using static System.Console;
using static System.Math;

partial class Joint
{
    static readonly int[] ids = Enumerable.Range(0, 47).ToArray();
    static readonly int[] modes = [0, 1, 2];
    static double[] ReadTrial(int cap)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText($"../../curve/trial-{cap}.json"));
        return doc.RootElement.GetProperty("corrected").Deserialize<double[]>()!;
    }
    static double[] Weights(double[] x) => ids.Select(i => modes.Aggregate(1.0, (w, k) => w * Len(x, 48 * i + 16 * k))).ToArray();
    static double[] Leg(double[] x, int i, int k) => x[(48 * i + 16 * k)..(48 * i + 16 * k + 16)];
    static string Show(IEnumerable<double> v, string f = "G4") => string.Join(" ", v.Select(a => a.ToString(f)));
    static (double[] s, double[] u, double[] vt) Decompose(double[] a, int n)
    {
        int m = a.Length / n, r = Min(m, n);
        double[] s = new double[r], u = new double[m * r], vt = new double[r * n];
        if (Svd(101, (byte)'S', m, n, a, n, s, u, r, vt, n) != 0)
            throw new Exception("SVD failed");
        return (s, u, vt);
    }
    static void Main(string[] args)
    {
        if (args.Length == 0)
            throw new ArgumentException("Expected BLAS directory and optional point JSON files.");
        LabBlas.Load(args[0]);
        if (args.Length > 1)
        {
            foreach (var path in args.Skip(1))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(path));
                var e = doc.RootElement;
                WriteLine(path);
                Analyze((int)Round(e.GetProperty("cap").GetDouble()), e.GetProperty("corrected").Deserialize<double[]>()!);
            }
            return;
        }
        int[] caps = [3300, 3900, 4096];
        foreach (int cap in caps)
            Analyze(cap, ReadTrial(cap));
    }

    static readonly int[] big = ids[6..39], mid = [3, 4, 5, 39, 40, 41, 42, 43, 44], small = [0, 1, 2, 45, 46];
    static double[] Sum(double[] x, int[] group) =>
        Tensor(x.Select((v, j) => group.Contains(j / 48) ? v : 0).ToArray(), x, x);

    static void Analyze(int cap, double[] x)
    {
        var g = Unit(x);
        var w = Weights(x);
        WriteLine($"N={cap}   relative error {Norm(Residual(x)) / 8:G10}");
        foreach (var group in new[] { big, mid, small })
            WriteLine($"  {group.Length,2} terms  weight range {group.Min(i => w[i]):F5}..{group.Max(i => w[i]):F5}  mass {group.Sum(i => w[i]):F4}");

        var raw = Sum(x, big);
        var middle = Sum(x, mid);
        var fixedPart = Sum(x, small);
        WriteLine($"  |B| {Norm(raw):F6}  |M| {Norm(middle):F6}  cos {Dot(raw, middle) / Norm(raw) / Norm(middle):F9}  |B+M| {Norm(Add(raw, middle)):F6}");
        var f = (double[])x.Clone();
        var source = (double[])g.Clone();
        var projected = new double[N];
        var delta = new double[N];
        double maxChange = 0;

        // Local coordinates (a,b,c) are cyclic. The stored order changes between files.
        foreach (var (d, p, q, r, t) in new[] { (3, 26, 32, 40, 44), (4, 24, 30, 41, 42), (5, 25, 31, 39, 43) })
        {
            double Cos(int i, int j, int k) => Dot(Leg(g, i, k), Leg(g, j, k));
            int c = modes.MinBy(k => Abs(Cos(p, r, k)));
            int a = (c + 1) % 3, b = (c + 2) % 3;
            double u = Cos(d, p, a), v = Cos(d, q, a), y = Cos(p, q, a);
            double alpha = (u - y * v) / (1 - y * y), beta = (v - y * u) / (1 - y * y);
            var split = Add(Mul(Leg(g, p, a), alpha), Leg(g, q, a), beta);
            // Use unused slots 0..2 in the expansion for the second half of d.
            // Keep the orthogonal split error in the first half.
            Array.Copy(g, 48 * d, source, 48 * (d - 3), 48);
            var second = Mul(Leg(g, q, a), beta);
            second.CopyTo(source, 48 * (d - 3) + 16 * a);
            Add(Leg(g, d, a), second, -1).CopyTo(source, 48 * d + 16 * a);
            foreach (int i in new[] { d, d - 3, r, t })
                Array.Copy(source, 48 * i, projected, 48 * i, 48);
            Mul(Leg(g, p, a), alpha).CopyTo(projected, 48 * d + 16 * a);
            WriteLine($"  d={d} p={p} q={q} r={r} t={t} abc={a}{b}{c}  alpha={alpha:F7} beta={beta:F7} split error={Norm(Add(split, Leg(g, d, a), -1)):G6}");

            // Project j onto the two shared legs of i. The bridge d contributes
            // its p component to p's c leg and its q component to q's b leg.
            void Fold(int i, int j, int free, int shared, double coefficient)
            {
                foreach (int k in new[] { a, shared })
                    Mul(Leg(g, i, k), Cos(i, j, k)).CopyTo(projected, 48 * j + 16 * k);
                Mul(Leg(g, i, shared), Cos(i, d, shared)).CopyTo(projected, 48 * (i == p ? d : d - 3) + 16 * shared);
                var leg = Mul(Leg(g, i, free), w[i]);
                leg = Add(leg, Leg(g, j, free), w[j] * Cos(i, j, a) * Cos(i, j, shared));
                leg = Add(leg, Leg(g, d, free), w[d] * coefficient * Cos(i, d, shared));
                foreach (int k in modes)
                    (k == free ? leg : Leg(g, i, k)).CopyTo(f, 48 * i + 16 * k);
                int near = big.Where(n => n != i).MaxBy(n => Abs(Dot(Leg(g, n, free), leg)));
                double Sine(double[] vec) => Norm(Add(vec, Leg(g, near, free), -Dot(vec, Leg(g, near, free)))) / Norm(vec);
                WriteLine($"    {i} leg {free} vs {near}  sin(raw)={Sine(Leg(g, i, free)):G7} sin(fold)={Sine(leg):G7}");
            }
            Fold(p, r, c, b, alpha);
            Fold(q, t, b, c, beta);
        }

        // Expand only the nine intermediate terms around the projected factors.
        foreach (int i in mid.Concat(ids[..3]))
        {
            foreach (int k in modes)
                maxChange = Max(maxChange, Norm(Add(Leg(source, i, k), Leg(projected, i, k), -1)));
            for (int j = 48 * i; j < 48 * i + 48; j++)
            {
                double scale = j < 48 * i + 16 ? w[i < 3 ? i + 3 : i] : 1;
                delta[j] = (source[j] - projected[j]) * scale;
                projected[j] *= scale;
            }
        }
        var folded = Sum(f, big);
        var linear = J(projected, delta);
        var higher = Add(Q(projected, delta), Tensor(delta, delta, delta));
        var remainder = Add(linear, higher);
        var closure = Add(Add(raw, middle), Add(folded, remainder), -1);
        WriteLine($"  max leg change {maxChange:G7}  |folded| {Norm(folded):F7}  |remainder| {Norm(remainder):F7}  |linear| {Norm(linear):F7}  |higher| {Norm(higher):F7}  |small| {Norm(fixedPart):F7}");
        WriteLine($"  closure {Norm(closure):G5}");
        if (!(Norm(closure) < 1e-8))
            throw new Exception("Fold identity failed");
        Spectrum("raw", g, w);
        Spectrum("folded", Unit(f), Weights(f));
        WriteLine();
    }

    static void Spectrum(string name, double[] g, double[] w)
    {
        static double[] Outer(double[] a, double[] b) => a.SelectMany(p => b.Select(q => p * q)).ToArray();
        var rows = big.SelectMany(i => Outer(Leg(g, i, 0), Outer(Leg(g, i, 1), Leg(g, i, 2)))).ToArray();
        var (s, u, _) = Decompose(rows, L);
        var left = Enumerable.Range(0, 33).Select(i => u[33 * i + 32]).ToArray();
        var weights = big.Select(i => w[i]).ToArray();
        double min = left.Min(x => Abs(x));
        WriteLine($"  {name}  s32,s33={Show(s[^2..], "G7")}  min|u|={min:G7}  deletion bound={min * s[^2]:G7}  cos(u,w)={Abs(Dot(left, weights)) / Norm(weights):F10}");
        foreach (int k in modes)
        {
            var leg = Decompose(big.SelectMany(i => Leg(g, i, k)).ToArray(), 16).s;
            var (pair, basis, _) = Decompose(big.SelectMany(i => Outer(Leg(g, i, (k + 1) % 3), Leg(g, i, (k + 2) % 3))).ToArray(), 256);
            // Relative distance of the weighted legs from the last 11 left singular vectors.
            double leak = 0;
            for (int j = 0; j < 22; j++)
            {
                var component = new double[16];
                for (int i = 0; i < 33; i++)
                    for (int l = 0; l < 16; l++)
                        component[l] += basis[i * 33 + j] * weights[i] * g[48 * big[i] + 16 * k + l];
                leak += Dot(component, component);
            }
            WriteLine($"    mode {k}  leg s11,s12={Show(leg[10..12], "G7")}  pair s22,s23={Show(pair[21..23], "G7")}  leakage={Sqrt(leak) / Norm(weights):G7}");
        }
    }
}
