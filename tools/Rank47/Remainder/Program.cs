using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using static System.Math;

internal static partial class Program
{
    const int L = 4096;
    static readonly int[] Modes = [0, 1, 2];
    static readonly int[] Small = [0, 1, 2, 45, 46];
    static readonly (int d, int p, int q, int r, int t)[] Groups =
        [(3, 26, 32, 40, 44), (4, 24, 30, 41, 42), (5, 25, 31, 39, 43)];

    static double Dot(double[] x, double[] y) => x.Zip(y, (a, b) => a * b).Sum();
    static double Norm(double[] x) => Sqrt(Dot(x, x));
    static double[] Scale(double[] x, double a) => Array.ConvertAll(x, v => v * a);
    static double[] Add(double[] x, double[] y, double a = 1) => x.Zip(y, (v, w) => v + a * w).ToArray();
    static double[] Target()
    {
        double[] result = new double[L];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    result[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
        return result;
    }

    // One row per factor, in stored mode order.
    static double[] Sum(double[][] x)
    {
        double[] y = new double[L];
        for (int u = 0; u < x.Length; u += 3)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        y[256 * i + 16 * j + k] += x[u][i] * x[u + 1][j] * x[u + 2][k];
        return y;
    }

    static double[][] Products(double[][] x, double[][] d, int degree)
    {
        List<double[]> rows = [];
        for (int u = 0; u < x.Length; u += 3)
            for (int mask = 1; mask < 8; mask++)
            {
                if (int.PopCount(mask) != degree)
                    continue;
                var term = Modes.Select(k => ((mask >> k & 1) == 0 ? x : d)[u + k]).ToArray();
                if (term.All(v => Norm(v) > 0))
                    rows.AddRange(term);
            }
        return rows.ToArray();
    }

    record Block(int A, double P, double Q, double[] R, double[] T);
    record Model(double N, double[][] X, double[][] V, Block[] Blocks, double[][] D, double[][] S);
    static int Big(int id, int k) => (id - 6) * 3 + k;
    static double[][] Z(Model m, double h = 0)
    {
        double[][] z = new double[36][];
        foreach (var (d, p, q, _, _) in Groups)
        {
            int u = 12 * (d - 3);
            var (a, f, l, r, t) = m.Blocks[d - 3];
            int b = (a + 1) % 3, c = (a + 2) % 3;
            z[u + a] = Scale(m.X[Big(p, a)], f);
            z[u + 9 + a] = Scale(m.X[Big(q, a)], l);
            z[u + 9 + b] = Add(m.X[Big(p, b)], m.D[u + b], h);
            z[u + 9 + c] = m.X[Big(q, c)];
            z[u + b] = z[u + 3 + b] = m.X[Big(p, b)];
            z[u + 6 + c] = m.X[Big(q, c)];
            z[u + c] = Add(m.X[Big(q, c)], m.D[u + 9 + c], h);
            z[u + 3 + a] = m.X[Big(p, a)];
            z[u + 6 + a] = m.X[Big(q, a)];
            z[u + 3 + c] = r;
            z[u + 6 + b] = t;
        }
        return z;
    }

    static Model Read(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        double n = doc.RootElement.GetProperty("cap").GetDouble();
        var raw = doc.RootElement.GetProperty("corrected").Deserialize<double[]>()!.Chunk(16).ToArray();
        var g = raw.Select(v => Scale(v, 1 / Norm(v))).ToArray();
        double[] G(int i, int k) => g[3 * i + k];
        double Cos(int i, int j, int k) => Dot(G(i, k), G(j, k));
        var w = raw.Chunk(3).Select(t => Norm(t[0]) * Norm(t[1]) * Norm(t[2])).ToArray();
        var x = g[18..117];
        for (int i = 6; i <= 38; i++)
            x[Big(i, 0)] = Scale(G(i, 0), w[i] / n);
        double[][] delta = Enumerable.Range(0, 36).Select(_ => new double[16]).ToArray();
        Block[] blocks = new Block[3];
        double mass = Groups.Sum(t => w[t.d] + w[t.r] + w[t.t]) / 9;
        double max = 0;
        foreach (var (d, p, q, r, t) in Groups)
        {
            int c = Modes.MinBy(k => Abs(Cos(p, r, k))), a = (c + 1) % 3, b = (c + 2) % 3;
            double y = Cos(p, q, a), alpha = (Cos(d, p, a) - y * Cos(d, q, a)) / (1 - y * y);
            double beta = Cos(d, q, a) - alpha * y;
            double[] da = Add(Scale(G(p, a), alpha), G(q, a), beta);
            int u = 12 * (d - 3);
            void Diff(int j, int k, int slot, double[] projected, double multiplier)
            {
                var diff = Add(G(j, k), projected, -1);
                max = Max(max, Norm(diff));
                delta[u + slot + k] = Scale(diff, multiplier);
            }
            double db = Cos(p, d, b), dc = Cos(q, d, c);
            Diff(d, a, 0, da, w[d] * db * dc);
            Diff(d, b, 0, Scale(G(p, b), db), mass / db);
            Diff(d, c, 9, Scale(G(q, c), dc), mass / dc);
            double[] Fold(int i, int j, int shared, int free, int slot, double coef)
            {
                double ja = Cos(i, j, a), js = Cos(i, j, shared);
                Diff(j, a, slot, Scale(G(i, a), ja), mass / ja);
                Diff(j, shared, slot, Scale(G(i, shared), js), mass / js);

                var leg = Scale(G(j, free), w[j] * ja * js / mass);
                var absorbed = Add(leg, G(d, free), w[d] * coef * Cos(i, d, shared) / mass);
                foreach (int k in Modes)
                    x[Big(i, k)] = G(i, k);
                x[Big(i, free)] = Add(Scale(G(i, free), w[i] / n), absorbed, mass / n);
                return leg;
            }
            blocks[d - 3] = new(a, w[d] * alpha * db * dc / mass, w[d] * beta * db * dc / mass,
                Fold(p, r, b, c, 3, alpha), Fold(q, t, c, b, 6, beta));
        }
        Model m = new(n, x, x.Select(_ => new double[16]).ToArray(), blocks, delta,
            Small.SelectMany(i => raw[(3 * i)..(3 * i + 3)]).ToArray());
        var z = Z(m, 1 / mass);
        var terms = Products(z, delta, 1);
        var linear = Sum(terms);
        var high = Scale(Add(Sum(Products(z, delta, 2)), Sum(Products(z, delta, 3)), 1 / mass), 1 / mass);
        var folded = Scale(Sum(x), n);
        var total = Add(Add(folded, Sum(m.S)), linear);
        double closure = Norm(Add(Add(total, high), Sum(raw), -1));
        Console.WriteLine($"{n,6:F0} {mass,9:F4} {max,10:G6} {Norm(folded):F7} {Norm(linear):F7} {Norm(high):G7} {Norm(Add(total, Target(), -1)):G7} {closure:G4}");
        if (!(closure < 1e-8) || terms.Length != 63)
            throw new Exception("Fold check failed");
        File.WriteAllText($"finite-{n:F0}.json", JsonSerializer.Serialize(new { n, mass, z, delta, terms }) + "\n");
        return m;
    }

    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Length is not (2 or 4))
            throw new ArgumentException("Expected lower directory, OpenBLAS directory and optionally frame path and iteration count");
        Environment.SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "2");
        Environment.SetEnvironmentVariable("OMP_NUM_THREADS", "2");
        var lib = NativeLibrary.Load(Path.GetFullPath(Directory.GetFiles(args[1], "*blas*.dll").Single()));
        NativeLibrary.SetDllImportResolver(typeof(Program).Assembly, (name, _, _) => name == "open" ? lib : 0);
        Console.WriteLine("     N mean_mass  max_delta   folded    linear    higher    linear_gap closure");
        var m = Directory.GetFiles(args[0], "point-*.json").OrderBy(f => int.Parse(Path.GetFileNameWithoutExtension(f)[6..])).Select(Read).ToArray().Last();
        if (args.Length == 2)
            Solve(m);
        else
            Refine(m, args[2], int.Parse(args[3]));
    }
}
