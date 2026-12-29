using System.Runtime.InteropServices;
using System.Text.Json;
using static System.Math;

internal static partial class Program
{
    [DllImport("open", EntryPoint = "scipy_cblas_dsyrk64_")]
    static extern void Gram(int layout, int triangle, int trans, long n, long k, double alpha, [In] double[] j, long ld, double beta, [In, Out] double[] g, long ldg);
    [DllImport("open", EntryPoint = "scipy_LAPACKE_dposv64_")]
    static extern long PositiveSolve(int layout, byte triangle, long n, long nrhs, [In, Out] double[] a, long ld, [In, Out] double[] b, long ldb);
    record Factor(int Mode, int Term, int Index, double Value, int P, int Q);
    record Frame(int[][] Pivots, Factor[] Coefficients);

    static void Refine(Model m, string file, int iterations)
    {
        var frame = JsonSerializer.Deserialize<Frame>(File.ReadAllText(file))!;
        var basis = Modes.SelectMany(k => frame.Pivots[k].Select(t => m.X[Big(t, k)])).Select(x => Scale(x, 1 / Norm(x))).ToArray();
        var norms = m.X.Select(Norm).ToArray();
        var active = Enumerable.Range(0, m.D.Length).Where(i => Norm(m.D[i]) > 0).ToArray();
        double[][] X(double[][] a, double p, double q)
        {
            var x = m.X.Select(_ => new double[16]).ToArray();
            foreach (var e in frame.Coefficients)
            {
                int i = e.Term * 3 + e.Mode;
                x[i] = Add(x[i], a[11 * e.Mode + e.Index], norms[i] * e.Value * Exp(p * e.P + q * e.Q));
            }
            return x;
        }
        var pole = X(basis, 0, 0);
        var initial = Plus(m.X, pole, -1).Select(u => Scale(u, m.N));
        var state = basis.Concat(initial).Concat(m.S).Concat(active.Select(i => m.D[i]))
            .Concat(m.Blocks.SelectMany(b => new[] { b.R, b.T })).SelectMany(x => x).Concat(new double[2]).ToArray();
        int n = state.Length;
        Model Decode(double[] y)
        {
            var a = y[..^2].Chunk(16).ToArray();
            int offset = 33 + 99 + 15;
            var d = m.D.ToArray();
            foreach (int i in active)
                d[i] = a[offset++];
            var blocks = m.Blocks.Select(b => b with { R = a[offset++], T = a[offset++] }).ToArray();
            return m with { X = X(a, y[^2], y[^1]), V = a[33..132], S = a[132..147], D = d, Blocks = blocks };
        }
        // Preserve the same product list even if a first-order coefficient vanishes.
        double[][] Terms(Model model)
        {
            List<double[]> terms = [.. model.S];
            void Append(double[][] x, double[][] v, IEnumerable<int> ids)
            {
                foreach (int i in ids)
                    foreach (int k in Modes)
                        terms.Add(i % 3 == k ? v[i] : x[3 * (i / 3) + k]);
            }
            Append(model.X, model.V, Enumerable.Range(0, 99));
            Append(Z(model), model.D, active);
            return terms.ToArray();
        }
        double[] Derivative(double[] y)
        {
            var j = new double[L * n];
            var terms = Terms(Decode(y));
            // Each leg is linear in every 16-vector with a scalar coefficient.
            // A unit change at coordinate zero measures that coefficient for all 16 columns.
            for (int b = 0; b < n - 2; b += 16)
            {
                var step = y.ToArray();
                step[b] += 1;
                var shifted = Terms(Decode(step));
                for (int i = 0; i < terms.Length; i++)
                {
                    double coeff = shifted[i][0] - terms[i][0];
                    if (coeff == 0)
                        continue;
                    int k = i % 3, u = (k + 1) % 3, v = (k + 2) % 3;
                    var left = terms[i - k + u];
                    var right = terms[i - k + v];
                    for (int r = 0; r < 16; r++)
                        for (int s = 0; s < 16; s++)
                        {
                            double prod = coeff * left[r] * right[s];
                            int pos = b * L + (r << (8 - 4 * u)) + (s << (8 - 4 * v));
                            for (int a = 0; a < 16; a++)
                                j[pos + a * (L + (1 << (8 - 4 * k)))] += prod;
                        }
                }
            }
            for (int i = n - 2; i < n; i++)
            {
                var z = y.ToArray();
                z[i] += 1e-5;
                var plus = Gap(Decode(z));
                z[i] -= 2e-5;
                Scale(Add(plus, Gap(Decode(z)), -1), .5e5).CopyTo(j, L * i);
            }
            return j;
        }
        double mu = 1e-6;
        for (int it = 0; it < iterations; it++)
        {
            var model = Decode(state);
            var gap = Gap(model);
            double score = Norm(gap);
            var j = Derivative(state);
            if (it == 0)
            {
                var dy = Enumerable.Range(0, n).Select(i => Sin(0.13 * i + 1)).ToArray();
                var diff = Scale(Add(Gap(Decode(Add(state, dy, 1e-6))), Gap(Decode(Add(state, dy, -1e-6))), -1), 5e5);
                var check = new double[L];
                for (int i = 0; i < n; i++)
                    for (int k = 0; k < L; k++)
                        check[k] += j[i * L + k] * dy[i];
                var err = Norm(Add(check, diff, -1)) / Norm(diff);
                Console.WriteLine($"variables={n} derivativeCheck={err:G6} initial={score:G10}");
                if (!(err < 1e-7))
                    throw new Exception("Jacobian check failed");
            }
            var gram = new double[n * n];
            Gram(101, 121, 111, n, L, 1, j, L, 0, gram, n);
            var rhs = new double[n];
            for (int i = 0; i < n; i++)
                for (int k = 0; k < L; k++)
                    rhs[i] -= j[i * L + k] * gap[k];
            double[]? best = null;
            double low = score;
            for (int retry = 0; retry < 6; retry++)
            {
                var a = gram.ToArray();
                var d = rhs.ToArray();
                for (int i = 0; i < n; i++)
                    a[i * n + i] += mu;
                if (PositiveSolve(101, (byte)'U', n, 1, a, n, d, 1) != 0)
                { mu *= 10; continue; }
                double accepted = 0;
                for (double t = 1; t >= .03125; t *= .5)
                {
                    var z = Add(state, d, t);
                    double test = Norm(Gap(Decode(z)));
                    if (test < low)
                    { low = test; best = z; accepted = t; }
                }
                if (best != null)
                {
                    mu = Max(1e-12, mu * (accepted == 1 ? .25 : accepted < .25 ? 4 : 1));
                    break;
                }
                mu *= 20;
            }
            if (best == null)
                break;
            state = best;
            Console.WriteLine($"step={it + 1} gap={low:G12} pole={Norm(Sum(Decode(state).X)):G4} mu={mu:G4} logP={state[^2]:G6} logQ={state[^1]:G6}");
            if (low < 2e-14)
                break;
        }
        var result = Decode(state);
        if (!(Norm(Sum(result.X)) < 1e-10))
            throw new Exception("Leading identity");
        Export(result, "joint.json");
    }
}
