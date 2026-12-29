using System.Runtime.InteropServices;


internal static partial class Program
{
    [DllImport("open", EntryPoint = "scipy_LAPACKE_dgesdd64_")]
    static extern long Svd(int order, byte job, long m, long n, [In, Out] double[] a, long lda,
        [Out] double[] s, [Out] double[] u, long ldu, [Out] double[] vt, long ldvt);

    // Columns in contiguous storage.
    static double[] Jacobian(double[][] x)
    {
        double[] j = new double[x.Length * 16 * L];
        for (int u = 0; u < x.Length; u += 3)
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                    for (int c = 0; c < 16; c++)
                    {
                        int at = u * 16 * L + a * 256 + b * 16 + c;
                        j[at + a * L] = x[u + 1][b] * x[u + 2][c];
                        j[at + (16 + b) * L] = x[u][a] * x[u + 2][c];
                        j[at + (32 + c) * L] = x[u][a] * x[u + 1][b];
                    }
        return j;
    }

    sealed class Basis
    {
        readonly double[] s, u, vt;
        public Basis(double[] j)
        {
            int n = j.Length / L;
            s = new double[n];
            u = new double[L * n];
            vt = new double[n * n];
            if (Svd(102, (byte)'S', L, n, j, L, s, u, L, vt, n) != 0)
                throw new Exception("SVD failed");

        }
        public double[][] Fit(double[] y, double cut)
        {
            int n = s.Length;
            int rank = s.Count(v => v > cut);
            Console.Write($"rank {rank} ({s[rank - 1]:G5}/{s[rank]:G5}) ");
            double[] result = new double[n];
            for (int i = 0; i < n && s[i] > cut; i++)
            {
                double f = 0;
                for (int k = 0; k < L; k++)
                    f += u[i * L + k] * y[k];
                f /= s[i];
                for (int k = 0; k < n; k++)
                    result[k] += f * vt[k * n + i];
            }
            return result.Chunk(16).ToArray();
        }
    }

    static double[][] Plus(double[][] x, double[][] d, double a = 1) => x.Zip(d, (v, w) => Add(v, w, a)).ToArray();
    static double[] J(double[][] x, double[][] d) => Sum(Products(x, d, 1));
    static double[] Gap(Model m) => Add(Add(Add(J(m.X, m.V), J(Z(m), m.D)), Sum(m.S)), Target(), -1);
    static void Solve(Model m)
    {
        var x = m.X;
        foreach (double cut in new[] { 0.002, 1e-7, 1e-7 })
        {
            var basis = new Basis(Jacobian(x));
            for (int i = 0; i < 2; i++)
                x = Plus(x, basis.Fit(Sum(x), cut), -1);
            Console.WriteLine($"cut {cut:G4} pole {Norm(Sum(x)):G8}");
        }
        m = m with { X = x, V = Plus(m.X, x, -1).Select(y => Scale(y, m.N)).ToArray() };
        Console.WriteLine($"initial constant gap {Norm(Gap(m)):G9}");
        int[] active = Enumerable.Range(0, m.D.Length).Where(i => Norm(m.D[i]) > 0).ToArray();
        var j = Jacobian(Z(m));
        double[] a = new double[(x.Length + active.Length) * 16 * L];
        Jacobian(x).CopyTo(a, 0);
        for (int i = 0; i < active.Length; i++)
            Array.Copy(j, active[i] * 16 * L, a, (x.Length + i) * 16 * L, 16 * L);
        var fit = new Basis(a);
        foreach (double cut in new[] { 1e-3, 1e-5, 1e-7, 1e-9 })
        {
            var step = fit.Fit(Gap(m), cut);
            var delta = m.D.ToArray();
            for (int i = 0; i < active.Length; i++)
                delta[active[i]] = Add(delta[active[i]], step[x.Length + i], -1);
            var model = m with { V = Plus(m.V, step, -1), D = delta };
            Console.WriteLine($"cut {cut:G4} adjustment {Norm(step.SelectMany(t => t).ToArray()):G7} remainder {Norm(J(Z(model), delta)):G9} gap {Norm(Gap(model)):G9}");
            if (cut == 1e-3)
                Export(model);
        }
    }
}
