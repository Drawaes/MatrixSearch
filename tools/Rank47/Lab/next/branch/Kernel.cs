
using System.Runtime.InteropServices;

partial class Joint
{
    [DllImport("open", EntryPoint = "scipy_cblas_dgemm64_")]
    static extern void Gemm(int layout, int ta, int tb, long m, long n, long k, double alpha, [In] double[] a, long lda, [In] double[] b, long ldb, double beta, [In, Out] double[] c, long ldc);
    const double Cut = 1e-11;
    static readonly double Root = Math.Sqrt(141);
    static double[] Hess(double[] x, double[] p, double lambda, Solver s, int q)
    {
        var g = Unit(x);
        var h = new double[N * 48];
        for (int t = 0; t < N; t += 48)
        {
            double mass = Len(x, t) * Len(x, t + 16) * Len(x, t + 32);
            for (int a = 0; a < 3; a++)
                for (int b = a; b < 3; b++)
                    for (int i = 0; i < 16; i++)
                        for (int j = 0; j < 16; j++)
                        {
                            int u = a * 16 + i, v = b * 16 + j;
                            double gg = g[t + u] * g[t + v];
                            double val = lambda * ((a == b ? (i == j ? 1 : 0) - gg : gg));
                            if (a != b)
                            {
                                int c = 3 - a - b, at = (i << (8 - 4 * a)) + (j << (8 - 4 * b));
                                for (int k = 0; k < 16; k++)
                                    val += p[at + (k << (8 - 4 * c))] * g[t + c * 16 + k];
                            }
                            h[(t + u) * 48 + v] = h[(t + v) * 48 + u] = val / mass;
                        }
        }
        var y = new double[q * N];
        var z = new double[q * N];
        Parallel.For(0, q, new ParallelOptions { MaxDegreeOfParallelism = 6 }, i =>
        {
            int r = i * N;
            for (int a = 0; a < N; a++)
                z[r + a] = s.vt[r + a] / s.s[i];
            for (int t = 0; t < N; t += 48)
                for (int a = t; a < t + 48; a++)
                {
                    double b = z[r + a];
                    for (int j = 0; j < 48; j++)
                        y[r + t + j] += b * h[48 * a + j];
                }
        });
        var f = new double[q * q];
        Gemm(101, 111, 112, q, q, N, 1, y, N, z, N, 0, f, q);
        return f;
    }
    static double[] Spin(double[] x, int axis, int a, int b)
    {
        var d = new double[N];
        for (int t = 0; t < N; t += 48)
            for (int k = 0; k < 4; k++)
            {
                int i = t + 16 * axis + 4 * a + k, j = t + 16 * axis + 4 * b + k;
                d[i] = -x[j];
                d[j] = x[i];
                i = t + 16 * ((axis + 2) % 3) + 4 * k + a;
                j = t + 16 * ((axis + 2) % 3) + 4 * k + b;
                d[i] = -x[j];
                d[j] = x[i];
            }
        return d;
    }
    static void Reflect(double[] x, double[] u)
    {
        double m = -2 * Dot(u, x);
        for (int i = 0; i < x.Length; i++)
            x[i] += m * u[i];
    }
    // Restrict the quadratic form to the orthogonal complement of the constraints.
    static (double[] eig, Func<int, double[]> vec) Modes(double[] f, int q, int k, List<double[]> constraints)
    {
        var h = new double[k * k];
        for (int i = 0; i < k; i++)
            Array.Copy(f, (q - k + i) * q + q - k, h, i * k, k);
        List<double[]> refs = [];
        foreach (var c in constraints)
        {
            var u = c[(q - k)..q];
            foreach (var prev in refs)
                Reflect(u, prev);
            int n = refs.Count;
            Array.Clear(u, 0, n);
            if (Norm(u) < 1e-13)
                throw new Exception("dependent constraint");
            u[n] += Math.CopySign(Norm(u), u[n]);
            u = Mul(u, 1 / Norm(u));
            refs.Add(u);
            var y = new double[k];
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++)
                    y[i] += h[i * k + j] * u[j];
            double l = Dot(u, y);
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++)
                    h[i * k + j] += 4 * l * u[i] * u[j] - 2 * (u[i] * y[j] + u[j] * y[i]);
        }
        int skip = refs.Count, m = k - skip;
        var mat = new double[m * m];
        var ev = new double[m];
        for (int i = 0; i < m; i++)
            Array.Copy(h, (skip + i) * k + skip, mat, i * m, m);
        long rc = Eig(101, (byte)'V', (byte)'U', m, mat, m, ev);
        if (rc != 0)
            throw new Exception("eigen " + rc);
        double[] Vec(int i)
        {
            var v = new double[k];
            for (int j = 0; j < m; j++)
                v[skip + j] = mat[j * m + i];
            for (int a = skip - 1; a >= 0; a--)
                Reflect(v, refs[a]);
            var b = new double[q];
            v.CopyTo(b, q - k);
            return b;
        }
        return (ev, Vec);
    }

    // Coefficient of J^T R + lambda grad M in the moving branch.
    static double[] Grad(List<double[]> path, List<double[]> residual, List<double> lam)
    {
        int n = path.Count - 1;
        var g = new double[N];
        for (int t = 0; t < N; t += 48)
        {
            var h = new double[3, n + 1];
            for (int a = 0; a < 3; a++)
            {
                int off = t + a * 16;
                h[a, 0] = Len(path[0], off);
                for (int k = 1; k <= n; k++)
                {
                    double z = 0;
                    for (int i = 0; i <= k; i++)
                        for (int j = off; j < off + 16; j++)
                            z += path[i][j] * path[k - i][j];
                    for (int i = 1; i < k; i++)
                        z -= h[a, i] * h[a, k - i];
                    h[a, k] = z / (2 * h[a, 0]);
                }
            }
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                var ratio = new double[n + 1];
                for (int k = 0; k <= n; k++)
                {
                    for (int i = 0; i <= k; i++)
                        ratio[k] += h[b, i] * h[c, k - i];
                    for (int i = 1; i <= k; i++)
                        ratio[k] -= h[a, i] * ratio[k - i];
                    ratio[k] /= h[a, 0];
                }
                for (int i = 0; i <= n; i++)
                    for (int j = 0; j <= n - i; j++)
                    {
                        int k = n - i - j;
                        var u = path[i];
                        var v = path[j];
                        var r = residual[k];
                        for (int m = 0; m < 16; m++)
                        {
                            int idx = t + 16 * a + m;
                            double val = lam[k] * ratio[j] * u[idx];
                            for (int l = 0; l < 16; l++)
                            {
                                double dot = 0;
                                int o = (m << (8 - 4 * a)) + (l << (8 - 4 * b));
                                for (int f = 0; f < 16; f++)
                                    dot += v[t + 16 * c + f] * r[o + (f << (8 - 4 * c))];
                                val += dot * u[t + 16 * b + l];
                            }
                            g[idx] += val;
                        }
                    }
            }
        }
        return g;
    }
}
