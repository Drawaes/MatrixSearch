// CPU-only Jacobian and implicit power-series correction.
using System.Diagnostics;
using System.Runtime.InteropServices;

partial class Joint
{
    const int L = 4096, N = 47 * 48;
    [DllImport("open", EntryPoint = "scipy_LAPACKE_dgesdd64_")]
    static extern long Svd(int order, byte job, long m, long n, [In, Out] double[] a, long lda, [Out] double[] s, [Out] double[] u, long ldu, [Out] double[] vt, long ldvt);
    [DllImport("open", EntryPoint = "scipy_LAPACKE_dsyevd64_")]
    static extern long Eig(int order, byte job, byte triangle, long n, [In, Out] double[] h, long ld, [Out] double[] w);

    static double Dot(double[] x, double[] y)
    {
        double d = 0;
        for (int i = 0; i < x.Length; i++)
            d += x[i] * y[i];
        return d;
    }
    static double Norm(double[] x) => Math.Sqrt(Dot(x, x));
    static double Len(double[] x, int t)
    {
        double d = 0;
        for (int k = t; k < t + 16; k++)
            d += x[k] * x[k];
        return Math.Sqrt(d);
    }
    static double Mass(double[] x)
    {
        double m = 0;
        for (int t = 0; t < N; t += 48)
            m += Len(x, t) * Len(x, t + 16) * Len(x, t + 32);
        return m;
    }
    static double[] Residual(double[] x)
    {
        var r = new double[L];
        var extra = new double[L];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    r[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = -1;
        for (int t = 0; t < N; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    double a = x[t + i] * x[t + 16 + j], b = Math.FusedMultiplyAdd(x[t + i], x[t + 16 + j], -a);
                    for (int k = 0; k < 16; k++)
                    {
                        int l = 256 * i + 16 * j + k;
                        double c = x[t + 32 + k], d = a * c, sum = r[l] + d, hi = sum - r[l];
                        extra[l] += ((r[l] - (sum - hi)) + (d - hi)) + (Math.FusedMultiplyAdd(a, c, -d) + b * c);
                        r[l] = sum;
                    }
                }
        for (int i = 0; i < L; i++)
            r[i] += extra[i];
        return r;
    }
    static double[] Step(double[] x, double[] d, double a = 1)
    {
        var y = new double[N];
        for (int i = 0; i < N; i++)
            y[i] = x[i] + a * d[i];
        return y;
    }
    static double[] Add(double[] x, double[] y, double a = 1) => x.Zip(y, (p, q) => p + a * q).ToArray();
    static double[] Mul(double[] x, double a) => Array.ConvertAll(x, v => v * a);
    static double[] Scale(double[] x)
    {
        var s = new double[N];
        for (int t = 0; t < N; t += 48)
        {
            double w = Len(x, t) * Len(x, t + 16) * Len(x, t + 32);
            for (int k = t; k < t + 48; k += 16)
                Array.Fill(s, Len(x, k) / w, k, 16);
        }
        return s;
    }
    static double[] Unit(double[] x)
    {
        var g = new double[N];
        for (int k = 0; k < N; k += 16)
        {
            double n = Len(x, k);
            for (int i = k; i < k + 16; i++)
                g[i] = x[i] / n;
        }
        return g;
    }
    static double[] Jacobian(double[] x, bool fix)
    {
        var m = fix ? L + 1 : L;
        var a = new double[m * N];
        var g = Unit(x);
        for (int t = 0; t < N; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        int row = (256 * i + 16 * j + k) * N + t;
                        a[row + i] = g[t + 16 + j] * g[t + 32 + k];
                        a[row + 16 + j] = g[t + i] * g[t + 32 + k];
                        a[row + 32 + k] = g[t + i] * g[t + 16 + j];
                    }
        if (fix)
            for (int j = 0; j < N; j++)
                a[L * N + j] = g[j] / Math.Sqrt(141);
        return a;
    }
    class Solver
    {
        public double[] s = new double[N], u, vt = new double[N * N], scale;
        public int m;
        public Solver(double[] x, bool fix)
        {
            m = fix ? L + 1 : L;
            scale = Scale(x);
            u = new double[m * N];
            var a = Jacobian(x, fix);
            var sw = Stopwatch.StartNew();
            var status = Svd(101, (byte)'S', m, N, a, N, s, u, N, vt, N);
            if (status != 0)
                throw new Exception("SVD " + status);
            Console.WriteLine($"svd {sw.Elapsed.TotalSeconds:F2}s fixed={fix} s[0]={s[0]:G5} s[2100]={s[2100]:G5}");
        }
        public double[] Project(double[] r, double mass = 0)
        {
            var b = new double[N];
            for (int i = 0; i < m; i++)
            {
                double v = i == L ? mass / Math.Sqrt(141) : r[i];
                for (int j = 0; j < N; j++)
                    b[j] += u[i * N + j] * v;
            }
            return b;
        }
        public double[] Solve(double[] b, double cut, double damp = 0)
        {
            var step = new double[N];
            for (int i = 0; i < N && s[i] > cut; i++)
            {
                var c = -b[i] * s[i] / (s[i] * s[i] + damp * damp);
                for (int j = 0; j < N; j++)
                    step[j] += c * vt[i * N + j];
            }
            for (int j = 0; j < N; j++)
                step[j] *= scale[j];
            return step;
        }
        public double[] Linear(double[] x, double[] d)
        {
            var g = Jacobian(x, false);
            var z = d.Zip(scale, (a, b) => a / b).ToArray();
            var f = new double[L];
            for (int i = 0; i < L; i++)
                for (int j = 0; j < N; j++)
                    f[i] += g[i * N + j] * z[j];
            return f;
        }
    }
    static double[] Normalize(double[] x, double target) => Mul(x, Math.Cbrt(target / Mass(x)));
    static double[] Tensor(double[] x, double[] y, double[] z)
    {
        var r = new double[L];
        for (int t = 0; t < N; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    double v = x[t + i] * y[t + 16 + j];
                    for (int k = 0; k < 16; k++)
                        r[i * 256 + j * 16 + k] += v * z[t + k + 32];
                }
        return r;
    }
    static double[] Q(double[] x, double[] d) => Add(Add(Tensor(d, d, x), Tensor(d, x, d)), Tensor(x, d, d));
    static double[] J(double[] x, double[] d) => Add(Add(Tensor(d, x, x), Tensor(x, d, x)), Tensor(x, x, d));

    // [t^k] mass of the truncated input path. Unknown coefficient k is
    // zero here. Its linear contribution is supplied by the Jacobian row.
    static double MassTerm(List<double[]> path)
    {
        int n = path.Count;
        double sum = 0;
        for (int at = 0; at < N; at += 48)
        {
            var lengths = new double[3, n + 1];
            for (int a = 0; a < 3; a++)
            {
                int off = at + a * 16;
                lengths[a, 0] = Len(path[0], off);
                for (int k = 1; k <= n; k++)
                {
                    double coeff = 0;
                    for (int i = 0; i <= k; i++)
                        if (i < n && k - i < n)
                            for (int h = off; h < off + 16; h++)
                                coeff += path[i][h] * path[k - i][h];
                    for (int i = 1; i < k; i++)
                        coeff -= lengths[a, i] * lengths[a, k - i];
                    lengths[a, k] = coeff / (2 * lengths[a, 0]);
                }
            }
            for (int i = 0; i <= n; i++)
                for (int j = 0; j <= n - i; j++)
                    sum += lengths[0, i] * lengths[1, j] * lengths[2, n - i - j];
        }
        return sum;
    }
    static double[] Nonlinear(List<double[]> path)
    {
        int n = path.Count;
        var q = new double[L];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n && i + j <= n; j++)
            {
                int k = n - i - j;
                if (k >= n)
                    continue;
                var t = Tensor(path[i], path[j], path[k]);
                for (int l = 0; l < L; l++)
                    q[l] += t[l];
            }
        return q;
    }
    static double[] Evaluate(List<double[]> path, double a)
    {
        var r = new double[N];
        for (int i = path.Count - 1; i >= 0; i--)
            for (int j = 0; j < N; j++)
                r[j] = path[i][j] + a * r[j];
        return r;
    }

}

static class LabBlas
{
    public static void Load(string directory)
    {
        System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
        var library = Directory.GetFiles(directory, "*blas*.dll").Single();
        var handle = NativeLibrary.Load(Path.GetFullPath(library));
        NativeLibrary.SetDllImportResolver(typeof(Joint).Assembly, (name, _, _) => name == "open" ? handle : 0);
    }
}
