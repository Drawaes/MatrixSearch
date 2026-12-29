// Eliminate one leg by box-constrained least squares, then optimize the other
// two legs by L-BFGS. The entrywise bound applies to each full rank-one tensor.
internal static partial class RankVariableProjection
{
    private static readonly double[] Target = MakeTarget();
    private static double[] MakeTarget()
    {
        double[] truth = new double[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    truth[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
        return truth;
    }
    private static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        double z = 0;
        for (int i = 0; i < x.Length; i++)
            z += x[i] * y[i];
        return z;
    }
    private static void Plus(Span<double> x, ReadOnlySpan<double> y, double h)
    {
        for (int i = 0; i < x.Length; i++)
            x[i] += h * y[i];
    }
    private static double[] Cross(double[] a, double[] b, int m, int d, int n)
    {
        var c = new double[m * n];
        for (int i = 0; i < m; i++)
            for (int k = 0; k < d; k++)
            {
                double h = a[i * d + k];
                if (h != 0)
                    Plus(c.AsSpan(i * n, n), b.AsSpan(k * n, n), h);
            }
        return c;
    }
    private static double[] Tr(double[] a, int m, int n)
    {
        var b = new double[a.Length];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                b[j * m + i] = a[i * n + j];
        return b;
    }
    private static void Solve(double[] a, double[] b, int n, int cols)
    {
        for (int i = 0; i < n; i++)
        {
            int r = i * n;
            for (int j = 0; j <= i; j++)
            {
                double sum = a[r + j];
                for (int k = 0; k < j; k++)
                    sum -= a[r + k] * a[j * n + k];
                if (i == j)
                {
                    if (!(sum > 1e-15))
                        throw new ArithmeticException("positive pivot");
                    a[r + j] = 1 / Math.Sqrt(sum);
                }
                else
                    a[r + j] = sum * a[j * n + j];
            }
            for (int j = 0; j < i; j++)
            {
                double v = a[r + j];
                for (int k = 0; k < cols; k++)
                    b[i * cols + k] -= v * b[j * cols + k];
            }
            for (int k = 0; k < cols; k++)
                b[i * cols + k] *= a[r + i];
        }
        for (int i = n - 1; i >= 0; i--)
        {
            for (int j = i + 1; j < n; j++)
            {
                double v = a[n * j + i];
                for (int k = 0; k < cols; k++)
                    b[i * cols + k] -= v * b[j * cols + k];
            }
            for (int k = 0; k < cols; k++)
                b[i * cols + k] *= a[n * i + i];
        }
    }


    private static (double[] x, double val, int used) Optimize(Func<double[], (double loss, double[] g, double[] f)> Eval, double[] start, int steps)
    {
        var x = start;
        int dim = x.Length, used = 1;
        var list = new List<(double[] dx, double[] dg, double rho)>();
        var y = Eval(x);
        for (int step = 0; step < steps; step++)
        {
            var v = y.g.ToArray();
            var alpha = new double[list.Count];
            for (int i = list.Count - 1; i >= 0; i--)
            {
                var t = list[i];
                double a = t.rho * Dot(t.dx, v);
                alpha[i] = a;
                for (int k = 0; k < dim; k++)
                    v[k] -= a * t.dg[k];
            }
            double sc = list.Count == 0 ? 1 : 1 / (list[^1].rho * Dot(list[^1].dg, list[^1].dg));
            for (int k = 0; k < dim; k++)
                v[k] *= sc;
            for (int i = 0; i < list.Count; i++)
            {
                var t = list[i];
                double a = alpha[i] - t.rho * Dot(t.dg, v);
                for (int k = 0; k < dim; k++)
                    v[k] += a * t.dx[k];
            }
            double slope = Dot(v, y.g);
            if (slope <= 1e-28)
                break;
            bool taken = false;
            var b = new double[dim];
            for (double f = Math.Min(1, 1 / Math.Sqrt(Dot(v, v))); f > 1e-9; f *= .5)
            {
                for (int k = 0; k < dim; k++)
                    b[k] = x[k] - f * v[k];
                used++;
                try
                {
                    var z = Eval(b);
                    if (!double.IsFinite(z.loss) || z.loss > y.loss - .0001 * f * slope)
                        continue;
                    var dx = b.Zip(x, (l, r) => l - r).ToArray();
                    var dg = z.g.Zip(y.g, (l, r) => l - r).ToArray();
                    double d = Dot(dx, dg);
                    if (d > 1e-28)
                    {
                        list.Add((dx, dg, 1 / d));
                        if (list.Count > 10)
                            list.RemoveAt(0);
                    }
                    x = b;
                    y = z;
                    taken = true;
                    break;
                }
                catch (ArithmeticException) { }
            }
            if (!taken)
                break;
        }
        return (x, y.loss, used);
    }

    private static void Normalize(double[] x)
    {
        for (int i = 0; i < x.Length; i += 48)
        {
            double[] z = new double[3];
            for (int j = 0; j < 48; j++)
                z[j / 16] += x[i + j] * x[i + j];
            double scale = Math.Pow(z[0] * z[1] * z[2], 1.0 / 6);
            if (!(scale > 0) || !double.IsFinite(scale))
                throw new ArithmeticException("Degenerate product");
            for (int j = 0; j < 48; j++)
                x[i + j] *= scale / Math.Sqrt(z[j / 16]);
        }
    }


    internal static double Peak(double[] x)
    {
        double peak = 0;
        for (int t = 0; t < x.Length; t += 48)
        {
            double size = 1;
            for (int a = 0; a < 3; a++)
            {
                double g = 0;
                for (int i = 0; i < 16; i++)
                    g = Math.Max(g, Math.Abs(x[t + 16 * a + i]));
                size *= g;
            }
            peak = Math.Max(peak, size);
        }
        return peak;
    }

    private static double[] Rotate(double[] x, int a)
    {
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i += 48)
            for (int k = 0; k < 48; k++)
                y[i + k] = x[i + (k + a * 16) % 48];
        return y;
    }

    internal static double Energy(double[] x)
    {
        double total = 0;
        for (int t = 0; t < x.Length; t += 48)
        {
            double v = 1;
            for (int a = 0; a < 3; a++)
            {
                var r = x.AsSpan(t + 16 * a, 16);
                v *= Dot(r, r);
            }
            total += v;
        }
        return total;
    }

    private static double[] Project(double[] start, int iterations, double reg, double cap)
    {
        double[] y = Target;
        int n = start.Length / 48, m = n * 16;
        double[] Initial()
        {
            var u = new double[m];
            var v = new double[m];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < 16; j++)
                {
                    u[j * n + i] = start[i * 48 + 16 + j];
                    v[i * 16 + j] = start[i * 48 + 32 + j];
                }
            return [.. u, .. v];
        }
        (double loss, double[] g, double[] f) Eval(double[] x)
        {
            var H = new double[n * 256];
            for (int k = 0; k < n; k++)
                for (int i = 0; i < 16; i++)
                    Plus(H.AsSpan(256 * k + i * 16, 16), x.AsSpan(m + k * 16, 16), x[i * n + k]);
            double[] gram = new double[n * n], c = new double[n * 16];

            for (int k = 0; k < n; k++)
            {
                var r = H.AsSpan(k * 256, 256);
                for (int j = 0; j <= k; j++)
                    gram[k * n + j] = Dot(r, H.AsSpan(j * 256, 256));
                gram[k * n + k] *= 1 + reg;
                gram[k * n + k] += 1e-13;
                for (int a = 0; a < 16; a++)
                    c[k * 16 + a] = Dot(r, y.AsSpan(a * 256, 256));
            }
            // Each output coordinate is a separate box problem with the same Gram matrix.
            // Add a violated bound or release a bound with the wrong multiplier sign.
            double[] matrix = gram.ToArray(), rhs = c.ToArray();
            Solve(gram, c, n, 16);
            double[] correction = new double[2 * m];
            {
                var bound = new double[n];
                var left = new int[n];
                var right = new int[n];
                for (int i = 0; i < n; i++)
                {
                    int u = i, v = m + i * 16;
                    for (int k = 1; k < 16; k++)
                    {
                        if (Math.Abs(x[u]) < Math.Abs(x[i + n * k]))
                            u = i + n * k;
                        if (Math.Abs(x[v]) < Math.Abs(x[m + i * 16 + k]))
                            v = m + i * 16 + k;
                    }
                    left[i] = u;
                    right[i] = v;
                    bound[i] = (cap - 1e-9) / Math.Abs(x[u] * x[v]);
                }
                var state = new int[n];
                var mat = new double[n * n];
                var vec = new double[n];
                for (int a = 0; a < 16; a++)
                {
                    Array.Clear(state);
                    for (int pass = 0; ; pass++)
                    {
                        if (pass > 32)
                            throw new ArithmeticException("active");
                        int violation = -1;
                        double worst = 1;
                        for (int i = 0; i < n; i++)
                            if (state[i] == 0)
                            {
                                double ratio = Math.Abs(c[i * 16 + a]) / bound[i];
                                if (ratio > worst)
                                {
                                    violation = i;
                                    worst = ratio;
                                }
                            }
                        if (violation >= 0)
                            state[violation] = Math.Sign(c[violation * 16 + a]);
                        else
                        {
                            if (pass == 0)
                                break;
                            int release = -1;
                            double bad = 1e-12;
                            for (int i = 0; i < n; i++)
                                if (state[i] != 0)
                                {
                                    double d = -rhs[16 * i + a];
                                    for (int j = 0; j < n; j++)
                                        d += matrix[Math.Max(i, j) * n + Math.Min(i, j)] * c[16 * j + a];
                                    vec[i] = d;
                                    if (d * state[i] > bad)
                                    {
                                        bad = d * state[i];
                                        release = i;
                                    }
                                }
                            if (release < 0)
                            {
                                // Differentiate active bounds through the two infinity norms.
                                for (int i = 0; i < n; i++)
                                    if (state[i] != 0)
                                    {
                                        double d = vec[i] * c[16 * i + a];
                                        correction[left[i]] -= d / x[left[i]];
                                        correction[right[i]] -= d / x[right[i]];
                                    }
                                break;
                            }
                            state[release] = 0;
                        }
                        Array.Clear(mat);
                        for (int i = 0; i < n; i++)
                        {
                            if (state[i] != 0)
                            {
                                mat[i * n + i] = 1;
                                vec[i] = state[i] * bound[i];
                                continue;
                            }
                            vec[i] = rhs[16 * i + a];
                            for (int j = 0; j < n; j++)
                            {
                                double z = matrix[Math.Max(i, j) * n + Math.Min(i, j)];
                                if (state[j] != 0)
                                    vec[i] -= state[j] * bound[j] * z;
                                else if (j <= i)
                                    mat[i * n + j] = z;
                            }
                        }
                        Solve(mat, vec, n, 1);
                        for (int i = 0; i < n; i++)
                            c[i * 16 + a] = vec[i];
                    }
                }
            }
            var e = Cross(Tr(c, n, 16), H, 16, n, 256);
            Plus(e, y, -1);
            var gh = Cross(c, e, n, 16, 256);
            var g = correction;
            double penalty = 0;
            for (int k = 0; k < n; k++)
            {
                var row = c.AsSpan(k * 16, 16);
                var h = H.AsSpan(k * 256, 256);
                double weight = reg * Dot(row, row);
                penalty += weight * Dot(h, h);
                Plus(gh.AsSpan(k * 256, 256), h, weight);
            }
            for (int k = 0; k < n; k++)
                for (int i = 0; i < 16; i++)
                {
                    var r = gh.AsSpan(256 * k + i * 16, 16);
                    g[i * n + k] += Dot(r, x.AsSpan(m + k * 16, 16));
                    Plus(g.AsSpan(m + k * 16, 16), r, x[i * n + k]);
                }
            return (.5 * (Dot(e, e) + penalty + 1e-13 * Dot(c, c)), g, c);
        }

        var ans = Optimize(Eval, Initial(), iterations);
        var coef = Eval(ans.x).f;
        var f = new double[start.Length];
        for (int t = 0; t < n; t++)
            for (int i = 0; i < 16; i++)
            {
                f[t * 48 + i] = coef[t * 16 + i];
                f[t * 48 + 16 + i] = ans.x[i * n + t];
                f[t * 48 + 32 + i] = ans.x[m + t * 16 + i];
            }
        Normalize(f);
        return f;
    }

    internal static double[] Refine(double[] start, int axis, int steps, double penalty, double limit)
    {
        var x = Rotate(start, axis);
        Normalize(x);
        var result = Project(x, steps, penalty, limit);
        return Rotate(result, 3 - axis);
    }
}
