internal static partial class RankVariableProjection
{
    private static double[] MM(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double[] m = new double[16];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    m[4 * i + j] += a[i * 4 + k] * b[k * 4 + j];
        return m;
    }
    private static double[] Invert4(double[] a)
    {
        a = a.ToArray();
        var b = new double[16];
        for (int i = 0; i < 4; i++)
            b[5 * i] = 1;
        for (int j = 0; j < 4; j++)
        {
            double d = a[5 * j];
            if (Math.Abs(d) < 1e-6)
                throw new ArithmeticException();
            for (int h = 0; h < 4; h++)
            {
                a[4 * j + h] /= d;
                b[4 * j + h] /= d;
            }
            for (int k = 0; k < 4; k++)
                if (k != j)
                {
                    double q = a[4 * k + j];
                    for (int h = 0; h < 4; h++)
                    {
                        a[4 * k + h] -= q * a[4 * j + h];
                        b[4 * k + h] -= q * b[4 * j + h];
                    }
                }
        }
        return b;
    }
    // Under G_m = I + X_m, leg m maps to G_m A_m inv(G_{m+1}).
    // The trace target is invariant. The residual transforms on six indices.
    // Contract it against each infinitesimal row and inverse column operation,
    // then pull that derivative back by dG inv(G).
    private static (double loss, double[] g, double[] f) Vertical(double[] x, double[] original, double[] error, double e0, double q0, double peak, double penalty, double extra)
    {
        var inv = new double[3][];
        var f = original.ToArray();
        var e = error.ToArray();
        Span<double> tmp = stackalloc double[4];
        for (int m = 0; m < 3; m++)
        {
            int z = (m + 2) % 3;
            var a = x[(m * 16)..(m * 16 + 16)];
            for (int i = 0; i < 4; i++)
                a[5 * i]++;
            var b = inv[m] = Invert4(a);
            for (int t = 0; t < f.Length; t += 48)
            {
                MM(a, f.AsSpan(t + 16 * m, 16)).CopyTo(f, t + 16 * m);
                MM(f.AsSpan(t + 16 * z, 16), b).CopyTo(f, t + 16 * z);
            }
            int u = 1 << (10 - m * 4), v = 1 << (8 - z * 4);
            for (int k = 0; k < 4096; k++)
                if ((k & (u * 3)) == 0)
                {
                    for (int l = 0; l < 4; l++)
                        tmp[l] = e[k + l * u];
                    for (int l = 0; l < 4; l++)
                        e[k + l * u] = Dot(tmp, a.AsSpan(4 * l, 4));
                }
            for (int k = 0; k < 4096; k++)
                if ((k & (v * 3)) == 0)
                {
                    for (int l = 0; l < 4; l++)
                        tmp[l] = e[k + l * v];
                    for (int l = 0; l < 4; l++)
                        e[k + l * v] = tmp[0] * b[l] + tmp[1] * b[l + 4] + tmp[2] * b[l + 8] + tmp[3] * b[l + 12];
                }
        }
        double loss = .5 * Dot(e, e) / e0;
        var g = new double[f.Length];
        var grad = new double[48];
        // Squared hinge for every coefficient product exceeding the budget.
        double cap = peak * (1 - extra);
        double q = 0;
        var norm = new double[f.Length / 16];
        for (int t = 0; t < f.Length; t += 48)
        {
            double h = 1;
            for (int j = t; j < t + 48; j += 16)
                h *= norm[j / 16] = Dot(f.AsSpan(j, 16), f.AsSpan(j, 16));
            q += h;
            double a = 0, b = 0, c = 0;
            for (int j = 0; j < 16; j++)
            {
                a = Math.Max(a, Math.Abs(f[t + j]));
                b = Math.Max(b, Math.Abs(f[t + j + 16]));
                c = Math.Max(c, Math.Abs(f[t + j + 32]));
            }
            if (a * b * c <= cap)
                continue;
            for (int i = t; i < t + 16; i++)
                if (Math.Abs(f[i]) * b * c > cap)
                    for (int j = t + 16; j < t + 32; j++)
                        if (Math.Abs(f[i] * f[j]) * c > cap)
                            for (int k = t + 32; k < t + 48; k++)
                            {
                                double val = Math.Abs(f[i] * f[j] * f[k]) / peak;
                                if (val <= 1 - extra)
                                    continue;
                                double h0 = val - (1 - extra), w = penalty * h0 * val;
                                loss += .5 * penalty * h0 * h0;
                                g[i] += w / f[i];
                                g[j] += w / f[j];
                                g[k] += w / f[k];
                            }
        }
        if (q > q0)
        {
            double ratio = q / q0 - 1, weight = 200;
            loss += .5 * weight * ratio * ratio;
            for (int i = 0; i < f.Length; i += 48)
                for (int a = 0; a < 3; a++)
                {
                    int k = i / 16;
                    Plus(g.AsSpan(i + 16 * a, 16), f.AsSpan(i + 16 * a, 16), 2 * weight * ratio / q0 * norm[k + (a + 1) % 3] * norm[k + (a + 2) % 3]);
                }
        }
        Span<double> w0 = stackalloc double[16];
        for (int m = 0; m < 3; m++)
        {
            int z = (m + 2) % 3, u = 1 << (10 - m * 4), v = 1 << (8 - z * 4);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    double h = 0;
                    for (int k = 0; k < 4096; k += 4 * u)
                        for (int l = k; l < k + u; l++)
                            h += e[l + i * u] * e[l + j * u];
                    for (int k = 0; k < 4096; k += 4 * v)
                        for (int l = k; l < k + v; l++)
                            h -= e[l + j * v] * e[l + i * v];
                    h /= e0;
                    for (int t = 0; t < f.Length; t += 48)
                        for (int l = 0; l < 4; l++)
                        {
                            int a = t + m * 16 + l, b = t + z * 16 + 4 * l;
                            h += g[a + 4 * i] * f[a + 4 * j] - g[b + j] * f[b + i];
                        }
                    w0[i * 4 + j] = h;
                }
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    grad[m * 16 + j * 4 + k] = Dot(w0.Slice(j * 4, 4), inv[m].AsSpan(k * 4, 4));
        }
        return (loss, grad, f);
    }


    internal static double[] Reframe(double[] start, double[] residual, int steps)
    {
        double initial = Dot(residual, residual);
        double energy = Energy(start), peak = Peak(start);
        if (!(initial > 1e-16 && double.IsFinite(initial) && energy > 0 && peak > 0))
            return start;
        double best = initial;
        double[] keep = start, x = new double[48];
        foreach (var (weight, slack) in new[] { (50.0, .006), (1000.0, .001) })
        {
            (double loss, double[] g, double[] f) Eval(double[] y) =>
                Vertical(y, start, residual, initial, .998 * energy, peak, weight, slack);
            x = Optimize(Eval, x, steps).x;
            double[] trial = Eval(x).f;
            Normalize(trial);
            if (!(Peak(trial) <= peak && Energy(trial) <= energy))
                continue;
            var error = Target.ToArray();
            for (int t = 0; t < trial.Length; t += 48)
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        Plus(error.AsSpan(256 * i + 16 * j, 16), trial.AsSpan(t + 32, 16), -trial[t + i] * trial[t + 16 + j]);
            double loss = Dot(error, error);
            if (loss < best * (1 - 1e-8))
            {
                keep = trial;
                best = loss;
            }
        }
        return keep;
    }
}
