using System.Runtime.Intrinsics;

internal static class LiveNullEscape
{
    internal sealed record Result(double[]? Improved, int Trials);

    private static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
            sum += x[i] * y[i];
        return sum;
    }

    private static double Mass(double[] x)
    {
        double sum = 0;
        for (int t = 0; t < x.Length; t += 48)
        {
            double product = 1;
            for (int l = t; l < t + 48; l += 16)
            {
                var v = x.AsSpan(l, 16);
                product *= Dot(v, v);
            }
            sum += Math.Sqrt(product);
        }
        return sum;
    }

    // T - F in term order. Never use the linear prediction for admission.
    private static double Residual(double[] x, double[] r)
    {
        Array.Clear(r);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    r[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
        for (int t = 0; t < x.Length; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int row = 256 * i + 16 * j;
                    double ab = x[t + i] * x[t + 16 + j];
                    for (int k = 0; k < 16; k++)
                        r[row + k] -= ab * x[t + 32 + k];
                }
        return Dot(r, r);
    }

    // Scale each leg update by the inverse product of the other two lengths.
    // Then g is both the concatenated unit legs and the mass gradient.
    private sealed class Jacobian(int n)
    {
        private readonly double[] g = new double[n], scale = new double[n / 16];
        private readonly double[] p = new double[n], b = new double[n], normal = new double[n];
        private readonly double[] image = new double[4096];
        private double gg;

        internal bool SetPoint(double[] x)
        {
            for (int t = 0; t < n; t += 48)
            {
                double mass = 1;
                for (int l = t; l < t + 48; l += 16)
                {
                    var v = x.AsSpan(l, 16);
                    mass *= scale[l / 16] = Math.Sqrt(Dot(v, v));
                }
                if (!double.IsFinite(mass))
                    return false;
                for (int l = t; l < t + 48; l += 16)
                {
                    double length = scale[l / 16];
                    scale[l / 16] = mass > 1e-15 ? length / mass : 0;
                    for (int i = l; i < l + 16; i++)
                        g[i] = mass > 1e-15 ? x[i] / length : 0;
                }
            }
            gg = Dot(g, g);
            return gg > 0;
        }

        private void Project(double[] v)
        {
            double component = Dot(g, v) / gg;
            for (int i = 0; i < n; i++)
                v[i] -= component * g[i];
        }

        private void Apply(double[] v)
        {
            Array.Clear(image);
            for (int t = 0; t < n; t += 48)
            {
                var c0 = Vector512.LoadUnsafe(ref g[t + 32]);
                var c1 = Vector512.LoadUnsafe(ref g[t + 40]);
                var dc0 = Vector512.LoadUnsafe(ref v[t + 32]);
                var dc1 = Vector512.LoadUnsafe(ref v[t + 40]);
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                    {
                        int a = t + i, b = t + 16 + j, row = 256 * i + 16 * j;
                        double ab = g[a] * g[b], dab = v[a] * g[b] + g[a] * v[b];
                        (Vector512.LoadUnsafe(ref image[row]) + (dab * c0 + ab * dc0)).StoreUnsafe(ref image[row]);
                        (Vector512.LoadUnsafe(ref image[row + 8]) + (dab * c1 + ab * dc1)).StoreUnsafe(ref image[row + 8]);
                    }
            }
        }

        private void Adjoint(double[] r, double[] v)
        {
            Array.Clear(v);
            for (int t = 0; t < n; t += 48)
            {
                var c0 = Vector512.LoadUnsafe(ref g[t + 32]);
                var c1 = Vector512.LoadUnsafe(ref g[t + 40]);
                var dc0 = Vector512<double>.Zero;
                var dc1 = Vector512<double>.Zero;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                    {
                        int a = t + i, b = t + 16 + j, row = 256 * i + 16 * j;
                        var r0 = Vector512.LoadUnsafe(ref r[row]);
                        var r1 = Vector512.LoadUnsafe(ref r[row + 8]);
                        double ab = g[a] * g[b], dot = Vector512.Sum(r0 * c0 + r1 * c1);
                        v[a] += dot * g[b];
                        v[b] += dot * g[a];
                        dc0 += ab * r0;
                        dc1 += ab * r1;
                    }
                dc0.StoreUnsafe(ref v[t + 32]);
                dc1.StoreUnsafe(ref v[t + 40]);
            }
        }

        // For escape, minimize ||Jv|| with g.v = -1. For correction, minimize
        // ||Jv - r|| with g.v = 0. CG works in the tangent space in both cases.
        internal double[] Solve(double[]? r, int iterations)
        {
            double[] v = new double[n];
            double offset = r == null ? 1 / gg : 0;
            if (r == null)
            {
                // Right-hand side for the tangent adjustment to -g / (g.g).
                Apply(g);
                for (int i = 0; i < image.Length; i++)
                    image[i] *= offset;
                r = image;
            }
            Adjoint(r, b);
            Project(b);
            b.CopyTo(p, 0);
            double rr = Dot(b, b), stop = rr * 1e-20;
            const double damping = 1e-8;
            for (int k = 0; k < iterations && rr > stop; k++)
            {
                Apply(p);
                Adjoint(image, normal);
                Project(normal);
                double alpha = rr / (Dot(image, image) + damping * Dot(p, p));
                for (int i = 0; i < n; i++)
                {
                    v[i] += alpha * p[i];
                    b[i] -= alpha * (normal[i] + damping * p[i]);
                }
                double next = Dot(b, b);
                for (int i = 0; i < n; i++)
                    p[i] = b[i] + (next / rr) * p[i];
                rr = next;
            }
            Project(v);
            for (int i = 0; i < n; i++)
                v[i] = (v[i] - offset * g[i]) * scale[i / 16];
            return v;
        }
    }

    internal static Result Search(double[] factors, int seed)
    {
        int n = factors.Length;
        if (n == 0 || n % 48 != 0 || n > 64 * 48)
            return new(null, 0);
        var jac = new Jacobian(n);
        double mass = Mass(factors);
        if (!(mass > 0 && mass <= 8 * 4096) || !jac.SetPoint(factors))
            return new(null, 0);
        var r = new double[4096];
        double loss = Residual(factors, r);
        if (!(loss > 0 && double.IsFinite(loss)))
            return new(null, 0);

        var escape = jac.Solve(null, 256);
        var fit = jac.Solve(r, 256);
        var trial = new double[n];
        double[]? best = null;
        double low = loss;
        int trials = 0;
        // Backtrack the requested mass decrease separately from the fit.
        // The latter can consume the budget through second-order terms.
        double start = .01 * mass * (.5 + new Random(seed).NextDouble());
        for (double fraction = 1; fraction >= 1.0 / 1024; fraction *= .25)
        {
            for (double step = start * fraction; step > mass * 1e-13; step *= .4)
            {
                for (int i = 0; i < n; i++)
                    trial[i] = factors[i] + fraction * fit[i] + step * escape[i];
                trials++;
                if (!(Mass(trial) < mass * (1 - 1e-14)))
                    continue;
                double error = Residual(trial, r);
                if (error < low * (1 - 1e-14))
                {
                    best = (double[])trial.Clone();
                    low = error;
                    break;
                }
            }
            if (best != null)
                break;
        }

        if (best != null && jac.SetPoint(best))
        {
            Residual(best, r);
            var correction = jac.Solve(r, 128);
            for (double step = 1; step >= .015625; step *= .25)
            {
                for (int i = 0; i < n; i++)
                    trial[i] = best[i] + step * correction[i];
                trials++;
                if (Mass(trial) < mass * (1 - 1e-14) && Residual(trial, r) < low)
                {
                    best = trial;
                    break;
                }
            }
        }
        return new(best, trials);
    }
}
