internal static class LiveComplement
{
    internal sealed record Result(double[] Factors, int First, int Second, double Cosine, int Trials, double Relative);
    private sealed record Parent(int Index, double[] X, double[] Residual, double Loss);
    private sealed record Pair(Parent A, Parent B, double Cosine, double Fraction);

    private static double Dot(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
            sum += a[i] * b[i];
        return sum;
    }

    private static double Measure(double[] x, double[] r)
    {
        Array.Clear(r);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    r[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
        for (int t = 0; t < x.Length; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    double ab = x[t + i] * x[t + 16 + j];
                    int row = i * 256 + j * 16;
                    for (int k = 0; k < 16; k++)
                        r[row + k] -= ab * x[t + 32 + k];
                }
        return Dot(r, r);
    }

    internal static Result? Search(double[][] samples, int seed)
    {
        List<Parent> pool = [];
        for (int i = 0; i < samples.Length && pool.Count < 20; i++)
        {
            var raw = samples[i];
            if (raw == null || raw.Length is not (46 * 48 or 47 * 48))
                continue;
            var x = raw.ToArray();
            if (!RankGaugeFit.Balance(x, 0) || !(LiveFamily.Norm(x) is >= 1 - 1e-10 and <= 4096 + 1e-10)
                || pool.Any(p => p.X.AsSpan().SequenceEqual(x)))
                continue;
            var residual = new double[4096];
            double loss = Measure(raw, residual);
            if (loss > 0 && double.IsFinite(loss))
                pool.Add(new(i, x, residual, loss));
        }

        pool.Sort((a, b) => a.Loss.CompareTo(b.Loss));
        List<Pair> pairs = [];
        for (int i = 0; i < pool.Count; i++)
            for (int j = i + 1; j < pool.Count; j++)
            {
                var a = pool[i];
                var b = pool[j];
                if (a.X.Length != b.X.Length)
                    continue;
                double cross = Dot(a.Residual, b.Residual);
                double cosine = Math.Clamp(cross / Math.Sqrt(a.Loss * b.Loss), -1, 1);
                if (cosine >= 1 - 1e-12)
                    continue;
                // Optimal fraction in tensor space. This only seeds the constrained fit.
                double fraction = Math.Clamp((a.Loss - cross) / (a.Loss + b.Loss - 2 * cross), 0, .5);
                pairs.Add(new(a, b, cosine, fraction));
            }

        var rng = new Random(seed);
        Result? best = null;
        double bestRatio = 1 - 1e-8;
        int trials = 0, fitted = 0;
        var r = new double[4096];
        // Prefer opposing residuals, falling back to the least correlated aligned pairs.
        foreach (var pair in pairs.OrderBy(p => p.Cosine))
        {
            var x = pair.A.X;
            var map = LiveFamily.Assign(x, pair.B.X, out double similarity);
            if (similarity < .8)
                continue;
            var d = Difference(x, pair.B.X, map);
            if (Dot(d, d) < 1e-24 * Dot(x, x))
                continue;
            int start = rng.Next(3);
            foreach (double fraction in new[] { pair.Fraction > 0 ? pair.Fraction : .25, 0 })
            {
                var z = x.ToArray();
                for (int i = 0; i < z.Length; i++)
                    z[i] += fraction * d[i];
                double loss = Measure(z, r);
                if (fraction > 0)
                    Consider();
                for (int pass = 0; pass < 2; pass++)
                {
                    // Joint steps capture cancellation across legs, but their
                    // quadratic and cubic products require a real line search.
                    var step = Fit(z, d, r, -1);
                    var trial = new double[z.Length];
                    for (double scale = 1; scale >= .25; scale *= .5)
                    {
                        for (int i = 0; i < z.Length; i++)
                            trial[i] = z[i] + scale * step[i];
                        double next = Measure(trial, r);
                        if (next < loss)
                        {
                            z = trial;
                            loss = next;
                            Consider();
                            break;
                        }
                        trials++;
                    }
                    if (z != trial)
                    {
                        Measure(z, r);
                        break;
                    }
                }
                for (int pass = 0; pass < 3; pass++)
                {
                    var step = Fit(z, d, r, (start + pass) % 3);
                    for (int i = 0; i < z.Length; i++)
                        z[i] += step[i];
                    loss = Measure(z, r);
                    Consider();
                }

                void Consider()
                {
                    trials++;
                    if (!(loss < pair.A.Loss * bestRatio))
                        return;
                    var candidate = z.ToArray();
                    if (!RankGaugeFit.Balance(candidate, 0) || !(LiveFamily.Norm(candidate) is >= 1 and <= 4096))
                        return;
                    double relative = LiveBorder.FamilyError(candidate);
                    double ratio = 64 * relative * relative / pair.A.Loss;
                    if (ratio < bestRatio)
                    {
                        bestRatio = ratio;
                        best = new(candidate, pair.A.Index, pair.B.Index, pair.Cosine, 0, relative);
                    }
                }
            }
            if (++fitted == 4)
                break;
        }
        return best == null ? null : best with { Trials = trials };
    }

    private static double[] Difference(double[] x, double[] y, int[] map)
    {
        var d = new double[x.Length];
        for (int t = 0; t < x.Length; t += 48)
        {
            int src = 48 * map[t / 48], weakest = 0;
            double parity = 1, low = double.PositiveInfinity;
            for (int l = 0; l < 48; l += 16)
            {
                double c = Dot(x.AsSpan(t + l, 16), y.AsSpan(src + l, 16));
                if (Math.Abs(c) < low)
                    (low, weakest) = (Math.Abs(c), l);
                double sign = Math.CopySign(1, c);
                parity *= sign;
                for (int i = l; i < l + 16; i++)
                    d[t + i] = sign * y[src + i];
            }
            for (int i = weakest; i < weakest + 16; i++)
                d[t + i] *= parity;
        }
        for (int i = 0; i < d.Length; i++)
            d[i] -= x[i];
        return d;
    }

    // Each column replaces one leg by its matched difference. Solve for
    // all three axes (-1) or a single axis, where the model is exact.
    // The Gram entries factor into three short inner products.
    private static double[] Fit(double[] z, double[] d, double[] residual, int axis)
    {
        int n = z.Length / (axis < 0 ? 16 : 48);
        int Leg(int p) => axis < 0 ? p : 3 * p + axis;
        var columns = new double[48 * n];
        var lower = new double[n * n];
        Span<double> rhs = stackalloc double[n];
        for (int p = 0; p < n; p++)
        {
            int t = 48 * p, leg = Leg(p);
            Array.Copy(z, 48 * (leg / 3), columns, t, 48);
            Array.Copy(d, 16 * leg, columns, t + 16 * (leg % 3), 16);
            var a = columns.AsSpan(t, 16);
            var b = columns.AsSpan(t + 16, 16);
            var c = columns.AsSpan(t + 32, 16);
            double sum = 0;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    sum += a[i] * b[j] * Dot(c, residual.AsSpan(i * 256 + j * 16, 16));
            for (int q = 0; q <= p; q++)
            {
                int u = 48 * q;
                double g = Dot(a, columns.AsSpan(u, 16)) * Dot(b, columns.AsSpan(u + 16, 16))
                    * Dot(c, columns.AsSpan(u + 32, 16));
                double v = g - Dot(lower.AsSpan(p * n, q), lower.AsSpan(q * n, q));
                lower[p * n + q] = p == q ? Math.Sqrt(v + 1e-10 * g + 1e-24) : v / lower[q * n + q];
            }
            rhs[p] = (sum - Dot(lower.AsSpan(p * n, p), rhs[..p])) / lower[p * n + p];
        }
        var step = new double[z.Length];
        for (int p = n - 1; p >= 0; p--)
        {
            rhs[p] /= lower[p * n + p];
            for (int q = 0; q < p; q++)
                rhs[q] -= lower[p * n + q] * rhs[p];
            int l = 16 * Leg(p);
            for (int i = l; i < l + 16; i++)
                step[i] = rhs[p] * d[i];
        }
        return step;
    }
}
