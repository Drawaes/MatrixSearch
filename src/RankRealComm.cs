internal static partial class RankGpu
{
    internal sealed record CommStats(long Trials = 0, long Invertible = 0, long Predicted = 0, long Accepted = 0, double Saved = 0, double Ms = 0, long Aligned = 0, long AlignedAccepted = 0);

    private static double[]? CommInverse(double[] h)
    {
        double[] a = h.ToArray(), b = new double[256];
        double size = h.Max(Math.Abs);
        for (int i = 0; i < 16; i++)
            b[17 * i] = 1;
        for (int i = 0; i < 16; i++)
        {
            int k = i;
            for (int j = i + 1; j < 16; j++)
                if (Math.Abs(a[16 * j + i]) > Math.Abs(a[16 * k + i]))
                    k = j;
            double pivot = a[16 * k + i];
            if (!(Math.Abs(pivot) > size * 1e-11))
                return null;
            foreach (var m in new[] { a, b })
                for (int j = 0; j < 16; j++)
                {
                    int r = i * 16 + j, t = k * 16 + j;
                    (m[r], m[t]) = (m[t], m[r]);
                    m[r] /= pivot;
                }
            for (int j = 0; j < 16; j++)
                if (j != i)
                {
                    double v = a[j * 16 + i];
                    for (int t = 0; t < 16; t++)
                    {
                        a[j * 16 + t] -= v * a[i * 16 + t];
                        b[j * 16 + t] -= v * b[i * 16 + t];
                    }
                }
        }
        return b.Max(Math.Abs) * size < 1e9 ? b : null;
    }

    // Xk = H^-1 Rk. Changing u by Hq keeps H fixed because alpha is
    // perpendicular to c. Each bracket changes by Yq v^T - q v^T Y.
    private static double[] CommTrial(double[] f, int cap, double mu, Random rng, ref CommStats stats, bool check)
    {
        int[] order = Enumerable.Range(0, 47).ToArray();
        rng.Shuffle(order);
        int pos = 48 * order[0];
        double[] v = f[(pos + 16)..(pos + 32)], c = f[(pos + 32)..(pos + 48)];
        double[] alpha = Enumerable.Range(0, 16).Select(_ => rng.NextDouble() - .5).ToArray();
        double dot = Inner(alpha, c) / Inner(c, c);
        for (int i = 0; i < 16; i++)
            alpha[i] -= dot * c[i];
        double[] h = new double[256], r = new double[4096], x = new double[4096];
        var target = Formulas.Target(4);
        for (int ij = 0; ij < 256; ij++)
            for (int k = 0; k < 16; k++)
            {
                double t = target[16 * ij + k];
                for (int j = 0; j < 31; j++)
                {
                    int idx = 48 * order[j];
                    t -= f[idx + ij / 16] * f[idx + 16 + ij % 16] * f[idx + 32 + k];
                }
                r[256 * k + ij] = t;
                h[ij] += alpha[k] * t;
            }
        var inv = CommInverse(h);
        if (inv == null)
            return f;
        stats = stats with { Invertible = stats.Invertible + 1 };
        for (int k = 0; k < 16; k++)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int l = 0; l < 16; l++)
                        x[256 * k + 16 * i + j] += inv[16 * i + l] * r[256 * k + 16 * l + j];

        double[] g = new double[16], a = new double[256], y = new double[256], br = new double[256], b = new double[16], cv = new double[16];
        double vv = Inner(v, v);
        double Brackets(double[] z, bool accumulate)
        {
            double sum = 0;
            for (int j = 0; j < 16; j++)
                for (int k = j + 1; k < 16; k++)
                {
                    Array.Clear(b);
                    Array.Clear(cv);
                    for (int i = 0; i < 16; i++)
                        for (int t = 0; t < 16; t++)
                        {
                            int ij = 16 * i + t;
                            y[ij] = c[j] * z[256 * k + ij] - c[k] * z[256 * j + ij];
                            b[t] += v[i] * y[ij];
                            double e = 0;
                            for (int l = 0; l < 16; l++)
                                e += z[256 * j + 16 * i + l] * z[256 * k + 16 * l + t] - z[256 * k + 16 * i + l] * z[256 * j + 16 * l + t];
                            br[ij] = e;
                            cv[i] += e * v[t];
                            sum += e * e;
                        }
                    if (!accumulate)
                        continue;
                    double bb = Inner(b, b), bv = Inner(b, v);
                    for (int i = 0; i < 16; i++)
                        for (int t = 0; t < 16; t++)
                        {
                            int ij = 16 * i + t;
                            g[i] += y[16 * t + i] * cv[t] - br[ij] * b[t];
                            double product = 0;
                            for (int l = 0; l < 16; l++)
                                product += y[16 * l + i] * y[16 * l + t];
                            a[ij] += vv * product - bv * (y[ij] + y[16 * t + i]) + (i == t ? bb : 0);
                        }
                }
            return sum;
        }
        double before = Brackets(x, true);
        double ridge = a.Max(Math.Abs) * 1e-7;
        for (int i = 0; i < 16; i++)
            a[17 * i] += ridge;
        var solve = CommInverse(a);
        if (solve == null)
            return f;
        double[] q = new double[16], du = new double[16];
        for (int i = 0; i < 256; i++)
            q[i / 16] -= solve[i] * g[i % 16];
        for (int i = 0; i < 256; i++)
            du[i / 16] += h[i] * q[i % 16];
        var residual = new double[4096];
        double old = Loss(f, residual);
        double[] corrU = new double[16], corrQ = new double[16];
        for (int ij = 0; ij < 4096; ij++)
            corrU[ij / 256] += residual[ij] * v[ij / 16 % 16] * c[ij % 16];
        bool aligned = Inner(du, corrU) <= 0;
        if (aligned)
        {
            // When the unconstrained step would increase true error, tilt
            // it just inside the descent half-space and refit its length.
            for (int i = 0; i < 256; i++)
                corrQ[i % 16] += h[i] * corrU[i / 16];
            double norm = Inner(corrQ, corrQ);
            if (!(norm > 1e-26))
                return f;
            double shift = .15 * Math.Sqrt(Inner(q, q) / norm) - Inner(q, corrQ) / norm;
            for (int i = 0; i < 16; i++)
                q[i] += shift * corrQ[i];
            double quadratic = 0;
            for (int i = 0; i < 256; i++)
                quadratic += q[i / 16] * a[i] * q[i % 16];
            double length = -Inner(q, g) / quadratic;
            if (!(length > 0 && double.IsFinite(length)))
                return f;
            for (int i = 0; i < 16; i++)
                q[i] *= length;
            Array.Clear(du);
            for (int i = 0; i < 256; i++)
                du[i / 16] += h[i] * q[i % 16];
            stats = stats with { Aligned = stats.Aligned + 1 };
        }
        double decrease = -Inner(q, g) + ridge * Inner(q, q);
        if (!(decrease > before * 1e-12 && double.IsFinite(decrease)))
            return f;
        if (check)
        {
            var z = x.ToArray();
            for (int k = 0; k < 16; k++)
                for (int i = 0; i < 256; i++)
                    z[256 * k + i] -= c[k] * q[i / 16] * v[i % 16];
            double actual = Brackets(z, false);
            if (!(Math.Abs(actual - before + decrease) < 1e-7 * before))
                throw new Exception("Commutator prediction");
        }
        stats = stats with { Predicted = stats.Predicted + 1 };
        double step = Math.Min(1, Inner(du, corrU) / (Inner(du, du) * vv * Inner(c, c)));
        for (int l = 0; l < 5 && step > 1e-10; l++, step *= .5)
        {
            var trial = f.ToArray();
            for (int i = 0; i < 16; i++)
                trial[pos + i] += step * du[i];
            if (!BalanceLengths(trial) || !FitsScale(trial) || NormRatio(trial) > cap)
                continue;
            double loss = Loss(trial);
            if (loss < old - 1e-12 && loss + mu * Inner(trial, trial) < old + mu * Inner(f, f))
            {
                stats = stats with
                {
                    Accepted = stats.Accepted + 1,
                    AlignedAccepted = stats.AlignedAccepted + (aligned ? 1 : 0),
                    Saved = stats.Saved + old - loss
                };
                return trial;
            }
        }
        return f;
    }

    private static double[] CommStep(double[] f, int cap, double mu, Random rng, ref CommStats stats, bool check = false)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var next = CommTrial(f, cap, mu, rng, ref stats, check);
        stats = stats with { Trials = stats.Trials + 1, Ms = stats.Ms + clock.Elapsed.TotalMilliseconds };
        return next;
    }

    private static void TestRealComm()
    {
        var rng = new Random(773);
        var stats = new CommStats();
        for (int i = 0; i < 24; i++)
        {
            var f = BalancedSeed(rng, 100, 1, null, []);
            var next = CommStep(f, 100, .002, rng, ref stats, true);
            if (!ReferenceEquals(f, next) && !(Loss(next) < Loss(f) && NormRatio(next) <= 100 && FitsScale(next)))
                throw new Exception("Bad commutator guard");
        }
        if (stats.Predicted < 8 || stats.Accepted == 0)
            throw new Exception("No useful direction");
        Console.WriteLine($"Verified {stats.Predicted} commutator predictions, accepted {stats.Accepted} full residual decreases in {stats.Trials} dense controls.");
    }
}
