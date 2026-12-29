internal static partial class RankGpu
{
    private static class Constrained
    {
        // These rotations preserve the trace tensor and the Frobenius loss.
        static readonly (int a, int u, int v)[] planes = (from a in Enumerable.Range(0, 3) from u in Enumerable.Range(0, 3) from v in Enumerable.Range(u + 1, 3 - u) select (a, u, v)).ToArray();
        static double[] Rotate(double[] f, double[] omega, double t)
        {
            var z = f.ToArray();
            for (int a = 0; a < 18; a++)
            {
                var (mode, i, j) = planes[a];
                if (omega[a] != 0)
                    RotateBasis(z, mode, i, j, omega[a] * t);
            }
            return z;
        }
        public static double[] PolishPeak(double[] f, int rounds = 12)
        {
            if (LargestPeak(f) < 62)
                return f;
            for (int it = 0; it < rounds; it++)
            {
                double p = LargestPeak(f);
                var constraints = new List<(double goal, double[] g, double sq)>();
                var changes = planes.Select(z =>
                {
                    var b = f.ToArray();
                    RotateBasis(b, z.a, z.u, z.v, 1e-7);
                    for (int j = 0; j < b.Length; j++)
                        b[j] = (b[j] - f[j]) * 1e7;
                    return b;
                }).ToArray();
                double slack = Math.Min(.25, Math.Max(.00001, p - 63.995));
                double bound = p - slack;
                double range = it < 3 ? .3 : .04;
                for (int k = 0; k < 47; k++)
                {
                    int a = 48 * k;
                    if (LargestPeak(f.AsSpan(a, 48)) < bound - range)
                        continue;
                    for (int i = a; i < a + 16; i++)
                        for (int j = a + 16; j < a + 32; j++)
                            for (int h = a + 32; h < a + 48; h++)
                            {
                                double s = f[i] * f[j] * f[h], val = Math.Abs(s);
                                if (val < bound - range)
                                    continue;
                                var g = changes.Select(x => val * (x[i] / f[i] + x[j] / f[j] + x[h] / f[h])).ToArray();
                                constraints.Add((bound - val, g, g.Sum(z => z * z)));
                            }
                }
                var u = new double[18];
                for (int pass = 0; pass < 50; pass++)
                    foreach (var (b, g, sq) in constraints)
                    {
                        double d = -b;
                        for (int k = 0; k < 18; k++)
                            d += g[k] * u[k];
                        if (d <= 0 || sq < 1e-12)
                            continue;
                        for (int k = 0; k < 18; k++)
                            u[k] -= d * g[k] / sq;
                    }
                var winner = f;
                double best = p;
                for (double t = 1; t >= 1e-7; t *= .25)
                {
                    var z = Rotate(f, u, t);
                    double current = LargestPeak(z);
                    if (current < best)
                    {
                        winner = z;
                        best = current;
                        break;
                    }
                }
                if (best >= p - 1e-10)
                {
                    for (int j = 0; j < 18; j++)
                        foreach (double angle in new[] { 1e-5, -1e-5, 1e-7, -1e-7, 1e-9, -1e-9 })
                        {
                            Array.Clear(u);
                            u[j] = angle;
                            var z = Rotate(f, u, 1);
                            double v = LargestPeak(z);
                            if (v < best)
                            {
                                best = v;
                                winner = z;
                            }
                        }
                }
                if (best >= p - 1e-11)
                    break;
                f = winner;
                if (best <= 63.995)
                    break;
            }
            return f;
        }

        public static unsafe double[] Tangent(double[] f, int cap, ref double gpu, int iter)
        {
            var u = new double[f.Length];
            var scale = new double[f.Length / 16];
            if (!NormalizeLegs(f, u, scale))
                return f;
            double[] e = new double[4096];
            double start = Loss(f, e), best = start;
            bool tight = NormRatio(f) > cap * .9999;
            var uu = u.Concat(u).Concat(u).ToArray();
            var y = e.Concat(e).Concat(e).ToArray();
            var z = new double[3 * f.Length];
            double[] rules = tight ? [-1e-6, -1e-4, -.003] : [1e-5, .003, .001];
            float time = 0;
            fixed (double* a = uu, b = y, r = rules, d = z)
            {
                int rc = SolveJacobian(a, b, r, d, 47, 3, iter, &time);
                if (rc != 0)
                    throw new InvalidOperationException("Bounded CUDA Jacobian failure " + rc);
            }
            gpu += time;
            var winner = f;
            for (int j = 0; j < 3; j++)
            {
                var trial = new double[f.Length];
                for (double alpha = 1; alpha >= 1 / 4096d; alpha *= .5)
                {
                    for (int i = 0; i < trial.Length; i++)
                        trial[i] = f[i] + alpha * z[j * f.Length + i] * scale[i / 16];
                    double s = NormRatio(trial);
                    if (s > cap)
                        for (int i = 0; i < trial.Length; i += 48)
                            for (int h = 0; h < 16; h++)
                                trial[i + h] *= cap / s * (1 - 1e-13);
                    if (!FitsScale(trial) || NormRatio(trial) > cap)
                        continue;
                    double l = Loss(trial);
                    if (l < best)
                    {
                        winner = trial;
                        best = l;
                        break;
                    }
                }
            }
            return winner;
        }

        public static double[] Stretch(double[] x, int mode, int a, int b, double t)
        {
            var f = x.ToArray();
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < f.Length; j += 48)
                {
                    int i = j + 16 * mode + k + 4 * a, h = j + 16 * ((mode + 2) % 3) + 4 * k + b;
                    if (a == b)
                    {
                        f[i] *= Math.Exp(t);
                        f[h] *= Math.Exp(-t);
                    }
                    else
                    {
                        f[i] += t * x[i + 4 * (b - a)];
                        f[h] -= t * x[h + a - b];
                    }
                }
            return f;
        }
        // Nonorthogonal transformations can change the residual. Retest each trial.
        public static double[] Change(double[] x, int cap)
        {
            double best = Loss(x);
            var winner = x;
            foreach (var t in new[] { .003, .0003, .00003 })
                for (int i = 0; i < 3; i++)
                    for (int a = 0; a < 4; a++)
                        for (int b = 0; b < 4; b++)
                            foreach (int s in new[] { -1, 1 })
                            {
                                var y = Stretch(winner, i, a, b, s * t);
                                if (!FitsScale(y) || NormRatio(y) > cap)
                                    continue;
                                double d = Loss(y);
                                if (d < best)
                                {
                                    best = d;
                                    winner = y;
                                }
                            }
            return winner;
        }

    }
}
