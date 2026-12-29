internal static class Reference
{
    static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        double s = 0;
        for (int i = 0; i < x.Length; i++)
            s += x[i] * y[i];
        return s;
    }

    static double Length(double[] x, int i) => Math.Sqrt(Dot(x.AsSpan(i, 16), x.AsSpan(i, 16)));

    public static double Norm(double[] x, ulong mask = ulong.MaxValue)
    {
        double sum = 0;
        for (int t = 0; t < x.Length; t += 48)
            if ((mask >> (t / 48) & 1) != 0)
                sum += Length(x, t) * Length(x, t + 16) * Length(x, t + 32);
        return sum / 8;
    }

    public static void Retract(double[] x, double target, ulong mask)
    {
        if (target == 0)
            return;
        double scale = Math.Cbrt((target - Norm(x, ~mask)) / Norm(x, mask));
        for (int i = 0; i < x.Length; i++)
            if ((mask >> (i / 48) & 1) != 0)
                x[i] *= scale;
    }

    // Explicit tensor contractions provide an independent reference for the
    // GPU pairwise normal operator and its projected CG denominator.
    static double[] Image(double[] x, double[]? v)
    {
        var y = new double[4096];
        if (v == null)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        y[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = -1;
        for (int t = 0; t < x.Length; t += 48)
            for (int i = t; i < t + 16; i++)
                for (int j = t + 16; j < t + 32; j++)
                {
                    int row = (i - t) * 256 + (j - t - 16) * 16;
                    double ab = x[i] * x[j], d = v == null ? 0 : v[i] * x[j] + x[i] * v[j];
                    for (int k = 0; k < 16; k++)
                        y[row + k] += v == null ? ab * x[t + 32 + k] :
                            d * x[t + 32 + k] + ab * v[t + 32 + k];
                }
        return y;
    }

    static double[] Adjoint(double[] x, double[] y)
    {
        var g = new double[x.Length];
        for (int t = 0; t < x.Length; t += 48)
            for (int i = t; i < t + 16; i++)
                for (int j = t + 16; j < t + 32; j++)
                {
                    int row = (i - t) * 256 + (j - t - 16) * 16;
                    double ab = x[i] * x[j], dot = 0;
                    for (int k = 0; k < 16; k++)
                    {
                        dot += y[row + k] * x[t + 32 + k];
                        g[t + 32 + k] += y[row + k] * ab;
                    }
                    g[i] += dot * x[j];
                    g[j] += dot * x[i];
                }
        return g;
    }

    public static double Loss(double[] x)
    {
        var y = Image(x, null);
        return Dot(y, y);
    }

    public static double[] Step(double[] x, double target, ulong mask)
    {
        Retract(x, target, mask);
        int n = x.Length;
        var unit = new double[n];
        var scale = new double[n];
        for (int t = 0; t < n; t += 48)
        {
            if ((mask >> (t / 48) & 1) == 0)
                continue;
            double mass = Length(x, t) * Length(x, t + 16) * Length(x, t + 32);
            if (mass == 0)
                continue;
            for (int i = t; i < t + 48; i += 16)
            {
                double length = Length(x, i);
                for (int j = i; j < i + 16; j++)
                {
                    unit[j] = x[j] / length;
                    scale[j] = length / mass;
                }
            }
        }
        void Project(double[] v)
        {
            if (target == 0)
                return;
            double c = Dot(unit, v) / Dot(unit, unit);
            for (int i = 0; i < n; i++)
                v[i] -= c * unit[i];
        }
        var r = Adjoint(unit, Image(x, null));
        Project(r);
        var p = r.ToArray();
        var step = new double[n];
        double rr = Dot(r, r), stop = rr * 1e-20;
        for (int iter = 0; iter < 128 && rr > stop; iter++)
        {
            var y = Image(unit, p);
            var q = Adjoint(unit, y);
            Project(q);
            double alpha = rr / (Dot(y, y) + 1e-8 * Dot(p, p));
            for (int i = 0; i < n; i++)
            {
                step[i] += alpha * p[i];
                r[i] -= alpha * (q[i] + 1e-8 * p[i]);
            }
            double next = Dot(r, r);
            for (int i = 0; i < n; i++)
                p[i] = r[i] + next / rr * p[i];
            rr = next;
        }
        Project(step);
        double loss = Loss(x);
        var trial = new double[n];
        for (double a = 1; a >= 1.0 / 256; a *= .5)
        {
            for (int i = 0; i < n; i++)
                trial[i] = x[i] - a * step[i] * scale[i];
            Retract(trial, target, mask);
            if (Loss(trial) < loss)
                return trial;
        }
        return x;
    }
}
