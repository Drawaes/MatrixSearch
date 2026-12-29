partial class Model
{
    static void Project(Span<double> x, int m)
    {
        Span<double> grad = stackalloc double[x.Length];
        double f = 0;
        foreach (double v in x)
            f += v * v;
        double e = Tail(x, grad, m, 16);
        for (int i = 0; i < x.Length; i++)
            x[i] = (1 - e) * x[i] - 0.5 * f * grad[i];
    }
    // Full cuts only. A singular projected inverse can terminate a trajectory.
    public (int, int) Alternate(double[] x, int limit)
    {
        if (sectors != 1 || n != 4)
            throw new ArgumentException("full 4x4 only");
        double[] g = new double[x.Length], y = new double[x.Length], trial = new double[x.Length];
        double best = Evaluate(x, g);
        x.CopyTo(y, 0);
        int it = 0;
        for (; it < limit; it++)
        {
            Fill(y);
            if (!Invert())
                break;
            foreach (var b in blocks)
                Project(dual.AsSpan(b.Base, b.Ch.Length * 64), b.Ch.Length * 4);
            dual.CopyTo(matrix, 0);
            if (!Invert())
                break;
            int pos = 0;
            foreach (var b in blocks)
            {
                int m = b.Ch.Length * 4;
                var z = packed.AsSpan(b.Base, m * 16);
                for (int i = 0; i < z.Length; i++)
                {
                    int a = i % 4, c = i / 4 % 4, l = i / 16;
                    z[i] = dual[b.Base + l / 4 * 64 + 16 * a + 4 * (l % 4) + c];
                }
                Project(z, m);
                int pivot = 0;
                for (int i = 1; i < z.Length; i++)
                    if (Math.Abs(z[i]) > Math.Abs(z[pivot]))
                        pivot = i;
                if (!(Math.Abs(z[pivot]) > 1e-15))
                    return (it, it + 1);
                for (int j = 0; j < m; j++)
                    trial[pos++] = z[16 * j + pivot % 16] / z[pivot];
                for (int j = 0; j < 16; j++)
                    trial[pos++] = z[pivot / 16 * 16 + j];
            }
            if (pos != trial.Length)
                throw new Exception("parameter order");
            double f = Evaluate(trial, g);
            if (!double.IsFinite(f))
                break;
            if (f < best)
            { best = f; trial.CopyTo(x, 0); }
            (y, trial) = (trial, y);
        }
        return (it, it + 1);
    }
}
