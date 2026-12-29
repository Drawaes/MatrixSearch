using static System.Math;

record Arc(int Pole, double[][] Coeff)
{
    public double[] At(double t)
    {
        var f = new double[Coeff[0].Length];
        foreach (var row in Coeff.Reverse())
            for (int i = 0; i < f.Length; i++)
                f[i] = f[i] * t + row[i];
        for (int i = 0; i < f.Length; i += 48)
            for (int j = i; j < i + 16; j++)
                f[j] /= Pow(t, Pole);
        return f;
    }
}

static partial class Audit
{
    static double Dot(double[] x, double[] y)
    {
        double v = 0;
        for (int i = 0; i < x.Length; i++)
            v += x[i] * y[i];
        return v;
    }

    // Least squares by twice orthogonalizing monomials. Track the coefficients
    // of each orthonormal column to return the original power basis.
    static double[][] Regress(double[] t, double[][] y, int degree, bool anchored)
    {
        int width = y[0].Length;
        double[][] fit = Indices(degree + 1).Select(_ => new double[width]).ToArray();
        List<(double[] Q, double[] Polynomial)> basis = [];
        if (anchored)
            fit[0] = y[^1].ToArray();
        for (int d = anchored ? 1 : 0; d <= degree; d++)
        {
            var poly = new double[degree + 1];
            poly[d] = 1;
            if (anchored)
                poly[0] = -Pow(t[^1], d);
            double[] col = t.Select(x => Pow(x, d) + (d == 0 ? 0 : poly[0])).ToArray();
            for (int pass = 0; pass < 2; pass++)
                foreach (var (q, p) in basis)
                {
                    double w = Dot(col, q);
                    for (int i = 0; i < t.Length; i++)
                        col[i] -= w * q[i];
                    for (int j = 0; j <= d; j++)
                        poly[j] -= w * p[j];
                }
            double n = Norm(col);
            Check(n > 1e-12, "singular design");
            for (int i = 0; i < t.Length; i++)
                col[i] /= n;
            for (int j = 0; j <= d; j++)
                poly[j] /= n;
            basis.Add((col, poly));
            for (int h = 0; h < width; h++)
            {
                double value = 0;
                for (int i = 0; i < t.Length; i++)
                    value += col[i] * (y[i][h] - (anchored ? y[^1][h] : 0));
                for (int j = 0; j <= d; j++)
                    fit[j][h] += value * poly[j];
            }
        }
        return fit;
    }

    // Two projective charts fix reciprocal leg rescalings. Keep the signed
    // product amplitude in A. The pivot variant fixes one coordinate per leg.
    static Arc Fit(Frame[] data, double[] t, int pole, int degree, bool anchor, bool pivot = false, int[]? orders = null)
    {
        double[][] y = data.Select(x => x.F.ToArray()).ToArray();
        int width = y[0].Length;
        for (int s = 0; s < width; s += 48)
            for (int leg = 1; leg <= 2; leg++)
            {
                int j = s + 16 * leg;
                var v = y[^1][j..(j + 16)];
                double len = Norm(v);
                int idx = Indices(16).MaxBy(k => Abs(v[k]));
                for (int i = 0; i < data.Length; i++)
                {
                    double scale = pivot ? y[i][j + idx] : Dot(y[i][j..(j + 16)], v) / len;
                    Check(Abs(scale) > 1e-9, "chart singular");
                    for (int k = 0; k < 16; k++)
                    {
                        y[i][j + k] /= scale;
                        y[i][s + k] *= scale;
                    }
                }
            }
        for (int i = 0; i < data.Length; i++)
            for (int j = 0; j < width; j++)
                if (j % 48 < 16)
                    y[i][j] *= Pow(t[i], orders?[j / 48] ?? pole);
        var fit = Regress(t, y, degree, anchor);
        if (orders == null)
            return new(pole, fit);
        // Embed mixed pole orders in a common denominator by shifting A.
        var shifted = Indices(degree + pole + 1).Select(_ => new double[width]).ToArray();
        for (int d = 0; d <= degree; d++)
            for (int i = 0; i < width; i++)
                shifted[d + (i % 48 < 16 ? pole - orders[i / 48] : 0)][i] = fit[d][i];
        return new(pole, shifted);
    }

    // Convolve all three factors before taking any limits.
    static (double[][] Coeff, double[] Mass) Expand(Arc arc)
    {
        var f = arc.Coeff;
        int count = 3 * f.Length - 2;
        var t = Indices(count).Select(_ => new double[4096]).ToArray();
        var mass = new double[count];
        var temp = new double[4096];
        for (int s = 0; s < f[0].Length; s += 48)
            for (int d = 0; d < count; d++)
            {
                Array.Clear(temp);
                for (int a = 0; a < f.Length; a++)
                    for (int b = 0; b < f.Length; b++)
                    {
                        int c = d - a - b;
                        if (c < 0 || c >= f.Length)
                            continue;
                        for (int i = 0; i < 16; i++)
                            for (int j = 0; j < 16; j++)
                            {
                                double w = f[a][s + i] * f[b][s + 16 + j];
                                if (w == 0)
                                    continue;
                                int index = 256 * i + 16 * j;
                                for (int k = 0; k < 16; k++)
                                    temp[index + k] += w * f[c][s + 32 + k];
                            }
                    }
                mass[d] += Norm(temp);
                for (int k = 0; k < 4096; k++)
                    t[d][k] += temp[k];
            }
        return (t, mass);
    }

    static double Cos(double[] x, int i, double[] y, int j, int leg)
    {
        int a = 48 * i + 16 * leg, b = 48 * j + 16 * leg;
        double xy = 0, xx = 0, yy = 0;
        for (int k = 0; k < 16; k++)
        {
            xy += x[a + k] * y[b + k];
            xx += x[a + k] * x[a + k];
            yy += y[b + k] * y[b + k];
        }
        return xy / Sqrt(xx * yy);
    }
    static double Similarity(Frame x, int i, Frame y, int j) =>
        Cos(x.F, i, y.F, j, 0) * Cos(x.F, i, y.F, j, 1) * Cos(x.F, i, y.F, j, 2);

    // Relative Frobenius prediction error for the stack of products (before cancellation).
    static double StackError(double[] f, Frame frame)
    {
        double sq = 0;
        for (int s = 0; s < f.Length; s += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 16; j < 32; j++)
                    for (int k = 32; k < 48; k++)
                    {
                        double e = f[s + i] * f[s + j] * f[s + k] - frame.F[s + i] * frame.F[s + j] * frame.F[s + k];
                        sq += e * e;
                    }
        return Sqrt(sq) / Norm(frame.Norms);
    }
}
