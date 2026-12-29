using System.Numerics;
using System.Runtime.Intrinsics;

internal sealed class Fit
{
    internal static double Dot(double[] a, double[] b)
    {
        Vector<double> sum = default;
        int i = 0, n = Vector<double>.Count;
        for (; i <= a.Length - n; i += n)
            sum += new Vector<double>(a, i) * new Vector<double>(b, i);
        double s = Vector.Sum(sum);
        for (; i < a.Length; i++)
            s += a[i] * b[i];
        return s;
    }

    internal static void Add(double[] a, double[] b, double scale)
    {
        int i = 0, n = Vector<double>.Count;
        for (; i <= a.Length - n; i += n)
            (new Vector<double>(a, i) + new Vector<double>(b, i) * scale).CopyTo(a, i);
        for (; i < a.Length; i++)
            a[i] += scale * b[i];
    }

    readonly (int I, double W)[][] map;
    readonly double[] factors, adjoint;
    internal readonly double[] Target = Group.Target.Select(x => (double)x).ToArray();
    readonly double[] error = new double[4096];
    internal int Calls;
    internal readonly int[] Ids;
    internal int Count => map.Length;
    internal Fit(Group g, int[] ids, (int I, double W)[][][] columns)
    {
        Ids = ids;
        var lists = new List<(int, double)[]>();
        int offset = 0;
        foreach (int id in ids)
        {
            foreach (var c in columns[id])
                lists.Add(c.Select(e => (e.I + offset, e.W)).ToArray());
            offset += 48 * g.Types[id].Size;
        }
        map = lists.ToArray();
        factors = new double[offset];
        adjoint = new double[offset];
    }

    internal double[] Expand(double[] x)
    {
        Array.Clear(factors);
        for (int i = 0; i < x.Length; i++)
            foreach (var (k, w) in map[i])
                factors[k] += x[i] * w;
        return factors;
    }

    internal double[] Start(Random rng)
    {
        var x = new double[Count];
        for (int i = 0; i < Count; i++)
            x[i] = (rng.NextDouble() - .5) * Math.Sqrt(factors.Length * .75 / Count);
        return x;
    }

    // Contract the final axis in two 8-double vectors, including the gradient.
    double Evaluate(double[] x, double[] grad)
    {
        Calls++;
        var f = Expand(x);
        for (int i = 0; i < 4096; i++)
            error[i] = -Target[i];
        ref double v = ref f[0], e = ref error[0];
        for (int k = 0; k < f.Length; k += 48)
        {
            var c0 = Vector512.LoadUnsafe(ref v, (nuint)(k + 32));
            var c1 = Vector512.LoadUnsafe(ref v, (nuint)(k + 40));
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    nuint n = (nuint)(i * 256 + j * 16);
                    var ab = Vector512.Create(f[k + i] * f[k + j + 16]);
                    (Vector512.LoadUnsafe(ref e, n) + ab * c0).StoreUnsafe(ref e, n);
                    (Vector512.LoadUnsafe(ref e, n + 8) + ab * c1).StoreUnsafe(ref e, n + 8);
                }
        }
        Array.Clear(adjoint);
        for (int k = 0; k < f.Length; k += 48)
        {
            var c0 = Vector512.LoadUnsafe(ref v, (nuint)(k + 32));
            var c1 = Vector512.LoadUnsafe(ref v, (nuint)(k + 40));
            Vector512<double> u = default, w = default;
            for (int i = 0; i < 16; i++)
            {
                double a = f[k + i], da = 0;
                for (int j = 0; j < 16; j++)
                {
                    double b = f[k + j + 16];
                    nuint n = (nuint)(i * 256 + j * 16);
                    var p = Vector512.LoadUnsafe(ref e, n);
                    var q = Vector512.LoadUnsafe(ref e, n + 8);
                    double d = Vector512.Sum(p * c0 + q * c1);
                    da += b * d;
                    adjoint[k + j + 16] += a * d;
                    u += p * (a * b);
                    w += q * (a * b);
                }
                adjoint[k + i] = da;
            }
            u.CopyTo(adjoint, k + 32);
            w.CopyTo(adjoint, k + 40);
        }
        for (int i = 0; i < x.Length; i++)
        {
            double val = 0;
            foreach (var (k, z) in map[i])
                val += z * adjoint[k];
            grad[i] = val;
        }
        return .5 * Dot(error, error);
    }

    internal double CheckDerivative(double[] x, Random rng)
    {
        var grad = new double[Count];
        var d = Start(rng);
        Evaluate(x, grad);
        double analytic = Dot(grad, d);
        var t = x.ToArray();
        const double h = 1e-5;
        Add(t, d, h);
        double plus = Evaluate(t, grad);
        Add(t, d, -2 * h);
        double numeric = (plus - Evaluate(t, grad)) / (2 * h);
        double err = Math.Abs(numeric - analytic) / (1 + Math.Abs(analytic));
        if (!(err < 1e-6))
            throw new Exception("Gradient");
        return err;
    }

    // Two-loop L-BFGS with Armijo backtracking and a positive curvature test.
    internal (double Initial, double Relative, int Steps) Optimize(double[] x, int limit)
    {
        const int m = 12;
        double[] g = new double[Count], p = new double[Count], t = new double[Count], z = new double[Count];
        double[][] s = new double[m][], y = new double[m][];
        double[] rho = new double[m], alpha = new double[m];
        int used = 0, steps = 0;
        double value = Evaluate(x, g), initial = value, scale = 1;
        while (steps < limit && value > 1e-24)
        {
            g.CopyTo(p, 0);
            for (int i = used - 1; i >= 0; i--)
            {
                alpha[i] = rho[i] * Dot(s[i], p);
                Add(p, y[i], -alpha[i]);
            }
            for (int j = 0; j < Count; j++)
                p[j] *= scale;
            for (int i = 0; i < used; i++)
                Add(p, s[i], alpha[i] - rho[i] * Dot(y[i], p));
            double slope = Dot(g, p);
            if (!(slope > 0))
                break;
            double step = 1, next;
            while (true)
            {
                x.CopyTo(t, 0);
                Add(t, p, -step);
                next = Evaluate(t, z);
                if (next <= value - .0001 * step * slope)
                    break;
                step *= .5;
                if (step < 1e-14)
                    return (Math.Sqrt(initial / 32), Math.Sqrt(value / 32), steps);
            }
            if (value - next <= 1e-14 * value)
                break;
            for (int j = 0; j < Count; j++)
            { p[j] = t[j] - x[j]; g[j] = z[j] - g[j]; }
            double sy = Dot(p, g), yy = Dot(g, g);
            if (sy > 1e-12 * Math.Sqrt(Dot(p, p) * yy))
            {
                scale = sy / yy;
                double[] ds = used == m ? s[0] : new double[Count];
                double[] dy = used == m ? y[0] : new double[Count];
                if (used == m)
                {
                    Array.Copy(s, 1, s, 0, m - 1);
                    Array.Copy(y, 1, y, 0, m - 1);
                    Array.Copy(rho, 1, rho, 0, m - 1);
                    used--;
                }
                p.CopyTo(ds, 0);
                g.CopyTo(dy, 0);
                s[used] = ds;
                y[used] = dy;
                rho[used++] = 1 / sy;
            }
            t.CopyTo(x, 0);
            z.CopyTo(g, 0);
            value = next;
            steps++;
        }
        return (Math.Sqrt(initial / 32), Math.Sqrt(value / 32), steps);
    }

    // Independently multiply each pair of matrix units. C[i,k] reads W[k,i].
    internal static double Verify(double[] f, double[]? synthetic = null)
    {
        double total = 0;
        Span<double> output = stackalloc double[16];
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                output.Clear();
                for (int t = f.Length - 48; t >= 0; t -= 48)
                {
                    double ab = f[t + a] * f[t + 16 + b];
                    for (int i = 0; i < 16; i++)
                        output[i] += ab * f[t + 32 + i];
                }
                for (int i = 0; i < 4; i++)
                    for (int k = 0; k < 4; k++)
                    {
                        double expected = synthetic?[256 * a + 16 * b + 4 * k + i] ??
                            (a / 4 == i && a % 4 == b / 4 && b % 4 == k ? 1.0 : 0.0);
                        double defect = output[4 * k + i] - expected;
                        total += defect * defect;
                    }
            }
        return Math.Sqrt(total) / 8;
    }
}


