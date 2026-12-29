using static Tensor;

internal sealed class Lm(int rank)
{
    private readonly double[] unit = new double[48 * rank];
    private readonly double[] scale = new double[3 * rank];
    private readonly double[] gram = new double[3 * rank * rank];
    private double damping = .001;
    internal int Accepted { get; private set; }
    internal int Predicted { get; private set; }
    internal int Products { get; private set; }

    // Coordinates p = dx * product of the other two leg norms.
    internal void Prepare(double[] x)
    {
        for (int k = 0; k < x.Length; k += 48)
        {
            double w = Weight(x, k);
            if (!(w > 0))
                throw new ArithmeticException("Degenerate term");
            for (int a = k; a < k + 48; a += 16)
            {
                double length = Math.Sqrt(Dot(x, a, x, a));
                scale[a / 16] = length / w;
                for (int i = a; i < a + 16; i++)
                    unit[i] = x[i] / length;
            }
        }
        for (int i = 0; i < rank; i++)
            for (int j = 0; j < rank; j++)
                for (int m = 0; m < 3; m++)
                    gram[(i * rank + j) * 3 + m] = Dot(unit, 48 * i + 16 * m, unit, 48 * j + 16 * m);
    }

    internal double[] Adjoint(double[] residual)
    {
        var t = Pack(residual);
        var result = new double[unit.Length];
        for (int k = 0; k < unit.Length; k += 48)
            for (int m = 0; m < 3; m++)
                Project(t[m], unit, k + (16 * m + 16) % 48, k + (16 * m + 32) % 48, result, k + 16 * m);
        return result;
    }

    // J'J p by pairwise contractions. Diagonal-mode blocks are scalar
    // identities and cross-mode blocks are outer products.
    internal void Normal(double[] p, double[] y)
    {
        Products++;
        Array.Clear(y);
        for (int i = 0; i < rank; i++)
            for (int j = 0; j < rank; j++)
            {
                int o = 48 * i, k = 48 * j, q = (i * rank + j) * 3;
                double a = gram[q], b = gram[q + 1], c = gram[q + 2];
                double u = Dot(unit, o, p, k), v = Dot(unit, o + 16, p, k + 16), w = Dot(unit, o + 32, p, k + 32);
                Add(y, o, b * c, p, k);
                Add(y, o, v * c + w * b, unit, k);
                Add(y, o + 16, c * a, p, k + 16);
                Add(y, o + 16, u * c + w * a, unit, k + 16);
                Add(y, o + 32, a * b, p, k + 32);
                Add(y, o + 32, u * b + v * a, unit, k + 32);
            }
    }

    private static double Inner(double[] a, double[] b)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i += 16)
            s += Dot(a, i, b, i);
        return s;
    }

    private double[] Solve(double[] g, int cg)
    {
        double[] r = [.. g], p = [.. g], y = new double[g.Length], h = new double[g.Length];
        double rr = Inner(r, r), stop = rr * 1e-14;
        for (int it = 0; it < cg && rr > stop; it++)
        {
            Normal(p, y);
            double alpha = rr / (Inner(p, y) + damping * Inner(p, p));
            for (int i = 0; i < g.Length; i++)
            {
                h[i] += alpha * p[i];
                r[i] -= alpha * (y[i] + damping * p[i]);
            }
            double next = Inner(r, r);
            for (int i = 0; i < g.Length; i++)
                p[i] = r[i] + next / rr * p[i];
            rr = next;
        }
        return h;
    }

    internal double[] Move(double[] x, double[] step, double fraction)
    {
        var next = new double[x.Length];
        for (int i = 0; i < x.Length; i++)
            next[i] = x[i] + fraction * scale[i / 16] * step[i];
        return next;
    }

    // The predictor solves J dx ~ delta T. A corrector uses T(t) - Phi(x).
    internal double[] Step(double[] x, double[] goal, double[]? increment, int cg)
    {
        Prepare(x);
        var residual = Map(x);
        for (int i = 0; i < residual.Length; i++)
            residual[i] = goal[i] - residual[i];
        var g = Adjoint(residual);
        var h = Solve(increment == null ? g : Adjoint(increment), cg);
        double loss = Inner(residual, residual);
        var image = new double[x.Length];
        Normal(h, image);
        double slope = 2 * Inner(g, h), curvature = Inner(h, image);
        for (double f = 1; f >= .03125; f *= .5)
        {
            double expected = f * (slope - f * curvature);
            if (expected <= 0)
                continue;
            var candidate = Move(x, h, f);
            double err = Distance(Map(candidate), goal);
            double gain = (loss - err * err) / expected;
            if (gain > .01)
            {
                if (increment != null)
                    Predicted++;
                Accepted++;
                damping = Math.Clamp(damping * (f < 1 || gain < .25 ? 2 : gain > .75 ? .5 : 1), 1e-8, 1);
                return candidate;
            }
        }
        damping = Math.Min(1, damping * 4);
        return x;
    }

    internal static void Check(double[] x)
    {
        var lm = new Lm(x.Length / 48);
        lm.Prepare(x);
        var rng = new Random(179);
        double[] p = x.Select(_ => rng.NextDouble() - .5).ToArray();
        double[] q = x.Select(_ => rng.NextDouble() - .5).ToArray();
        double[] Diff(double[] d) => Map(lm.Move(x, d, 1e-5)).Zip(Map(lm.Move(x, d, -1e-5)), (a, b) => (a - b) / 2e-5).ToArray();
        var y = new double[x.Length];
        lm.Normal(p, y);
        double[] jp = Diff(p), jq = Diff(q);
        if (Math.Abs(Inner(q, y) - Inner(jp, jq)) > 1e-6 || Distance(lm.Adjoint(jp), y) > 1e-6)
            throw new ArithmeticException("Jacobian check failed");
    }
}
