using System.Numerics;

namespace MatrixResearch;

/// <summary>Finite-parameter least squares in a constrained family of corrections.</summary>
public sealed class Fit
{
    private readonly int[] x, y, start;
    private readonly bool cyclic;
    private readonly double[] tail = new double[4096];
    private readonly List<(int A, int B, int Index, double Coeff, bool First)> terms = [];
    private readonly int count;

    // The W,D kernel is linear. Changing Y also changes W,D quadratically.
    /// <summary>Builds the chosen linear or quadratic coefficient map.</summary>
    public Fit(bool original, bool independent, bool first, bool expanded)
    {
        cyclic = !(independent || first || expanded);
        var model = new Border(cyclic, original);
        int[] Select(string keys) => cyclic ? model.Join(keys).Chunk(144).SelectMany(t => t.Take(48)).ToArray() : model.Join(keys);
        x = Select("XM");
        y = Select("Y");
        start = Select("WD");
        double[] s = Array.ConvertAll(model.Rows['S'], v => (double)v);
        tail = Tensor.Residual(s);
        int offset = model.Kernel.Count;
        for (int n = 0; n < offset; n++)
            foreach (var (index, c) in model.Kernel[n])
                terms.Add((-1, n, index, (double)c, false));
        count = offset;
        if (!(first || expanded))
            return;
        var active = model.Compatible(expanded);
        count += active.Count;
        for (int n = 0; n < active.Count; n++)
            foreach (var (index, c) in active[n])
                terms.Add((-1, n + offset, index, (double)c, true));
        foreach (var (a, b, rem, delta) in model.Quadratics(active))
        {
            Check(rem.Count == 0, "Incompatible order-two family");
            foreach (var (index, c) in delta)
                terms.Add((a < 0 ? -1 : a + offset, b + offset, index, (double)c, false));
        }
    }

    private double[] Evaluate(double[] z, double t, double[][]? jac = null)
    {
        double[] legs = Array.ConvertAll(start, v => (double)v);
        foreach (var (a, b, h, c, first) in terms)
            legs[h] += c * z[b] * (a < 0 ? 1 : z[a]) / (first ? t : 1);
        for (int h = 0; h < x.Length; h++)
            legs[h] = x[h] + t * (h < y.Length ? y[h] + t * legs[h] : legs[h]);
        double[] r = [.. tail];
        for (int i = 0; i < x.Length; i += 48)
            for (int shift = 0; shift < (cyclic ? 3 : 1); shift++)
                Tensor.Add(r, legs.AsSpan(i + 16 * shift), legs.AsSpan(i + 16 * ((shift + 1) % 3)),
                    legs.AsSpan(i + 16 * ((shift + 2) % 3)), i < y.Length ? 1 / (t * t) : 1 / t);
        if (jac == null)
            return r;
        foreach (var row in jac)
            Array.Clear(row);
        foreach (var (a, b, h, c, first) in terms)
        {
            int axis = h / 16 % 3, block = h / 48 * 48;
            double da = c * z[b], db = c * (a < 0 ? 1 : z[a]) / (first ? t : 1);
            for (int j = 0; j < 16; j++)
            {
                double v = legs[block + 16 * ((axis + 1) % 3) + j];
                if (v == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                {
                    double vw = v * legs[block + 16 * ((axis + 2) % 3) + k];
                    if (vw == 0)
                        continue;
                    for (int shift = 0; shift < (cyclic ? 3 : 1); shift++)
                    {
                        int pos = Tensor.Index((axis + shift) % 3, h % 16, j, k);
                        jac[b][pos] += db * vw;
                        if (a >= 0)
                            jac[a][pos] += da * vw;
                    }
                }
            }
        }
        return r;
    }

    private static double Dot(double[] x, double[] y)
    {
        var sum = Vector<double>.Zero;
        int i = 0;
        for (; i <= x.Length - Vector<double>.Count; i += Vector<double>.Count)
            sum += new Vector<double>(x, i) * new Vector<double>(y, i);
        double r = Vector.Sum(sum);
        for (; i < x.Length; i++)
            r += x[i] * y[i];
        return r;
    }

    // Cholesky of the damped normal equations. Reuse the Gram matrix between retries.
    private static double[]? Step(double[][] gram, double[] gradient, double damping)
    {
        int n = gradient.Length;
        double[][] l = new double[n][];
        double[] s = new double[n];
        for (int i = 0; i < n; i++)
        {
            var row = l[i] = new double[i + 1];
            double rhs = -gradient[i];
            for (int j = 0; j < i; j++)
            {
                double v = gram[i][j];
                for (int k = 0; k < j; k++)
                    v -= row[k] * l[j][k];
                row[j] = v / l[j][j];
                rhs -= row[j] * s[j];
            }
            double diag = gram[i][i] + damping - Dot(row, row);
            if (!(diag > 0))
                return null;
            row[i] = Math.Sqrt(diag);
            s[i] = rhs / row[i];
        }
        for (int i = n - 1; i >= 0; i--)
        {
            for (int j = i + 1; j < n; j++)
                s[i] -= l[j][i] * s[j];
            s[i] /= l[i][i];
        }
        return s;
    }

    private static double Normal(Random rng) => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
    private double[][] Jacobian() => Enumerable.Range(0, count).Select(_ => new double[4096]).ToArray();
    /// <summary>Compares the analytic derivative with a finite difference.</summary>
    public void CheckDerivative()
    {
        Random rng = new(47);
        double[] d = Enumerable.Range(0, count).Select(_ => Normal(rng)).ToArray();
        double[] z = Enumerable.Range(0, count).Select(_ => .1 * Normal(rng)).ToArray();
        var jac = Jacobian();
        Evaluate(z, .5, jac);
        double[] Probe(double h) => Evaluate(z.Select((v, i) => v + h * d[i]).ToArray(), .5);
        double[] Central(double h) => Probe(h).Zip(Probe(-h), (a, b) => (a - b) / (2 * h)).ToArray();
        var a = Central(.0625);
        var b = Central(.125);
        var c = Central(.25);
        for (int i = 0; i < 4096; i++)
        {
            double expected = (64 * a[i] - 20 * b[i] + c[i]) / 45;
            double actual = 0;
            for (int j = 0; j < count; j++)
                actual += d[j] * jac[j][i];
            Check(Math.Abs(expected - actual) <= 1e-11 + 1e-10 * Math.Abs(expected), "Jacobian directional derivative");
        }
        Console.WriteLine($"Verified {count} variables and 4096 directional derivatives");
    }

    /// <summary>Fits the tensor at the chosen signed reciprocal and prints the residuals.</summary>
    public void Solve(string label, int q, int sign, int iterations, Random? rng)
    {
        double[] z = new double[count];
        if (rng != null)
            for (int i = 0; i < (count == 888 ? 885 : count); i++)
                z[i] = .1 * Normal(rng);
        double damping = 1e-3, t = (double)sign / q;
        var jac = Jacobian();
        for (int iter = 0; iter < iterations && damping < 1e10; iter++)
        {
            double[] r = Evaluate(z, t, jac);
            double loss = Dot(r, r);
            double[] grad = jac.Select(row => Dot(row, r)).ToArray();
            if (loss < 1e-20 || Dot(grad, grad) < 1e-24)
                break;
            double[][] gram = new double[count][];
            Parallel.For(0, count, i =>
            {
                var row = gram[i] = new double[i + 1];
                for (int j = 0; j <= i; j++)
                    row[j] = Dot(jac[i], jac[j]);
            });
            while (damping < 1e10)
            {
                var step = Step(gram, grad, damping);
                if (step != null)
                {
                    var trial = z.Zip(step, (a, b) => a + b).ToArray();
                    var proposed = Evaluate(trial, t);
                    double predicted = damping * Dot(step, step) - Dot(step, grad);
                    double gain = loss - Dot(proposed, proposed);
                    if (predicted > 0 && gain > 0)
                    {
                        z = trial;
                        damping = Math.Max(1e-11, damping * (gain / predicted > .7 ? .4 : gain / predicted < .25 ? 2 : 1));
                        break;
                    }
                }
                damping *= 5;
            }
        }
        var final = Evaluate(z, t);
        Console.WriteLine($"{label} t={sign:+0;-0}/{q} residual={Math.Sqrt(Dot(final, final)):G10} parameter norm={Math.Sqrt(Dot(z, z)):G6}");
    }
}
