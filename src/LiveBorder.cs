using System.Numerics;
using System.Runtime.CompilerServices;

// Term-major, then ascending powers, then 16 entries of each trace leg.
// The numerator must equal epsilon^degree T modulo epsilon^(degree+1).
internal static partial class LiveBorder
{
    private const double TailWeight = 1.0 / 1024;
    private const double EnergyWeight = 1e-9;

    internal sealed record Fit(double[] Coefficients, double Constant, double Linear)
    {
        public int Degree { get; init; } = 1;

        // Recompute on first use after loading, including legacy degree-one
        // checkpoints. Neither stored floating-point error is a certificate.
        public double Loss => Scores.GetValue(this, Measure).Loss;
    }

    private sealed record Score(double[] Errors, double Energy, double Loss);
    // Published fits are immutable. Cache diagnostics without retaining an
    // optimizer workspace or serializing the derived tensors.
    private static readonly ConditionalWeakTable<Fit, Score> Scores = new();
    private static readonly ConditionalWeakTable<Fit, object> Summaries = new();

    private static bool Valid(double[] x, int degree) =>
        degree is >= 1 and <= 3 && x.Length % (48 * (degree + 1)) == 0 &&
        x.Length / (48 * (degree + 1)) is >= 1 and <= 64 && x.All(double.IsFinite);

    private static double Weight(int order, int degree) => order <= degree ? 1 : TailWeight;

    internal static Fit Replay(double[] x, int degree = 1)
    {
        if (!Valid(x, degree))
            throw new ArgumentException("Invalid polynomial factors", nameof(x));
        double[] errors = Errors(x, degree);
        return new(x, errors[0], errors[1]) { Degree = degree };
    }

    private static Score Measure(Fit fit)
    {
        if (!Valid(fit.Coefficients, fit.Degree))
            throw new ArgumentException("Invalid polynomial fit");
        double[] x = (double[])fit.Coefficients.Clone();
        if (!Balance(x, fit.Degree))
            throw new ArithmeticException("Non-finite polynomial gauge");
        return MeasureBalanced(x, fit.Degree);
    }

    private static Score MeasureBalanced(double[] x, int d)
    {
        double[] errors = Errors(x, d);
        double energy = 0;
        for (int t = 0; t < x.Length; t += 48 * (d + 1))
            energy += Norm2(x, t, d) * Norm2(x, t + 16, d) * Norm2(x, t + 32, d);
        double loss = EnergyWeight * Math.Max(0, energy - 64);
        for (int i = 0; i < errors.Length; i++)
            loss += Weight(i, d) * errors[i];
        return new(errors, energy, loss);
    }

    private static double Norm2(double[] x, int offset, int d)
    {
        double sum = 0;
        for (int i = 0; i <= d; i++)
            for (int j = 0; j < 16; j++)
            {
                double v = x[offset + 48 * i + j];
                sum += v * v;
            }
        return sum;
    }

    // Reciprocal leg multipliers can overflow a square even when their
    // product is small. Redistribute binary exponents before taking norms.
    private static void StabilizeLegs(double[] x, int t, int stride)
    {
        Span<int> exponents = stackalloc int[3];
        bool extreme = false;
        for (int leg = 0; leg < 3; leg++)
        {
            double max = 0;
            for (int i = t + 16 * leg; i < t + stride; i += 48)
                for (int j = 0; j < 16; j++)
                    max = Math.Max(max, Math.Abs(x[i + j]));
            if (max == 0 || !double.IsFinite(max))
                return;
            exponents[leg] = Math.ILogB(max);
            extreme |= exponents[leg] is < -150 or > 150;
        }
        if (!extreme)
            return;
        int mean = (exponents[0] + exponents[1] + exponents[2]) / 3;
        int u = mean - exponents[0], v = mean - exponents[1];
        for (int i = t; i < t + stride; i += 48)
            for (int j = 0; j < 16; j++)
            {
                x[i + j] = Math.ScaleB(x[i + j], u);
                x[i + j + 16] = Math.ScaleB(x[i + j + 16], v);
                x[i + j + 32] = Math.ScaleB(x[i + j + 32], -u - v);
            }
    }

    // For order k, accumulate the squared norms of the individual rank-one
    // contributions before cancellation. Under epsilon -> s epsilon and
    // division by s^d, this energy is multiplied by s^(2(k-d)).
    private static bool Balance(double[] x, int d)
    {
        int stride = 48 * (d + 1);
        Span<double> energy = stackalloc double[10];
        energy.Clear();
        Span<double> norms = stackalloc double[12];
        for (int t = 0; t < x.Length; t += stride)
        {
            StabilizeLegs(x, t, stride);
            for (int i = 0; i < 3 * (d + 1); i++)
                norms[i] = Norm2(x, t + 16 * i, 0);
            for (int i = 0; i <= d; i++)
                for (int j = 0; j <= d; j++)
                    for (int k = 0; k <= d; k++)
                        energy[i + j + k] += norms[3 * i] * norms[3 * j + 1] * norms[3 * k + 2];
        }

        // Minimize total energy in log s. With support on only one side
        // there is no interior minimum, so anchor that side to unit energy.
        bool lower = false, higher = false;
        for (int k = 0; k <= 3 * d; k++)
        {
            if (!double.IsFinite(energy[k]))
                return false;
            lower |= k < d && energy[k] > 0;
            higher |= k > d && energy[k] > 0;
        }
        if (lower || higher)
        {
            double lo = -400, hi = 400;
            for (int iter = 0; iter < 60; iter++)
            {
                double mid = (lo + hi) * .5;
                double slope = (lower ? 1 : 0) - (higher ? 1 : 0);
                for (int k = 0; k <= 3 * d; k++)
                {
                    if (energy[k] == 0 || k == d)
                        continue;
                    int exponent = k - d;
                    slope += (lower && higher ? exponent : Math.Sign(exponent)) *
                        energy[k] * Math.Exp(2 * exponent * mid);
                }
                if (slope > 0)
                    hi = mid;
                else
                    lo = mid;
            }
            double logScale = (lo + hi) * .5;
            if (Math.Abs(logScale) > 1e-13)
                for (int k = 0; k <= d; k++)
                {
                    double scale = Math.Exp((k - d / 3.0) * logScale);
                    for (int t = 48 * k; t < x.Length; t += stride)
                        for (int j = 0; j < 48; j++)
                            x[t + j] *= scale;
                }
        }

        // A single multiplier per whole leg preserves every coefficient.
        for (int t = 0; t < x.Length; t += stride)
        {
            double a = Math.Sqrt(Norm2(x, t, d)), b = Math.Sqrt(Norm2(x, t + 16, d));
            double c = Math.Sqrt(Norm2(x, t + 32, d));
            if (!double.IsFinite(a + b + c))
                return false;
            if (a == 0 || b == 0 || c == 0)
                continue;
            double mean = Math.Cbrt(a * b * c);
            if (!(mean > 0 && double.IsFinite(mean)))
                return false;
            if (Math.Max(a, Math.Max(b, c)) <= 1.0000000000001 * Math.Min(a, Math.Min(b, c)))
                continue;
            for (int k = t; k < t + stride; k += 48)
                for (int j = 0; j < 16; j++)
                {
                    x[k + j] *= mean / a;
                    x[k + 16 + j] *= mean / b;
                    x[k + 32 + j] *= mean / c;
                }
        }
        return true;
    }

    private static void Outer(double[] x, int u, int v, int w, Span<double> tensor)
    {
        for (int i = 0; i < 16; i++)
        {
            if (x[u + i] == 0)
                continue;
            for (int j = 0; j < 16; j++)
            {
                double ab = x[u + i] * x[v + j];
                if (ab == 0)
                    continue;
                var factor = new Vector<double>(ab);
                int h = 256 * i + 16 * j;
                for (int k = 0; k < 16; k += Vector<double>.Count)
                {
                    Span<double> row = tensor[(h + k)..];
                    (new Vector<double>(row) + factor * new Vector<double>(x, w + k)).CopyTo(row);
                }
            }
        }
    }

    private static void SubtractTarget(Span<double> tensor, double scale)
    {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    tensor[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= scale;
    }

    private static double Squared(ReadOnlySpan<double> v)
    {
        double sum = 0;
        foreach (double a in v)
            sum += a * a;
        return sum;
    }

    private static double[] Errors(double[] x, int d)
    {
        double[] errors = new double[3 * d + 1];
        Span<double> tensor = stackalloc double[4096];
        for (int k = 0; k <= 3 * d; k++)
        {
            tensor.Clear();
            for (int a = 0; a <= d; a++)
                for (int b = 0; b <= d; b++)
                {
                    int c = k - a - b;
                    if (c < 0 || c > d)
                        continue;
                    for (int t = 0; t < x.Length; t += 48 * (d + 1))
                        Outer(x, t + 48 * a, t + 48 * b + 16, t + 48 * c + 32, tensor);
                }
            if (k == d)
                SubtractTarget(tensor, 1);
            errors[k] = Squared(tensor);
        }
        return errors;
    }

    // Evaluate the legs directly by Horner's rule, independently of convolution.
    private static double Direct(double[] x, int d, double epsilon)
    {
        Span<double> tensor = stackalloc double[4096];
        tensor.Clear();
        double[] f = new double[48];
        for (int t = 0; t < x.Length; t += 48 * (d + 1))
        {
            for (int j = 0; j < 48; j++)
            {
                double v = x[t + 48 * d + j];
                for (int k = d - 1; k >= 0; k--)
                    v = v * epsilon + x[t + 48 * k + j];
                f[j] = v;
            }
            Outer(f, 0, 16, 32, tensor);
        }
        double power = Math.Pow(epsilon, d);
        SubtractTarget(tensor, power);
        return Math.Sqrt(Squared(tensor)) / (8 * Math.Abs(power));
    }

    internal static object Summary(Fit fit) => Summaries.GetValue(fit, f =>
    {
        int d = f.Degree;
        var score = Scores.GetValue(f, Measure);
        double[] x = (double[])f.Coefficients.Clone();
        Balance(x, d);
        var errors = score.Errors;
        return new
        {
            degree = d,
            rank = x.Length / (48 * (d + 1)),
            constant = Math.Sqrt(errors[0]) / 8,
            linear = Math.Sqrt(errors[1]) / 8,
            target = Math.Sqrt(errors[d]) / 8,
            coefficientRelative = errors.Select(v => Math.Sqrt(v) / 8).ToArray(),
            formalRelative = Math.Sqrt(errors.Take(d + 1).Sum()) / 8,
            higherRelative = Math.Sqrt(errors.Skip(d + 1).Sum()) / 8,
            relative = Math.Sqrt(score.Loss) / 8,
            loss = score.Loss,
            productEnergy = score.Energy,
            maxCoefficient = x.Max(Math.Abs),
            tailWeight = TailWeight,
            energyWeight = EnergyWeight,
            evaluations = new[] { .25, -.25, .0625, -.0625, .015625, -.015625, .00390625, -.00390625 }
                .Select(epsilon => new { epsilon, relative = Direct(x, d, epsilon) }).ToArray()
        };
    });
}
