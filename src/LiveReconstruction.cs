using System.Numerics;

internal static partial class LiveReconstruction
{
    // A negative d uses the embedding sqrt(d) = i sqrt(-d). In particular
    // Q(sqrt(-3)) includes omega = (-1 + sqrt(-3))/2.
    private static readonly int[] ComplexFields = [-1, -3, -2, -5, -7, -11];
    private static readonly int[] RealFields = [0, 2, 3, 5, 6, 7, 10, 13];
    private static readonly (int Limit, double Error)[] Bounds =
        [(4096, 1e-11), (1_000_000, 2e-13), (1024, 2e-8), (128, 2e-5), (64, 3e-4), (24, 8e-4)];

    internal static string? Recover(double[] real, double[]? imaginary)
    {
        ArgumentNullException.ThrowIfNull(real);
        if (real.Length % 48 != 0 || real.Length / 48 is < 16 or > 64 ||
            imaginary != null && imaginary.Length != real.Length)
            return null;
        var raw = new Complex[real.Length];
        for (int i = 0; i < raw.Length; i++)
        {
            raw[i] = new Complex(real[i], imaginary?[i] ?? 0);
            if (!Complex.IsFinite(raw[i]))
                return null;
        }

        // Keep the potentially expensive linear solves bounded per call.
        int solves = 6;
        if (!Normalize(raw, out var ratios, out var weights))
            return null;
        string? answer = TryBasis(raw, ratios, weights, "input factors", ref solves);
        if (answer != null)
            return answer;

        // Frames act on all three spaces simultaneously. Products of adjacent
        // factors cancel their shared basis and can expose more projective lines.
        foreach (bool products in new[] { false, true })
        {
            var frame = LiveComplex.ReconstructionFrame(raw, products);
            if (frame == null || !Normalize(frame, out ratios, out weights))
                continue;
            answer = TryBasis(frame, ratios, weights, products ? "product frames" : "projective frames", ref solves);
            if (answer != null)
                return answer;
        }
        return null;
    }

    // Divide each leg by its strongest complex pivot. Retain the product
    // of the three pivots, including its phase, separately from directions.
    private static bool Normalize(Complex[] x, out Complex[] ratios, out Complex[] weights)
    {
        ratios = new Complex[x.Length];
        weights = new Complex[x.Length / 48];
        Array.Fill(weights, Complex.One);
        for (int k = 0; k < x.Length; k += 16)
        {
            Complex pivot = x[k];
            for (int j = 1; j < 16; j++)
                if (x[k + j].Magnitude > pivot.Magnitude)
                    pivot = x[k + j];
            if (!double.IsFinite(pivot.Magnitude) || pivot == 0)
                return false;
            weights[k / 48] *= pivot;
            for (int j = 0; j < 16; j++)
            {
                ratios[k + j] = x[k + j] / pivot;
                if (!Complex.IsFinite(ratios[k + j]))
                    return false;
            }
        }
        return weights.All(z => Complex.IsFinite(z) && z != 0);
    }

    private static string? TryBasis(Complex[] x, Complex[] ratios, Complex[] weights, string route, ref int solves)
    {
        var f = new Number[x.Length];
        bool rawReal = NearlyReal(x), ratiosReal = NearlyReal(ratios) && NearlyReal(weights);
        foreach (var (limit, epsilon) in Bounds)
        {
            // A single real embedding cannot reliably separate a and b at
            // loose tolerances. Restrict that search to the tighter tiers.
            ReadOnlySpan<int> fields = limit <= 4096 && epsilon <= 1e-5 ? RealFields : RealFields.AsSpan(0, 1);
            // A genuine phase-only gauge should give a rational certificate
            // even if the raw factors themselves lie in a quadratic extension.
            if (rawReal || !ratiosReal)
            {
                foreach (int d in rawReal ? fields : ComplexFields)
                {
                    var fit = new Fit(d, limit, epsilon);
                    if (!fit.Read(x, f))
                        continue;
                    if (Certificate(f, d, route) is { } direct)
                        return direct;
                    if (d == 0)
                        break; // Real quadratic fits try the same fractions first.
                }
            }

            foreach (int d in ratiosReal ? fields : ComplexFields)
            {
                var fit = new Fit(d, limit, epsilon);
                int failed = -1;
                for (int k = 0; k < f.Length; k += 16)
                {
                    int leg = k / 16 % 3;
                    if (leg == failed || fit.Read(ratios.AsSpan(k, 16), f.AsSpan(k, 16)))
                        continue;
                    if (failed >= 0)
                    {
                        failed = 3;
                        break;
                    }
                    failed = leg;
                }
                if (failed == 3)
                    continue;
                bool rationalFit = false;
                if (failed < 0)
                {
                    var candidate = (Number[])f.Clone();
                    bool ok = true;
                    for (int i = 0; i < weights.Length; i++)
                    {
                        if (!fit.Read(weights[i], out var weight))
                        {
                            ok = false;
                            break;
                        }
                        for (int j = 48 * i + 32; j < 48 * i + 48; j++)
                            candidate[j] = f[j].Times(weight, d);
                    }
                    if (ok && Certificate(candidate, d, route + " with scalar normalization") is { } hit)
                        return hit;
                    rationalFit = ok && d == 0;
                }

                // Avoid feeding accidental high-denominator approximations
                // or identical rational directions to repeated solves.
                if (solves > 0 && limit <= 4096 && (d is 0 or -1 || HasExtension(f, failed)))
                {
                    for (int axis = 0; axis < 3 && solves > 0; axis++)
                    {
                        if (failed >= 0 && failed != axis)
                            continue;
                        solves--;
                        if (Complete(f, ratios, weights, axis, d) is { } completed &&
                            Certificate(completed, d, route + " with exact leg completion") is { } result)
                            return result;
                    }
                }
                if (rationalFit)
                    break;
            }
        }
        return null;
    }

    private static bool HasExtension(Number[] f, int missing)
    {
        for (int i = 0; i < f.Length; i++)
            if (i / 16 % 3 != missing && !f[i].Value.B.IsZero)
                return true;
        return false;
    }

    private static bool NearlyReal(Complex[] x) =>
        x.All(z => Math.Abs(z.Imaginary) <= 1e-9 * Math.Max(1, Math.Abs(z.Real)));

    private readonly struct Fit(int d, int limit, double epsilon)
    {
        private readonly double root = Math.Sqrt(Math.Abs(d));

        internal bool Read(ReadOnlySpan<Complex> values, Span<Number> output)
        {
            for (int i = 0; i < values.Length; i++)
                if (!Read(values[i], out output[i]))
                    return false;
            return true;
        }

        internal bool Read(Complex z, out Number result)
        {
            result = default;
            double tolerance = epsilon * Math.Max(1, z.Magnitude);
            if (d >= 0 && Math.Abs(z.Imaginary) > tolerance)
                return false;
            if (Fraction(z.Real, tolerance, limit, out BigInteger a, out int q))
            {
                if (d >= 0 || Math.Abs(z.Imaginary) <= tolerance)
                {
                    result = new(new(a, 0), q);
                    return true;
                }
                if (!Fraction(z.Imaginary / root, tolerance / root, limit, out var b, out int r))
                    return false;
                result = Number.Create(a * r, b * q, (BigInteger)q * r);
                return true;
            }
            if (d <= 0)
                return false;

            // For a real quadratic embedding the two components overlap.
            // Bound the height of b and test (a + b sqrt(d)) / q directly.
            for (int den = 1; den <= Math.Min(limit, 64); den++)
            {
                double target = den * z.Real;
                for (int b = 1; b <= 96; b++)
                {
                    double h = b * root;
                    double n = Math.Round(target - h);
                    if (Math.Abs(target - h - n) <= den * tolerance)
                    {
                        result = Number.Create((BigInteger)n, b, den);
                        return true;
                    }
                    n = Math.Round(target + h);
                    if (Math.Abs(target + h - n) <= den * tolerance)
                    {
                        result = Number.Create((BigInteger)n, -b, den);
                        return true;
                    }
                }
            }
            return false;
        }

        // Test continued-fraction convergents in order of increasing denominator.
        private static bool Fraction(double x, double tolerance, int bound, out BigInteger p, out int q)
        {
            p = 0;
            q = 1;
            double nearest = Math.Round(x);
            if (Math.Abs(x - nearest) <= tolerance)
            {
                p = (BigInteger)nearest;
                return true;
            }
            double tail = 1 / (Math.Abs(x) - Math.Floor(Math.Abs(x)));
            int previous = 0;
            while (tail < bound + 1)
            {
                long next = previous + (long)tail * q;
                if (next > bound)
                    return false;
                previous = q;
                q = (int)next;
                double numerator = Math.Round(x * q);
                if (Math.Abs(x - numerator / q) <= tolerance)
                {
                    p = (BigInteger)numerator;
                    return true;
                }
                tail = 1 / (tail - Math.Floor(tail));
            }
            return false;
        }
    }
}

// Reuse the same GL(4,C)^3 frame selection as the complex search, without
// projecting the transformed candidate onto its real part.
internal static partial class LiveComplex
{
    internal static Complex[]? ReconstructionFrame(Complex[] x, bool products) => Frame(x, products);
}
