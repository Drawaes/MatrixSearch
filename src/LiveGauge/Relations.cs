using System.Numerics;

internal static partial class LiveGauge
{
    private const int MaxHeight = 65536;

    // For a normalized leg x, a lattice vector has the form
    // (q, q round(M x_1) - M p_1, ..., q round(M x_k) - M p_k).
    // Use a few coordinates to propose q, then check every coordinate.
    // Fraction-free Gram-Schmidt follows src/RankLatticeLift.cs.
    internal static int Lattice(double[] x, double tolerance)
    {
        ArgumentNullException.ThrowIfNull(x);
        return Lattice(x.AsSpan(), tolerance);
    }

    private static int Lattice(ReadOnlySpan<double> x, double tolerance)
    {
        long m = (long)Math.Ceiling(1 / tolerance);
        Span<long> values = stackalloc long[4];
        int count = 0;
        foreach (double coordinate in x)
        {
            long value = (long)Math.Round(m * Math.Abs(coordinate));
            if (value <= 1 || value >= m - 1 || values[..count].Contains(value))
                continue;
            values[count++] = value;
            if (count == values.Length)
                break;
        }
        if (count == 0)
            return 1;
        int n = count + 1;
        var b = new BigInteger[n][];
        for (int i = 0; i < n; i++)
            b[i] = new BigInteger[n];
        b[0][0] = 1;
        for (int i = 1; i < n; i++)
        {
            b[0][i] = values[i - 1];
            b[i][i] = m;
        }
        var d = new BigInteger[n + 1];
        var l = new BigInteger[n, n];
        d[0] = 1;
        void GramRow(int i)
        {
            for (int j = 0; j <= i; j++)
            {
                BigInteger u = 0;
                for (int h = 0; h < n; h++)
                    u += b[i][h] * b[j][h];
                for (int h = 0; h < j; h++)
                {
                    u = d[h + 1] * u - l[i, h] * l[j, h];
                    if (h > 0)
                        u /= d[h]; // d[0] = 1.
                }
                if (i == j)
                    d[i + 1] = u;
                else
                    l[i, j] = u;
            }
        }
        GramRow(0);
        int k = 1;
        for (int steps = 0; k < n && steps < 512; steps++)
        {
            // The step reads only rows 0..k. A swap invalidates rows k-1
            // onward, so rebuild each row only when it reaches the front.
            GramRow(k);
            for (int j = k - 1; j >= 0; j--)
            {
                var den = d[j + 1];
                var t = l[k, j];
                if (t.IsZero)
                    continue;
                // Since den is positive, floor(den / 2) also tests 2 * |t| <= den.
                BigInteger half = den >> 1;
                if (BigInteger.Abs(t) <= half)
                    continue;
                BigInteger q = (t + (t.Sign > 0 ? half : -half)) / den;
                for (int h = 0; h < n; h++)
                    b[k][h] -= q * b[j][h];
                for (int h = 0; h < j; h++)
                    l[k, h] -= q * l[j, h];
                l[k, j] -= q * den;
            }
            if (4 * (d[k - 1] * d[k + 1] + l[k, k - 1] * l[k, k - 1]) >= 3 * d[k] * d[k])
                k++;
            else
            {
                (b[k], b[k - 1]) = (b[k - 1], b[k]);
                if (k == 1)
                    GramRow(0);
                else
                    k--;
            }
        }
        var result = BigInteger.Abs(b[0][0]);
        return result <= MaxHeight ? (int)result : 0;
    }

    private static (long P, int Q) Fraction(double value, double epsilon, int limit)
    {
        double x = Math.Abs(value), tail = x;
        long a = 0, b = 1, c = 1, d = 0;
        while (double.IsFinite(tail) && tail < 1e10)
        {
            long digit = (long)tail;
            long q = b + digit * d;
            if (q > limit)
                break;
            long p = a + digit * c;
            if (Math.Abs(x - (double)p / q) <= epsilon)
                return (Math.Sign(value) * p, (int)q);
            (a, b, c, d) = (c, d, p, q);
            tail = 1 / (tail - digit);
        }
        return (0, 0);
    }

    internal static int Height(ReadOnlySpan<double> ratios, double epsilon, ref int latticeBudget)
    {
        // Try cheap convergents first. A short simultaneous relation can fit
        // even when separate convergents have an excessive common denominator.
        int h = 1;
        foreach (double v in ratios)
        {
            int den = Fraction(v, epsilon, MaxHeight).Q;
            long lcm = (long)h / (long)BigInteger.GreatestCommonDivisor(h, den) * den;
            if (lcm is 0 or > MaxHeight)
            {
                h = 0;
                break;
            }
            h = (int)lcm;
        }
        static bool Fits(ReadOnlySpan<double> ratios, double epsilon, int q)
        {
            if (q <= 0)
                return false;
            foreach (double v in ratios)
                if (!(Math.Abs(v - Math.Round(q * v) / q) <= epsilon))
                    return false;
            return true;
        }
        if (Fits(ratios, epsilon, h))
            return h;
        if (latticeBudget == 0)
            return 0;
        // Count even a provable miss against the same per-candidate work limit.
        latticeBudget--;
        if (!MayFitTogether(ratios, epsilon))
            return 0;
        int q = Lattice(ratios, epsilon);
        return Fits(ratios, epsilon, q) ? q : 0;
    }

    // Any accepted normalized coordinate x satisfies |qx - p| <= q * epsilon
    // up to the rounding of p/q. Quantize x to a fraction with 32 bits and
    // allow a full extra unit for both roundings. Discarding the high word
    // removes p. Shifting by the tolerance turns the wraparound interval
    // about zero into [0, 2 * q * tolerance].
    internal static bool MayFitTogether(ReadOnlySpan<double> ratios, double epsilon)
    {
        // At 1e-7 the upper endpoint is at most 2 * 65536 * 431.
        // The filter loses selectivity at coarser tolerances.
        if (!Vector.IsHardwareAccelerated || !(epsilon > 0 && epsilon <= 1e-7))
            return true;

        const double scale = 1L << 32;
        uint margin = 1 + (uint)Math.Ceiling(epsilon * scale);
        Span<uint> samples = stackalloc uint[4];
        int n = 0;
        foreach (double v in ratios)
        {
            double x = Math.Abs(v);
            if (!(x > epsilon && x < 1 - epsilon))
                continue;
            uint fixedPoint = unchecked((uint)(long)Math.Round(x * scale));
            if (samples[..n].Contains(fixedPoint))
                continue;
            samples[n++] = fixedPoint;
            if (n == samples.Length)
                break;
        }
        if (n == 0)
            return true;
        samples[n..].Clear();
        var a = new Vector<uint>(unchecked(samples[0] + margin));
        var b = new Vector<uint>(unchecked(samples[1] + margin));
        var c = new Vector<uint>(unchecked(samples[2] + margin));
        var d = new Vector<uint>(unchecked(samples[3] + margin));
        var width = new Vector<uint>(2 * margin);
        var q = Vector<uint>.Indices + Vector<uint>.One;
        var step = new Vector<uint>((uint)Vector<uint>.Count);
        for (int i = 0; i < MaxHeight; i += Vector<uint>.Count, q += step)
        {
            var largest = Vector.Max(Vector.Max(q * a, q * b), Vector.Max(q * c, q * d));
            if (Vector.LessThanOrEqualAny(largest, q * width))
                return true;
        }
        return false;
    }

    // Distribute the reduced weight across the three legs. In particular,
    // a denominator can divide Scale^3 even if it does not divide Scale.
    private static bool Pack(ReadOnlySpan<int> term, BigInteger numerator, BigInteger denominator, Span<int> output)
    {
        if (numerator <= 0 || denominator <= 0)
            return false;
        var gcd = BigInteger.GreatestCommonDivisor(numerator, denominator);
        numerator /= gcd;
        denominator /= gcd;
        Span<int> peaks = stackalloc int[3];
        for (int i = 0; i < 3; i++)
        {
            int peak = 0;
            for (int j = 0; j < 16; j++)
                peak = Math.Max(peak, Math.Abs(term[16 * i + j]));
            if (peak == 0)
                return false;
            peaks[i] = peak;
        }
        Span<int> multipliers = [Scale, Scale, Scale];
        for (int k = 0; k < 3 && denominator > 1; k++)
        {
            int i = 0;
            for (int j = 1; j < 3; j++)
                if (peaks[j] > peaks[i])
                    i = j;
            int divisor = (int)BigInteger.GreatestCommonDivisor(Scale, denominator);
            denominator /= divisor;
            multipliers[i] /= divisor;
            peaks[i] = 0;
        }
        if (denominator != 1)
            return false;
        int carry = 0;
        long smallest = long.MaxValue;
        for (int i = 0; i < 3; i++)
        {
            long peak = 0;
            for (int j = 0; j < 16; j++)
            {
                int k = 16 * i + j;
                long v = (long)term[k] * multipliers[i];
                if (Math.Abs(v) > int.MaxValue)
                    return false;
                output[k] = (int)v;
                peak = Math.Max(peak, Math.Abs(v));
            }
            if (peak < smallest)
                (carry, smallest) = (i, peak);
        }
        if (smallest * numerator > int.MaxValue)
            return false;
        for (int j = 0; j < 16; j++)
            output[16 * carry + j] *= (int)numerator;
        return true;
    }
}
