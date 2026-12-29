using System.Numerics;

internal static partial class LiveGauge
{
    // For a normalized leg x, a lattice vector has the form
    // (q, q round(M x_1) - M p_1, ..., q round(M x_k) - M p_k).
    // Use a few coordinates to propose q, then check every coordinate.
    // Fraction-free Gram-Schmidt follows src/RankLatticeLift.cs.
    internal static int Lattice(double[] x, double tolerance)
    {
        long m = (long)Math.Ceiling(1 / tolerance);
        long[] values = x.Select(a => (long)Math.Round(m * Math.Abs(a)))
            .Where(z => z > 1 && z < m - 1).Distinct().Take(4).ToArray();
        int n = values.Length + 1;
        if (n == 1) return 1;
        BigInteger[][] b = Enumerable.Range(0, n).Select(_ => new BigInteger[n]).ToArray();
        b[0][0] = 1;
        for (int i = 1; i < n; i++)
        {
            b[0][i] = values[i - 1];
            b[i][i] = m;
        }
        var d = new BigInteger[n + 1];
        var l = new BigInteger[n, n];
        d[0] = 1;
        void Gram(int low)
        {
            for (int i = low; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                BigInteger u = 0;
                for (int h = 0; h < n; h++) u += b[i][h] * b[j][h];
                for (int h = 0; h < j; h++) u = (d[h + 1] * u - l[i, h] * l[j, h]) / d[h];
                if (i == j) d[i + 1] = u;
                else l[i, j] = u;
            }
        }
        Gram(0);
        int k = 1;
        for (int steps = 0; k < n && steps < 512; steps++)
        {
            for (int j = k - 1; j >= 0; j--)
            {
                var den = d[j + 1];
                var t = l[k, j];
                if (2 * BigInteger.Abs(t) <= den) continue;
                BigInteger q = (t + t.Sign * (den / 2)) / den;
                for (int h = 0; h < n; h++) b[k][h] -= q * b[j][h];
                for (int h = 0; h < j; h++) l[k, h] -= q * l[j, h];
                l[k, j] -= q * den;
            }
            if (4 * (d[k - 1] * d[k + 1] + l[k, k - 1] * l[k, k - 1]) >= 3 * d[k] * d[k])
                k++;
            else
            {
                (b[k], b[k - 1]) = (b[k - 1], b[k]);
                Gram(k - 1);
                k = Math.Max(1, k - 1);
            }
        }
        var result = BigInteger.Abs(b[0][0]);
        return result <= 65536 ? (int)result : 0;
    }

    private static (long P, int Q) Fraction(double value, double epsilon, int limit)
    {
        double x = Math.Abs(value), tail = x;
        long a = 0, b = 1, c = 1, d = 0;
        while (double.IsFinite(tail) && tail < 1e10)
        {
            long digit = (long)tail;
            long q = b + digit * d;
            if (q > limit) break;
            long p = a + digit * c;
            if (Math.Abs(x - (double)p / q) <= epsilon) return (Math.Sign(value) * p, (int)q);
            (a, b, c, d) = (c, d, p, q);
            tail = 1 / (tail - digit);
        }
        return (0, 0);
    }

    internal static int Height(double[] ratios, double epsilon, ref int latticeBudget)
    {
        // Try cheap convergents first. A short simultaneous relation can fit
        // even when separate convergents have an excessive common denominator.
        int h = 1;
        foreach (double v in ratios)
        {
            int den = Fraction(v, epsilon, 65536).Q;
            long lcm = (long)h / (long)BigInteger.GreatestCommonDivisor(h, den) * den;
            if (lcm is 0 or > 65536)
            {
                h = 0;
                break;
            }
            h = (int)lcm;
        }
        bool Fits(int q) => q > 0 && ratios.All(v => Math.Abs(v - Math.Round(q * v) / q) <= epsilon);
        if (Fits(h)) return h;
        if (latticeBudget == 0) return 0;
        latticeBudget--;
        int q = Lattice(ratios, epsilon);
        return Fits(q) ? q : 0;
    }

    // Distribute the reduced weight across the three legs. In particular,
    // a denominator can divide Scale^3 even if it does not divide Scale.
    private static bool Pack(int[] term, BigInteger numerator, BigInteger denominator, Span<int> output)
    {
        if (numerator <= 0 || denominator <= 0) return false;
        var gcd = BigInteger.GreatestCommonDivisor(numerator, denominator);
        numerator /= gcd;
        denominator /= gcd;
        Span<int> peaks = stackalloc int[3];
        for (int i = 0; i < 3; i++)
        {
            int peak = 0;
            for (int j = 0; j < 16; j++) peak = Math.Max(peak, Math.Abs(term[16 * i + j]));
            if (peak == 0) return false;
            peaks[i] = peak;
        }
        Span<int> multipliers = [Scale, Scale, Scale];
        for (int k = 0; k < 3 && denominator > 1; k++)
        {
            int i = 0;
            for (int j = 1; j < 3; j++)
                if (peaks[j] > peaks[i]) i = j;
            int divisor = (int)BigInteger.GreatestCommonDivisor(Scale, denominator);
            denominator /= divisor;
            multipliers[i] /= divisor;
            peaks[i] = 0;
        }
        if (denominator != 1) return false;
        int carry = 0;
        long smallest = long.MaxValue;
        for (int i = 0; i < 3; i++)
        {
            long peak = 0;
            for (int j = 0; j < 16; j++)
            {
                int k = 16 * i + j;
                long v = (long)term[k] * multipliers[i];
                if (Math.Abs(v) > int.MaxValue) return false;
                output[k] = (int)v;
                peak = Math.Max(peak, Math.Abs(v));
            }
            if (peak < smallest) (carry, smallest) = (i, peak);
        }
        if (smallest * numerator > int.MaxValue) return false;
        for (int j = 0; j < 16; j++) output[16 * carry + j] *= (int)numerator;
        return true;
    }
}
