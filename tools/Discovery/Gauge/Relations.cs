using System.Numerics;

internal static class Relations
{
    // For a normalized leg x, a lattice vector has the form
    // (q, q round(M x_1) - M p_1, ..., q round(M x_k) - M p_k).
    // Use a few coordinates to propose q, then check every coordinate.
    // Fraction-free Gram-Schmidt follows src/RankLatticeLift.cs.
    private static int Lattice(double[] x, double tolerance)
    {
        long m = (long)Math.Ceiling(1 / tolerance);
        long[] values = x.Select(a => (long)Math.Round(m * Math.Abs(a)))
            .Where(z => z > 1 && z < m - 1).Distinct().Take(4).ToArray();
        int n = values.Length + 1;
        if (n == 1)
            return 1;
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
                    for (int h = 0; h < n; h++)
                        u += b[i][h] * b[j][h];
                    for (int h = 0; h < j; h++)
                        u = (d[h + 1] * u - l[i, h] * l[j, h]) / d[h];
                    if (i == j)
                        d[i + 1] = u;
                    else
                        l[i, j] = u;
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
                if (2 * BigInteger.Abs(t) <= den)
                    continue;
                BigInteger q = (t + t.Sign * (den / 2)) / den;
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

    public static int Height(double[] x, double epsilon, out bool usedLll, bool lattice = true)
    {
        int q = lattice ? Lattice(x, epsilon) : 0;
        bool Fits(int h) => h > 0 && x.All(v => Math.Abs(v - Math.Round(h * v) / h) <= epsilon);
        usedLll = q > 1 && Fits(q);
        if (usedLll || q == 1 && Fits(1))
            return q;
        // Coordinates omitted from the small lattice may require extra factors.
        int h = 1;
        foreach (double v in x)
        {
            int den = Fraction(v, epsilon, 65536).Q;
            if (den == 0)
                return 0;
            long lcm = (long)h / (long)BigInteger.GreatestCommonDivisor(h, den) * den;
            if (lcm > 65536)
                return 0;
            h = (int)lcm;
        }
        return Fits(h) ? h : 0;
    }

    public static Certificate? Recover(double[] x, double epsilon, out int legs, out int lll, out string method, bool lattice)
    {
        legs = lll = 0;
        method = "miss";
        var terms = new List<Product>();
        var integers = new List<int[]>();
        int failed = -1;
        foreach (var t in x.Chunk(48))
        {
            int[] coeff = new int[48];
            double weight = 1;
            long divisor = 1;
            for (int i = 0; i < 48; i += 16)
            {
                if (failed == i / 16)
                    continue;
                double[] leg = t[i..(i + 16)];
                double peak = leg.Max(Math.Abs);
                if (!(peak > 0 && double.IsFinite(peak)))
                    return null;
                double[] ratios = leg.Select(a => a / peak).ToArray();
                int q = Height(ratios, epsilon, out bool used, lattice);
                if (q == 0)
                {
                    if (failed >= 0)
                        return null;
                    failed = i / 16;
                    continue;
                }
                if (used)
                    lll++;
                legs++;
                weight *= peak;
                divisor *= q;
                for (int j = 0; j < 16; j++)
                    coeff[i + j] = (int)Math.Round(q * ratios[j]);
            }
            integers.Add(coeff);
            var (p, den) = Fraction(weight, epsilon * Math.Max(weight, 1), 1000000);
            if (p != 0)
                terms.Add(new Product(coeff, p, (BigInteger)den * divisor));
        }
        if (failed < 0 && terms.Count == integers.Count)
        {
            var result = new Certificate(terms.ToArray());
            if (result.Exact())
            {
                method = "weights";
                return result;
            }
        }
        var data = integers.ToArray();
        for (int i = 0; i < 3; i++)
        {
            if (failed >= 0 && i != failed)
                continue;
            if (Completion.Solve(data, i) is { } hit)
            {
                method = $"solve{i}";
                return hit;
            }
        }
        return null;
    }
}
