using System.Numerics;

// Solve the 256 x rank system from two integer legs, with 16 RHS.
// A unique solution modulo p supplies candidates for rational lifting.
internal static class Completion
{
    private const int Prime = 2147483647;

    private static (int Numerator, int Denominator) Lift(int residue)
    {
        long a = Prime, b = residue < 0 ? Prime + residue : residue, c = 0, d = 1;
        while (b > 32767)
        {
            long q = a / b;
            (a, b, c, d) = (b, a - q * b, d, c - q * d);
        }
        if (Math.Abs(d) > 32767)
            return default;
        return ((int)b * Math.Sign(d), (int)Math.Abs(d));
    }

    public static Certificate? Solve(int[][] v, int missing)
    {
        int rank = v.Length, n = rank + 16;
        int next = 16 * ((missing + 1) % 3), last = 16 * ((missing + 2) % 3);
        int[][] rows = new int[256][];
        for (int r = 0; r < 256; r++)
        {
            int[] row = rows[r] = new int[n];
            int a = r / 16, b = r % 16;
            for (int i = 0; i < rank; i++)
                row[i] = (int)((long)v[i][next + a] * v[i][last + b] % Prime);
            if (a % 4 == b / 4)
                row[rank + (b % 4) * 4 + a / 4] = 1;
        }
        for (int i = 0; i < rank; i++)
        {
            int r = i;
            while (r < 256 && rows[r][i] == 0)
                r++;
            if (r == 256)
                return null;
            (rows[r], rows[i]) = (rows[i], rows[r]);
            var top = rows[i];
            long inverse = (long)BigInteger.ModPow(top[i], Prime - 2, Prime);
            for (int k = i; k < n; k++)
                top[k] = (int)(top[k] * inverse % Prime);
            for (int j = 0; j < 256; j++)
            {
                var row = rows[j];
                long multiplier = row[i];
                if (i == j || multiplier == 0)
                    continue;
                for (int k = i; k < n; k++)
                    row[k] = (int)((row[k] - multiplier * top[k]) % Prime);
            }
        }
        for (int j = rank; j < 256; j++)
            for (int k = rank; k < n; k++)
                if (rows[j][k] != 0)
                    return null;

        Product[] products = new Product[rank];
        for (int i = 0; i < rank; i++)
        {
            var fractions = rows[i][rank..].Select(Lift).ToArray();
            if (fractions.Any(f => f.Denominator == 0) || fractions.All(f => f.Numerator == 0))
                return null;
            BigInteger common = 1;
            foreach (var (_, q) in fractions)
                common *= q / BigInteger.GreatestCommonDivisor(common, q);
            var coeff = (int[])v[i].Clone();
            for (int j = 0; j < 16; j++)
            {
                var (p, q) = fractions[j];
                BigInteger z = common / q * p;
                if (BigInteger.Abs(z) > int.MaxValue)
                    return null;
                coeff[16 * missing + j] = (int)z;
            }
            products[i] = new Product(coeff, 1, common);
        }
        var certificate = new Certificate(products);
        return certificate.Exact() ? certificate : null;
    }
}
