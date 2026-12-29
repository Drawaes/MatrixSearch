using System.Numerics;

// Solve the 256 x rank system from two integer legs, with 16 RHS.
// A unique solution modulo p supplies candidates for rational lifting.
internal static partial class LiveGauge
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

    private static int[]? Solve(int[][] v, int missing)
    {
        int rank = v.Length, n = rank + 16;
        int next = 16 * ((missing + 1) % 3), last = 16 * ((missing + 2) % 3);
        // Reduce one equation at a time. On a miss, the first inconsistent
        // equation ends this attempt without processing the other tensor rows.
        int[][] rows = new int[rank][];
        int pivots = 0;
        Span<int> row = stackalloc int[n];
        for (int r = 0; r < 256; r++)
        {
            row.Clear();
            int a = r / 16, b = r % 16;
            for (int i = 0; i < rank; i++)
                row[i] = (int)((long)v[i][next + a] * v[i][last + b] % Prime);
            if (a % 4 == b / 4)
                row[rank + (b % 4) * 4 + a / 4] = 1;

            int column = 0;
            for (; column < rank; column++)
            {
                long multiplier = row[column];
                if (multiplier == 0)
                    continue;
                if (rows[column] is not { } pivot)
                {
                    long inverse = (long)BigInteger.ModPow(multiplier, Prime - 2, Prime);
                    for (int k = column; k < n; k++)
                        row[k] = (int)(row[k] * inverse % Prime);
                    rows[column] = row.ToArray();
                    pivots++;
                    break;
                }
                for (int k = column + 1; k < n; k++)
                    row[k] = (int)((row[k] - multiplier * pivot[k]) % Prime);
                row[column] = 0;
            }
            if (column == rank && row[rank..].ContainsAnyExcept(0))
                return null;
        }
        if (pivots != rank)
            return null;
        for (int i = rank - 1; i >= 0; i--)
            for (int j = i + 1; j < rank; j++)
            {
                long multiplier = rows[i][j];
                if (multiplier == 0)
                    continue;
                for (int k = rank; k < n; k++)
                    rows[i][k] = (int)((rows[i][k] - multiplier * rows[j][k]) % Prime);
            }

        int[] result = new int[rank * 48];
        for (int i = 0; i < rank; i++)
        {
            var fractions = rows[i][rank..].Select(Lift).ToArray();
            if (fractions.Any(f => f.Denominator == 0))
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
            if (!Pack(coeff, 1, common, result.AsSpan(i * 48, 48)))
                return null;
        }
        return Exact(result) ? result : null;
    }
}
