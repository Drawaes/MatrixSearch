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

    private static bool Solve(ReadOnlySpan<int> terms, int missing, Span<int> result)
    {
        int rank = terms.Length / 48, n = rank + 16;
        int next = 16 * ((missing + 1) % 3), last = 16 * ((missing + 2) % 3);
        // One row per pivot, at most 48 * 64 integers. Ignore its contents
        // until the pivot has been installed.
        Span<int> rows = stackalloc int[rank * n];
        ulong pivots = 0;
        Span<int> row = stackalloc int[n];
        for (int r = 0; r < 256; r++)
        {
            row[rank..].Clear();
            int a = r / 16, b = r % 16;
            for (int i = 0; i < rank; i++)
                row[i] = (int)((long)terms[48 * i + next + a] * terms[48 * i + last + b] % Prime);
            if (a % 4 == b / 4)
                row[rank + (b % 4) * 4 + a / 4] = 1;

            int column = 0;
            for (; column < rank; column++)
            {
                long multiplier = row[column];
                if (multiplier == 0)
                    continue;
                var pivot = rows.Slice(column * n, n);
                if ((pivots & (1UL << column)) == 0)
                {
                    long inverse = (long)BigInteger.ModPow(multiplier, Prime - 2, Prime);
                    for (int k = column; k < n; k++)
                        pivot[k] = (int)(row[k] * inverse % Prime);
                    pivots |= 1UL << column;
                    break;
                }
                for (int k = column + 1; k < n; k++)
                    row[k] = (int)((row[k] - multiplier * pivot[k]) % Prime);
            }
            if (column == rank && row[rank..].ContainsAnyExcept(0))
                return false;
        }
        if (BitOperations.PopCount(pivots) != rank)
            return false;
        for (int i = rank - 1; i >= 0; i--)
        {
            var current = rows.Slice(i * n, n);
            for (int j = i + 1; j < rank; j++)
            {
                long multiplier = current[j];
                if (multiplier == 0)
                    continue;
                var pivot = rows.Slice(j * n, n);
                for (int k = rank; k < n; k++)
                    current[k] = (int)((current[k] - multiplier * pivot[k]) % Prime);
            }
        }

        Span<(int Numerator, int Denominator)> fractions = stackalloc (int, int)[16];
        Span<int> coeff = stackalloc int[48];
        for (int i = 0; i < rank; i++)
        {
            BigInteger common = 1;
            for (int j = 0; j < 16; j++)
            {
                fractions[j] = Lift(rows[i * n + rank + j]);
                int q = fractions[j].Denominator;
                if (q == 0)
                    return false;
                common *= q / BigInteger.GreatestCommonDivisor(common, q);
            }
            terms.Slice(i * 48, 48).CopyTo(coeff);
            for (int j = 0; j < 16; j++)
            {
                var (p, q) = fractions[j];
                BigInteger z = common / q * p;
                if (BigInteger.Abs(z) > int.MaxValue)
                    return false;
                coeff[16 * missing + j] = (int)z;
            }
            if (!Pack(coeff, 1, common, result.Slice(i * 48, 48)))
                return false;
        }
        return Exact(result);
    }
}
