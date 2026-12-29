using System.Numerics;

internal static partial class LiveReconstruction
{
    // Solve for all sixteen outputs at once, reducing coefficients in
    // F_p[T]/(T^2-d). A non-unit pivot makes the attempt inconclusive.
    private const long Prime = (1L << 61) - 1;
    private const long LiftBound = (1L << 30) - 1;

    private readonly record struct Residue(long A, long B)
    {
        internal Residue Times(Residue y, int d)
        {
            Int128 a = (Int128)A * y.A;
            if (B == 0 && y.B == 0)
                return new((long)(a % Prime), 0);
            // |d| <= 13 and each input has magnitude < 2^61.
            return new((long)((a + (Int128)d * B * y.B) % Prime),
                (long)(((Int128)A * y.B + (Int128)B * y.A) % Prime));
        }

        internal Residue Minus(Residue y) => new((A - y.A) % Prime, (B - y.B) % Prime);

        internal Residue Inverse(int d)
        {
            var conjugate = new Residue(A, -B);
            long norm = Times(conjugate, d).A;
            if (norm == 0)
                return default;
            return conjugate.Times(new((long)BigInteger.ModPow(norm, Prime - 2, Prime), 0), d);
        }
    }

    private static bool LiftFraction(long residue, out long numerator, out long denominator)
    {
        long a = Prime, b = residue < 0 ? residue + Prime : residue, c = 0, e = 1;
        while (b > LiftBound)
        {
            long q = a / b;
            (a, b) = (b, a - q * b);
            (c, e) = (e, c - q * e);
        }
        numerator = b * Math.Sign(e);
        denominator = Math.Abs(e);
        return denominator is > 0 and <= LiftBound;
    }

    private static Number[]? Complete(Number[] f, Complex[] ratios, Complex[] weights, int missing, int d)
    {
        int rank = weights.Length, width = rank + 16;
        int first = (missing + 1) % 3, second = (missing + 2) % 3;
        var data = new Residue[f.Length];
        var inverses = new Dictionary<BigInteger, long> { [1] = 1 };
        for (int i = 0; i < f.Length; i++)
        {
            if (i / 16 % 3 == missing || f[i].Value == default)
                continue;
            if (!inverses.TryGetValue(f[i].Den, out long inverse))
            {
                inverse = (long)BigInteger.ModPow(f[i].Den, Prime - 2, Prime);
                if (inverse == 0)
                    return null;
                inverses[f[i].Den] = inverse;
            }
            var z = f[i].Value;
            data[i] = new Residue((long)(z.A % Prime), (long)(z.B % Prime)).Times(new(inverse, 0), d);
        }

        var rows = new Residue[rank][];
        Span<Residue> row = stackalloc Residue[width];
        int pivots = 0;
        for (int r = 0; r < 256 && pivots < rank; r++)
        {
            int a = r / 16, b = r % 16;
            row.Clear();
            for (int t = 0; t < rank; t++)
                row[t] = data[48 * t + 16 * first + a].Times(data[48 * t + 16 * second + b], d);
            if (a % 4 == b / 4)
                row[rank + 4 * (b % 4) + a / 4] = new(1, 0);
            int col = 0;
            for (; col < rank; col++)
            {
                Residue factor = row[col];
                if (factor == default)
                    continue;
                if (rows[col] is not { } pivot)
                {
                    var inv = factor.Inverse(d);
                    if (inv == default)
                        return null;
                    for (int j = col; j < width; j++)
                        row[j] = row[j].Times(inv, d);
                    rows[col] = row.ToArray();
                    pivots++;
                    break;
                }
                row[col] = default;
                for (int j = col + 1; j < width; j++)
                    if (pivot[j] != default)
                        row[j] = row[j].Minus(factor.Times(pivot[j], d));
            }
            if (col == rank && row[rank..].ContainsAnyExcept(default(Residue)))
                return null;
        }
        if (pivots < rank)
            return null;

        var result = (Number[])f.Clone();
        Complex root = Complex.Sqrt(d);
        for (int i = rank - 1; i >= 0; i--)
        {
            for (int j = i + 1; j < rank; j++)
            {
                Residue factor = rows[i][j];
                if (factor == default)
                    continue;
                for (int k = rank; k < width; k++)
                    rows[i][k] = rows[i][k].Minus(factor.Times(rows[j][k], d));
            }
            for (int k = 0; k < 16; k++)
            {
                Residue z = rows[i][rank + k];
                if (!LiftFraction(z.A, out long a, out long q) || !LiftFraction(z.B, out long b, out long r))
                    return null;
                var value = Number.Create(a * r, b * q, q * r);
                int pos = 48 * i + 16 * missing + k;
                // Stay local to the supplied fit. The caller verifies the
                // reconstructed leg against all rows over the number field.
                double error = (value.Approximate(root) - ratios[pos] * weights[i]).Magnitude;
                if (!(error <= .01 * weights[i].Magnitude))
                    return null;
                result[pos] = value;
            }
        }
        return result;
    }
}
