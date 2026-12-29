using System.Numerics;

internal static partial class LiveBorder
{
    // The residual after removing epsilon^(d+1) has degree at most five.
    // For a primitive polynomial with leading coefficient a, every rational
    // root p/q gives an integer root y = a*p/q with |y| <= |a*f(0)|.
    // This avoids factoring potentially very large cleared denominators.
    internal static IEnumerable<(BigInteger P, BigInteger Q)> RationalRoots(BigInteger[] tail)
    {
        int first = Array.FindIndex(tail, v => !v.IsZero);
        if (first < 0)
        {
            yield return (1, 1); // all higher coefficients vanish
            yield break;
        }
        int last = Array.FindLastIndex(tail, v => !v.IsZero);
        if (first == last)
            yield break;
        var f = tail[first..(last + 1)];
        BigInteger content = f.Aggregate(BigInteger.GreatestCommonDivisor);
        BigInteger a = BigInteger.Abs(f[^1]) / content;
        BigInteger bound = a * BigInteger.Abs(f[0]) / content;
        // Replace f(x) by a^degree * f(y/a) / content.
        for (int i = 0; i < f.Length; i++)
            f[i] = f[i] / content * BigInteger.Pow(a, f.Length - 1 - i);
        foreach (BigInteger y in Brackets(f, bound))
        {
            if (y.IsZero || SignAt(f, y) != 0)
                continue;
            BigInteger gcd = BigInteger.GreatestCommonDivisor(y, a);
            yield return (y / gcd, a / gcd);
        }
    }

    private static int SignAt(BigInteger[] f, BigInteger x)
    {
        BigInteger y = f[^1];
        for (int i = f.Length - 2; i >= 0; i--)
            y = y * x + f[i];
        return y.Sign;
    }

    // Include both boundaries and the floor and ceiling of every real root
    // in the interval. Between consecutive derivative brackets more than one
    // unit apart, f is strictly monotone. Repeated roots are already bracketed.
    private static SortedSet<BigInteger> Brackets(BigInteger[] f, BigInteger bound)
    {
        if (f.Length == 1)
            return [-bound, bound];
        var derivative = new BigInteger[f.Length - 1];
        for (int i = 1; i < f.Length; i++)
            derivative[i - 1] = i * f[i];
        var result = Brackets(derivative, bound);
        var points = result.ToArray();
        for (int i = 1; i < points.Length; i++)
        {
            var lo = points[i - 1];
            var hi = points[i];
            int sign = SignAt(f, lo);
            if (sign == 0 || SignAt(f, hi) != -sign)
                continue;
            while (hi - lo > 1)
            {
                var mid = (lo + hi) >> 1;
                if (SignAt(f, mid) == sign)
                    lo = mid;
                else
                    hi = mid;
            }
            result.Add(lo);
            result.Add(hi);
        }
        return result;
    }
}
