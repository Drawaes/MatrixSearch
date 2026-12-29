internal static partial class RankGpu
{
    // Coefficients in ascending order. The empty polynomial represents zero.
    private static class CurvePolynomial
    {
        internal static int[] Trim(int[] a)
        {
            int n = a.Length;
            while (n > 0 && a[n - 1] == 0)
                n--;
            return n == a.Length ? a : a[..n];
        }

        private static int[] Multiply(int[] a, int[] b)
        {
            if (a.Length == 0 || b.Length == 0)
                return [];
            var c = new int[a.Length + b.Length - 1];
            for (int i = 0; i < a.Length; i++)
                for (int j = 0; j < b.Length; j++)
                    c[i + j] = Mod(c[i + j] + (long)a[i] * b[j], Prime);
            return Trim(c);
        }

        private static int[] Subtract(int[] a, int[] b)
        {
            int[] c = new int[Math.Max(a.Length, b.Length)];
            for (int i = 0; i < c.Length; i++)
                c[i] = Mod((i < a.Length ? a[i] : 0) - (i < b.Length ? b[i] : 0), Prime);
            return Trim(c);
        }

        private static int[] Remainder(int[] a, int[] b)
        {
            if (a.Length < b.Length)
                return a;
            if (b.Length == 1)
                return [];
            var c = (int[])a.Clone();
            int inv = b[^1] == 1 ? 1 : Inverse(b[^1]);
            for (int i = c.Length - b.Length; i >= 0; i--)
            {
                int m = Mod((long)c[i + b.Length - 1] * inv, Prime);
                for (int j = 0; j < b.Length; j++)
                    c[i + j] = Mod(c[i + j] - (long)m * b[j], Prime);
            }
            return Trim(c);
        }

        internal static int[] Gcd(int[] a, int[] b)
        {
            while (b.Length > 0)
                (a, b) = (b, Remainder(a, b));
            if (a.Length == 0 || a[^1] == 1)
                return a;
            int inv = Inverse(a[^1]);
            return Array.ConvertAll(a, c => Mod((long)c * inv, Prime));
        }

        private static int[] Power(int[] a, int n, int[] f)
        {
            int[] v = [1];
            for (; n > 0; n >>= 1)
            {
                if ((n & 1) != 0)
                    v = Remainder(Multiply(v, a), f);
                a = Remainder(Multiply(a, a), f);
            }
            return v;
        }

        // Intersect with x^p-x, then split its distinct linear factors by
        // quadratic character. A shift hitting a root belongs to neither sign.
        internal static void Roots(int[] f, HashSet<int> roots)
        {
            if (f.Length > 2)
                f = Gcd(f, Subtract(Power([0, 1], Prime, f), [0, 1]));
            Split(f, roots);
        }

        private static void Split(int[] f, HashSet<int> roots)
        {
            if (f.Length <= 1)
                return;
            if (f.Length == 2)
            {
                roots.Add(Mod(-(long)f[0] * Inverse(f[1]), Prime));
                return;
            }
            for (int shift = 0; shift < Prime; shift++)
            {
                int[] sign = Power([shift, 1], (Prime - 1) / 2, f);
                var left = Gcd(f, Subtract(sign, [1]));
                var right = Gcd(f, Subtract(sign, [Prime - 1]));
                if (left.Length == f.Length || right.Length == f.Length)
                    continue;
                if (left.Length + right.Length == f.Length)
                    roots.Add(Mod(-shift, Prime));
                Split(left, roots);
                Split(right, roots);
                return;
            }
            throw new InvalidOperationException("Could not separate field roots");
        }

        // Clear denominators separately for each 2x2 minor. Check every
        // nonzero row pair because a fixed pivot can vanish at the desired step.
        internal static int[] Minors((int[] Top, int[] Bottom)[] c, int a, int b)
        {
            int[] g = [];
            for (int i = 0; i < 16; i++)
            {
                var x = c[a + i];
                var y = c[b + i];
                if (x.Top.Length == 0 && y.Top.Length == 0)
                    continue;
                for (int j = i + 1; j < 16; j++)
                {
                    var u = c[a + j];
                    var v = c[b + j];
                    if ((x.Top.Length == 0 || v.Top.Length == 0) && (y.Top.Length == 0 || u.Top.Length == 0))
                        continue;
                    int[] left = Multiply(Multiply(x.Top, v.Top), Multiply(y.Bottom, u.Bottom));
                    int[] right = Multiply(Multiply(y.Top, u.Top), Multiply(x.Bottom, v.Bottom));
                    g = Gcd(g, Subtract(left, right));
                    if (g.Length == 1)
                        return g;
                }
            }
            return g;
        }
    }

    private static HashSet<int> ReductionSteps((int[] Top, int[] Bottom)[] curves, int[] active, ref CurveStats stats)
    {
        var c = curves.Select(x => (Top: CurvePolynomial.Trim(x.Top), x.Bottom)).ToArray();
        HashSet<int> vanish = [], merge = [];
        long pairs = 0;
        foreach (int a in active)
        {
            for (int l = 0; l < Width; l += 16)
            {
                int[] g = [];
                for (int i = 0; i < 16 && g.Length != 1; i++)
                    g = CurvePolynomial.Gcd(g, c[a + l + i].Top);
                CurvePolynomial.Roots(g, vanish);
            }
            for (int b = 0; b < c.Length; b += Width)
            {
                if (a == b || (b < a && Array.BinarySearch(active, b) >= 0))
                    continue;
                pairs++;
                var x = CurvePolynomial.Minors(c, a, b);
                var y = CurvePolynomial.Minors(c, a + 16, b + 16);
                if (x.Length == 1 && y.Length == 1)
                    continue;
                var z = CurvePolynomial.Minors(c, a + 32, b + 32);
                CurvePolynomial.Roots(CurvePolynomial.Gcd(x, y), merge);
                CurvePolynomial.Roots(CurvePolynomial.Gcd(x, z), merge);
                CurvePolynomial.Roots(CurvePolynomial.Gcd(y, z), merge);
            }
        }
        vanish.Remove(0);
        merge.Remove(0);
        stats = stats with
        {
            VanishingSteps = stats.VanishingSteps + vanish.Count,
            MergeSteps = stats.MergeSteps + merge.Count,
            PolynomialPairs = stats.PolynomialPairs + pairs
        };
        vanish.UnionWith(merge);
        return vanish;
    }

    // The separate coefficients may be outside the rational bounds even
    // when their merged sum lifts. Only try pairs involving the failed term.
    private static int[]? MergeBeforeLift(int[] field, int failed)
    {
        static int Ratio(int[] f, int a, int b)
        {
            int ratio = 0;
            for (int i = 0; i < 16; i++)
            {
                int x = Mod(f[a + i], Prime), y = Mod(f[b + i], Prime);
                if ((x == 0) != (y == 0))
                    return 0;
                if (x == 0)
                    continue;
                if (ratio == 0)
                    ratio = Mod((long)y * Inverse(x), Prime);
                else if (Mod((long)x * ratio, Prime) != y)
                    return 0;
            }
            return ratio;
        }
        for (int other = 0; other < field.Length; other += Width)
        {
            if (other == failed)
                continue;
            for (int direction = 0; direction < 2; direction++)
                for (int leg = 0; leg < 3; leg++)
                {
                    int a = direction == 0 ? failed : other, b = direction == 0 ? other : failed;
                    int u = 16 * leg, v = 16 * ((leg + 1) % 3), w = 16 * ((leg + 2) % 3);
                    int x = Ratio(field, a + u, b + u);
                    if (x == 0)
                        continue;
                    int y = Ratio(field, a + v, b + v);
                    if (y == 0)
                        continue;
                    int scale = Mod((long)x * y, Prime);
                    int[] merged = (int[])field.Clone();
                    for (int k = 0; k < 16; k++)
                        merged[a + w + k] = Mod(merged[a + w + k] + (long)scale * field[b + w + k], Prime);
                    int[] lifted = new int[field.Length - Width];
                    bool rescaled = false, ok = true;
                    int n = 0;
                    for (int i = 0; i < merged.Length; i += Width)
                    {
                        if (i == b)
                            continue;
                        if (!LiftCurveTerm(merged.AsSpan(i, Width), lifted.AsSpan(n, Width), ref rescaled))
                        {
                            ok = false;
                            break;
                        }
                        if (lifted.AsSpan(n, Width).ContainsAnyExcept(0))
                            n += Width;
                    }
                    if (!ok || n < 34 * Width)
                        continue;
                    var result = lifted[..n];
                    if (CurveCrossCheck(result) && Exact(result))
                        return result;
                }
        }
        return null;
    }

    // Rational endpoints use denominator Scale. The product of two leg
    // ratios and a coefficient may exceed Int64 even for small fractions.
    private static int[]? RationalMerge(int[] f)
    {
        for (int a = 0; a < f.Length; a += Width)
            for (int b = 0; b < f.Length; b += Width)
            {
                if (a == b)
                    continue;
                for (int l = 0; l < 3; l++)
                {
                    int u = 16 * l, v = 16 * ((l + 1) % 3), w = 16 * ((l + 2) % 3);
                    if (!ParallelLeg(f, a + u, b + u, out int x, out int y) ||
                       !ParallelLeg(f, a + v, b + v, out int z, out int t))
                        continue;
                    var g = (int[])f.Clone();
                    Int128 den = (Int128)y * t;
                    bool ok = true;
                    for (int k = 0; k < 16; k++)
                    {
                        Int128 d = (Int128)x * z * f[b + w + k];
                        Int128 value = g[a + w + k] + d / den;
                        if (d % den != 0 || value < -64L * Scale || value > 64L * Scale)
                        {
                            ok = false;
                            break;
                        }
                        g[a + w + k] = (int)value;
                    }
                    if (!ok)
                        continue;
                    int[] reduced = g.Chunk(Width).Where((term, i) => i != b / Width && HasProducts(term)).SelectMany(t => t).ToArray();
                    if (Exact(reduced))
                        return reduced;
                }
            }
        return null;
    }
}
