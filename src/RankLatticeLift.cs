using System.Numerics;

internal static partial class RankGpu
{
    internal static BigInteger Canon(BigInteger v, BigInteger m) => (v % m + m) % m;
    private static BigInteger UnitInverse(BigInteger x, BigInteger m, int p) =>
        BigInteger.ModPow(Canon(x, m), m - m / p - 1, m);

    // Integer LLL with fraction-free Gram-Schmidt. Coordinates with
    // repeated normalized residues are folded together before reduction.
    private static BigInteger[]? ShortLeg(BigInteger[] x, BigInteger m, int p, out BigInteger multiplier)
    {
        multiplier = 0;
        int first = Array.FindIndex(x, v => v % p != 0);
        if (first < 0)
            return null;
        BigInteger inv = UnitInverse(x[first], m, p);
        var val = x.Select(z => Canon(z * inv, m)).Select(z => 2 * z > m ? z - m : z).ToArray();
        var distinct = val.Select(BigInteger.Abs).Where(v => v > 1).Distinct().ToArray();
        int n = distinct.Length + 1;
        BigInteger[][] b = Enumerable.Range(0, n).Select(_ => new BigInteger[n]).ToArray();
        b[0][0] = 1;
        for (int j = 1; j < n; j++)
        {
            b[0][j] = distinct[j - 1];
            b[j][j] = m;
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
        int k = 1, steps = 0;
        while (k < n)
        {
            if (++steps > 2048)
                return null;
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
            {
                k++;
                continue;
            }
            (b[k], b[k - 1]) = (b[k - 1], b[k]);
            Gram(k - 1);
            k = Math.Max(1, k - 1);
        }
        foreach (var v in b)
        {
            if (v[0] % p == 0)
                continue;
            var row = val.Select(z => z.IsZero ? BigInteger.Zero : z.Sign * v[BigInteger.Abs(z) == 1 ? 0 : Array.IndexOf(distinct, BigInteger.Abs(z)) + 1]).ToArray();
            if (row.Any(y => BigInteger.Abs(y) > 65536))
                continue;
            var scalar = Canon(x[first] * UnitInverse(v[0], m, p), m);
            if (row.Where((t, i) => Canon(scalar * t - x[i], m) != 0).Any())
                continue;
            multiplier = scalar;
            return row;
        }
        return null;
    }

    private static int[]? RebuildLattice(BigInteger[] x, int p, BigInteger m)
    {
        var y = new int[x.Length];
        for (int t = 0; t < x.Length; t += Width)
        {
            var legs = new BigInteger[3][];
            BigInteger scalar = 1;
            for (int a = 0; a < 3; a++)
            {
                var v = ShortLeg(x.AsSpan(t + a * 16, 16).ToArray(), m, p, out var s);
                if (v == null)
                    return null;
                legs[a] = v;
                scalar = scalar * s % m;
            }
            BigInteger num = scalar, den = 1, r = m, q = 0;
            while (2 * num * num > m)
            {
                if (num == 0)
                    return null;
                var step = r / num;
                (r, num) = (num, r - step * num);
                (q, den) = (den, q - step * den);
            }
            if (den < 0)
            {
                num = -num;
                den = -den;
            }
            if (num == 0 || den <= 0 || den % p == 0 || Canon(num - den * scalar, m) != 0)
                return null;
            int[] peak = legs.Select(v => (int)v.Max(BigInteger.Abs)).ToArray();
            int carry = Array.IndexOf(peak, peak.Min());
            for (int a = 0; a < 3; a++)
            {
                var part = BigInteger.GreatestCommonDivisor(den, Scale);
                den /= part;
                var factor = Scale / part * (a == carry ? num : 1);
                if (BigInteger.Abs(factor) * peak[a] > 64L * Scale)
                    return null;
                for (int j = 0; j < 16; j++)
                    y[t + 16 * a + j] = (int)(factor * legs[a][j]);
            }
            if (den != 1)
                return null;
        }
        return HasProducts(y) && Exact(y) ? y : null;
    }

    private static int[]? DeepLift(int[] start, int p, int modulus, int depth, ref int power, Action<string>? publish = null)
    {
        BigInteger m = modulus;
        var x = Array.ConvertAll(start, v => (BigInteger)v);
        var baseField = Array.ConvertAll(start, v => v % p);
        while (true)
        {
            power = Math.Max(power, depth);
            if (depth >= 32 || depth % 8 == 0)
            {
                var answer = RebuildLattice(x, p, m);
                if (answer != null)
                    return answer;
                var framed = PrimeFrame(x, p, m);
                answer = RebuildLattice(framed, p, m);
                if (answer != null)
                    return answer;
                if (publish != null && (RecoverPrime(x, p, m) ?? RecoverPrime(framed, p, m)) is { } json)
                {
                    publish(json);
                    publish = null;
                }
                if (depth >= 32)
                    return null;
            }
            // Give free coordinates the next digit of a small rational
            // approximation. Setting every free digit to zero can destroy
            // an otherwise stable fractional branch. Solve for the rest.
            var guesses = new Dictionary<BigInteger, BigInteger>();
            for (int i = 0; i < x.Length; i++)
            {
                BigInteger value = x[i];
                if (value.IsZero)
                    continue;
                if (!guesses.TryGetValue(value, out var guess))
                {
                    BigInteger a = m, b = value, u = 0, v = 1;
                    while (2 * b * b > m)
                    {
                        var t = a / b;
                        (a, b) = (b, a - t * b);
                        (u, v) = (v, u - t * v);
                    }
                    guess = value;
                    if (v % p != 0 && BigInteger.Abs(v) <= 65536 && BigInteger.Abs(b) <= 65536)
                    {
                        var next = Canon(b * UnitInverse(v, m * p, p), m * p);
                        if (next % m == value)
                            guess = next;
                    }
                    guesses[value] = guess;
                }
                x[i] = guess;
            }
            var err = Array.ConvertAll(Formulas.Target(4), z => (BigInteger)z);
            for (int t = 0; t < x.Length; t += 48)
                for (int i = 0; i < 16; i++)
                    if (x[t + i] != 0)
                        for (int j = 0; j < 16; j++)
                            if (x[t + 16 + j] != 0)
                            {
                                var z = x[t + i] * x[t + 16 + j];
                                for (int k = 0; k < 16; k++)
                                    err[256 * i + 16 * j + k] -= z * x[t + 32 + k];
                            }
            if (err.Any(z => z % m != 0))
                throw new InvalidDataException("Lost lifted identity");
            int[] rhs = Array.ConvertAll(err, z => (int)Canon(z / m, p));
            var correction = LiftCorrections(baseField, p, 1, true, rhs) ?? LiftCorrections(baseField, p, 1, false, rhs);
            if (correction == null)
                return null;
            for (int i = 0; i < x.Length; i++)
                x[i] = (x[i] + m * correction[0][i]) % (m * p);
            m *= p;
            depth++;
        }
    }

    private static void TestLattice()
    {
        foreach (int p in new[] { 3, 5, 7 })
        {
            var m = BigInteger.Pow(p, 32);
            var control = CoreFixture.Value.Full;
            int power = 7, modulus = (int)BigInteger.Pow(p, power);
            var start = control.Select(y => (int)Canon(y * UnitInverse(4, modulus, p), modulus)).ToArray();
            if (DeepLift(start, p, modulus, power, ref power) == null || power != 8)
                throw new Exception($"Prime-power extension failed at {p}^{power}");
            var x = control.Select(y => Canon(y * UnitInverse(4, m, p), m)).ToArray();
            for (int i = 0; i < x.Length; i += 48)
            {
                var z = m / 3 + p + i + 1;
                while (z % p == 0)
                    z++;
                var inv = UnitInverse(z, m, p);
                for (int j = 0; j < 16; j++)
                {
                    x[i + j] = x[i + j] * z % m;
                    x[i + 16 + j] = x[i + 16 + j] * inv % m;
                }
            }
            if (RebuildLattice(x, p, m) == null)
                throw new Exception("Scaled 48 control lost");
            var v = Enumerable.Range(1, 16).Select(j => Canon((j * j + 1) * UnitInverse(17, m, p), m)).ToArray();
            if (ShortLeg(v, m, p, out _) == null)
                throw new Exception("Dense row failed");
            x[0] = Canon(x[0] + 1, m);
            if (RebuildLattice(x, p, m) != null)
                throw new Exception("Damaged control accepted");
        }
        Console.WriteLine("Prime-power lattice recovery passed at 32 digits in F3, F5, F7. Corruptions rejected.");
    }
}
