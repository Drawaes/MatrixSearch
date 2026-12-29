using System.Numerics;

// E(a,b) e_i = (-1)^(b.i) e_(i xor a).
// E(a,b) E(c,d) = (-1)^(b.c) E(a xor c,b xor d).
internal static class RankTwist
{
    internal sealed record Orbit(int[] H, int X, int Y);
    internal sealed record Result(int Errors, int[] Coeff);
    internal static int Sign(int x, int y) => 1 - 2 * ((int)BitOperations.PopCount((uint)(x & y)) & 1);
    private static int Mod(int v, int p) => (v % p + p) % p;
    private static int Inv(int n, int p)
    {
        for (int i = 1; i < p; i++)
            if (i * n % p == 1)
                return i;
        throw new InvalidOperationException();
    }
    internal static Orbit[] School() => Enumerable.Range(0, 16).Select(i => new Orbit([0, 1, 2, 3], i & 12, (i % 4) * 4)).ToArray();
    internal static int[] SchoolCoefficients(int p)
    {
        var f = new int[16 * 48];
        int t = 0;
        foreach (var o in School())
        {
            foreach (int v in o.H)
            {
                f[t + v + o.X] = 1;
                f[t + 16 + v + o.Y] = Mod(Sign(o.X >> 2, v), p);
                f[t + 32 + v + (o.X ^ o.Y)] = 1;
            }
            t += 48;
        }
        return f;
    }
    internal static Orbit[] Make(int[] sizes, Random rng)
    {
        return sizes.Select(n =>
        {
            var h = new List<int> { 0 };
            if (n < 1 || n > 16 || (n & (n - 1)) != 0)
                throw new ArgumentException();
            while (h.Count < n)
            {
                int v = rng.Next(1, 16);
                if (!h.Contains(v))
                    h.AddRange(h.Select(j => j ^ v).ToArray());
            }
            return new Orbit(h.ToArray(), n == 16 ? 0 : rng.Next(16), n == 16 ? 0 : rng.Next(16));
        }).ToArray();
    }
    internal static int Errors(int[] f, int p)
    {
        int errors = 0;
        for (int x = 0; x < 16; x++)
            for (int y = 0; y < 16; y++)
            {
                int v = Sign(x >> 2, y & 3);
                for (int i = 0; i < f.Length; i += 48)
                    v -= f[i + x] * f[i + 16 + y] * f[i + 32 + (x ^ y)];
                if (v % p != 0)
                    errors++;
            }
        return errors;
    }
    // Average over the characters of H. The three supports lie in
    // X+H, Y+H, and X+Y+H. Averages kill all off-XOR coefficients.
    internal static int[] Expand(Orbit[] orbits, int[] f, int p)
    {
        int[] terms = new int[48 * orbits.Sum(o => o.H.Length)];
        int pos = 0, inv4 = Inv(4, p);
        for (int j = 0; j < orbits.Length; j++)
        {
            var o = orbits[j];
            var seen = new HashSet<int>();
            for (int ch = 0; ch < 16; ch++)
            {
                int signature = 0;
                foreach (int t in o.H)
                    if (Sign(ch, t) < 0)
                        signature |= 1 << t;
                if (!seen.Add(signature))
                    continue;
                for (int a = 0; a < 3; a++)
                {
                    int origin = a == 0 ? o.X : a == 1 ? o.Y : o.X ^ o.Y;
                    int scale = a < 2 ? inv4 : Inv(o.H.Length, p);
                    for (int x = 0; x < 16; x++)
                    {
                        int v = f[48 * j + 16 * a + x];
                        if (v == 0)
                            continue;
                        if (!o.H.Contains(x ^ origin))
                            throw new InvalidDataException("Term outside coset");
                        for (int i = 0; i < 4; i++)
                        {
                            int k = i ^ (x & 3);
                            int idx = pos + 16 * a + (a == 2 ? 4 * i + k : 4 * k + i);
                            terms[idx] = Mod(terms[idx] + scale * v * Sign(ch, x ^ origin) * Sign(x >> 2, i), p);
                        }
                    }
                }
                pos += 48;
            }
            if (seen.Count != o.H.Length)
                throw new InvalidDataException("Dual size mismatch");
        }
        return terms;
    }
    internal static Result Fit(Orbit[] orbits, int p, int sweeps, Random rng)
    {
        int n = orbits.Length;
        int[] f = new int[n * 48], r = new int[256], best = f.ToArray();
        var masks = new int[3 * n];
        for (int j = 0; j < n; j++)
        {
            var o = orbits[j];
            foreach (var x in o.H)
            {
                masks[3 * j] |= 1 << (x ^ o.X);
                masks[3 * j + 1] |= 1 << (x ^ o.Y);
                masks[3 * j + 2] |= 1 << (x ^ o.X ^ o.Y);
            }
        }
        for (int i = 0; i < f.Length; i++)
            if ((masks[i / 16] & (1 << (i % 16))) != 0)
                f[i] = rng.Next(p);
        for (int x = 0; x < 16; x++)
            for (int y = 0; y < 16; y++)
            {
                int v = Sign(x >> 2, y & 3);
                for (int j = 0; j < f.Length; j += 48)
                    v -= f[j + x] * f[j + 16 + y] * f[j + 32 + (x ^ y)];
                r[16 * x + y] = Mod(v, p);
            }
        int low = r.Count(z => z != 0), current = low;
        f.CopyTo(best, 0);
        int[] order = Enumerable.Range(0, n).ToArray();
        Span<int> hist = stackalloc int[25], u = stackalloc int[16], v2 = stackalloc int[16], idx = stackalloc int[16];
        for (int t = 0; t < sweeps && low != 0; t++)
            for (int pass = 0; pass < 3; pass++)
            {
                int a = (t + pass) % 3, b = (a + 1) % 3, c = (a + 2) % 3;
                rng.Shuffle(order);
                for (int pair = 0; pair < n; pair += 2)
                {
                    int j = order[pair], k = pair + 1 < n ? order[pair + 1] : -1;
                    int left = masks[3 * j + a], right = k < 0 ? 0 : masks[3 * k + a];
                    for (int rem = left | right; rem != 0; rem &= rem - 1)
                    {
                        int i = BitOperations.TrailingZeroCount((uint)rem);
                        bool first = (left & (1 << i)) != 0, second = (right & (1 << i)) != 0;
                        int x0 = j * 48 + a * 16 + i, y0 = k * 48 + a * 16 + i;
                        hist.Clear();
                        for (int z = 0; z < 16; z++)
                        {
                            int h = idx[z] = a == 0 ? i * 16 + z : a == 1 ? (i ^ z) * 16 + i : z * 16 + (i ^ z);
                            int l = u[z] = first ? f[48 * j + 16 * b + z] * f[48 * j + 16 * c + (i ^ z)] % p : 0;
                            int m = v2[z] = second ? f[48 * k + 16 * b + z] * f[48 * k + 16 * c + (i ^ z)] % p : 0;
                            if ((l | m) == 0)
                                continue;
                            for (int d = 0; d < (first ? p : 1); d++)
                                for (int e = 0; e < (second ? p : 1); e++)
                                    if ((d * l + e * m) % p == r[h])
                                        hist[p * d + e]++;
                        }
                        int at = 0, ties = 1;
                        bool drift = t + 1 < sweeps && rng.Next(4) == 0;
                        for (int d = 0; d < (first ? p : 1); d++)
                            for (int e = 0; e < (second ? p : 1); e++)
                            {
                                int w = p * d + e;
                                if (w == 0)
                                    continue;
                                if (hist[w] > hist[at])
                                {
                                    at = w;
                                    ties = 1;
                                }
                                else if (drift && hist[w] == hist[at] && rng.Next(++ties) == 0)
                                    at = w;
                            }
                        if (at == 0)
                            continue;
                        current += hist[0] - hist[at];
                        if (first)
                            f[x0] = (f[x0] + at / p) % p;
                        if (second)
                            f[y0] = (f[y0] + at % p) % p;
                        for (int z = 0; z < 16; z++)
                            r[idx[z]] = Mod(r[idx[z]] - at / p * u[z] - at % p * v2[z], p);
                    }
                }
                if (current < low)
                {
                    low = current;
                    f.CopyTo(best, 0);
                }
            }
        if (Errors(best, p) != low)
            throw new InvalidDataException("Twisted scores");
        return new(low, best);
    }
}
