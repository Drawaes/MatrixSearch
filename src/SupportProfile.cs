internal static class SupportProfile
{
    internal static int[] Shifted(int[] parent, int seed, int k)
    {
        var r = new Random(unchecked(seed + 97 * k));
        int[] v = parent.ToArray();
        for (int n = 0; n < 3; n++)
        {
            int a = r.Next(3), i = r.Next(4), j = (i + r.Next(1, 4)) % 4;
            RankGauge47.Shift(v, 3, a, i, j, r.Next(1, 3));
        }
        return v;
    }
    static int Rank(int[] m)
    {
        int[] t = m.ToArray();
        int r = 0;
        for (int j = 0; j < 4; j++)
        {
            int i = r;
            while (i < 4 && t[i * 4 + j] == 0)
                i++;
            if (i == 4)
                continue;
            for (int k = j; k < 4; k++)
                (t[4 * i + k], t[4 * r + k]) = (t[4 * r + k], t[4 * i + k]);
            for (i = r + 1; i < 4; i++)
            {
                int d = t[i * 4 + j] * t[r * 4 + j] % 3;
                if (d != 0)
                    for (int k = j; k < 4; k++)
                        t[4 * i + k] = (t[4 * i + k] + (3 - d) * t[4 * r + k]) % 3;
            }
            r++;
        }
        return r;
    }
    static int[] Mul(int[] x, int[] y)
    {
        int[] p = new int[16];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
            {
                int s = 0;
                for (int k = 0; k < 4; k++)
                    s += x[4 * i + k] * y[4 * k + j];
                p[4 * i + j] = s % 3;
            }
        return p;
    }
    static int Group(int a, int b, int c)
    {
        if (b < a)
            (a, b) = (b, a);
        if (c < b)
            (c, b) = (b, c);
        return Math.Min(a, b) + 5 * Math.Max(a, b) + 25 * c;
    }
    static int Term(int[] t)
    {
        int[] a = t[..16], b = t[16..32], c = t[32..], ab = Mul(a, b), bc = Mul(b, c), ca = Mul(c, a), abc = Mul(ab, c);
        int x = Group(Rank(a), Rank(b), Rank(c));
        int y = Group(Rank(ab), Rank(bc), Rank(ca));
        int z = Group(Rank(abc), Rank(Mul(bc, a)), Rank(Mul(ca, b)));
        return ((x * 125 + y) * 125 + z) * 3 + (abc[0] + abc[5] + abc[10] + abc[15]) % 3;
    }
    // A difference certifies inequivalence. Equal values can describe different orbits.
    internal static string Key(int[] state) => string.Join(',', state.Chunk(48).Select(Term).Order());
}
