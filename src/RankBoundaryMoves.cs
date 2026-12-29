internal static partial class RankGpu
{
    // Representatives modulo the span of the 16 mobile legs on each axis.
    private static int[][] QuotientLegs(int[] source, int[] fixedTerms, int p)
    {
        int[][] quotient = new int[96][];
        for (int a = 0; a < 3; a++)
        {
            var basis = new int[16][];
            for (int j = 0; j < 48; j++)
            {
                int off = (j % 16) * 48 + 16 * a;
                var x = j < 16 ? source[off..(off + 16)] : fixedTerms[(48 * (j - 16) + 16 * a)..(48 * (j - 16) + 16 * a + 16)];
                for (int k = 0; k < 16; k++)
                    if (x[k] != 0)
                    {
                        int c = x[k];
                        if (basis[k] is { } row)
                        {
                            for (int l = k; l < 16; l++)
                                x[l] = Mod(x[l] - c * row[l], p);
                        }
                        else if (j < 16)
                        {
                            int z = Reciprocal(c, p);
                            for (int l = k; l < 16; l++)
                                x[l] = x[l] * z % p;
                            basis[k] = x;
                            break;
                        }
                    }
                if (j >= 16)
                    quotient[3 * (j - 16) + a] = x;
            }
        }
        return quotient;
    }

    private static bool ShiftFixed(int[] src, int[] f, int p, Random rng, bool kernel)
    {
        var rem = QuotientLegs(src, f, p);
        int first = rng.Next(3), sign = rng.Next(2) == 0 ? 1 : 2;
        for (int d = 0; d < 3; d++)
        {
            int a = (first + d) % 3, b = (a + sign) % 3, c = (a + 2 * sign) % 3;
            if (!kernel)
            {
                // ak in A, bi in B, ck-gamma*ci in C. The exterior
                // components of the two simultaneous changes cancel.
                int[] order = Enumerable.Range(0, 32).ToArray();
                rng.Shuffle(order);
                foreach (int k in order)
                    if (!rem[k * 3 + a].AsSpan().ContainsAnyExcept(0))
                        foreach (int i in order)
                            if (i != k && !rem[i * 3 + b].AsSpan().ContainsAnyExcept(0))
                            {
                                int ci = 48 * i + 16 * c, ck = 48 * k + 16 * c;
                                for (int g = 1; g < p; g++)
                                {
                                    int j = 0;
                                    while (j < 16 && rem[3 * k + c][j] == g * rem[3 * i + c][j] % p)
                                        j++;
                                    if (j < 16)
                                        continue;
                                    j = 0;
                                    while (j < 16 && f[ck + j] == g * f[ci + j] % p)
                                        j++;
                                    if (j == 16)
                                        continue;
                                    int scale = rng.Next(1, p);
                                    var next = f.ToArray();
                                    for (j = 0; j < 16; j++)
                                    {
                                        int x = i * 48 + a * 16 + j, y = k * 48 + b * 16 + j;
                                        next[x] = (f[x] + g * scale * f[k * 48 + a * 16 + j]) % p;
                                        next[y] = Mod(f[y] - scale * f[i * 48 + b * 16 + j], p);
                                    }
                                    if (!HasProducts(next))
                                        continue;
                                    next.CopyTo(f, 0);
                                    return true;
                                }
                            }
                continue;
            }
            // Reduce the projected outer products with a 32-column
            // identity attached. Dependent rows supply exact kernel vectors.
            var piv = new int[256][];
            for (int t = 0; t < 32; t++)
            {
                var row = new int[288];
                row[256 + t] = 1;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                    {
                        int u = f[t * 48 + b * 16 + i], v = f[t * 48 + c * 16 + j];
                        int ub = rem[t * 3 + b][i], vc = rem[t * 3 + c][j];
                        row[16 * i + j] = Mod(ub * v + u * vc - ub * vc, p);
                    }
                int h = 0;
                for (; h < 256; h++)
                    if (row[h] != 0)
                    {
                        int scale = row[h];
                        if (piv[h] == null)
                        {
                            int inv = Reciprocal(scale, p);
                            for (int j = h; j < 288; j++)
                                row[j] = row[j] * inv % p;
                            piv[h] = row;
                            break;
                        }
                        for (int j = h; j < 288; j++)
                            row[j] = Mod(row[j] - scale * piv[h][j], p);
                    }
                if (h < 256)
                    continue;
                int offset = rng.Next(16) * 48 + 16 * a, weight = rng.Next(1, p);
                var next = f.ToArray();
                for (int i = 0; i <= t; i++)
                    if (row[256 + i] != 0)
                        for (int j = 0; j < 16; j++)
                        {
                            int k = i * 48 + 16 * a + j;
                            next[k] = (f[k] + row[256 + i] * weight * src[offset + j]) % p;
                        }
                if (!HasProducts(next) || FieldResidual(f, p).AsSpan().SequenceEqual(FieldResidual(next, p)))
                    continue;
                next.CopyTo(f, 0);
                return true;
            }
        }
        return false;
    }

    private static void ExchangeFixed(int[] src, int[] fixedTerms, Random rng)
    {
        int[] order = Enumerable.Range(0, 47).ToArray();
        rng.Shuffle(order.AsSpan(0, 32));
        rng.Shuffle(order.AsSpan(32));
        int n = rng.Next(1, 7);
        for (int t = 0; t < n; t++)
            for (int j = 0; j < 48; j++)
            {
                int a = order[t] * 48 + j, b = (order[32 + t] - 32) * 48 + j;
                (fixedTerms[a], src[b]) = (src[b], fixedTerms[a]);
            }
    }
}
