using System.Numerics;

internal static class SupportCuts
{
    internal static int Gap(int[] x, int middle, int side)
    {
        int other = (middle + (side == 0 ? 2 : 1)) % 3;
        Span<(ulong P, ulong N)> basis = stackalloc (ulong, ulong)[64];
        basis.Clear();
        int gap = 64;
        for (int t = 0; t < x.Length; t += 48)
        {
            ulong p = 0, n = 0;
            for (int i = 0; i < 16; i++)
            {
                int v = x[t + 16 * other + i];
                if (v == 1)
                    p |= 1UL << i;
                if (v == 2)
                    n |= 1UL << i;
            }
            for (int j = 0; j < 4; j++)
            {
                ulong u = 0, v = 0;
                for (int k = 0; k < 4; k++)
                {
                    int z = x[t + 16 * middle + (side == 0 ? 4 * j + k : 4 * k + j)];
                    if (z != 0)
                    {
                        u |= (z == 1 ? p : n) << (16 * k);
                        v |= (z == 1 ? n : p) << (16 * k);
                    }
                }
                while ((u | v) != 0)
                {
                    int a = BitOperations.TrailingZeroCount(u | v);
                    if (((v >> a) & 1) != 0)
                        (u, v) = (v, u);
                    var (d, c) = basis[a];
                    if ((c | d) == 0)
                    {
                        basis[a] = (u, v);
                        if (--gap == 0)
                            return 0;
                        break;
                    }
                    ulong y = ~(u | v), z = ~(c | d);
                    (u, v) = ((y & c) | (z & u) | (v & d), (y & d) | (z & v) | (u & c));
                }
            }
        }
        return gap;
    }

    internal static int Total(int[] x)
    {
        int gap = 0;
        for (int a = 0; a < 3; a++)
            gap += Gap(x, a, 0) + Gap(x, a, 1);
        return gap;
    }

    private readonly record struct Word(ulong P, ulong N)
    {
        internal bool Empty => (P | N) == 0;
        internal Word Negate() => new(N, P);
        internal Word Add(Word other)
        {
            ulong a = ~(P | N), b = ~(other.P | other.N);
            return new((a & other.P) | (b & P) | (N & other.N), (a & other.N) | (b & N) | (P & other.P));
        }
    }

    // Split the middle factor by its rows or columns. Editing one entry
    // replaces just one of the 188 vectors. Track its coordinates in the
    // chosen basis, and which pivots can be replaced by dependent vectors.
    internal static int Gradient(int[] x, int middle, int side, Span<int> changes)
    {
        int other = (middle + (side == 0 ? 2 : 1)) % 3;
        Span<Word> basis = stackalloc Word[64], weights = stackalloc Word[64];
        Span<int> pivots = stackalloc int[188];
        Span<Word> source = stackalloc Word[47];
        basis.Clear();
        int rank = 0;
        ulong flexible = 0;
        for (int t = 0; t < 47; t++)
        {
            ulong p = 0, n = 0;
            for (int i = 0; i < 16; i++)
            {
                int z = x[48 * t + 16 * other + i];
                if (z == 1)
                    p |= 1UL << i;
                if (z == 2)
                    n |= 1UL << i;
            }
            source[t] = new(p, n);
            for (int j = 0; j < 4; j++)
            {
                ulong u = 0, v = 0;
                for (int k = 0; k < 4; k++)
                {
                    int z = x[48 * t + 16 * middle + (side == 0 ? 4 * j + k : 4 * k + j)];
                    if (z != 0)
                    {
                        u |= (z == 1 ? p : n) << (16 * k);
                        v |= (z == 1 ? n : p) << (16 * k);
                    }
                }
                var a = new Word(u, v);
                Word coeff = default;
                pivots[4 * t + j] = -1;
                while (!a.Empty)
                {
                    int b = BitOperations.TrailingZeroCount(a.P | a.N);
                    if (basis[b].Empty)
                    {
                        coeff = coeff with { P = coeff.P | (1UL << rank) };
                        bool neg = ((a.N >> b) & 1) != 0;
                        basis[b] = neg ? a.Negate() : a;
                        weights[b] = neg ? coeff.Negate() : coeff;
                        pivots[4 * t + j] = rank++;
                        break;
                    }
                    bool sub = ((a.P >> b) & 1) != 0;
                    a = a.Add(sub ? basis[b].Negate() : basis[b]);
                    coeff = coeff.Add(sub ? weights[b].Negate() : weights[b]);
                }
                if (a.Empty)
                    flexible |= coeff.P | coeff.N;
            }
        }
        for (int t = 0; t < 47; t++)
            for (int k = 0; k < 4; k++)
            {
                var a = new Word(source[t].P << (16 * k), source[t].N << (16 * k));
                Word coeff = default;
                while (!a.Empty)
                {
                    int b = BitOperations.TrailingZeroCount(a.P | a.N);
                    if (basis[b].Empty)
                        break;
                    bool sub = ((a.P >> b) & 1) != 0;
                    a = a.Add(sub ? basis[b].Negate() : basis[b]);
                    coeff = coeff.Add(sub ? weights[b].Negate() : weights[b]);
                }
                for (int j = 0; j < 4; j++)
                {
                    int index = pivots[4 * t + j], pos = 94 * (side == 0 ? 4 * j + k : 4 * k + j) + t;
                    if (index < 0 || ((flexible >> index) & 1) != 0)
                    {
                        if (!a.Empty)
                        {
                            changes[pos]--;
                            changes[pos + 47]--;
                        }
                    }
                    else if (a.Empty)
                    {
                        changes[pos] += (int)(coeff.P >> index & 1);
                        changes[pos + 47] += (int)(coeff.N >> index & 1);
                    }
                }
            }
        return 64 - rank;
    }

    internal static int[] Prices(int[] x, int axis)
    {
        var delta = new int[1504];
        Gradient(x, axis, 0, delta);
        Gradient(x, axis, 1, delta);
        return delta;
    }

    internal static void Check(int[] x)
    {
        for (int a = 0; a < 3; a++)
        {
            var delta = Prices(x, a);
            int gap = Gap(x, a, 0) + Gap(x, a, 1);
            for (int t = 0; t < 47; t++)
                for (int i = 0; i < 16; i++)
                    for (int d = 1; d <= 2; d++)
                    {
                        int z = 48 * t + 16 * a + i;
                        x[z] = (x[z] + d) % 3;
                        int actual = Gap(x, a, 0) + Gap(x, a, 1) - gap;
                        x[z] = (x[z] + 3 - d) % 3;
                        if (actual != delta[94 * i + 47 * (d - 1) + t])
                            throw new InvalidDataException("Cut gradient");
                    }
        }
    }
}
