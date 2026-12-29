internal static partial class RankLineCover
{
    // Compress the first mode to three arbitrary slices. One simple term
    // contributes a 3 by 3 skew matrix tensored with a rank-one matrix, of
    // rank at most two. A nonzero minor is a one-sided exclusion witness.
    internal static bool Koszul(int[] e, int p, int limit, int tries = 9)
    {
        if (p is not (3 or 5 or 7 or 11 or 13) || e.Length != 4096 || limit <= 0)
            throw new ArgumentException();
        if (2 * limit >= 48)
            return false;
        var rng = new Random(1987);
        Span<int> z = stackalloc int[48 * 48];
        Span<int> w = stackalloc int[48];
        Span<int> invTable = stackalloc int[16];
        for (int v = 1; v < p; v++)
        {
            int iv = 1;
            while (v * iv % p != 1)
                iv++;
            invTable[v] = iv;
        }
        for (int trial = 0; trial < tries; trial++)
        {
            int a = trial % 3;
            z.Clear();
            for (int j = 0; j < 48; j++)
                w[j] = rng.Next(p);
            for (int j = 0; j < 4096; j++)
                if (e[j] != 0)
                {
                    int x = (j >> (8 - 4 * a)) & 15, y = (j >> (8 - 4 * ((a + 1) % 3))) & 15, t = (j >> (8 - 4 * ((a + 2) % 3))) & 15;
                    for (int h = 0; h < 3; h++)
                    {
                        int m = 16 * ((h + 1) % 3), n = 16 * ((h + 2) % 3);
                        int v = e[j] * w[16 * h + x] % p;
                        z[48 * (m + y) + n + t] += v;
                        z[48 * (n + y) + m + t] += p - v;
                    }
                }
            int rank = 0;
            for (int j = 0; j < 48; j++)
            {
                if (rank + (48 - j) <= 2 * limit)
                    break;
                int i = rank;
                while (i < 48 && (z[i * 48 + j] %= p) == 0)
                    i++;
                if (i == 48)
                    continue;
                if (rank + 1 > 2 * limit)
                    return true;
                int rOff = 48 * rank, iOff = 48 * i;
                if (i != rank)
                    for (int k = j; k < 48; k++)
                        (z[iOff + k], z[rOff + k]) = (z[rOff + k], z[iOff + k]);
                int inv = invTable[z[rOff + j]];
                for (i = rank + 1; i < 48; i++)
                {
                    int uOff = 48 * i;
                    int v = (z[uOff + j] % p) * inv % p;
                    if (v == 0)
                        continue;
                    int pv = p - v;
                    for (int k = j + 1; k < 48; k++)
                        z[uOff + k] = (z[uOff + k] + pv * (z[rOff + k] % p)) % p;
                }
                rank++;
            }
        }
        return false;
    }
}
