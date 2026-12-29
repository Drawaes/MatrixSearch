internal static class RankCrossChange
{
    internal readonly record struct Move(int Left, int Right, int Axis, int Scale, int Offset, int Cost);
    internal static List<Move> Choices(int[] x, int[] error, int[] wrong, int p, byte[] locks, Random rng, int limit)
    {
        var moves = new List<Move>();
        if (wrong.Length == 0)
            return moves;
        Span<int> nz = stackalloc int[141];
        for (int i = 0; i < 141; i++)
        {
            int n = 0;
            for (int j = 0; j < 16; j++)
                if (x[16 * i + j] != 0)
                    n++;
            nz[i] = n;
        }
        int start = rng.Next(wrong.Length);
        for (int step = 0; step < Math.Min(wrong.Length, 8); step++)
        {
            int e = wrong[(start + step) % wrong.Length];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                int i = e >> (8 - 4 * a) & 15, j = e >> (8 - 4 * b) & 15, k = e >> (8 - 4 * c) & 15;
                for (int t = 0; t < 47; t++)
                {
                    int u = t * 48, first = x[u + 16 * a + i];
                    if (first == 0 || locks[u + 16 * b] != 0)
                        continue;
                    for (int s = 0; s < 47; s++)
                    {
                        int v = s * 48, second = x[v + 16 * b + j];
                        if (s == t || second == 0 || locks[v + 16 * a] != 0)
                            continue;
                        int d = nz[3 * t + a] * nz[3 * s + b];
                        if (d > limit)
                            continue;
                        for (int f = 1; f < p; f++)
                            for (int g = 1; g < p; g++)
                            {
                                if ((f * x[v + 16 * c + k] + g * x[u + 16 * c + k]) * first * second % p != error[e])
                                    continue;
                                int count = 0;
                                for (int h = 0; h < 16; h++)
                                    if ((f * x[v + 16 * c + h] + g * x[u + 16 * c + h]) % p != 0)
                                        count++;
                                int cost = d * count;
                                if (cost > limit)
                                    continue;
                                bool alive1 = false, alive2 = false;
                                for (int h = 0; h < 16; h++)
                                {
                                    alive1 |= (x[v + 16 * a + h] + f * x[u + 16 * a + h]) % p != 0;
                                    alive2 |= (x[u + 16 * b + h] + g * x[v + 16 * b + h]) % p != 0;
                                }
                                if (alive1 && alive2)
                                    moves.Add(new(u, v, a, f, g, cost));
                            }
                    }
                }
            }
        }
        return moves;
    }
    internal static void Apply(Span<byte> lane, Move move, int p)
    {
        int a = move.Axis * 16, b = (move.Axis + 1) % 3 * 16;
        for (int i = 0; i < 16; i++)
        {
            int u = move.Left + i, v = move.Right + i;
            lane[v + a] = (byte)((lane[v + a] + move.Scale * lane[u + a]) % p);
            lane[u + b] = (byte)((lane[u + b] + move.Offset * lane[v + b]) % p);
        }
    }
}

internal static partial class RankGpu
{
    private static int[] CrossPair(ReadOnlySpan<byte> data, int j, int a, int p)
    {
        int b = 48 * j + 16 * ((a + 1) % 3), c = 48 * j + 16 * ((a + 2) % 3);
        var pair = new int[256];
        for (int i = 0; i < 16; i++)
            if (data[b + i] != 0)
                for (int k = 0; k < 16; k++)
                    pair[16 * i + k] = data[b + i] * data[c + k] % p;
        return pair;
    }
    private static ModularRows[] CrossSpans(byte[] source, int p)
    {
        var spaces = new ModularRows[3];
        for (int a = 0; a < 3; a++)
        {
            var basis = spaces[a] = new ModularRows(256, p);
            for (int j = 0; j < 47; j++)
                basis.Add(CrossPair(source, j, a, p));
            for (int i = 0; i < 16; i++)
            {
                var e = new int[256];
                for (int k = 0; k < 4; k++)
                    e[(4 * (i % 4) + k) * 16 + 4 * k + i / 4] = 1;
                basis.Add(e);
            }
        }
        return spaces;
    }
    private static bool CrossOutsideAll(ModularRows[] spaces, byte[] parent, ReadOnlySpan<byte> endpoint, int p)
    {
        for (int a = 0; a < 3; a++)
        {
            bool outside = false;
            for (int j = 0; j < 47; j++)
            {
                if (parent.AsSpan(j * 48, 48).SequenceEqual(endpoint.Slice(j * 48, 48)))
                    continue;
                if (!spaces[a].Add(CrossPair(endpoint, j, a, p), false))
                    continue;
                outside = true;
                break;
            }
            if (!outside)
                return false;
        }
        return true;
    }
}
