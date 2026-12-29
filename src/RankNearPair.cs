internal static class RankNearPair
{
    internal readonly record struct Move(int Score, int Left, int A, int Right, int B)
    {
        internal void Apply(byte[] x, int p)
        {
            x[Left] = (byte)((x[Left] + A) % p);
            if (Right >= 0)
                x[Right] = (byte)((x[Right] + B) % p);
        }
    }
    internal static List<Move> Choices(byte[] x, int[] residual, int p)
    {
        if (x.Length != 2256 || residual.Length != 4096 || p is not (3 or 5))
            throw new ArgumentException("Expected 47 products over F3 or F5");
        // All linear columns for the current point. The two legs not being changed
        // are shared by all 16 coordinates of the same term and axis.
        var support = new int[141][];
        int[] Product(int off)
        {
            int t = off / 48 * 48, a = off / 16 % 3, b = (a + 1) % 3, c = (a + 2) % 3;
            // Pack the tensor offset above the three bits of the field value.
            var v = new List<int>(16);
            for (int i = 0; i < 16; i++)
                if (x[t + b * 16 + i] != 0)
                    for (int j = 0; j < 16; j++)
                    {
                        int d = x[t + b * 16 + i] * x[t + c * 16 + j] % p;
                        if (d != 0)
                            v.Add((i << (11 - 4 * b)) + (j << (11 - 4 * c)) + d);
                    }
            return v.ToArray();
        }
        var touching = new List<int>?[4096];
        for (int leg = 0; leg < 141; leg++)
        {
            support[leg] = Product(16 * leg);
            int shift = 8 - 4 * (leg % 3);
            foreach (int h in support[leg])
                for (int k = 0; k < 16; k++)
                    (touching[(h >> 3) + (k << shift)] ??= new()).Add(16 * leg + k);
        }
        int[] errors = Enumerable.Range(0, 4096).Where(i => residual[i] != 0).ToArray();
        int score = errors.Length;
        var candidates = new HashSet<int>();
        foreach (int i in errors)
            if (touching[i] != null)
                candidates.UnionWith(touching[i]!);
        var work = residual.ToArray();
        var seen = new int[x.Length];
        int stamp = 0;
        var options = new List<Move>();
        int Delta(int index, int scale, int[] row)
        {
            int z = (index % 16) << (8 - 4 * (index / 16 % 3)), d = 0;
            foreach (int h in row)
            {
                int e = work[(h >> 3) + z];
                if (e == 0)
                    d++;
                else if (e == scale * (h & 7) % p)
                    d--;
            }
            return d;
        }
        // For two simultaneous changes on different legs of a single product
        // re-form the second column. This includes the nonlinear cross term.
        foreach (int i in candidates)
        {
            int leg = i / 16, z = (i % 16) << (8 - 4 * (leg % 3));
            for (int f = 1; f < p; f++)
            {
                int loss = score + Delta(i, f, support[leg]);
                if (loss <= score)
                    options.Add(new(loss, i, f, -1, 0));
                stamp++;
                foreach (int h in support[leg])
                {
                    int j = (h >> 3) + z;
                    work[j] = (work[j] + p - f * (h & 7) % p) % p;
                }
                void Visit(int j)
                {
                    if (touching[j] == null)
                        return;
                    foreach (int k in touching[j]!)
                    {
                        if (seen[k] == stamp || k == i || i / 48 == k / 48 && i / 16 != k / 16)
                            continue;
                        seen[k] = stamp;
                        if (k < i && candidates.Contains(k))
                            continue;
                        int[] w = support[k / 16];
                        if (loss - w.Length > score)
                            continue;
                        for (int g = 1; g < p; g++)
                        {
                            int s = loss + Delta(k, g, w);
                            if (s <= score)
                                options.Add(new(s, i, f, k, g));
                        }
                    }
                }
                foreach (int j in errors)
                    Visit(j);
                foreach (int h in support[leg])
                    Visit((h >> 3) + z);
                var copy = x[i];
                x[i] = (byte)((copy + f) % p);
                for (int a = 0; a < 3; a++)
                    if (a != leg % 3)
                    {
                        int r = i / 48 * 48 + a * 16;
                        var w = Product(r);
                        for (int k = r; k < r + 16; k++)
                        {
                            if (k < i && candidates.Contains(k))
                                continue;
                            for (int g = 1; g < p; g++)
                            {
                                int s = loss + Delta(k, g, w);
                                if (s <= score)
                                    options.Add(new(s, i, f, k, g));
                            }
                        }
                    }
                x[i] = copy;
                foreach (int h in support[leg])
                    work[(h >> 3) + z] = residual[(h >> 3) + z];
            }
        }
        // A pair whose individual columns both miss the residual can still
        // hit an error through the cross term of the same product.
        var extra = new HashSet<(int, int)>();
        foreach (int j in errors)
            for (int t = 0; t < 2256; t += 48)
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    if (x[t + 16 * c + ((j >> (8 - 4 * c)) & 15)] == 0)
                        continue;
                    int i = t + 16 * a + ((j >> (8 - 4 * a)) & 15), k = t + 16 * b + ((j >> (8 - 4 * b)) & 15);
                    if (candidates.Contains(i) || candidates.Contains(k) || !extra.Add((i, k)))
                        continue;
                    int z = (i % 16) << (8 - 4 * a);
                    var row = support[i / 16];
                    for (int f = 1; f < p; f++)
                    {
                        int loss = score + Delta(i, f, row);
                        foreach (int h in row)
                            work[(h >> 3) + z] = (work[(h >> 3) + z] + p - f * (h & 7) % p) % p;
                        var copy = x[i];
                        x[i] = (byte)((copy + f) % p);
                        var w = Product(k);
                        for (int g = 1; g < p; g++)
                        {
                            int s = loss + Delta(k, g, w);
                            if (s <= score)
                                options.Add(new(s, i, f, k, g));
                        }
                        x[i] = copy;
                        foreach (int h in row)
                            work[(h >> 3) + z] = residual[(h >> 3) + z];
                    }
                }
        return options;
    }
}
