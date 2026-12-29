using System.IO.Compression;

internal static class RankBinary
{
    internal static int[] Read(string path, int side, int rank)
    {
        using var archive = ZipFile.OpenRead(path);
        using var input = archive.GetEntry($"{side},{side},{side}.npy")!.Open();
        using var reader = new BinaryReader(input);
        var marker = reader.ReadBytes(8);
        if (marker[0] != 147 || marker[6] != 1)
            throw new InvalidDataException("Invalid array");
        var header = System.Text.Encoding.ASCII.GetString(reader.ReadBytes(reader.ReadUInt16()));
        int n = side * side;
        if (!header.Contains("'<i8'") || !header.Contains("'fortran_order': False") || !header.Contains($"(3, {n}, {rank})"))
            throw new InvalidDataException("Unexpected array layout");
        var f = new int[rank * 3 * n];
        for (int a = 0; a < 3; a++)
            for (int j = 0; j < n; j++)
                for (int t = 0; t < rank; t++)
                    f[3 * n * t + a * n + j] = (int)(reader.ReadInt64() & 1);
        return f;
    }

    // Over F2 the residual divided by 2 must be a linear combination
    // of the partial derivatives. Stop on the first inconsistent row.
    internal static bool Liftable(int[] f, int side, out int independent, out int checkedRows)
        => Obstructions(f, side, out independent, out checkedRows, true) == 0;

    // The count depends on the equation order. Only zero is intrinsic.
    internal static int Obstructions(int[] f, int side, out int independent, out int checkedRows, bool early = false)
    {
        int failures = 0;
        int n = side * side, w = 3 * n;
        if (f.Length % w != 0 || f.Any(x => x != 0 && x != 1))
            throw new ArgumentException();
        int m = (f.Length + 63) / 64;
        var bases = new ulong[f.Length][];
        var rhs = new int[f.Length];
        var row = new ulong[m];
        independent = 0;
        checkedRows = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < n; k++)
                {
                    int d = i / side == k % side && j / side == i % side && k / side == j % side ? 1 : 0;
                    Array.Clear(row);
                    checkedRows++;
                    for (int h = 0; h < f.Length; h += w)
                    {
                        int a = h + i, b = h + n + j, c = h + 2 * n + k;
                        d -= f[a] * f[b] * f[c];
                        if ((f[b] & f[c]) != 0)
                            row[a >> 6] |= 1UL << (a & 63);
                        if ((f[a] & f[c]) != 0)
                            row[b >> 6] |= 1UL << (b & 63);
                        if ((f[a] & f[b]) != 0)
                            row[c >> 6] |= 1UL << (c & 63);
                    }
                    if ((d & 1) != 0)
                        throw new InvalidDataException("Invalid binary identity");
                    d = (d >> 1) & 1;
                    for (int col = 0; col < m; col++)
                    {
                        while (row[col] != 0)
                        {
                            int lead = 64 * col + System.Numerics.BitOperations.TrailingZeroCount(row[col]);
                            if (bases[lead] is not { } pivot)
                            {
                                bases[lead] = row;
                                rhs[lead] = d;
                                row = new ulong[m];
                                independent++;
                                d = 0;
                                col = m;
                                break;
                            }
                            for (int t = col; t < m; t++)
                                row[t] ^= pivot[t];
                            d ^= rhs[lead];
                        }
                    }
                    if (d != 0)
                    {
                        if (early)
                            return 1;
                        failures++;
                    }
                }
        return failures;
    }
    internal static bool Exact(int[] f, int side)
    {
        int n = side * side;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < n; k++)
                {
                    int d = i / side == k % side && j / side == i % side && k / side == j % side ? 1 : 0;
                    for (int t = 0; t < f.Length; t += 3 * n)
                        d ^= f[t + i] & f[t + n + j] & f[t + 2 * n + k];
                    if (d != 0)
                        return false;
                }
        return true;
    }
    internal static int[][] Moves(int[] f, int n)
    {
        var list = new List<int[]>();
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < f.Length; i += 3 * n)
                for (int j = 0; j < f.Length; j += 3 * n)
                    if (i != j && f.AsSpan(i + n * a, n).SequenceEqual(f.AsSpan(j + n * a, n)))
                        list.Add([a, i, j]);
        return list.ToArray();
    }
    internal static void Flip(int[] f, int n, int[] move)
    {
        int a = move[0], i = move[1], j = move[2], b = n * ((a + 1) % 3), c = n * ((a + 2) % 3);
        for (int t = 0; t < n; t++)
        {
            f[i + b + t] ^= f[j + b + t];
            f[j + c + t] ^= f[i + c + t];
        }
    }
    internal static ulong[] Pack(int[] f)
    {
        var words = new ulong[f.Length / 48];
        for (int i = 0; i < f.Length; i++)
            words[i / 48] |= (ulong)f[i] << (i % 48);
        return words;
    }
    internal static int[] Expand(ulong[] words)
    {
        int[] f = new int[words.Length * 48];
        for (int i = 0; i < f.Length; i++)
            f[i] = (int)(words[i / 48] >> (i % 48)) & 1;
        return f;
    }
    private static bool Nonzero(ulong t) => ((t & 65535) != 0 && (t & 0xffff0000) != 0 && (t >> 32) != 0);

    // A B C + D E F = (A+D) B C + D (E+B) F + D B (C+F).
    // Search at temporary ranks, rejecting an immediate inverse when possible.
    internal static ulong[]? Excursion(ulong[] src, int height, int moves, Random rng, out int flips)
    {
        var list = src.ToList();
        flips = 0;
        var previous = new HashSet<ulong>();
        for (int step = 0; step < moves; step++)
        {
            bool up = step == 0 || step == 4 && height > 1 || step == 9 && height > 2;
            if (up && list.Count < src.Length + height)
            {
                int i = rng.Next(list.Count), j = (i + rng.Next(1, list.Count)) % list.Count;
                int a = rng.Next(3), b = (a + 1) % 3, c = (a + 2) % 3;
                if (rng.Next(2) != 0)
                    (b, c) = (c, b);
                ulong ma = 65535UL << (16 * a), mb = 65535UL << (16 * b), mc = 65535UL << (16 * c);
                var x = list[i];
                var y = list[j];
                var u = x ^ (y & ma);
                var v = y ^ (x & mb);
                var w = (y & ma) | (x & mb) | ((x ^ y) & mc);
                if (Nonzero(u) && Nonzero(v) && Nonzero(w))
                {
                    list[i] = u;
                    list[j] = v;
                    list.Add(w);
                    previous.Clear();
                    previous.Add(x);
                    previous.Add(y);
                    continue;
                }
            }
            int seen = 0, mi = -1, mj = -1, quality = -1;
            ulong mu = 0, mv = 0;
            for (int i = 0; i < list.Count; i++)
                for (int j = 0; j < i; j++)
                {
                    ulong x = list[i], y = list[j], diff = x ^ y;
                    for (int a = 0; a < 3; a++)
                        if (((diff >> (16 * a)) & 65535) == 0)
                        {
                            for (int d = 1; d <= 2; d++)
                            {
                                int b = (a + d) % 3, c = 3 - a - b;
                                ulong u = x ^ (y & (65535UL << (16 * b))), v = y ^ (x & (65535UL << (16 * c)));
                                bool reduction = !Nonzero(u) || !Nonzero(v);
                                int score = reduction && step >= moves / 3 ? 2 : previous.Contains(u) || previous.Contains(v) ? 0 : 1;
                                if (score < quality)
                                    continue;
                                if (score > quality)
                                {
                                    seen = 0;
                                    quality = score;
                                }
                                if (rng.Next(++seen) == 0)
                                {
                                    mi = i;
                                    mj = j;
                                    mu = u;
                                    mv = v;
                                }
                            }
                        }
                }
            if (mi < 0)
                return null;
            previous.Clear();
            previous.Add(list[mi]);
            previous.Add(list[mj]);
            list[mi] = mu;
            list[mj] = mv;
            if (!Nonzero(mu))
                list.RemoveAt(mi);
            if (!Nonzero(mv))
                list.RemoveAt(mj);
            flips++;
            if (list.Count <= src.Length)
                return list.Order().ToArray();
        }
        return null;
    }
}

