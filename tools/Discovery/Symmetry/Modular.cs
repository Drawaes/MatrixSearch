using System.Diagnostics;

partial class Model
{
    // W is stored transposed, with each row corresponding to one component of A.
    static int Reciprocal(int x, int p)
    {
        for (int i = 1; i < p; i++)
            if (x * i % p == 1)
                return i;
        throw new InvalidOperationException();
    }
    static bool InverseMod(int[] a, int[] w, int p)
    {
        var m = a.ToArray();
        Array.Clear(w);
        for (int i = 0; i < 64; i++)
            w[65 * i] = 1;
        for (int j = 0; j < 64; j++)
        {
            int b = 64 * j, l = b;
            while (l < 4096 && m[l + j] == 0)
                l += 64;
            if (l == 4096)
                return false;
            int inv = Reciprocal(m[l + j], p);
            for (int k = 0; k < 64; k++)
            {
                (m[b + k], m[l + k]) = (m[l + k], m[b + k]);
                (w[b + k], w[l + k]) = (w[l + k], w[b + k]);
                m[b + k] = m[b + k] * inv % p;
                w[b + k] = w[b + k] * inv % p;
            }
            for (int i = 0; i < 4096; i += 64)
                if (i != b && m[i + j] != 0)
                {
                    int d = p - m[i + j];
                    for (int k = 0; k < 64; k++)
                    {
                        m[i + k] = (m[i + k] + d * m[b + k]) % p;
                        w[i + k] = (w[i + k] + d * w[b + k]) % p;
                    }
                }
        }
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < i; j++)
                (w[64 * i + j], w[64 * j + i]) = (w[64 * j + i], w[64 * i + j]);
        return true;
    }
    static bool ReplaceRow(int[] w, int row, ReadOnlySpan<int> v, int p)
    {
        Span<int> z = stackalloc int[64];
        for (int i = 0; i < 64; i++)
        {
            int sum = 0;
            for (int j = 0; j < 64; j++)
                sum += v[j] * w[64 * i + j];
            z[i] = sum % p;
        }
        if (z[row] == 0)
            return false;
        int b = row * 64, inv = Reciprocal(z[row], p);
        for (int j = 0; j < 64; j++)
            w[b + j] = w[b + j] * inv % p;
        for (int i = 0; i < 64; i++)
            if (i != row && z[i] != 0)
                for (int j = 0; j < 64; j++)
                    w[i * 64 + j] = (w[i * 64 + j] + (p - z[i]) * w[b + j]) % p;
        return true;
    }
    static int RankMod(ReadOnlySpan<int> a, int width, int p)
    {
        Span<int> m = stackalloc int[a.Length];
        a.CopyTo(m);
        int rank = 0;
        for (int j = 0; j < width && rank < m.Length; j++)
        {
            int l = rank;
            while (l < m.Length && m[l + j] == 0)
                l += width;
            if (l == m.Length)
                continue;
            for (int k = j; k < width; k++)
                (m[l + k], m[rank + k]) = (m[rank + k], m[l + k]);
            int inv = Reciprocal(m[rank + j], p);
            for (int i = rank + width; i < m.Length; i += width)
                if (m[i + j] != 0)
                {
                    int d = p - m[i + j] * inv % p;
                    for (int k = j; k < width; k++)
                        m[i + k] = (m[i + k] + d * m[rank + k]) % p;
                }
            rank += width;
        }
        return rank / width;
    }
    static int Defect(int[] w, int[] sizes, int p)
    {
        int d = 0, off = 0;
        foreach (int r in sizes)
        {
            d += RankMod(w.AsSpan(off, 64 * r), 16, p) - 1;
            off += 64 * r;
        }
        return d;
    }
    static string VerifyMod(int[] w, int[] v, int[] c, int[] sizes, int p)
    {
        int[] tensor = new int[4096];
        int off = 0, nb = 0, nc = 0;
        for (int t = 0; t < sizes.Length; t++)
        {
            int r = sizes[t], k = off * 64;
            while (w[k] == 0)
                k++;
            int[] b = w[(k / 16 * 16)..(k / 16 * 16 + 16)];
            int[] a = new int[16];
            int inv = Reciprocal(w[k], p);
            for (int i = 0; i < 16; i++)
                for (int j = off; j < off + r; j++)
                    a[i] = (a[i] + w[j * 64 + i / 4 * 16 + k % 16] * inv * v[j * 4 + i % 4]) % p;
            if (RankMod(a, 4, p) != r)
                throw new Exception("A rank");
            nb += RankMod(b, 4, p);
            nc += RankMod(c.AsSpan(16 * t, 16), 4, p);
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int l = 0; l < 16; l++)
                        tensor[i * 256 + j * 16 + l] += a[i] * b[j] * c[16 * t + l];
            off += r;
        }
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int l = 0; l < 16; l++)
                    if (tensor[i * 256 + j * 16 + l] % p != (i % 4 == j / 4 && j % 4 == l / 4 && l % 4 == i / 4 ? 1 : 0))
                        throw new Exception("tensor");
        return $"64/{nb}/{nc}";
    }
    public void Walk(int p, int seed, int trials, bool split)
    {
        var timer = Stopwatch.StartNew();
        var random = new Random(seed);
        var ranks = blocks.Select(z => z.Ch.Length).ToList();
        int one = ranks.IndexOf(2);
        if (split)
        { ranks[one] = 1; ranks.Insert(one, 1); }
        int[] sizes = ranks.ToArray();
        int[] v = new int[256], c = new int[sizes.Length * 16], a = new int[4096], w = new int[4096], next = new int[4096];
        var offsets = sizes.Select((_, i) => sizes.Take(i).Sum()).ToArray();
        void Build(int t)
        {
            for (int j = offsets[t]; j < offsets[t] + sizes[t]; j++)
                for (int l = 0; l < 64; l++)
                    a[64 * j + l] = v[4 * j + l / 4 % 4] * c[16 * t + l % 4 * 4 + l / 16] % p;
        }
        int tries = 0;
        do
        {
            tries++;
            if (Mode == "full49")
            {
                Forward(Start);
                for (int t = 0; t < sizes.Length; t++)
                {
                    var z = blocks[split && t > one ? t - 1 : t];
                    for (int i = 0; i < 16; i++)
                        c[t * 16 + i] = ((int)val[z.C[i]] + p) % p;
                    for (int i = 0; i < sizes[t] * 4; i++)
                        v[offsets[t] * 4 + i] = ((int)val[z.V[i + (split && t == one + 1 ? 4 : 0)]] + p) % p;
                }
                if (tries > 1)
                    throw new Exception("singular control");
            }
            else
            {
                for (int i = 0; i < v.Length; i++)
                    v[i] = random.Next(p);
                for (int i = 0; i < c.Length; i++)
                    c[i] = random.Next(p);
            }
            for (int i = 0; i < sizes.Length; i++)
                Build(i);
        } while (!InverseMod(a, w, p));
        int start = Defect(w, sizes, p), score = start, valid = 0, moves = 0;
        for (int i = 0; i < trials && score > 0; i++)
        {
            int t = random.Next(sizes.Length);
            bool changeV = random.Next(2) == 0;
            int[] x = changeV ? v : c;
            int j = changeV ? 4 * offsets[t] + random.Next(sizes[t] * 4) : 16 * t + random.Next(16);
            int old = x[j];
            x[j] = (old + random.Next(1, p)) % p;
            Build(t);
            w.CopyTo(next, 0);
            bool ok = true;
            for (int l = offsets[t]; l < offsets[t] + sizes[t]; l++)
                if (!ReplaceRow(next, l, a.AsSpan(64 * l, 64), p))
                { ok = false; break; }
            if (ok)
            {
                valid++;
                int d = Defect(next, sizes, p);
                if (d <= score)
                { moves++; score = d; (w, next) = (next, w); continue; }
            }
            x[j] = old;
            Build(t);
        }
        if (!InverseMod(a, next, p) || !w.SequenceEqual(next))
            throw new Exception("update mismatch");
        string check = score == 0 ? VerifyMod(w, v, c, sizes, p) : "-";
        if (Mode == "full49" && score != 0)
            throw new Exception("control");
        Console.WriteLine($"{Mode},{sizes.Length},{p},{seed},{tries},{trials},{valid},{moves},{start},{score},{check},{timer.Elapsed.TotalMilliseconds:F3}");
    }
}
