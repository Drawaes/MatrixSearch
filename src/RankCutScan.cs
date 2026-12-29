internal static partial class RankLineCover
{
    // Search subsets in increasing bitmask order so a checkpoint only
    // needs the last completed mask. A missing bound leaves a case open.
    internal sealed record ScanResult(bool Independent, bool Done, ulong After, long Nodes,
        int Survivors, int Excluded, int Open, int[]? Terms, long Directions, int Overflows)
    {
        internal int[][] Solutions { get; init; } = [];
        internal int Rigid { get; init; }
        internal int MinorPrunes { get; init; }
        internal int QuadraticCuts { get; init; }
        internal int KoszulCuts { get; init; }
    }
    // Input buffers are immutable. Recompute after restore.
    private sealed record MinorCertificate(int P, int Mask, int[] Source);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<int[], MinorCertificate> Certificates = new();
    private sealed class StackBasis(int p)
    {
        private const ulong Ones = 0x1111111111111111UL, Sign = Ones * 8;
        private readonly ulong[] rows = new ulong[128];
        private readonly int[] history = new int[320];
        private int top;
        internal int Count;
        internal static ulong Pack(int[] f, int start)
        {
            ulong v = 0;
            for (int i = 15; i >= 0; i--)
                v = v * 16 + (uint)f[start + i];
            return v;
        }
        // Sixteen field elements in independent four-bit lanes. The
        // largest sum plus bias is p+6 <= 13, so no carry crosses a lane.
        private ulong Add(ulong x, ulong y)
        {
            ulong sum = x + y;
            return sum - (((sum + (ulong)(8 - p) * Ones) & Sign) >> 3) * (ulong)p;
        }
        internal void Push(int[] v, int offset) => Push(Pack(v, offset), 16);
        internal void Push(ulong v, int limit)
        {
            while (v != 0)
            {
                int shift = System.Numerics.BitOperations.TrailingZeroCount(v) & ~3;
                int first = (int)(v >> shift & 15);
                int k = 2 * shift;
                if (rows[k] == 0)
                {
                    Count++;
                    history[top++] = k;
                    if (Count > limit)
                        return;
                    // Row w cancels pivot coefficient w.
                    rows[k] = v;
                    ulong z = v;
                    int w = p - first;
                    for (int j = 1; j < p; j++)
                    {
                        rows[k + w] = z;
                        if (j + 1 < p)
                        {
                            z = Add(z, v);
                            w -= first;
                            if (w < 0)
                                w += p;
                        }
                    }
                    return;
                }
                v = Add(v, rows[k + first]);
            }
            history[top++] = -1;
        }
        internal void Pop()
        {
            int k = history[--top];
            if (k < 0)
                return;
            rows[k] = 0;
            Count--;
        }
    }
    internal static void ValidatePacking(int p)
    {
        var rng = new Random(312 + p);
        var samples = new List<int[]>();
        var fast = new StackBasis(p);
        for (int test = 0; test < 600; test++)
        {
            if (samples.Count > 0 && (samples.Count >= 21 || rng.Next(3) == 0))
            {
                fast.Pop();
                samples.RemoveAt(samples.Count - 1);
            }
            else
            {
                var v = Enumerable.Range(0, 16).Select(_ => rng.Next(p)).ToArray();
                if (samples.Count > 0 && rng.Next(3) == 0)
                {
                    int n = rng.Next(samples.Count), m = rng.Next(samples.Count);
                    for (int i = 0; i < v.Length; i++)
                        v[i] = (samples[n][i] + samples[m][i]) % p;
                }
                samples.Add(v);
                fast.Push(v, 0);
            }
            var slow = new Rows(16, p);
            if (samples.Count(v => slow.Insert(v.ToArray())) != fast.Count)
                throw new Exception("Packed rank");
        }
        var e = new int[4096];
        for (int j = 0; j < 9; j++)
            e[273 * j] = 1;
        if (Koszul(e, p, 9) || KoszulFive(e, p, 9) || !Koszul(e, p, 8, 48) || !KoszulFive(e, p, 8, 48))
            throw new Exception("Koszul diagonal");
    }

    // Static data for one input. A checkpoint restore rebuilds these tables.
    private sealed record CutInput(int P, int[] Source, int[] Residual, ulong[] Vectors, ulong[][] Initial, bool Independent);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<int[], CutInput> CutInputs = new();
    private static CutInput PrepareCut(int[] f, int[] e, int p)
    {
        var vectors = new ulong[f.Length / 16];
        for (int i = 0; i < vectors.Length; i++)
            vectors[i] = StackBasis.Pack(f, 16 * i);
        var seed = new ulong[3][];
        for (int a = 0; a < 3; a++)
        {
            var paired = new Rows(256, p);
            int b = (a + 1) % 3, c = (a + 2) % 3;
            for (int i = 0; i < 16; i++)
            {
                var v = new int[256];
                for (int j = 0; j < 256; j++)
                    v[j] = e[Cell(a, i, j)];
                paired.Insert(v);
            }
            for (int t = 0; t < f.Length; t += 48)
            {
                var v = new int[256];
                for (int j = 0; j < 256; j++)
                    v[j] = f[t + b * 16 + j / 16] * f[t + c * 16 + j % 16] % p;
                if (!paired.Insert(v))
                    return new(p, f.ToArray(), e.ToArray(), vectors, seed, false);
            }
            var col = new int[16];
            var basis = new Rows(16, p);
            var keep = new List<ulong>();
            for (int i = 0; i < 256; i++)
            {
                for (int j = 0; j < 16; j++)
                    col[j] = e[Cell(a, j, i)];
                ulong packed = StackBasis.Pack(col, 0);
                if (packed != 0 && basis.Insert(col.ToArray()))
                    keep.Add(packed);
            }
            seed[a] = keep.ToArray();
        }
        return new(p, f.ToArray(), e.ToArray(), vectors, seed, true);
    }

    // Let E be the target minus all frozen products. When all frozen
    // pair columns are independent modulo each slice space of E, adding
    // a subset increases each flattening rank by exactly the growth of
    // the corresponding leg span modulo the column space of E.
    internal static ScanResult Scan(int[] f, int[] e, int p, int release, int target,
        ulong after = 0, int nodeBudget = 50000, int batch = 32, bool useMinors = false)
    {
        int h = f.Length / 48, cap = target - h + release;
        if (h * 48 != f.Length || h is < 1 or > 52 || e.Length != 4096 || release < 1 || release > h || p is not (3 or 5 or 7) ||
            batch is < 1 or > 128 || nodeBudget < 100 || cap < 1 || cap > (p == 7 ? 8 : 10) ||
            f.Any(x => (uint)x >= p) || e.Any(x => (uint)x >= p))
            throw new ArgumentException("Cut inputs");
        StackBasis[] spans = [new(p), new(p), new(p)];
        if (!CutInputs.TryGetValue(f, out var input))
            input = CutInputs.GetValue(f, key => PrepareCut(key, e, p));
        if (input.P != p || !f.AsSpan().SequenceEqual(input.Source) || !e.AsSpan().SequenceEqual(input.Residual))
            input = PrepareCut(f, e, p);
        if (!input.Independent)
            return new(false, true, after, 0, 0, 0, 0, null, 0, 0);
        for (int a = 0; a < 3; a++)
            foreach (ulong v in input.Initial[a])
                spans[a].Push(v, 16);
        if (spans.Any(x => x.Count > cap))
            return new(true, true, after, 0, 0, 0, 0, null, 0, 0);
        // An exact input with a rigid pair span cannot lose a product
        // when the flattening rank equals the replacement budget.
        int maskBound = 0, pruned = 0;
        if (useMinors && cap < release && e.All(x => x == 0))
        {
            var cert = Certificates.GetValue(f, key => new(p, RankMinorBound.Certificate(key, p), key.ToArray()));
            if (cert.P == p && f.AsSpan().SequenceEqual(cert.Source))
                maskBound = cert.Mask;
        }
        var vectors = input.Vectors;
        int nodes = 0;
        var matches = new List<ulong>();
        bool done = true;
        ulong through = after;
        void Visit(int top, int left, ulong prefix)
        {
            for (int i = left - 1; i < top; i++)
            {
                ulong last = prefix | (((1UL << left) - 1) << (i - left + 1));
                if (last <= after)
                    continue;
                if (nodes >= nodeBudget || matches.Count >= batch)
                {
                    done = false;
                    return;
                }
                nodes++;
                int a = 0;
                for (; a < 3; a++)
                {
                    spans[a].Push(vectors[3 * i + a], cap - ((maskBound >> a) & 1));
                    if (spans[a].Count > cap)
                        break;
                    if (spans[a].Count == cap && (maskBound & (1 << a)) != 0)
                    {
                        pruned++;
                        break;
                    }
                }
                if (a == 3)
                {
                    ulong chosen = prefix | (1UL << i);
                    if (left == 1)
                        matches.Add(chosen);
                    else
                        Visit(i, left - 1, chosen);
                }
                for (int j = Math.Min(a, 2); j >= 0; j--)
                    spans[j].Pop();
                if (!done)
                    return;
                through = last;
            }
        }
        Visit(h, release, 0);
        int denied = 0, open = 0, overflows = 0, koszul = 0, quadratic = 0;
        long directions = 0;
        var cases = new List<Case>();
        var masks = new List<ulong>();
        foreach (ulong mask in matches)
        {
            int[] z = e.ToArray();
            for (int j = 0; j < h; j++)
                if ((mask & (1UL << j)) != 0)
                {
                    int t = 48 * j;
                    for (int a = 0; a < 16; a++)
                        if (f[t + a] != 0)
                            for (int b = 0; b < 16; b++)
                                if (f[t + 16 + b] != 0)
                                    for (int c = 0; c < 16; c++)
                                    {
                                        int idx = 256 * a + 16 * b + c;
                                        z[idx] = (z[idx] + f[t + a] * f[t + 16 + b] * f[t + 32 + c]) % p;
                                    }
                }
            if (Prepare(z, p, cap) is not { } q)
            {
                if (Koszul(z, p, cap) || KoszulFive(z, p, cap))
                {
                    denied++;
                    koszul++;
                }
                else
                    open++;
                continue;
            }
            // Smaller projective spaces are cheaper to scan directly.
            if ((p == 5 && cap >= 8 || p == 7 && cap >= 7) && Quadratic(q))
            {
                denied++;
                quadratic++;
                continue;
            }
            long n = 0;
            for (int j = 0; j < q.Indices.Length; j++)
                n = n * p + 1;
            directions += n;
            cases.Add(q);
            masks.Add(mask);
        }
        var results = Analyze(cases.ToArray());
        int[]? best = null;
        var solutions = new List<int[]>();
        for (int i = 0; i < results.Length; i++)
        {
            var r = results[i];
            if (r.Count > 256)
                overflows++;
            if (r.Excluded)
            {
                denied++;
                continue;
            }
            if (r.Terms == null)
            {
                if (Koszul(cases[i].Tensor, p, cap) || KoszulFive(cases[i].Tensor, p, cap))
                {
                    denied++;
                    koszul++;
                }
                else
                    open++;
                continue;
            }
            int[] point = [.. f.Chunk(48).Where((_, j) => (masks[i] & (1UL << j)) == 0).SelectMany(x => x), .. r.Terms];
            if (point.Length > target * 48)
                throw new InvalidDataException("Cut cost");
            solutions.Add(point);
            if (best == null || point.Length < best.Length)
                best = point;
        }
        return new(true, done, through, nodes, matches.Count, denied, open, best, directions, overflows)
        {
            Solutions = solutions.ToArray(),
            Rigid = maskBound,
            MinorPrunes = pruned,
            QuadraticCuts = quadratic,
            KoszulCuts = koszul
        };
    }
}
