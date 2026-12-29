using System.Numerics;

internal static class RankSampleAudit
{
    internal sealed record Result(int Tested, int Failed, int Gap, int Axis, ulong Direction);
    private const ulong One = 0x1111111111111111UL, High = 8 * One;
    private readonly record struct Row(ulong A, ulong B, ulong C, ulong V)
    {
        internal int At(int i) => (int)(((i < 16 ? A : i < 32 ? B : C) >> (4 * (i % 16))) & 15);
        internal int Weight => Nonzero(A) + Nonzero(B) + Nonzero(C);
        private static int Nonzero(ulong a) => BitOperations.PopCount((a + 7 * One) & High);
        private static ulong Add(ulong x, ulong y, int p)
        {
            ulong s = x + y;
            return s - (((s + (ulong)(8 - p) * One) & High) >> 3) * (ulong)p;
        }
        internal Row Add(Row y, int p) => new(Add(A, y.A, p), Add(B, y.B, p), Add(C, y.C, p), Add(V, y.V, p));
        internal Row Times(int m, int p)
        {
            var v = this;
            for (int i = 1; i < m; i++)
                v = v.Add(this, p);
            return v;
        }
    }
    private static int MatrixRank(ulong v, int p)
    {
        Span<int> rows = stackalloc int[16];
        for (int i = 0; i < 16; i++)
            rows[i] = (int)(v >> (4 * i) & 15);
        int rank = 0;
        for (int j = 0; j < 4; j++)
        {
            int k = rank;
            while (k < 4 && rows[4 * k + j] == 0)
                k++;
            if (k == 4)
                continue;
            for (int h = j; h < 4; h++)
                (rows[4 * k + h], rows[4 * rank + h]) = (rows[4 * rank + h], rows[4 * k + h]);
            for (int i = rank + 1; i < 4; i++)
            {
                int w = p - rows[4 * i + j];
                if (w == p)
                    continue;
                for (int h = j; h < 4; h++)
                    rows[4 * i + h] = (rows[4 * i + h] * rows[4 * rank + j] + w * rows[4 * rank + h]) % p;
            }
            rank++;
        }
        return rank;
    }
    internal sealed record Coverage(bool Complete, int Radius, int Tested, int Failed, int Gap, int Axis, ulong Direction);
    // Three information sets of size 16. If their union misses at most one
    // coordinate, their total weight on any word of weight <=15 is <=17.
    internal static Coverage Exhaust(int[] f, int p)
    {
        if (f.Length != 2256 || p is not (3 or 5) || f.Any(x => (uint)x >= p))
            throw new ArgumentException();
        var rng = new Random(7241);
        int count = 0, failed = 0, best = 0, axis = 0, maxRadius = 0;
        ulong worst = 0;
        var rows = new Row[16];
        var current = new Row[16];
        for (int a = 0; a < 3; a++)
        {
            for (int i = 0; i < 16; i++)
            {
                int offset = 16 * a + i;
                ulong u = 0, v = 0, w = 0;
                for (int t = 0; t < 47; t++)
                {
                    ulong z = (ulong)f[48 * t + offset] << (4 * (t % 16));
                    if (t < 16)
                        u |= z;
                    else if (t < 32)
                        v |= z;
                    else
                        w |= z;
                }
                rows[i] = new(u, v, w, 1UL << (4 * i));
            }

            int[] order = Enumerable.Range(0, 47).ToArray();
            var bases = new Row[3][];
            var masks = new Row[3];
            int radius = 16;
            for (int attempt = 0; attempt < 64 && radius > 5; attempt++)
            {
                int[] used = new int[47];
                var sets = new Row[3][];
                var active = new Row[3];
                for (int h = 0; h < 3; h++)
                {
                    rng.Shuffle(order);
                    order = order.OrderBy(k => used[k]).ToArray();
                    rows.CopyTo(current, 0);
                    var ids = new int[16];
                    int rank = 0;
                    foreach (int j in order)
                    {
                        int i = rank;
                        while (i < 16 && current[i].At(j) == 0)
                            i++;
                        if (i == 16)
                            continue;
                        (current[i], current[rank]) = (current[rank], current[i]);
                        var pivot = current[rank];
                        int inv = 1;
                        while (inv * pivot.At(j) % p != 1)
                            inv++;
                        pivot = current[rank] = pivot.Times(inv, p);
                        for (i = 0; i < 16; i++)
                            if (i != rank)
                            {
                                int w = p - current[i].At(j);
                                if (w != p)
                                    current[i] = current[i].Add(pivot.Times(w, p), p);
                            }
                        ids[rank] = j;
                        used[j]++;
                        if (++rank == 16)
                            break;
                    }

                    if (rank != 16)
                        return new(false, 16, count, failed, best, axis, worst);
                    sets[h] = current.ToArray();
                    ulong Mask(int part) => ids.Where(j => j / 16 == part).Aggregate(0UL, (v, j) => v | (15UL << (4 * (j % 16))));
                    active[h] = new(Mask(0), Mask(1), Mask(2), 0);
                }
                int r = (15 + 48 - used.Count(x => x != 0)) / 3;
                if (r < radius)
                {
                    radius = r;
                    bases = sets;
                    masks = active;
                }
            }
            if (radius > 5)
                return new(false, radius, count, failed, best, axis, worst);
            maxRadius = Math.Max(maxRadius, radius);
            for (int h = 0; h < 3; h++)
            {
                var basis = bases[h];
                void Visit(int start, int weight, Row word)
                {
                    for (int i = start; i < 16; i++)
                    {
                        var v = word;
                        int limit = weight == 0 ? 2 : p;
                        for (int k = 1; k < limit; k++)
                        {
                            v = v.Add(basis[i], p);
                            int support = v.Weight;
                            if (support < 16)
                            {
                                bool prior = false;
                                for (int j = 0; j < h; j++)
                                {
                                    Row m = masks[j];
                                    if (new Row(m.A & v.A, m.B & v.B, m.C & v.C, 0).Weight <= radius)
                                    {
                                        prior = true;
                                        break;
                                    }
                                }
                                if (!prior)
                                {
                                    count++;
                                    int gap = 4 * MatrixRank(v.V, p) - support;
                                    if (gap > 0)
                                        failed++;
                                    if (gap > best)
                                    {
                                        best = gap;
                                        axis = a;
                                        worst = v.V;
                                    }
                                }
                            }
                            if (weight + 1 < radius)
                                Visit(i + 1, weight + 1, v);
                        }
                    }
                }
                Visit(0, 0, default);
            }
        }
        if (best > 0)
        {
            int weight = 0;
            for (int t = 0; t < 47; t++)
            {
                int v = 0;
                for (int j = 0; j < 16; j++)
                    v += f[t * 48 + axis * 16 + j] * (int)(worst >> (4 * j) & 15);
                if (v % p != 0)
                    weight++;
            }
            if (4 * MatrixRank(worst, p) - weight != best)
                throw new InvalidDataException("Coverage witness");
        }
        return new(true, maxRadius, count, failed, best, axis, worst);
    }
    internal static Result Confirm(int[] f) => Measure(f, 5, 32, 4937, 2);
    internal static Result Measure(int[] f, int p, int rounds, int seed = 1427, int triples = 0)
    {
        if (p is not (3 or 5 or 7) || f.Length != 2256 || f.Any(x => (uint)x >= p) || rounds < 1 || triples < 0 || triples > rounds)
            throw new ArgumentException();
        int failed = 0, count = 0, best = 0, axis = 0;
        ulong worst = 0;
        var seen = new HashSet<ulong>();
        var rng = new Random(seed);
        Span<int> order = stackalloc int[47];
        for (int j = 0; j < 47; j++)
            order[j] = j;
        Span<Row> rows = stackalloc Row[16], current = stackalloc Row[16];
        for (int a = 0; a < 3; a++)
        {
            seen.Clear();
            for (int i = 0; i < 16; i++)
            {
                int offset = 16 * a + i;
                ulong u = 0, v = 0, w = 0;
                for (int t = 0; t < 47; t++)
                {
                    ulong z = (ulong)f[48 * t + offset] << (4 * (t % 16));
                    if (t < 16)
                        u |= z;
                    else if (t < 32)
                        v |= z;
                    else
                        w |= z;
                }
                rows[i] = new(u, v, w, 1UL << (4 * i));
            }
            void Test(Row x)
            {
                int support = x.Weight;
                if (support >= 16)
                    return;
                if (x.V == 0)
                    throw new InvalidDataException("Noninvertible row operation");
                int first = (int)(x.V >> (BitOperations.TrailingZeroCount(x.V) & ~3) & 15);
                int inv = 1;
                while (first * inv % p != 1)
                    inv++;
                var key = x.Times(inv, p).V;
                if (!seen.Add(key))
                    return;
                count++;
                int gap = 4 * MatrixRank(key, p) - support;
                if (gap > 0)
                    failed++;
                if (gap > best)
                {
                    best = gap;
                    axis = a;
                    worst = key;
                }
            }
            for (int pass = 0; pass < rounds; pass++)
            {
                rows.CopyTo(current);
                rng.Shuffle(order);
                int rank = 0;
                foreach (int j in order)
                {
                    int i = rank;
                    while (i < 16 && current[i].At(j) == 0)
                        i++;
                    if (i == 16)
                        continue;
                    (current[i], current[rank]) = (current[rank], current[i]);
                    var pivot = current[rank];
                    int inv = 1;
                    while (inv * pivot.At(j) % p != 1)
                        inv++;
                    pivot = current[rank] = pivot.Times(inv, p);
                    for (i = 0; i < 16; i++)
                        if (i != rank)
                        {
                            int w = p - current[i].At(j);
                            if (w != p)
                                current[i] = current[i].Add(pivot.Times(w, p), p);
                        }
                    if (++rank == 16)
                        break;
                }
                for (int i = 0; i < 16; i++)
                {
                    var x = current[i];
                    Test(x);
                    for (int j = 0; j < i; j++)
                    {
                        var v = current[j];
                        for (int m = 1; m < p; m++)
                        {
                            v = v.Add(x, p);
                            Test(v);
                            if (pass < triples)
                                for (int k = 0; k < j; k++)
                                {
                                    var z = v;
                                    for (int l = 1; l < p; l++)
                                    {
                                        z = z.Add(current[k], p);
                                        Test(z);
                                    }
                                }
                        }
                    }
                }
            }
        }
        if (best > 0)
        {
            // Independently score the reported witness with scalar elimination.
            int support = 0;
            for (int t = 0; t < f.Length; t += 48)
            {
                int v = 0;
                for (int j = 0; j < 16; j++)
                    v += f[t + axis * 16 + j] * (int)(worst >> (4 * j) & 15);
                if (v % p != 0)
                    support++;
            }
            if (4 * MatrixRank(worst, p) - support != best)
                throw new InvalidDataException("Packed support mismatch");
        }
        return new(count, failed, best, axis, worst);
    }
}
