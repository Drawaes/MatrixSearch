using System.Numerics;

internal static class SupportDistance
{
    private static uint[] Encode(int[] x, int axis)
    {
        var a = new uint[x.Length / 48];
        for (int i = 0; i < a.Length; i++)
            for (int j = 0; j < 16; j++)
            {
                int v = x[i * 48 + axis * 16 + j];
                if (v != 0)
                    a[i] |= 1U << (16 * (v - 1) + j);
            }
        return a;
    }
    private static uint Minus(uint t) => t >> 16 | t << 16;
    private static uint Canon(uint t) => Math.Min(t, Minus(t));
    private static uint Add(uint x, uint y)
    {
        uint a = x & 65535, b = x >> 16, c = y & 65535, d = y >> 16;
        uint u = ~(a | b), v = ~(c | d);
        return (a & v) | (u & c) | (b & d) | (((b & v) | (u & d) | (a & c)) << 16);
    }
    static int[] Stats(uint[] w)
    {
        int n = w.Length;
        var parent = Enumerable.Range(0, n).ToArray();
        int Find(int i)
        {
            while (parent[i] != i)
                i = parent[i];
            return i;
        }
        var byKey = new Dictionary<uint, ulong>();
        ulong used = 0;
        int hits = 0;
        for (int i = 0; i < n; i++)
        {
            var c = Canon(w[i]);
            if (c == 0)
                throw new Exception("zero factor");
            if (byKey.TryGetValue(c, out ulong mask))
            {
                var free = mask & ~used;
                if (free != 0)
                {
                    hits++;
                    used |= 1UL << i | 1UL << BitOperations.TrailingZeroCount(free);
                }
            }
            byKey[c] = mask | (1UL << i);
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++)
                if (Canon(w[i]) != Canon(w[j]))
                    for (int q = 1; q <= 2; q++)
                    {
                        uint key = Canon(Add(w[i], q == 1 ? w[j] : Minus(w[j])));
                        if (!byKey.TryGetValue(key, out ulong mask))
                            continue;
                        mask &= (1UL << j) - 1;
                        while (mask != 0)
                        {
                            int k = BitOperations.TrailingZeroCount(mask);
                            mask &= mask - 1;
                            parent[Find(i)] = Find(k);
                            parent[Find(j)] = Find(k);
                            ulong edge = 1UL << i | 1UL << j | 1UL << k;
                            if ((edge & used) == 0)
                            {
                                used |= edge;
                                hits++;
                            }
                        }
                    }
        int upper = Enumerable.Range(0, n).GroupBy(Find).Sum(g => g.Count() / 3);
        return [n - byKey.Count, upper, hits];
    }
    private static Dictionary<string, int> Terms(int[] seed) => SupportProfile.Key(seed).Split(',').GroupBy(t => t).ToDictionary(g => g.Key, g => g.Count());
    private static readonly Lazy<Dictionary<string, int>> Reference = new(ReferenceCounts);

    private static readonly Lazy<int[]> Seed = new(LoadSeed);
    private static int[] LoadSeed()
    {
        using var input = SolverTables.Embedded("RankOrbitSeeds.json");
        using var json = System.Text.Json.JsonDocument.Parse(input);
        var f = json.RootElement.GetProperty("Sixteenths").EnumerateArray().Select(z => (z.GetInt32() % 3 + 3) % 3).ToArray();
        if (f.Length != 2304 || RankGauge47.Error(f, 3).Any(z => z != 0))
            throw new InvalidDataException("Invalid reference");
        return f;
    }

    internal static int[] Deletion(int seed, int lane, int index, out int[] frame)
    {
        // Only the last sixteen deletions pass the full ternary support test.
        if (index is < 32 or >= 48)
            throw new ArgumentOutOfRangeException(nameof(index));
        var f = Seed.Value;
        var v = f[..(48 * index)].Concat(f[(48 * index + 48)..]).ToArray();
        var random = new Random(unchecked(seed + 97 * lane));
        frame = f.ToArray();
        v = RankGauge47.Reduce(v, 3, random, 72, true, out _, frame);
        int count = (seed >> 8) & 3;
        if (count != 0)
            v = SupportExchange.Move(v, random, 24, 40);
        if (count > 1)
            v = SupportExchange.Move(v, random, 24, 40);
        frame = SupportProfile.Shifted(frame, seed, lane);
        return SupportProfile.Shifted(v, seed, lane);
    }

    private static Dictionary<string, int> ReferenceCounts()
    {
        var f = Seed.Value;
        // Sixteen disjoint proper triples on the first leg. The other legs
        // have neither proportional pairs nor dependent triples.
        for (int axis = 0; axis < 3; axis++)
        {
            var w = Encode(f, axis);
            var dirs = w.Select(Canon).ToHashSet();
            var covered = new HashSet<int>();
            if (dirs.Count != 48 || dirs.Contains(0))
                throw new InvalidDataException("Reference directions");
            for (int i = 0; i < 48; i++)
                for (int j = 0; j < i; j++)
                    for (int sign = 1; sign <= 2; sign++)
                    {
                        var key = Canon(Add(w[i], sign == 1 ? w[j] : Minus(w[j])));
                        if (!dirs.Contains(key))
                            continue;
                        int k = Array.FindIndex(w, v => Canon(v) == key);
                        if (k >= j)
                            continue;
                        if (axis != 0 || !covered.Add(i) || !covered.Add(j) || !covered.Add(k))
                            throw new InvalidDataException("Reference circuits");
                    }
            if (axis == 0 && covered.Count != 48)
                throw new InvalidDataException("Incomplete circuits");
        }
        return Terms(f);
    }

    // Each duplicate direction costs a slot. At most one reference leg
    // has dependent triples. A 47-slot match after d edits must preserve
    // at least 15-d disjoint triples on that leg. Counts only bound edits.
    internal static int LowerBound(int[] x)
    {
        var reference = Reference.Value;
        var st = Enumerable.Range(0, 3).Select(i => Stats(Encode(x, i))).ToArray();
        int surplus = Terms(x).Sum(pair => Math.Max(0, pair.Value - reference.GetValueOrDefault(pair.Key)));
        int disjoint = st.Select(t => t[2]).OrderDescending().ElementAt(1);
        return new[] { surplus, st.Max(t => t[0]), x.Length / 48 - 32 - st.Max(t => t[1]), disjoint }.Max();
    }
}
