using System.Numerics;

partial class Search
{
    // For each base point i, quotient the other points by i. Equal projective
    // images give all collinear triples. Repeat in those quotients for planes.
    static bool Zero(int[] a) => Array.TrueForAll(a, x => x == 0);
    int[] Quot(int[] x, int[] a)
    {
        int i = Array.FindIndex(a, u => u != 0);
        var v = (int[])x.Clone();
        if (i >= 0 && x[i] != 0)
            Sub(v, a, M(x[i] * Inv(a[i])));
        return v;
    }
    IEnumerable<int[]> Circuits(int[][] c)
    {
        int n = c[0].Length - 1;
        var alpha = c.Select(v => v[n]).ToArray();
        var pts = Range(n).Select(i => Quot(c.Select(r => r[i]).ToArray(), alpha)).ToArray();
        var keys = pts.Select(v => Zero(v) ? "" : Line(v)).ToArray();
        for (int i = 0; i < n; i++)
        {
            if (keys[i] == "")
            { yield return [i]; continue; }
            var seen = new Dictionary<string, List<int>>();
            for (int j = i + 1; j < n; j++)
            {
                if (keys[j] == "")
                    continue;
                if (keys[i] == keys[j])
                { yield return [i, j]; continue; }
                var key = Line(Quot(pts[j], pts[i]));
                if (!seen.TryGetValue(key, out var group))
                    seen[key] = group = [];
                foreach (int k in group)
                    if (keys[j] != keys[k])
                        yield return [i, k, j];
                group.Add(j);
            }
        }
    }
    static IEnumerable<int> Bits(ulong v)
    {
        while (v != 0)
        { yield return BitOperations.TrailingZeroCount(v); v &= v - 1; }
    }
    // Generate all size >= (dimension+1) flats of rank <=3. Prefix
    // independence permits pruning. Closure includes parallel points.
    IEnumerable<ulong> Flats(int[][] x, int dim)
    {
        var found = new HashSet<ulong>();
        int n = x.Length;
        void Extend(int[][] q, int start, int left)
        {
            if (left == 1)
            {
                ulong zero = 0;
                var map = new Dictionary<string, ulong>();
                for (int i = 0; i < n; i++)
                {
                    if (Zero(q[i]))
                    { zero |= 1UL << i; continue; }
                    var k = Line(q[i]);
                    map[k] = map.GetValueOrDefault(k) | (1UL << i);
                }
                foreach (var val in map.Values)
                    if (BitOperations.PopCount(val | zero) > dim)
                        found.Add(val | zero);
                return;
            }
            for (int j = start; j < n; j++)
            {
                if (Zero(q[j]))
                    continue;
                var next = Array.ConvertAll(q, v => Quot(v, q[j]));
                Extend(next, j + 1, left - 1);
            }
        }
        if (Rank(x, 16) < dim)
            found.Add((1UL << n) - 1);
        else
            Extend(x, 0, dim);
        return found;
    }
    static IEnumerable<ulong> Choose(ulong mask, int size)
    {
        if (size == 0)
        { yield return 0; yield break; }
        while (BitOperations.PopCount(mask) >= size)
        {
            ulong rest = mask & (mask - 1), bit = mask ^ rest;
            foreach (var sub in Choose(rest, size - 1))
                yield return sub | bit;
            mask = rest;
        }
    }
    IEnumerable<int[]> Boxes(Term[] x)
    {
        var b = x.Select(t => t.B).ToArray();
        var c = x.Select(t => t.C).ToArray();
        foreach (int dim in new[] { 1, 2, 3 })
        {
            var seen = new HashSet<ulong>();
            foreach (var flat in Flats(b, dim))
            {
                for (int k = dim + 1; k <= (dim == 3 ? 6 : dim + 1); k++)
                    foreach (var mask in Choose(flat, k))
                    {
                        if (!seen.Add(mask))
                            continue;
                        int[] ids = Bits(mask).ToArray();
                        int rc = Rank(ids.Select(i => c[i]), 16);
                        if (dim == 1 || rc <= dim)
                            yield return ids;
                    }
            }
            if (dim == 1)
                foreach (var flat in Flats(c, 1))
                    foreach (var mask in Choose(flat, 2))
                        if (seen.Add(mask))
                            yield return Bits(mask).ToArray();
        }
    }
    static string Histogram(int[][] ks) => string.Join(',', ks.GroupBy(k => k.Length).OrderBy(g => g.Key).Select(g => $"{g.Key}x{g.Count()}"));
}
