using System.Runtime.CompilerServices;
using Move = RankCrossChange.Move;

internal static partial class RankGpu
{
    private readonly record struct IndependentPair(Move First, Move Second, int Delta);
    private readonly record struct Step(Move Move, int[] Directions, int[] Changes, int Delta);
    // Only immutable pool entries are keyed here. Retiring the entry also retires the menu.
    private static readonly ConditionalWeakTable<FullEntry, IndependentPair[]> DirectionMenus = new();

    private static IndependentPair[] IndependentChanges(byte[] source, int[] error, int p)
    {
        var spaces = CrossSpans(source, p);
        var names = new Dictionary<string, int>();
        int Tag(int first, int second, int axis)
        {
            int[] row = new int[256];
            for (int i = 0; i < 16; i++)
                if (source[first + i] != 0)
                    for (int j = 0; j < 16; j++)
                        row[16 * i + j] = source[first + i] * source[second + j] % p;
            if (!spaces[axis].Direction(row))
                return 0;
            string key = string.Create(256, row, (dst, src) =>
            {
                for (int i = 0; i < 256; i++)
                    dst[i] = (char)src[i];
            });
            if (!names.TryGetValue(key, out int tag))
                names[key] = tag = names.Count + 1;
            return tag;
        }
        var steps = new List<Step>();
        Span<int> nz = stackalloc int[141];
        nz.Clear();
        for (int i = 0; i < source.Length; i++)
            if (source[i] != 0)
                nz[i / 16]++;
        for (int t = 0; t < 2256; t += 48)
            for (int s = 0; s < 2256; s += 48)
                if (t != s)
                    for (int a = 0; a < 3; a++)
                    {
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        int size = nz[t / 16 + a] * nz[s / 16 + b];
                        if (size == 0 || size > 9)
                            continue;
                        int ta = t + 16 * a, sb = s + 16 * b, tc = t + 16 * c, sc = s + 16 * c;
                        int[]? tags = null;
                        for (int f = 1; f < p; f++)
                            for (int g = 1; g < p; g++)
                            {
                                int count = 0;
                                for (int k = 0; k < 16; k++)
                                    if ((f * source[sc + k] + g * source[tc + k]) % p != 0)
                                        count++;
                                if (count == 0 || count * size > 9)
                                    continue;
                                if (tags == null)
                                {
                                    // The two changed terms add one line per mode, independent of f and g.
                                    tags = new int[3];
                                    tags[a] = Tag(sb, tc, a);
                                    tags[b] = Tag(sc, ta, b);
                                    tags[c] = Tag(ta, sb, c);
                                }
                                if (tags[0] == 0 || tags[1] == 0 || tags[2] == 0)
                                    continue;
                                int[] changes = new int[size * count];
                                int m = 0, delta = 0;
                                for (int i = 0; i < 16; i++)
                                    if (source[ta + i] != 0)
                                        for (int j = 0; j < 16; j++)
                                            if (source[sb + j] != 0)
                                                for (int k = 0; k < 16; k++)
                                                {
                                                    int d = source[ta + i] * source[sb + j] * (f * source[sc + k] + g * source[tc + k]) % p;
                                                    if (d == 0)
                                                        continue;
                                                    int z = (i << (8 - 4 * a)) + (j << (8 - 4 * b)) + (k << (8 - 4 * c));
                                                    changes[m++] = 8 * z + d;
                                                    delta += error[z] == 0 ? 1 : error[z] == d ? -1 : 0;
                                                }
                                steps.Add(new(new(t, s, a, f, g, m), tags, changes, delta));
                            }
                    }
        var top = steps.OrderBy(x => x.Delta).Take(512).ToArray();
        var buckets = new List<(int, int)>?[37];
        for (int i = 0; i < top.Length; i++)
            for (int j = 0; j < i; j++)
            {
                var x = top[i];
                var y = top[j];
                var l = x.Move;
                var r = y.Move;
                if (l.Left == r.Left || l.Left == r.Right || l.Right == r.Left || l.Right == r.Right)
                    continue;
                if (x.Directions[0] == y.Directions[0] || x.Directions[1] == y.Directions[1] || x.Directions[2] == y.Directions[2])
                    continue;
                int cost = x.Delta + y.Delta;
                foreach (int e in x.Changes)
                    foreach (int h in y.Changes)
                        if (e / 8 == h / 8)
                        {
                            int z = error[e / 8], u = e % 8, v = h % 8;
                            int V(int n) => n % p == 0 ? 0 : 1;
                            cost += V(z - u - v) + V(z) - V(z - u) - V(z - v);
                        }
                var bucket = buckets[cost + 18] ??= new();
                if (bucket.Count < 4096)
                    bucket.Add((i, j));
            }
        var menu = new List<IndependentPair>();
        for (int k = 0; k < buckets.Length; k++)
            if (buckets[k] is { } bucket)
                foreach (var (i, j) in bucket)
                {
                    menu.Add(new(top[i].Move, top[j].Move, k - 18));
                    if (menu.Count == 4096)
                        return menu.ToArray();
                }
        return menu.ToArray();
    }

    private static IndependentPair[] AvailableChanges(IndependentPair[] menu, byte[] locks)
    {
        bool Free(Move m) => locks[m.Right + 16 * m.Axis] == 0 && locks[m.Left + 16 * ((m.Axis + 1) % 3)] == 0;
        var result = new List<IndependentPair>(48);
        foreach (var pair in menu)
            if (Free(pair.First) && Free(pair.Second))
            {
                result.Add(pair);
                if (result.Count == 48)
                    break;
            }
        return result.ToArray();
    }

    private static bool TwoDirections(ModularRows[] spaces, byte[] parent, ReadOnlySpan<byte> item, int p)
    {
        for (int a = 0; a < 3; a++)
        {
            int[]? first = null;
            bool two = false;
            for (int j = 0; j < 47; j++)
            {
                if (parent.AsSpan(j * 48, 48).SequenceEqual(item.Slice(j * 48, 48)))
                    continue;
                var row = CrossPair(item, j, a, p);
                if (!spaces[a].Direction(row))
                    continue;
                if (first == null)
                    first = row;
                else if (!first.AsSpan().SequenceEqual(row))
                {
                    two = true;
                    break;
                }
            }
            if (!two)
                return false;
        }
        // Require a nonredundant endpoint before charging an independent hit.
        for (int a = 0; a < 3; a++)
        {
            var basis = new ModularRows(256, p);
            for (int j = 0; j < 47; j++)
                if (!basis.Add(CrossPair(item, j, a, p)))
                    return false;
        }
        return true;
    }
}
