using System.Numerics;
using System.Text.Json;
using System.Runtime.CompilerServices;
class Study
{
    public record Entry(int K, int M, int Id, int Index, int Variant, int[] Tags, int[] Left, int[] Right, int[][] Target);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int Neg(int x) => ((x & 255) << 8) | (x >> 8);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int Add(int a, int b)
    {
        int u = a & 255, v = a >> 8, x = b & 255, y = b >> 8;
        return (u & ~(x | y)) | (x & ~(u | v)) | (v & y) | (((v & ~(x | y)) | (y & ~(u | v)) | (u & x)) << 8);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int S(int a, int k) => k == 0 ? 0 : k == 1 ? a : Neg(a);
    static int At(int a, int i) => (a >> i & 1) + 2 * (a >> (8 + i) & 1);
    static int Pack(IEnumerable<int> row)
    {
        int x = 0, i = 0;
        foreach (int t in row)
        { if (t != 0) x |= 1 << (i + 8 * (t - 1)); i++; }
        return x;
    }
    static int Lead(int a) => BitOperations.TrailingZeroCount((uint)((a | (a >> 8)) & 255));
    static int Norm(int a) => a == 0 || At(a, Lead(a)) == 1 ? a : Neg(a);
    static int[] Lines(int d)
    {
        List<int> result = [];
        for (int i = 1; i < (int)Math.Pow(3, d); i++)
        {
            int v = 0;
            for (int t = i, j = 0; t > 0; j++, t /= 3)
            if (t % 3 != 0)
                v |= 1 << (j + 8 * (t % 3 - 1));
            if (v == Norm(v))
                result.Add(v);
        }
        return result.ToArray();
    }
    static bool Put(Span<int> piv, int z)
    {
        while (z != 0)
        { int i = Lead(z); z = Norm(z); if (piv[i] == 0) { piv[i] = z; return true; } z = Add(z, Neg(piv[i])); }
        return false;
    }
    static int Dimension(IEnumerable<int> rows)
    {
        int r = 0;
        Span<int> piv = stackalloc int[8];
        piv.Clear();
        foreach (var x in rows)
        if (Put(piv, x))
            r++;
        return r;
    }
    static int[] Product(int u, int v) => Enumerable.Range(0, 8).Select(i => S(v, At(u, i))).ToArray();
    static int[] Mix(int[][] mats, int vec)
    {
        int[] output = new int[8];
        for (int i = 0; i < mats.Length; i++)
        for (int j = 0; j < 8; j++)
            output[j] = Add(output[j], S(mats[i][j], At(vec, i)));
        return output;
    }
    static Entry Shear(Entry q, int variant)
    {
        var rng = new Random(q.Index * 101 + variant * 100019 + q.Id * 23);
        var l = q.Left.ToArray();
        var r = q.Right.ToArray();
        var pairs = (from i in Enumerable.Range(0, q.M) from j in Enumerable.Range(0, q.M) where i != j && q.Tags[i] == q.Tags[j] select (i, j)).ToArray();
        if (pairs.Length == 0)
            return q;
        for (int t = 0; t < 1 + variant % 7; t++)
        {
            var (i, j) = pairs[rng.Next(pairs.Length)];
            int a = rng.Next(1, 3);
            int x = Add(l[i], S(l[j], a)), y = Add(r[j], S(r[i], 3 - a));
            if (x == 0 || y == 0)
                continue;
            l[i] = x;
            r[j] = y;
        }
        return q with { Left = l, Right = r, Variant = variant };
    }
    static IEnumerable<Entry> Load()
    {
        var T = JsonDocument.Parse(File.ReadAllText("RankCore.json")).RootElement.GetProperty("tensorNumerators").EnumerateArray()
            .SelectMany(a => a.EnumerateArray()).SelectMany(a => a.EnumerateArray()).Select(x => (x.GetInt32() % 3 + 3) % 3).ToArray();
        int index = 0;
        foreach (var line in File.ReadLines("RankTriples.csv"))
        {
            var parts = line.Split(',');
            int h = int.Parse(parts[1]), m = int.Parse(parts[5]);
            var base3 = parts.Skip(2).Take(3).Select(s => Pack(s.Select(z => z - '0'))).ToList();
            for (int j = 0; j < 8; j++)
            if (Dimension(base3.Append(1 << j)) > base3.Count)
                base3.Add(1 << j);
            int Value(int v, int j, int k) => Enumerable.Range(0, 8).Sum(i => At(v, i) * T[h == 0 ? 64 * i + 8 * j + k : h == 1 ? 64 * k + 8 * i + j : 64 * j + 8 * k + i]) % 3;
            var target = base3.Select(v => Enumerable.Range(0, 8).Select(j => Pack(Enumerable.Range(0, 8).Select(k => Value(v, j, k)))).ToArray()).ToArray();
            int[] Read(int begin, int len) => Enumerable.Range(0, m).Select(j => Pack(parts[6].Substring(19 * j + begin, len).Select(z => z - '0'))).ToArray();
            yield return new(3, m, int.Parse(parts[0]), index++, 0, Read(0, 3), Read(3, 8), Read(11, 8), target);
        }
    }
    static string Key(Entry q) => string.Join(',', q.Left.Zip(q.Right, (x, y) => ((uint)Norm(x) << 16) | (uint)Norm(y)).Order());
    static int[][] Products(Entry q)
    {
        var a = q.Left.Zip(q.Right, Product).ToArray();
        for (int i = 0; i < q.K; i++)
        for (int j = 0; j < 8; j++)
        {
            int v = 0;
            for (int t = 0; t < q.M; t++)
                v = Add(v, S(a[t][j], At(q.Tags[t], i)));
            if (v != q.Target[i][j])
                throw new Exception("bad defining slice");
        }
        return a;
    }
    static IEnumerable<Entry> Orbit(Entry q)
    {
        int[][] g = Enumerable.Range(0, q.M).GroupBy(i => q.Tags[i]).Where(p => p.Count() > 1).Select(p => p.ToArray()).ToArray();
        IEnumerable<Entry> Next(Entry x, int t)
        {
            if (t == g.Length)
            { yield return x; yield break; }
            if (g[t].Length != 2)
                throw new Exception("large group");
            int i = g[t][0], j = g[t][1];
            if (Dimension([x.Left[i], x.Left[j]]) != 2 || Dimension([x.Right[i], x.Right[j]]) != 2)
                throw new Exception("dependent");
            int[] u = Lines(2);
            for (int a = 0; a < 4; a++)
            for (int b = a + 1; b < 4; b++)
            {
                int s = At(u[a], 0), p = At(u[a], 1), r = At(u[b], 0), v = At(u[b], 1), det = (s * v - p * r + 6) % 3;
                int[] l = x.Left.ToArray(), y = x.Right.ToArray();
                l[i] = Add(S(x.Left[i], s), S(x.Left[j], p));
                l[j] = Add(S(x.Left[i], r), S(x.Left[j], v));
                y[i] = S(Add(S(x.Right[i], v), Neg(S(x.Right[j], r))), det);
                y[j] = S(Add(S(x.Right[j], s), Neg(S(x.Right[i], p))), det);
                foreach (var z in Next(x with { Left = l, Right = y }, t + 1))
                    yield return z;
            }
        }
        return Next(q, 0);
    }
    static Entry[] All()
    {
        List<Entry> entries = [];
        foreach (var g in Load().Where(x => x.K == 3).GroupBy(x => x.Id))
        {
            var seen = new HashSet<string>();
            foreach (var q in g)
            {
                int t = 0;
                foreach (var x in Orbit(q))
                {
                    if (seen.Add(Key(x)))
                        entries.Add(x with { Variant = t });
                    t++;
                }
            }
            Console.WriteLine($"{g.Key} m{g.First().M} count {seen.Count}");
        }
        return entries.ToArray();
    }
    static void Main(string[] args)
    {
        Directory.SetCurrentDirectory(args[0]);
        var ranks = File.ReadLines("orbit.csv").Skip(1).Select(s => s.Split(',')).ToDictionary(a => (int.Parse(a[3]), int.Parse(a[4])), a => a[16]);
        using var writer = new StreamWriter("replay.csv");
        foreach (var q in All())
        {
            _ = Products(q);
            writer.WriteLine($"{q.Id},{q.Index},{q.Variant},{ranks[(q.Index, q.Variant)]},{string.Join(',', q.Tags)},{string.Join(',', q.Left)},{string.Join(',', q.Right)}");
        }
    }
}
