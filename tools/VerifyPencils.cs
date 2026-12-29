// dotnet run -c Release --file tools/VerifyPencils.cs -- <audit directory>
using System.Text.Json;
using System.Security.Cryptography;

Directory.SetCurrentDirectory(args[0]);
var core = JsonDocument.Parse(File.ReadAllBytes("RankCore.json")).RootElement;
var terms = core.GetProperty("control16Numerators").EnumerateArray().Select(t => t.EnumerateArray()
    .Select(a => a.EnumerateArray().Select(v => Mod(v.GetInt32())).ToArray()).ToArray()).ToArray();
var target = core.GetProperty("tensorNumerators").EnumerateArray().SelectMany(a => a.EnumerateArray())
    .SelectMany(a => a.EnumerateArray()).Select(t => Mod(t.GetInt32())).ToArray();
var maps = File.ReadLines("Maps.csv").Select(Parse).ToArray();
int[] slots = [3, 16, 34, 41, 12, 32, 42, 44, 35, 36, 39, 45, 14, 17, 38, 40];
var origin = maps[0];
static int[] Parse(string s) => s.Split(',').Select(int.Parse).ToArray();
static int Mod(int x) => (x % 3 + 3) % 3;
static int[] Add(int[] a, int[] b, int k) => a.Zip(b, (x, y) => Mod(x + k * y)).ToArray();
static int Dot(int[] a, int[] b) => a.Zip(b, (x, y) => x * y).Sum() % 3;
static int[] Unit(int i) => Enumerable.Range(0, 8).Select(j => i == j ? 1 : 0).ToArray();
static int[] Vector(int x) => Enumerable.Range(0, 8).Select(_ => { int y = x % 3; x /= 3; return y; }).ToArray();
static int Code(int[] v)
{
    int s = v.FirstOrDefault(x => x != 0), n = 0;
    for (int i = v.Length - 1; i >= 0; i--)
        n = n * 3 + v[i] * s % 3;
    return n;
}
static int[][] Lines(int n) => Enumerable.Range(1, (int)Math.Pow(3, n) - 1).Select(Vector)
    .Where(x => x.First(t => t != 0) == 1).ToArray();
static int Rank(IEnumerable<int[]> input)
{
    int[][] piv = new int[8][];
    int n = 0;
    foreach (var a in input)
    {
        var v = a;
        for (int i = 7; i >= 0; i--)
        if (v[i] != 0)
        {
            if (piv[i] == null)
            { piv[i] = v; n++; break; }
            v = Add(v, piv[i], -v[i] * piv[i][i]);
        }
    }
    return n;
}
static (int, int, int) Key(int h, int[] a, int[] b)
{
    int[] x = [Code(a), Code(b), Code(Add(a, b, 1)), Code(Add(a, b, -1))];
    Array.Sort(x);
    return (h, x[0], x[1]);
}
static (int h, int[] a, int[] b) Input(string line)
{
    var p = line.Split(',');
    return (int.Parse(p[0]), p[1].Select(t => t - '0').ToArray(), p[2].Select(t => t - '0').ToArray());
}
var blocks = new[] { ("RankPencils.csv", "orbits.csv", 38), ("one.csv", "one-orbits.csv", 174), ("both-deficient.csv", "both-orbits.csv", 236) };
var checks = blocks.Select(pair =>
{
    var raw = File.ReadLines(pair.Item1).Skip(pair.Item3 == 38 ? 1 : 0).ToArray();
    if (pair.Item3 == 38)
        new Random(71953).Shuffle(raw);
    var rows = raw.Select(Input).ToArray();
    var index = rows.Select((x, i) => (Key(x.h, x.a, x.b), i)).ToDictionary(z => z.Item1, z => z.i);
    var groups = File.ReadLines(pair.Item2).Select(Parse).ToArray();
    if (groups.Length != pair.Item3 || !groups.SelectMany(g => g).Order().SequenceEqual(Enumerable.Range(0, raw.Length)))
        throw new Exception("partition");
    return (rows, index, groups, seen: groups.Select(_ => new HashSet<int>()).ToArray());
}).ToArray();
int Ratio(int[] row, int h, int i) => Mod(row[20 + 17 * h] * row[21 + 17 * h + i]);
// Solve each 8x8 change of dual coordinates directly by elimination against
// the 16 factor evaluations. Apply to the two pencil vectors, not their signatures.
foreach (var map in maps.Skip(1))
{
    int[] weights = Enumerable.Repeat(1, 16).ToArray();
    for (int h = 0; h < 3; h++)
    {
        int from = origin[17 + h], g = map[17 + h], to = origin[17 + g];
        var eq = new int[16][];
        for (int j = 0; j < 16; j++)
        {
            int q = Array.IndexOf(slots, map[1 + j]);
            int z = Ratio(origin, h, j) * Ratio(map, h, j) * Ratio(origin, g, q) % 3;
            weights[j] = weights[j] * z % 3;
            eq[j] = [.. terms[origin[1 + q]][to], .. terms[origin[1 + j]][from].Select(x => x * z % 3)];
        }
        for (int i = 0; i < 8; i++)
        {
            int k = Array.FindIndex(eq, i, v => v[i] != 0);
            if (k < 0)
                throw new Exception("singular");
            (eq[i], eq[k]) = (eq[k], eq[i]);
            if (eq[i][i] == 2)
                eq[i] = eq[i].Select(x => x * 2 % 3).ToArray();
            for (int j = 0; j < 16; j++)
            if (j != i)
                eq[j] = Add(eq[j], eq[i], -eq[j][i]);
        }
        var transform = eq[..8].Select(x => x[8..]).ToArray();
        if (Rank(transform) != 8 || eq[8..].SelectMany(t => t).Any(x => x != 0))
            throw new Exception("invalid map");
        int[] Apply(int[] v) => transform.Select(x => Dot(x, v)).ToArray();
        foreach (var set in checks)
        for (int j = 0; j < set.groups.Length; j++)
        {
            var (axis, a, b) = set.rows[set.groups[j][0]];
            if (axis == from)
                set.seen[j].Add(set.index[Key(to, Apply(a), Apply(b))]);
        }
    }
    if (weights.Any(x => x != 1))
        throw new Exception("scaling");
}
foreach (var set in checks)
{
    for (int j = 0; j < set.groups.Length; j++)
    if (!set.seen[j].SetEquals(set.groups[j]))
        throw new Exception("orbit mismatch");
    Console.WriteLine($"Verified {set.rows.Length} cases from {set.groups.Length} representatives");
}
var points = Lines(8);
int Combine(int a, int b, int s)
{
    int c = 0, k = 1, scale = 0;
    for (int i = 0; i < 8; i++, k *= 3, a /= 3, b /= 3)
    {
        int d = Mod(a % 3 + s * (b % 3));
        if (scale == 0)
            scale = d;
        c += k * (d * scale % 3);
    }
    return c;
}
var tests = File.ReadLines("one-star.csv").Select(Parse).Where(x => x[2] > 0).Select(z => z[0]).Order().ToArray();
if (tests.Length != 17) throw new Exception("unexpected final cases");
var witness = new string[tests.Length];
Parallel.For(0, tests.Length, new ParallelOptions { MaxDegreeOfParallelism = 6 }, idx =>
{
    var s = tests[idx];
    var (h, a, b) = checks[1].rows[s];
    var dirs = new List<int[]> { a, b };
    for (int k = 7; k >= 0; k--)
    if (Rank(dirs.Append(Unit(k))) > dirs.Count)
        dirs.Add(Unit(k));
    int[][] Slice(int[] v)
    {
        int[][] t = Enumerable.Range(0, 8).Select(_ => new int[8]).ToArray();
        for (int i = 0; i < 512; i++)
        {
            int[] x = [i / 64, i / 8 % 8, i % 8];
            ref int z = ref t[x[(h + 1) % 3]][x[(h + 2) % 3]];
            z = (z + v[x[h]] * target[i]) % 3;
        }
        return t;
    }
    var m = dirs.Select(Slice).ToArray();
    if (Rank(m[0].Concat(m[1])) != 8)
        m = m.Select(t => Enumerable.Range(0, 8).Select(i => t.Select(r => r[i]).ToArray()).ToArray()).ToArray();
    // Orient with independent columns, so dual rows act on the right by transposition.
    var rows = new List<(int[] w, int[] y, int[][] obs)>();
    foreach (var w in points)
    {
        var obs = m.Select(t => t.Select(r => Dot(r, w)).ToArray()).ToArray();
        if (Rank(obs[..2]) == 1)
            rows.Add((w, obs.Take(2).First(x => Code(x) != 0), obs[2..]));
    }
    if (rows.Count >= 128)
        throw new Exception();
    var span = new Dictionary<UInt128, bool>();
    bool Full(UInt128 mask)
    {
        if (UInt128.PopCount(mask) < 8)
            return false;
        if (!span.TryGetValue(mask, out bool good))
            span[mask] = good = Rank(rows.Where((r, i) => (mask & (UInt128.One << i)) != 0).Select(r => r.w)) == 8;
        return good;
    }
    var edges = new Dictionary<int, UInt128[]>();
    var units = new Dictionary<int, UInt128[]>();
    foreach (var v in Lines(6))
    {
        var by = new Dictionary<int, UInt128>();
        for (int i = 0; i < rows.Count; i++)
        {
            var (_, y, obs) = rows[i];
            var x = new int[8];
            for (int j = 0; j < 6; j++)
                x = Add(x, obs[j], v[j]);
            for (int z = 0; z < 3; z++)
            { int k = Code(Add(x, y, z)); by[k] = by.GetValueOrDefault(k) | (UInt128.One << i); }
        }
        var zero = by.GetValueOrDefault(0);
        if (Full(zero))
            throw new Exception("possible zero");
        by.Remove(0);
        var singles = by.Values.Select(x => x | zero).Where(Full).Distinct().ToArray();
        if (singles.Length != 0)
            units.Add(Code(v), singles);
        var planes = singles.ToHashSet();
        foreach (int x in by.Keys)
        foreach (int y in by.Keys)
        if (x < y)
        {
            var q = zero | by[x] | by[y] | by.GetValueOrDefault(Combine(x, y, 1)) | by.GetValueOrDefault(Combine(x, y, -1));
            if (Full(q))
                planes.Add(q);
        }
        if (planes.Count != 0)
            edges.Add(Code(v), planes.ToArray());
    }

    var all = edges.Keys.OrderByDescending(x => x).ToArray();
    var solo = units.Keys.OrderByDescending(x => x).ToArray();
    long nodes = 0;
    int[] chosen = new int[6];
    int[] signs = new int[6];
    bool Search(int n, int singles, int start, HashSet<UInt128> masks)
    {
        if (n == 6)
            return true;
        nodes++;
        bool single = n < singles;
        var list = single ? solo : all;
        for (int i = start; i < list.Length; i++)
        {
            int v = chosen[n] = list[i];
            if (Rank(chosen.Take(n + 1).Select(Vector)) <= n)
                continue;
            for (int sign = 1; sign <= (single || n == singles ? 1 : 2); sign++)
            {
                signs[n] = sign;
                List<UInt128[]> needs = [single ? units[v] : edges[v]];
                for (int k = single ? 0 : singles; k < n; k++)
                {
                    needs.Add(edges.GetValueOrDefault(Combine(v, chosen[k], -sign * signs[k])) ?? []);
                    if (single)
                        needs.Add(edges.GetValueOrDefault(Combine(v, chosen[k], 1)) ?? []);
                }
                if (needs.Any(x => x.Length == 0))
                    continue;
                var kept = masks;
                foreach (var constraint in needs.OrderBy(q => q.Length))
                {
                    HashSet<UInt128> narrowed = [];
                    foreach (var x in kept)
                    foreach (var y in constraint)
                    if (Full(x & y))
                        narrowed.Add(x & y);
                    kept = narrowed;
                    if (kept.Count == 0)
                        break;
                }
                if (kept.Count != 0 && Search(n + 1, singles, n + 1 == singles ? 0 : i + 1, kept))
                    return true;
            }
        }
        return false;
    }
    for (int t = 0; t <= Math.Min(6, units.Count); t++)
        if (Search(0, t, 0, [(UInt128.One << rows.Count) - 1]))
            throw new Exception($"common basis survives {s}");
    witness[idx] = $"{s},{rows.Count},{units.Count},{edges.Count},{nodes}";
});
File.WriteAllLines("independent.csv", witness);
Console.WriteLine($"Excluded {tests.Length} cases. Witness SHA256 {Convert.ToHexString(SHA256.HashData(File.ReadAllBytes("independent.csv")))}");
