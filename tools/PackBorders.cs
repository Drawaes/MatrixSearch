static int[] Decode(string s, int n)
{
    ulong x = ulong.Parse(s);
    var v = Enumerable.Range(0, n).Select(i => (int)((x >> i & 1) + 2 * (x >> (32 + i) & 1))).ToArray();
    if (v.Any(z => z > 2) || v.All(z => z == 0) || ((x | x >> 32) & 0xffffffffUL) >> n != 0)
        throw new Exception("invalid leg");
    return v;
}
static int Rank(int[][] rows)
{
    var a = rows.Select(r => r.ToArray()).ToArray();
    int p = 0;
    for (int j = 0; j < a[0].Length; j++)
    {
        int i = Array.FindIndex(a, p, z => z[j] != 0);
        if (i == -1)
            continue;
        (a[p], a[i]) = (a[i], a[p]);
        for (i = p + 1; i < a.Length; i++)
        {
            int k = a[i][j] * a[p][j];
            for (int t = j; t < a[i].Length; t++)
                a[i][t] = (a[i][t] + 9 - k * a[p][t]) % 3;
        }
        p++;
    }
    return p;
}
Directory.SetCurrentDirectory(args[0]);
var input = File.ReadLines("profiles.csv").Select(l => l.Split(',')).ToDictionary(t => t[0]);
var pack = new Dictionary<int, List<ushort[]>>();
foreach (var file in new[] { "seeds.csv", "variants1.csv", "variants2.csv", "variants3.csv" })
{
    foreach (var line in File.ReadLines(file))
    {
        var tokens = line.Split(',');
        var p = input[tokens[0]];
        int n = int.Parse(p[2]), x = int.Parse(p[3]), y = int.Parse(p[4]);
        var state = tokens[^1];
        var h = int.Parse(p[1]);
        if (state != "excluded" && state != "open")
        {
            int[] types = p[5].SelectMany((c, i) => Enumerable.Repeat(i, c - '0')).ToArray();
            var terms = state.Split(';').Select(t => t.Split(':')).ToArray();
            var X = terms.Select(t => Decode(t[0], x)).ToArray();
            var Y = terms.Select(t => Decode(t[1], y)).ToArray();
            if (terms.Length != n || Rank(X) != x || Rank(Y) != y)
                throw new Exception("bad dimension " + p[0]);
            int[][] coeff = [[0, 1], [1, 0], [1, 2], [1, 1]];
            for (int i = 0; i < x; i++)
            for (int a = 0; a < 2; a++)
            for (int j = 0; j < y; j++)
            {
                int value = 0;
                for (int t = 0; t < n; t++)
                    value += coeff[types[t]][a] * X[t][i] * Y[t][j];
                if (value % 3 != p[6][(2 * i + a) * y + j] - '0')
                    throw new Exception("wrong entry " + p[0]);
            }

            int id = int.Parse(p[0]);
            if (!pack.TryGetValue(id, out var pool))
                pack[id] = pool = [];
            static ushort Code(int[] leg)
            {
                int z = 0;
                for (int i = 0; i < leg.Length; i++)
                if (leg[i] != 0)
                    z |= 1 << (8 - leg.Length + i + 8 * (leg[i] - 1));
                return (ushort)z;
            }
            ushort[] entry = X.Zip(Y, (a, b) => new[] { Code(a), Code(b) }).SelectMany(l => l).ToArray();
            if (!pool.Any(a => a.SequenceEqual(entry)))
                pool.Add(entry);
        }
    }
}
var expected = File.ReadLines("classification.csv").Where(l => l.EndsWith(",exact")).Select(l => int.Parse(l.Split(',')[0])).ToHashSet();
if (!expected.SetEquals(pack.Keys) || pack.Count != 15109) throw new Exception("unexpected classification");
using var stream = new BinaryWriter(File.Create("RankBorders.bin"));
foreach (var (id, pool) in pack.OrderBy(p => p.Key))
{
    stream.Write((ushort)id);
    stream.Write((byte)pool.Count);
    foreach (var row in pool)
    foreach (ushort v in row)
        stream.Write(v);
}
Console.WriteLine($"{pack.Count} profiles, {pack.Values.Sum(p => p.Count)} distinct stored bases.");
