#!/usr/bin/env dotnet
#:property PublishAot=false
#:property CheckForOverflowUnderflow=true
using System.Numerics;
using System.Text.Json;

var data = JsonDocument.Parse(File.ReadAllBytes(args[0])).RootElement.GetProperty("Products").EnumerateArray().Skip(32).ToArray();
if (data.Length != 16) throw new Exception("length");
var powers = data.Select(t => t.GetProperty("Powers").Deserialize<int[]>()!).ToArray();
var coef = data.Select(t => t.GetProperty("Coefficients").Deserialize<int[]>()!).ToArray();
int[] Id(int n) => Enumerable.Range(0, n).ToArray();
int W(int u) => BitOperations.PopCount((uint)u);
var ids = Id(16);
int[] Which(int m) => ids.Where(k => (m >> k & 1) != 0).ToArray();
int[][] Null(int n, IEnumerable<int[]> lines)
{
    var bs = new BigInteger[n][];
    void Clean(BigInteger[] v, int j)
    {
        BigInteger g = 0;
        for (int i = j; i < n; i++)
        if (v[i] != 0)
        { g = BigInteger.GreatestCommonDivisor(g, v[i]); if (g == 1) break; }
        if (g > 1)
        for (int i = j; i < n; i++)
            v[i] /= g;
    }
    foreach (var line in lines)
    {
        var v = Array.ConvertAll(line, x => (BigInteger)x);
        for (int j = 0; j < n; j++)
        if (v[j] != 0)
        {
            if (bs[j] == null)
            { Clean(v, j); bs[j] = v; break; }
            var b = bs[j];
            BigInteger d = v[j];
            for (int h = j; h < n; h++)
                v[h] = v[h] * b[j] - b[h] * d;
            Clean(v, j + 1);
        }
    }
    var result = new List<int[]>();
    for (int t = 0; t < n; t++)
    if (bs[t] == null)
    {
        var x = new BigInteger[n];
        x[t] = 1;
        for (int j = t - 1; j >= 0; j--)
        if (bs[j] is { } v)
        {
            BigInteger h = 0;
            for (int k = j + 1; k <= t; k++)
                h -= v[k] * x[k];
            if (h == 0)
                continue;
            for (int k = j + 1; k <= t; k++)
                x[k] *= v[j];
            x[j] = h;
            Clean(x, j);
        }
        result.Add(Array.ConvertAll(x, u => (int)u));
    }
    return result.ToArray();
}


int[] Piv(IEnumerable<int[]> rows)
{
    int[][] basis = new int[16][];
    var ans = new List<int>();
    int j = 0;
    foreach (var row in rows)
    {
        var v = (int[])row.Clone();
        for (int i = 0; i < 16; i++)
        {
            if (v[i] == 0)
                continue;
            if (basis[i] == null)
            { basis[i] = v; ans.Add(j); break; }
            var r = basis[i];
            for (int a = i + 1; a < 16; a++)
                v[a] = (v[a] * r[i] - v[i] * r[a]) % 1009;
        }
        j++;
    }
    return ans.ToArray();
}
int Dot(int[] x, int i) => (int)ids.Aggregate(BigInteger.Zero, (v, j) => v + (BigInteger)x[j] * coef[i][16 + j]);
if (powers.Any(p => p[16..32].Any(t => t != 0))) throw new Exception("D");
int Lower(IEnumerable<L[]> rows)
{
    var piv = new Dictionary<int, L[]>();
    foreach (var src in rows)
    {
        var row = (L[])src.Clone();
        void Clear(L[] v, int j, L[] b)
        {
            L h = v[j];
            if (h.Zero)
                return;
            for (int k = 0; k < v.Length; k++)
                v[k] = L.Diff(v[k], b[j], b[k], h);
            L.Normalize(v);
        }
        foreach (var (k, w) in piv)
            Clear(row, k, w);
        int h = Array.FindIndex(row, t => t.Unit);
        if (h < 0)
            continue;

        piv.Add(h, row);
    }

    return piv.Count;
}
var left = Id(65536).Where(m => W(m) == 8).ToHashSet();
var rules = new List<int>();
int checks = 0;
var stat = new Dictionary<string, int>();
foreach (int dim in new[] { 3, 5 })
foreach (int m in Id(65536).Where(m => W(m) == 8 - dim))
{
    if (!left.Any(t => (t & m) == m))
        continue;
    var all = Null(16, Which(m).Select(i => coef[i][16..32]));
    var d = all.Select(x => ids.Select(i => Dot(x, i)).ToArray()).ToArray();
    var p = Piv(d).Take(dim).Select(i => d[i]).ToArray();
    if (p.Length < dim || Which(m).Any(i => p.Any(l => l[i] != 0)))
        throw new Exception("annihilation");
    int sup = ids.Where(i => p.Any(l => l[i] != 0)).Sum(i => 1 << i);
    if (!left.Any(t => (t & m) == m && (t | sup) == 65535))
        continue;
    int Bound(int side)
    {
        IEnumerable<L[]> Columns()
        {
            foreach (int i in Which(sup))
            {
                int s = Array.FindIndex(p, r => r[i] != 0);
                int degree = dim / 2;
                var sets = Id(1 << dim).Where(w => W(w) == degree + 1).ToArray();
                foreach (int h in Id(1 << dim).Where(w => W(w) == degree && (w >> s & 1) == 0))
                {
                    var row = Id(16 * sets.Length).Select(_ => new L(0, 0)).ToArray();
                    for (int a = 0; a < dim; a++)
                    if ((h >> a & 1) == 0)
                    {
                        int j = Array.IndexOf(sets, h | 1 << a);
                        int w = W(h >> a) % 2 == 0 ? p[a][i] : -p[a][i];
                        for (int l = 0; l < 16; l++)
                        {
                            int pos = side * 32 + l;
                            row[j * 16 + l] = new L(w * coef[i][pos], powers[i][pos]);
                        }
                    }
                    yield return row;
                }
            }
        }
        return Lower(Columns());
    }
    int weight = dim == 3 ? 2 : 6;
    int n = weight * W(sup);
    int x = Bound(0), y = Bound(1);
    checks++;
    if (x + y <= 2 * n - weight)
        continue;

    // Build the whole exterior flattening directly at b=2 over F_1009.
    // This is a regression check only. The exclusion uses Laurent pivots.
    int DirectRank(int mask)
    {
        var ins = Id(1 << dim).Where(v => W(v) == dim / 2).ToArray();
        var outs = Id(1 << dim).Where(v => W(v) == dim / 2 + 1).ToArray();
        int size = ins.Length * 16;
        int[][] mat = Id(size).Select(_ => new int[size]).ToArray();
        int At(int i, int j) => coef[i][j] * (powers[i][j] switch { 0 => 1, -1 => 505, 1 => 2, _ => throw new Exception() });
        foreach (int i in Which(mask))
        foreach (int u in ids)
        if (At(i, u) != 0)
        foreach (int v in ids)
        if (At(i, 32 + v) != 0)
        {
            int c = At(i, u) * At(i, 32 + v) % 1009;
            for (int j = 0; j < ins.Length; j++)
            for (int z = 0; z < dim; z++)
            if ((ins[j] >> z & 1) == 0)
            {
                int r = Array.IndexOf(outs, ins[j] | 1 << z);
                int sign = W(ins[j] & ((1 << z) - 1)) % 2 == 1 ? -1 : 1;
                ref int w = ref mat[j * 16 + u][r * 16 + v];
                w = (w + sign * c * p[z][i]) % 1009;
            }
        }
        int[][] piv = new int[size][];
        int rank = 0;
        foreach (var row in mat)
        for (int j = 0; j < size; j++)
        if (row[j] != 0)
        {
            if (piv[j] == null)
            { piv[j] = row; rank++; break; }
            int[] w = piv[j];
            int scale = row[j];
            for (int h = j + 1; h < size; h++)
                row[h] = (row[h] * w[j] - scale * w[h]) % 1009;
        }
        return rank;
    }
    if (x > n || y > n || DirectRank(sup) < x + y - n || DirectRank(sup & (sup - 1)) > n - weight)
        throw new Exception("direct or deletion control");
    var key = $"{n}/{x}/{y}";
    stat[key] = stat.GetValueOrDefault(key) + 1;
    int fixedMask = 65535 ^ sup;
    rules.Add(fixedMask);
    left.RemoveWhere(t => (t & fixedMask) == fixedMask);
}
Console.WriteLine($"witnesses {rules.Count} computed {checks} remain {left.Count} {string.Join(' ', stat)}");
int[] hard = [26058, 30750, 34785, 39477];
int[] groups = [57856, 5264, 2372, 43];
bool Balanced(int t) => groups.All(g => W(t & g) == 2);
if (!left.SetEquals(hard) || left.Any(t => !Balanced(t))) throw new Exception("exceptions");
int n8 = 0, n9 = 0, balanced = 0;
foreach (int t in Id(65536).Where(t => W(t) is 8 or 9))
{
    bool excluded = rules.Any(s => (s & t) == s);
    if (excluded == left.Contains(t))
        throw new Exception("coverage");
    if (W(t) == 9)
    { n9++; continue; }
    n8++;
    if (Balanced(t))
        balanced++;
    int[] slack = groups.Select(g => W(g & t) - 1).ToArray();
    bool fails = slack.Any(s => s < 0) || slack.Any(s => slack.Sum() - s < 3);
    if (fails == Balanced(t))
        throw new Exception("slack");
}
if (n8 != 12870 || n9 != 11440 || balanced != 1296) throw new Exception("totals");
Console.WriteLine($"{n9} nine-sets and {n8 - left.Count}/{n8} eight-sets excluded for a=1. Direct F1009 and deletion checks passed.");
Console.WriteLine($"For a different from one the slack test leaves {balanced} balanced eight-sets.");
sealed class L
{
    readonly Dictionary<int, BigInteger> c = [];
    public bool Unit => c.Count == 1;
    public bool Zero => c.Count == 0;
    public L(int v, int e) { if (v != 0) c[e] = v; }
    public static L Diff(L x, L y, L z, L w)
    {
        var sum = new L(0, 0);
        void Add(L a, L b, int s)
        {
            foreach (var (i, u) in a.c)
            foreach (var (j, v) in b.c)
            {
                var t = sum.c.GetValueOrDefault(i + j) + s * u * v;
                if (t == 0)
                    sum.c.Remove(i + j);
                else
                    sum.c[i + j] = t;
            }
        }
        Add(x, y, 1);
        Add(z, w, -1);
        return sum;
    }
    public static void Normalize(L[] row)
    {
        int e = row.SelectMany(t => t.c.Keys).DefaultIfEmpty().Min();
        if (e != 0)
        foreach (var t in row)
        {
            var v = t.c.ToArray();
            t.c.Clear();
            foreach (var (i, x) in v)
                t.c[i - e] = x;
        }
        BigInteger g = 0;
        foreach (var h in row)
        foreach (var v in h.c.Values)
            g = BigInteger.GreatestCommonDivisor(g, v);
        if (g > 1)
        foreach (var h in row)
        foreach (int k in h.c.Keys)
            h.c[k] /= g;
    }
}
