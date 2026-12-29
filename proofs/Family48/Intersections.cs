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
void Verify(int m, int[] z)
{
    if (z.Length != 16 || powers.Any(r => r[16..32].Any(j => j != 0)))
        throw new Exception("D data");
    int s = ids.Where(k => ids.Sum(i => coef[k][16 + i] * z[i]) != 0).Sum(k => 1 << k);
    if (m != s)
        throw new Exception("support");
}
var masks = new HashSet<int>();
foreach (var line in File.ReadLines(args[1]))
{
    var cells = line.Split(' ');
    if (cells.Length != 6 || !int.TryParse(cells[0], out int m))
        continue;
    Verify(m, cells[1].Split(',').Select(int.Parse).ToArray());
    masks.Add(m);
}
int[] four = [57856, 5264, 2372, 43];
int[] signs = [1, -1, 1, 1];
for (int i = 0; i < 4; i++)
{
    var z = new int[16];
    if (i is 0 or 3)
    { z[9] = i == 0 ? 1 : -1; z[12] = 1; }
    else
    { z[8] = -1; z[13] = signs[i]; }
    Verify(four[i], z);
    masks.Add(four[i]);
}
var dirs = Id(2).Select(q => ids.Select(i => ids.Select(j =>
{
    int t = 32 * q + j;
    return new L(coef[i][t], powers[i][t]);
}).ToArray()).ToArray()).ToArray();

// Reduce over Q[b,b^-1], accepting only monomial pivots. Such pivots
// are nonzero at every allowed value. A failed pivot is inconclusive.
(int rank, L[][]? kernel) Reduce(IEnumerable<L[]> rows, bool kernel = false)
{
    var piv = new Dictionary<int, L[]>();
    foreach (var src in rows)
    {
        if (piv.Count == 16)
            break;
        var row = (L[])src.Clone();
        void Clear(L[] v, int j, L[] b)
        {
            L h = v[j];
            if (h.Zero)
                return;
            for (int k = 0; k < 16; k++)
                v[k] = L.Diff(v[k], b[j], b[k], h);
            L.Normalize(v);
        }
        foreach (var (k, w) in piv)
            Clear(row, k, w);
        int h = Array.FindIndex(row, t => t.Unit);
        if (h < 0)
            continue;
        foreach (var w in piv.Values)
            Clear(w, h, row);
        piv[h] = row;
    }
    if (!kernel)
        return (piv.Count, null);
    var dual = new List<L[]>();
    foreach (int i in ids.Except(piv.Keys))
    {
        var v = ids.Select(_ => new L(0, 0)).ToArray();
        v[i] = new L(1, 0);
        foreach (var (k, row) in piv)
        {
            var scale = v[i];
            for (int j = 0; j < 16; j++)
                v[j] = L.Diff(v[j], row[k], j == k ? row[i] : new L(0, 0), scale);
            L.Normalize(v);
        }
        dual.Add(v);
    }
    foreach (var z in dual)
    foreach (var r in rows)
    {
        var prod = new L(0, 0);
        for (int j = 0; j < 16; j++)
            prod = L.Diff(prod, new L(1, 0), z[j], r[j]);
        if (!prod.Zero)
            throw new Exception("annihilator");
    }
    return (piv.Count, dual.ToArray());
}
var orth = new Dictionary<(int, int), L[][]>();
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

var known = new HashSet<int>(masks);
foreach (int t in Id(65536).Where(t => W(t) == 7))
{
    var z = Null(16, Which(t).Select(i => coef[i][16..32]));
    foreach (var v in z)
    {
        int m = ids.Where(j => v.Zip(coef[j][16..32], (x, y) => x * y).Sum() != 0).Sum(j => 1 << j);
        if (m == 0 || W(m) > 8 || !known.Add(m))
            continue;
        if (Id(2).All(side => Reduce(Which(m).Select(j => dirs[side][j])).rank == W(m)))
        {
            masks.Add(m);
            Verify(m, v);
        }
    }
}
foreach (int m in masks)
foreach (int side in Id(2))
{
    var test = Reduce(Which(m).Select(j => dirs[side][j]), true);
    if (test.rank != W(m))
        throw new Exception($"active set {m} {side} {test.rank}/{W(m)}");
    orth[(m, side)] = test.kernel!;
}
Console.WriteLine($"checked {masks.Count} supports and both independent families");
int Inter(int[] tests, int side) => 16 - Reduce(tests.SelectMany(m => orth[(m, side)])).rank;
foreach (int omitted in new[] { 4, 5 })
{
    int easy = 0, inter = 0, split = 0, none = 0;

    foreach (int m in Id(65536).Where(m => W(m) == omitted))
    {
        if (masks.Any(w => (w & m) == m))
        { easy++; continue; }
        int[] tests = masks.Where(w => W(w & m) == omitted - 1).ToArray();
        if (tests.Length == 0)
        { none++; continue; }
        int x = Inter(tests, 0), y = Inter(tests, 1);
        if (x < omitted - 1 || y < omitted - 1)
        { inter++; continue; }
        if ((x == omitted - 1 || y == omitted - 1) && masks.OrderByDescending(z => W(m & z) - W(z)).Any(z => W(m & z) > 0 && (Inter([z, .. tests], 0) < W(m & z) || Inter([z, .. tests], 1) < W(m & z))))
        { inter++; continue; }
        bool proved = false;
        foreach (var g in four)
        foreach (var h in four.Where(w => w < g))
        {
            if (W((g | h) & m) != omitted - 1 || W(g | h) != 8)
                continue;
            bool Independent(int side, int mask) => Reduce(Which(mask).Select(i => dirs[side][i])).rank == W(mask);
            if (!Independent(0, g | h) || !Independent(1, g | h))
                continue;
            foreach (int t in tests)
            {
                int z = t & ~(g | h);
                if ((z & m) == 0)
                    continue;
                if (!Independent(0, g | z) || !Independent(1, h | z))
                    continue;
                proved = true;
                break;
            }
        }
        if (proved)
            split++;
        else
            throw new Exception($"unresolved mask {m}");
    }
    if (none != 0 || easy + inter + split != (omitted == 4 ? 1820 : 4368))
        throw new Exception("coverage");
    Console.WriteLine($"{omitted} omissions, direct {easy}, intersection {inter}, split {split}");
}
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
