#!/usr/bin/env dotnet
#:property PublishAot=false
#:property CheckForOverflowUnderflow=true
using System.Numerics;
using System.Text.Json;

var data = JsonDocument.Parse(File.ReadAllBytes(args[0])).RootElement;
long d = data.GetProperty("Denominator").GetInt64();
var terms = data.GetProperty("Products").EnumerateArray().ToArray();
var c = terms.Select(t => t.GetProperty("Coefficients").Deserialize<long[]>()!).ToArray();
var p = terms.Select(t => t.GetProperty("Powers").Deserialize<int[]>()!).ToArray();
if (terms.Length != 48 || d != 1024 || c.Concat(p.Select(t => t.Select(j => (long)j).ToArray())).Any(t => t.Length != 48)) throw new Exception();
int min = p.Min(t => t.Min()), max = p.Max(t => t.Max());
long Pow(long x, int n) => checked((long)BigInteger.Pow(x, n));
long[][] Eval(int b) => Enumerable.Range(0, 48).Select(t => c[t].Select((v, i) => v * Pow(b, p[t][i] - min)).ToArray()).ToArray();
int Errors(long[][] input, long denominator)
{
    int bad = 0;
    for (int u = 0; u < 16; u++)
    for (int v = 0; v < 16; v++)
    {
        var m = new long[16];
        foreach (var t in input)
        for (int i = 0; i < 16; i++)
            m[4 * (i % 4) + i / 4] += t[u] * t[16 + v] * t[32 + i];
        if (u % 4 == v / 4)
            m[4 * (u / 4) + v % 4] -= denominator;
        bad += m.Count(x => x != 0);
    }
    return bad;
}
int[] range = Enumerable.Range(1, 3 * (max - min) + 1).Select(i => i % 2 == 0 ? i / 2 : -(i + 1) / 2).ToArray();
foreach (int b in range) if (Errors(Eval(b), d * Pow(b, -3 * min)) != 0) throw new Exception("basis test " + b);
var corrupted = Eval(1);
corrupted[0][0]++;
if (Errors(corrupted, d) == 0 || Errors(Eval(1)[..47], d) == 0) throw new Exception("negative");
Console.WriteLine($"Verified rank at most 48 at {string.Join(',', range)}. Cleared degree at most {3 * (max - min)}. Deletion and coefficient corruption rejected.");
var known = JsonDocument.Parse(File.ReadAllBytes(args[1])).RootElement.GetProperty("Sixteenths").Deserialize<long[]>()!.Chunk(48).ToArray();
if (Errors(known, 4096) != 0) throw new Exception("control");
int[] ids = Enumerable.Range(0, 4).ToArray();
long[] Norm(long[] v)
{
    long h = v.Aggregate(0L, (x, y) => (long)BigInteger.GreatestCommonDivisor(x, y)) * Math.Sign(v.First(x => x != 0));
    return v.Select(x => x / h).ToArray();
}
void Ratios(long[][] all, string name)
{
    var pairs = new List<(long m, long n)>();
    int[] counts = new int[3];
    for (int a = 0; a < 3; a++)
    {
        long[][] Lines(int axis, bool first)
        {
            var result = new List<long[]>();
            foreach (var t in all)
            {
                var v = t[(axis * 16)..(axis * 16 + 16)];
                int u = Array.FindIndex(v, z => z != 0);
                if (v.Where((x, k) => x * v[u] != v[k / 4 * 4 + u % 4] * v[u / 4 * 4 + k % 4]).Any())
                    continue;
                var x = Norm(ids.Select(i => first ? v[u / 4 * 4 + i] : v[i * 4 + u % 4]).ToArray());
                if (!result.Any(z => x.SequenceEqual(z)))
                    result.Add(x);
            }
            return result.ToArray();
        }
        var rows = Lines(a, true);
        var cols = Lines((a + 1) % 3, false);
        long Dot(long[] x, long[] y) => x.Zip(y, (u, v) => u * v).Sum();
        foreach (var i in rows)
        foreach (var j in rows)
        foreach (var k in cols)
        foreach (var l in cols)
        {
            var m = Dot(i, k) * Dot(j, l);
            var n = Dot(i, l) * Dot(j, k);
            if (m == 0 || n == 0)
                continue;
            var r = Norm([n, m]);
            pairs.Add((r[1], r[0]));
            counts[a]++;
        }
    }
    Console.WriteLine($"{name} {string.Join('/', counts)} " + string.Join(' ', pairs.GroupBy(g => g).OrderBy(g => g.Key).Select(g => $"{g.Key.m}/{g.Key.n}={g.Count()}")));
}
Ratios(known, "reference");
foreach (int b in new[] { 1, -1, 2, -2, 3, 4 }) Ratios(Eval(b), "b=" + b);
