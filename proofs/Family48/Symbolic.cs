#!/usr/bin/env dotnet
#:property PublishAot=false
#:property CheckForOverflowUnderflow=true
using System.Numerics;
using System.Text.Json;

void Check(bool ok, string msg) { if (!ok) throw new Exception(msg); }
int[] I(int n) => Enumerable.Range(0, n).ToArray();
var raw = JsonDocument.Parse(File.ReadAllBytes(args[0])).RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!.Chunk(48).ToArray();
int[,] L = { { 1, 1, 0, 0 }, { 1, -1, 0, 0 }, { 0, 0, 1, 1 }, { 0, 0, 1, -1 } };
int[] B(int t) => I(16).Select(k => I(4).Sum(j => raw[t][4 * (k / 4) + j] * L[j, k % 4])).ToArray();
int[] Normalize(int[] x)
{
    int a = x.First(i => i != 0);
    Check(x.All(i => i == 0 || Math.Abs(i) == Math.Abs(a)), "unit vector");
    return x.Select(i => i / a).ToArray();
}
var slots = I(32).Select(t =>
{
    var m = B(t);
    var aa = raw[t][32..];
    var cc = raw[t][16..32];
    int row = Array.FindIndex(aa, i => i != 0) / 4;
    int col = Array.FindIndex(cc, i => i != 0) % 4;
    var x = Normalize(aa[(4 * row)..(4 * row + 4)]);
    var y = Normalize(I(4).Select(i => I(4).Sum(j => L[i, j] * cc[4 * j + col])).ToArray());
    int l = I(3).Sum(i => m[4 * i + 4] * m[0] > 0 ? 4 >> i : 0);
    int r = I(3).Sum(i => m[i + 1] * m[0] > 0 ? 4 >> i : 0);
    int[] rows = [7, 2, 6, 3, 4, 1, 5, 0], cols = [2, 7, 0, 5, 1, 4, 3, 6];
    int v = I(16).Sum(i => x[i / 4] * m[i] * y[i % 4]);
    Check(v != 0 && m.All(s => Math.Abs(4 * s) == Math.Abs(v)), "normalized direction");
    return (i: Array.IndexOf(rows, l), j: Array.IndexOf(cols, r), x, y, m: m.Select(s => 4 * s / v).ToArray());
}).ToArray();
foreach (var slot in slots)
{
    int n = 0;
    foreach (var s in slots)
    {
        int dot = I(16).Sum(i => slot.x[i / 4] * s.m[i] * slot.y[i % 4]);
        bool shared = slot.x.SequenceEqual(s.x) && slot.y.SequenceEqual(s.y);
        Check(dot == (shared ? 4 : 0), "frames");
        if (shared)
            n++;
    }
    Check(n == 4, "size");
    for (int j = 32; j < 48; j++)
        Check(I(16).Sum(i => slot.x[i / 4] * B(j)[i] * slot.y[i % 4]) == 0, "annihilator");
}
int Support(int[] z) => I(16).Sum(t => B(t + 32).Zip(z, (u, v) => u * v).Sum() == 0 ? 0 : 1 << t);
int Count(int n) => BitOperations.PopCount((uint)n);
Poly a = new(1, 0), b = new(0, 1);
Poly Minor(int[] z, int[] rr, int[] cc, bool line)
{
    var x = line ? (Poly)1 : a;
    var y = b;
    var w = 1 - x + y;
    Poly[,] Q = { { 0, 1, 1, 1 }, { -1, 0, 1, x }, { -1, -1, 0, y }, { -1, -x, -y, 0 } };
    Poly[,] P = new Poly[4, 4];
    foreach (int i in I(4))
    foreach (int j in I(4))
    {
        if (i == j)
        { P[i, j] = 0; continue; }
        int[] other = I(4).Except([i, j]).ToArray();
        P[i, j] = ((i + j) % 2 == 1 ? -1 : 1) * Math.Sign(j - i) * Q[other[0], other[1]];
    }
    Poly R(int i, int j) => i < 4 ? (i == j ? 1 : 0) : P[i - 4, j];
    Poly C(int i, int j) => j < 4 ? (i == j ? 1 : 0) : Q[i, j - 4];
    var scale = line ? b : x * y * w;
    var divisors = line ? new[] { (d: (Poly)1, m: b), (d: b, m: (Poly)1) } : new[] { (d: (Poly)1, m: scale), (d: x, m: y * w), (d: y, m: x * w), (d: w, m: x * y) };
    var factors = slots.Select(s =>
    {
        Poly h = 0;
        foreach (int k in I(4))
            h += R(s.i, k) * C(k, s.j);
        foreach (var (d, m) in divisors)
        foreach (int sign in new[] { 1, -1 })
        {
            if (!(h - sign * d).Zero)
                continue;
            int coef = s.m.Zip(z, (u, v) => u * v).Sum();
            return (s.i, s.j, s.x, s.y, factor: sign * coef * m);
        }
        throw new Exception("pairing");
    }).ToArray();
    var n = rr.Length;
    Poly[,] data = new Poly[n, n];
    foreach (int r in I(n))
    foreach (int c in I(n))
    {
        int i = rr[r] / 4, j = rr[r] % 4, k = cc[c] / 4, l = cc[c] % 4;
        Poly entry = i == l ? 4 * z[4 * j + k] * scale : 0;
        foreach (var f in factors)
        {
            if (f.x[j] * f.y[k] == 0 || f.factor.Zero)
                continue;
            entry -= f.x[j] * f.y[k] * f.factor * C(i, f.j) * R(f.i, l);
        }
        data[r, c] = entry;
    }
    var det = new Poly[1 << n];
    det[0] = 1;
    for (int t = 1; t < det.Length; t++)
    {
        int r = Count(t) - 1;
        Poly d = 0;
        for (int c = 0; c < n; c++)
        if ((t >> c & 1) == 1)
            d += (Count(t >> (c + 1)) % 2 == 0 ? 1 : -1) * det[t ^ (1 << c)] * data[r, c];
        det[t] = d;
    }
    return det[^1];
}
int[] z0 = new int[16];
z0[9] = z0[12] = 1;
Check(Count(Support(z0)) == 4, "support");
var expected = 256 * (a - 1).Pow(4) * a.Pow(7) * b.Pow(7) * (1 - a + b).Pow(6);
foreach (var z in new[] { z0, IdZ(8, -1, 13, -1), IdZ(8, -1, 13, 1), IdZ(9, -1, 12, 1) })
{
    var first = Minor(z, [3, 4, 8, 9, 6, 14, 2, 5], [12, 4, 10, 15, 0, 7, 2, 3], false);
    Check((first - expected).Zero && Count(Support(z)) == 4, "bivariate minor");
    Console.WriteLine($"Support {Support(z)} passed.");
}
int[] IdZ(int i, int a, int j, int b) { var r = new int[16]; r[i] = a; r[j] = b; return r; }
var actual = Minor(z0, [3, 4, 8, 9, 6, 14, 2, 5], [12, 4, 10, 15, 0, 7, 2, 3], false);
Check((actual - expected).Zero, "bivariate minor");
Check(!(actual - 2 * expected).Zero, "negative control");
var sets = new HashSet<int>();
foreach (var line in File.ReadLines(args[1]))
{
    var cells = line.Split(' ');
    if (cells.Length != 6 || !int.TryParse(cells[0], out int mask))
        continue;
    int[] Read(int i) => cells[i].Split(',').Select(int.Parse).ToArray();
    var z = Read(1);
    var rr = Read(2);
    var cc = Read(3);
    Check(z.Length == 16 && Support(z) == mask && rr.Length == Count(mask) && cc.Length == rr.Length, "support");
    var det = Minor(z, rr, cc, true);
    Check(!det.Zero && (det - int.Parse(cells[4]) * b.Pow(int.Parse(cells[5]))).Zero, "monomial");
    sets.Add(mask);
}
int covered = I(65536).Count(t => Count(t) == 3 && sets.Any(s => (t & s) == t));
Check(covered == 560, "incomplete");
Console.WriteLine($"Symbolic determinants passed. Four bivariate, {sets.Count} univariate, {covered} triples. Incorrect scaling rejected.");

sealed class Poly
{
    readonly Dictionary<(int a, int b), BigInteger> terms = [];
    public Poly(int a, int b) { terms[(a, b)] = 1; }
    Poly() { }
    void Add((int a, int b) k, BigInteger v)
    {
        var c = terms.GetValueOrDefault(k) + v;
        if (c == 0)
            terms.Remove(k);
        else
            terms[k] = c;
    }
    public static implicit operator Poly(int v) { var t = new Poly(); t.Add((0, 0), v); return t; }
    public bool Zero => terms.Count == 0;
    public static Poly operator -(Poly x) => -1 * x;
    public static Poly operator -(Poly x, Poly y) => x + (-y);
    public static Poly operator +(Poly x, Poly y)
    {
        var t = new Poly();
        foreach (var (k, v) in x.terms)
            t.Add(k, v);
        foreach (var (k, v) in y.terms)
            t.Add(k, v);
        return t;
    }
    public static Poly operator *(Poly x, Poly y)
    {
        var t = new Poly();
        foreach (var (i, u) in x.terms)
        foreach (var (j, v) in y.terms)
            t.Add((i.a + j.a, i.b + j.b), u * v);
        return t;
    }
    public Poly Pow(int n) { if (n < 0) throw new Exception(); Poly t = 1; while (n-- > 0) t *= this; return t; }
}
