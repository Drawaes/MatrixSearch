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

Term[][] tail = [
    [new(1,-1),new(-1,-1),new(-1,-1),new(1,-1),new(1,-1),new(-1,-1),new(-1,-1),new(1,-1),0,0,0,0,0,2,2,0,new(4,1),0,-2,2,0,0,2,-2,0,0,-2,2,new(4,1),0,-2,2,-2],
    [4,0,0,-4,0,0,0,0,-2,2,2,2,-2,2,2,2,2,-2,0,0,2,-2,4,0,-2,2,-4,0,-2,2,0,0,1],
    [0,0,0,0,0,0,0,0,-2,-2,2,-2,-2,2,2,2,-4,4,-2,-2,0,0,-2,2,4,-4,2,2,0,0,-2,2,-1],
    [0,0,0,0,4,0,0,4,2,2,-2,2,2,2,-2,2,-2,2,0,0,2,-2,0,4,2,-2,0,4,-2,2,0,0,-1],
    [0,0,0,0,0,0,0,0,2,-2,2,2,-2,-2,-2,2,0,0,2,-2,0,0,2,2,0,0,-2,2,0,0,2,2,1],
    [new(-1,-1),new(-1,-1),new(1,-1),new(1,-1),new(-1,-1),new(-1,-1),new(1,-1),new(1,-1),0,-2,2,0,0,0,0,0,0,new(-4,1),2,-2,0,0,2,-2,0,0,2,-2,0,new(4,1),-2,2,-2],
    [1,1,-1,-1,-1,1,1,-1,-2,0,2,0,-2,0,2,0,new(1,1),new(-1,1),0,0,new(-1,1),new(-1,1),2,-2,new(-1,1),new(1,1),0,0,new(1,1),new(1,1),-2,2,new(4,-1)],
    [1,-1,1,-1,1,1,1,1,0,2,0,2,0,2,0,2,-2,-2,0,0,2,-2,0,0,2,2,0,0,-2,2,0,0,2],
    [-2,2,-2,2,2,2,2,2,0,0,0,0,0,0,0,0,2,-2,0,0,2,2,0,0,2,-2,0,0,2,2,0,0,-1],
    [new(1,-1),new(1,-1),new(-1,-1),new(-1,-1),new(1,-1),new(1,-1),new(-1,-1),new(-1,-1),0,0,0,0,-2,0,0,2,0,0,-2,2,0,new(-4,1),2,-2,0,new(4,1),-2,2,0,0,-2,2,-2],
    [2,2,-2,-2,2,-2,-2,2,0,0,0,0,0,0,0,0,-2,-2,new(4,-1),new(-4,-1),-2,2,0,0,-2,-2,new(4,-1),new(-4,-1),-2,2,0,0,1],
    [0,new(4,-1),0,new(-4,-1),0,new(4,-1),0,new(-4,-1),-2,2,-2,-2,-2,-2,-2,2,0,0,-2,-2,0,0,2,-2,0,0,-2,-2,0,0,-2,2,-1],
    [new(4,-1),0,new(-4,-1),0,new(4,-1),0,new(-4,-1),0,2,2,-2,2,-2,2,2,2,0,0,2,-2,-4,4,-2,-2,0,0,2,-2,4,-4,2,2,1],
    [0,-4,4,0,0,0,0,0,2,2,-2,2,2,2,-2,2,-1,1,0,-2,-1,1,0,0,1,-1,0,0,1,-1,0,2,2],
    [0,0,0,0,0,4,4,0,-2,2,2,2,-2,2,2,2,1,-1,2,0,-1,1,0,0,-1,1,0,0,1,-1,2,0,2],
    [new(1,-1),new(-1,-1),new(-1,-1),new(1,-1),new(1,-1),new(-1,-1),new(-1,-1),new(1,-1),2,0,0,2,0,0,0,0,0,0,2,-2,new(-4,1),0,2,-2,new(-4,1),0,2,-2,0,0,-2,2,2]
];
Term[,] Q = { { 0, 1, 1, 1 }, { -1, 0, 1, 1 }, { -1, -1, 0, new(1, 1) }, { -1, -1, new(-1, 1), 0 } };
Term[,] P = { { 0, new(-1, 1), 1, -1 }, { new(1, 1), 0, -1, 1 }, { -1, 1, 0, -1 }, { 1, -1, 1, 0 } };
Term Row(int i, int j) => i < 4 ? (i == j ? 1 : 0) : P[i - 4, j];
Term Col(int i, int j) => j < 4 ? (j == i ? 1 : 0) : Q[i, j - 4];
var triple = new List<Term[]>();
foreach (var s in slots)
{
    var dot = I(4).Select(i => Row(s.i, i) * Col(i, s.j)).GroupBy(t => t.Power)
      .Select(g => new Term(g.Sum(t => t.Value), g.Key)).Single(t => t.Value != 0);
    Check(Math.Abs(dot.Value) == 1, "pairing");
    var scale = new Term(256 * dot.Value, -dot.Power);
    var first = I(16).Select(i => Col(i / 4, s.j) * s.x[i % 4]);
    var second = s.m.Select(v => (Term)v);
    var third = I(16).Select(i => Row(s.i, i % 4) * s.y[i / 4] * scale);
    triple.Add(first.Concat(second).Concat(third).ToArray());
}
foreach (int i in I(16))
{
    var row = tail[i];
    triple.Add(row[..16].Concat(B(32 + i).Select(v => (Term)v)).Concat(row[16..32].Select(v => v * row[32])).ToArray());
}
int checkedTerms = 0;
foreach (int i in I(16))
foreach (int j in I(16))
foreach (int k in I(16))
{
    var coef = new Dictionary<int, BigInteger>();
    foreach (var s in triple)
    {
        Term t = s[i] * s[16 + j] * s[32 + k];
        coef[t.Power] = coef.GetValueOrDefault(t.Power) + t.Value;
    }
    int target = i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 1024 : 0;
    Check(coef.GetValueOrDefault(0) == target && coef.All(u => u.Key == 0 || u.Value == 0), $"{i},{j},{k}: {string.Join(' ', coef)}");
    checkedTerms++;
}
Console.WriteLine($"Verified {checkedTerms} identities over Q[b,b^-1]. Products {triple.Count}.");
if (args.Length > 1)
{
    var output = triple.Select(row => new { Coefficients = row.Select(v => v.Value), Powers = row.Select(v => v.Power) });
    File.WriteAllText(args[1], JsonSerializer.Serialize(new { Denominator = 1024, Products = output }));
}
readonly record struct Term(int Value, int Power)
{
    public static implicit operator Term(int i) => new(i, 0);
    public static Term operator *(Term a, Term b) => new(a.Value * b.Value, a.Power + b.Power);
}
