#!/usr/bin/env dotnet
#:property PublishAot=false
using System.Numerics;
using System.Text.Json;

if (args.Length is not (1 or 3 or 5)) throw new ArgumentException("Expected PencilFamily.json [numerator denominator [left.json right.json]]");
var data = JsonDocument.Parse(File.ReadAllBytes(args[0])).RootElement;
var n = args.Length >= 3 ? BigInteger.Parse(args[1]) : 2;
var d = args.Length >= 3 ? BigInteger.Parse(args[2]) : 1;
if (n == 0 || d == 0) throw new ArgumentException("Use a nonzero rational parameter.");
int[] I = Enumerable.Range(0, 16).ToArray();
var ops = data.GetProperty("Products").EnumerateArray().Select(t =>
{
    var c = t.GetProperty("Coefficients").Deserialize<int[]>()!;
    var p = t.GetProperty("Powers").Deserialize<int[]>()!;
    return I.Concat(I.Select(k => k + 16)).Concat(I.Select(k => k + 32)).Select(k => c[k] * BigInteger.Pow(n, 1 + p[k]) * BigInteger.Pow(d, 1 - p[k])).ToArray();
}).ToArray();
BigInteger den = data.GetProperty("Denominator").GetInt32() * BigInteger.Pow(n * d, 3);
BigInteger[] Read(string file)
{
    var v = JsonDocument.Parse(File.ReadAllBytes(file)).RootElement.EnumerateArray().Select(z => BigInteger.Parse(z.GetRawText())).ToArray();
    if (v.Length != 16)
        throw new ArgumentException("Use a flat array of 16 integers.");
    return v;
}
BigInteger[] Apply(BigInteger[] x, BigInteger[] y)
{
    var z = new BigInteger[16];
    foreach (var product in ops)
    {
        BigInteger l = 0, r = 0;
        foreach (int i in I)
        {
            l += x[i] * product[i];
            r += y[i] * product[i + 16];
        }
        BigInteger mixed = l * r;
        foreach (int i in I)
            z[i] += mixed * product[32 + 4 * (i % 4) + i / 4];
    }
    foreach (int i in I)
    {
        z[i] = BigInteger.DivRem(z[i], den, out var rem);
        if (rem != 0)
            throw new Exception("nonintegral output");
    }
    return z;
}
if (args.Length == 5)
    Console.WriteLine("[" + string.Join(',', Apply(Read(args[3]), Read(args[4]))) + "]");
else
{
    var rng = new Random(74862);
    BigInteger[] Draw() => I.Select(_ => (BigInteger)rng.Next(-100000, 100001)).ToArray();
    for (int t = 0; t < 256; t++)
    {
        var x = Draw();
        var y = Draw();
        var z = Apply(x, y);
        foreach (int i in I)
        {
            BigInteger v = 0;
            for (int j = 0; j < 4; j++)
                v += x[4 * (i / 4) + j] * y[j * 4 + i % 4];
            if (v != z[i])
                throw new Exception("product mismatch");
        }
    }
    Console.WriteLine($"Verified 256 integer matrix pairs at {n}/{d} using {ops.Length} bilinear products per pair.");
}
