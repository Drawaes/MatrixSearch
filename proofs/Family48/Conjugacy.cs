#!/usr/bin/env dotnet
#:property PublishAot=false
#:property CheckForOverflowUnderflow=true
using System.Numerics;
using System.Text.Json;

var old = JsonDocument.Parse(File.ReadAllBytes(args[0])).RootElement;
var family = JsonDocument.Parse(File.ReadAllBytes(args[1])).RootElement;
var forms = family.GetProperty("Products").EnumerateArray().ToArray();
int[] Read(JsonElement element, string name) => element.GetProperty(name).Deserialize<int[]>()!;
var m = Read(old, "Minus");
var u = Read(old, "Center");
var p = Read(old, "Plus");
if (forms.Length != 48 || old.GetProperty("Denominator").GetInt32() != 4 || family.GetProperty("Denominator").GetInt32() != 1024)
    throw new Exception("control");
int[] I(int n) => Enumerable.Range(0, n).ToArray();
int[] Prod(int[] a, int[] b) => I(16).Select(i => I(4).Sum(j => a[4 * (i / 4) + j] * b[4 * j + i % 4])).ToArray();
int Det(int[] m, int n)
{
    if (n == 1)
        return m[0];
    return I(n).Sum(i => (i % 2 == 0 ? 1 : -1) * m[i] * Det(m.Skip(n).Where((v, j) => j % n != i).ToArray(), n - 1));
}
foreach (int b in new[] { -4, -3, -2, -1, 1, 2, 3, 4 })
{
    int[][] g = [
      [1,-1,1,1,-1,1,1,1,1,-1,-1,1,-1,-1,1,1],
      [0,0,1,1,1,-1,0,0,-1,0,0,1,0,1,-1,0],
      [-1,0,0,0,-1,2*b,0,0,-b,2*b,0,2*b,-b,2*b,-2*b,2*b]];
    if (Det(g[0], 4) == 0 || Det(g[1], 4) == 0 || Math.Abs(Det(g[2], 4)) != 8 * Math.Abs(b * b * b))
        throw new Exception("singular");
    foreach (int t in I(48))
    {
        var c = Read(forms[t], "Coefficients");
        var h = Read(forms[t], "Powers");
        BigInteger x = 1024, y = 64;
        foreach (int axis in I(3))
        {
            var left = Prod(g[axis], I(16).Select(j =>
            {
                int i = 48 * t + 16 * axis + j;
                return m[i] + b * u[i] + b * b * p[i];
            }).ToArray());
            var right = Prod(I(16).Select(j =>
            {
                int i = 16 * ((axis + 1) % 3) + j;
                return c[i] * (h[i] switch { -1 => 1, 0 => b, 1 => b * b, _ => throw new Exception("power") });
            }).ToArray(), g[(axis + 1) % 3]);
            int k = Array.FindIndex(left, i => i != 0);
            if (k < 0 || right[k] == 0 || I(16).Any(j => (long)left[j] * right[k] != (long)right[j] * left[k]))
                throw new Exception("direction");
            x *= left[k];
            y *= right[k];
        }
        if (x != y)
            throw new Exception("weight");
    }
}
Console.WriteLine("All 48 weighted terms agree at eight nonzero points. Degree after clearing denominators is at most seven.");
