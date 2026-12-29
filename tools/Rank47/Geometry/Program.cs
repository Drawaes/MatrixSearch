using System.Text.Json;
using static System.Math;
using V = double[];

int[] axes = [0, 1, 2, 3];
int[] target = new int[4096];
foreach (int i in axes)
    foreach (int j in axes)
        foreach (int k in axes)
            target[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;


if (args.FirstOrDefault() == "--verify")
{
    var cert = JsonSerializer.Deserialize<Dictionary<string, int[][]>>(File.ReadAllText(args.ElementAtOrDefault(1) ?? "exact.json"))!;
    Verify(cert["X"], cert["Y"], cert["W"], cert["M"], cert["D"], cert["S"]);
    return;
}

var data = JsonSerializer.Deserialize<Dictionary<string, JsonElement>>(File.ReadAllText(args.FirstOrDefault() ?? "../Remainder/joint.json"))!;
V[] Read(string key) => data[key].Deserialize<V[]>()!;
var x = Read("X");
var m = Read("M");
var s = Read("S");
int[] modes = [0, 1, 2];

double Dot(V a, V b) => a.Zip(b, (u, v) => u * v).Sum();
double Norm(V a) => Sqrt(Dot(a, a));
V Scale(V a, double t) => Array.ConvertAll(a, u => u * t);
V Unit(V a) => Scale(a, 1 / Norm(a));
V Add(V a, V b, double t) => a.Zip(b, (u, v) => u + t * v).ToArray();
V[] Rows(V a) => a.Chunk(4).ToArray();
V[] Cols(V a) => axes.Select(i => axes.Select(j => a[4 * j + i]).ToArray()).ToArray();
V[] Pivots(V[] rows)
{
    List<V> basis = [];
    while (true)
    {
        var v = rows.MaxBy(Norm)!;
        if (Norm(v) < 1e-8)
            return basis.ToArray();
        basis.Add(v);
        var u = Unit(v);
        rows = rows.Select(r => Add(r, u, -Dot(u, r))).ToArray();
    }
}
List<V>[] left = [[], [], []], right = [[], [], []];
int Id(List<V> list, V a)
{
    a = Unit(a);
    int n = list.FindIndex(v => Norm(Add(a, v, -Dot(v, a))) < 1e-7);
    if (n >= 0)
        return n;
    list.Add(a);
    return list.Count - 1;
}
foreach (var (key, legs) in new[] { ("X", x), ("S", s), ("M", m) })
{
    int count = 0;
    foreach (var t in legs.Chunk(3))
    {
        foreach (int k in modes)
        {
            var a = Unit(t[k]);
            var p = Pivots(Rows(a));
            if (p.Length is not (1 or 2))
                throw new Exception("Unexpected leg rank");
            if (p.Length == 2)
                continue;
            count++;
            Id(left[k], Cols(a).MaxBy(Norm)!);
            Id(right[(k + 1) % 3], p[0]);
        }
    }
    Console.WriteLine($"{key} rank one {count}, rank two {legs.Length - count}, directions {string.Join(",", left.Select(z => z.Count))} left {string.Join(",", right.Select(z => z.Count))} right");
}

V[] Inverse(V[] cols)
{
    var a = axes.Select(i => cols[i].Concat(axes.Select(j => i == j ? 1d : 0)).ToArray()).ToArray();
    foreach (int i in axes)
    {
        int p = axes.Skip(i).MaxBy(j => Abs(a[j][i]));
        (a[i], a[p]) = (a[p], a[i]);
        a[i] = Scale(a[i], 1 / a[i][i]);
        foreach (int j in axes)
            if (i != j)
                a[j] = Add(a[j], a[i], -a[j][i]);
    }
    return Cols(a.SelectMany(v => v[4..]).ToArray());
}
V[] Transform(V[] a, V[] b) => a.Select(v => b.Select(w => Dot(v, w)).ToArray()).ToArray();
// Use projective directions in order of first appearance. Rescale the four
// columns so directions k and 5 become (-1,1,-1,0) and (0,0,-1,1).
V[][] basis = modes.Select(k => new[] { left[k][(k + 1) % 3], left[k][(k + 2) % 3], left[k][4], left[k][6] }).ToArray();
foreach (int k in modes)
{
    var inv = Inverse(basis[k]);
    V u = inv.Select(v => Dot(v, left[k][k])).ToArray();
    V w = inv.Select(v => Dot(v, left[k][5])).ToArray();
    V d = [-u[0], u[1], -u[2], u[2] * w[3] / w[2]];
    basis[k] = axes.Select(j => Scale(basis[k][j], d[j])).ToArray();
}
V Frame(int k, V v) => Transform(Transform(Inverse(basis[k]), Cols(v)), basis[(k + 1) % 3]).SelectMany(a => a).ToArray();
double dropped = 0, kept = 1;
foreach (var legs in new[] { x, s, m })
{
    for (int i = 0; i < legs.Length; i++)
    {
        var f = Frame(i % 3, legs[i]);
        double peak = f.Max(Abs);
        for (int j = 0; j < 16; j++)
        {
            double ratio = Abs(f[j]) / peak;
            if (ratio < .2)
                dropped = Max(dropped, ratio);
            else
                kept = Min(kept, ratio);
            legs[i][j] = ratio < .2 ? 0 : Sign(f[j]);
        }
    }
}

Console.WriteLine($"Largest discarded ratio {dropped:G6}, smallest retained {kept:G6}");

int[][] Integer(V[] a) => a.Select(v => Array.ConvertAll(v, z => checked((int)z))).ToArray();
var X = Integer(x);
var M = Integer(m);
var S = Integer(s);
IEnumerable<int> NZ(int[] a) => Enumerable.Range(0, a.Length).Where(i => a[i] != 0);
int[] NegativeSum(int[][] a)
{
    var t = new int[4096];
    for (int i = 0; i < a.Length; i += 3)
        foreach (int p in NZ(a[i]))
            foreach (int q in NZ(a[i + 1]))
                foreach (int r in NZ(a[i + 2]))
                    t[p * 256 + q * 16 + r] -= a[i][p] * a[i + 1][q] * a[i + 2][r];
    return t;
}

// Eliminate columns of the derivative. Rows after the tensor store the
// combination of original columns so reducing the RHS gives a solution.
int[][] Solve(int[][] legs, int[] rhs, int[] allowed)
{
    Dictionary<int, Dictionary<int, int>> piv = [];
    var answer = legs.Select(_ => new int[16]).ToArray();
    foreach (int h in allowed.SelectMany(i => Enumerable.Range(16 * i, 16)).Append(-1))
    {
        Dictionary<int, int> col = [];
        if (h < 0)
            col = NZ(rhs).ToDictionary(j => j, j => rhs[j]);
        else
        {
            int i = h / 16, k = i % 3, b = (k + 1) % 3, c = (k + 2) % 3;
            var u = legs[i - k + b];
            var v = legs[i - k + c];
            foreach (int p in NZ(u))
                foreach (int q in NZ(v))
                    col[((h % 16) << (8 - 4 * k)) + (p << (8 - 4 * b)) + (q << (8 - 4 * c))] = u[p] * v[q];
            col[4096 + h] = 1;
        }
        while (col.Count > 0 && col.Keys.Min() < 4096)
        {
            int p = col.Keys.Min();
            if (!piv.TryGetValue(p, out var a))
            {
                if (h < 0)
                    throw new Exception($"Inconsistent row {p}");
                piv[p] = col;
                break;
            }
            if (col[p] % a[p] != 0)
                throw new Exception("Nonintegral elimination");
            int f = col[p] / a[p];
            foreach (var (j, d) in a)
            {
                int z = checked(col.GetValueOrDefault(j) - d * f);
                if (z == 0)
                    col.Remove(j);
                else
                    col[j] = z;
            }
        }
        if (h < 0)
            foreach (var (j, d) in col)
                answer[(j - 4096) / 16][j % 16] = -d;
    }
    Console.WriteLine($"rank {piv.Count}, nonzeros {answer.Sum(v => NZ(v).Count())}, max {answer.Max(v => v.Max(Abs))}");
    return answer;
}

var Y = Solve(X, NegativeSum(M), [18 * 3, 19 * 3 + 1, 20 * 3 + 2, 24 * 3 + 2, 25 * 3, 26 * 3 + 1]);
var all = X.Concat(M).ToArray();
var sol = Solve(all, NegativeSum(S).Zip(target, (a, b) => a + b).ToArray(), Enumerable.Range(0, all.Length).ToArray());
var W = sol[..X.Length];
var D = sol[X.Length..];
Verify(X, Y, W, M, D, S);
File.WriteAllText("exact.json", JsonSerializer.Serialize(new { X, Y, W, M, D, S }) + "\n");

// Multiply the three polynomial legs directly, including all quadratic Y terms.
void Verify(int[][] x0, int[][] y, int[][] w, int[][] m0, int[][] d, int[][] s0)
{
    if (x0.Length != 99 || m0.Length != 27 || s0.Length != 15 || y.Length != 99 || w.Length != 99 || d.Length != 27 ||
       new[] { x0, y, w, m0, d, s0 }.SelectMany(a => a).Any(v => v.Length != 16))
        throw new Exception("Invalid factor dimensions");
    int[][] coeff = [new int[4096], new int[4096], new int[4096]];
    void Expand(int offset, params int[][][] series)
    {
        for (int t = 0; t < series[0].Length; t += 3)
            for (int a = 0; a < series.Length; a++)
                for (int b = 0; b < series.Length; b++)
                    for (int c = 0; c < series.Length; c++)
                    {
                        int degree = offset + a + b + c;
                        if (degree > 2)
                            continue;
                        var u = series[a][t];
                        var v = series[b][t + 1];
                        var z = series[c][t + 2];
                        checked
                        {
                            for (int i = 0; i < 16; i++)
                                for (int j = 0; j < 16; j++)
                                    for (int k = 0; k < 16; k++)
                                        coeff[degree][256 * i + 16 * j + k] += u[i] * v[j] * z[k];
                        }
                    }
    }
    Expand(0, x0, y, w);
    Expand(1, m0, d);
    Expand(2, s0);
    if (NZ(coeff[0]).Any() || NZ(coeff[1]).Any() || !target.SequenceEqual(coeff[2]))
        throw new Exception("Certificate failed");
    Console.WriteLine("47 products verified. Both poles vanish and all 4096 constant entries match.");
}
