#!/usr/bin/env dotnet
#:property PublishAot=false
#:property CheckForOverflowUnderflow=true
using System.Text.Json;
using System.Numerics;

int[] raw = JsonDocument.Parse(File.ReadAllBytes(args[0])).RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!;
int[] Change(int[] v) => Enumerable.Range(0, 4).SelectMany(k => new[] { v[k * 4] + v[k * 4 + 1], v[k * 4] - v[k * 4 + 1], v[k * 4 + 2] + v[k * 4 + 3], v[k * 4 + 2] - v[k * 4 + 3] }).ToArray();
bool InK(int[] b) => b[1] == 0 && b[4] == 0 && b[11] == 0 && b[14] == 0 && b[8] == -b[7] && b[9] == -b[3] && b[12] == b[6] && b[13] == -b[2];

IEnumerable<int> Id(int n) => Enumerable.Range(0, n);
var D = raw.Chunk(48).Skip(32).Select(v => Change(v)).ToArray();
if (D.Any(x => !InK(x))) throw new Exception();

int RBig(IEnumerable<BigInteger[]> vs)
{
    var basis = new Dictionary<int, BigInteger[]>();
    foreach (var v in vs)
    {
        var u = v.ToArray();
        while (true)
        {
            int i = Array.FindIndex(u, t => t != 0);
            if (i < 0)
                break;
            if (!basis.TryGetValue(i, out var b))
            { basis[i] = u; break; }
            var x = u[i];
            for (int j = i; j < u.Length; j++)
                u[j] = b[i] * u[j] - x * b[j];
            var g = u.Aggregate(BigInteger.GreatestCommonDivisor);
            if (g > 1)
            for (int j = i; j < u.Length; j++)
                u[j] /= g;
        }
    }
    return basis.Count;
}

// Verify the input directions and the reduction to the space K.
if (raw.Length != 48 * 48 || raw.Any(t => Math.Abs((long)t) > 1024)) throw new Exception("reference size");
var reference = raw.Chunk(48).ToArray();
for (int i = 0; i < 16; i++)
for (int j = 0; j < 16; j++)
for (int k = 0; k < 16; k++)
{
    long sum = reference.Sum(t => (long)t[i] * t[16 + j] * t[32 + k]);
    if (sum != (i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 4096 : 0))
        throw new Exception("coefficient");
}
var dirs = reference.Select(Change).ToArray();
for (int j = 0; j < 48; j++)
{
    var aa = dirs[j].Chunk(4).Select(v => v.Select(t => (BigInteger)t).ToArray());
    if (RBig(aa) != (j < 32 ? 1 : 2))
        throw new Exception("individual rank");
    for (int i = 0; i < j; i++)
    if (RBig(new[] { dirs[i], dirs[j] }.Select(v => v.Select(t => (BigInteger)t).ToArray())) != 2)
        throw new Exception("pair");
}
var signs = Id(81).Select(k => Id(4).Select(_ => { int v = k % 3; k /= 3; return v == 2 ? -1 : v; }).ToArray())
 .Where(v => v.FirstOrDefault(i => i != 0) == 1).ToArray();

var labels = new List<(int j, int[] a, int[] b, int[] u, int[] v)>();
foreach (var a in signs)
foreach (var b in signs)
{
    var z = a.SelectMany(h => b.Select(j => (BigInteger)h * j)).ToArray();
    var active = Id(48).Where(k => Id(16).Sum(j => (long)z[j] * dirs[k][j]) != 0).ToArray();
    if (active.Length != 4 || active.Any(k => k >= 32))
        continue;
    int[][] factors(int[] m)
    { int j = Array.FindIndex(m, t => t != 0); int[] u = Id(4).Select(i => m[i * 4 + j % 4] * Math.Sign(m[j])).ToArray(), v = m[(j / 4 * 4)..(j / 4 * 4 + 4)]; return [u, v]; }
    foreach (int k in active)
        labels.Add((k, a, b, factors(dirs[k])[0], factors(dirs[k])[1]));
}
int Dot(int[] a, int[] b) => Id(4).Sum(i => a[i] * b[i]);

var groups = labels.Chunk(4).ToArray();
int Rank(IEnumerable<int[]> vs) => RBig(vs.Select(v => v.Select(t => (BigInteger)t).ToArray()));
if (groups.Length != 8 || labels.Select(t => t.j).Distinct().Count() != 32 || Rank(D) != 8) throw new Exception("partition");
if (Rank(groups.Select(g => g[0].a.SelectMany(i => g[0].b.Select(j => i * j)).ToArray())) != 8) throw new Exception("witnesses");
foreach (var t in labels) if (t.u.Concat(t.v).Any(v => v == 0) || t.u.Select(Math.Abs).Distinct().Count() != 1 || t.v.Select(Math.Abs).Distinct().Count() != 1) throw new Exception("normalization");

string norm(int[] a) => string.Concat(a.Select(t => Math.Sign(t * a.First(v => v != 0)) == 1 ? "+" : "-"));

var U = labels.Select(t => norm(t.u)).Distinct().OrderDescending(StringComparer.Ordinal).ToArray();
var V = labels.Select(t => norm(t.v)).Distinct().OrderDescending(StringComparer.Ordinal).ToArray();
int L(int i) => Array.IndexOf(U, norm(labels[i].u));
int R(int i) => Array.IndexOf(V, norm(labels[i].v));

// Index vectors b_l,d_r on B, and projective factors p_l in C, q_r in A.
var families = Id(2).Select(side => Id(8).Select(i => Id(32).Where(j => (side == 0 ? L(j) : R(j)) == i).Select(j => j / 4).Order().ToArray()).ToArray()).ToArray();
if (U.Length != 8 || V.Length != 8 || families.Any(f => f.Any(g => g.Length != 4 || g.Distinct().Count() != 4))) throw new Exception("groups");
int edges = 0, triangles = 0;
int RefRank(IEnumerable<int> indices, int side)
{
    return RBig(indices.Select(k =>
    {
        var f = raw.Skip(48 * labels[k].j).ToArray();
        int[] mat = Id(16).Select(i => side == 0 ? f[16 + 4 * (i % 4) + i / 4] : f[32 + i]).ToArray();
        int j = Array.FindIndex(mat, t => t != 0);
        return Id(4).Select(i => (BigInteger)mat[4 * i + j % 4]).ToArray();
    }));
}
for (int i = 0; i < 8; i++)
for (int j = 0; j < 8; j++)
{
    var ll = families[0][i];
    var rr = families[1][j];
    int overlap = ll.Intersect(rr).Count();
    bool paired = Id(32).Any(k => L(k) == i && R(k) == j);
    if (overlap != (paired ? 1 : 3))
        throw new Exception("incidence");
}
for (int g = 0; g < 8; g++)
for (int h = 0; h < g; h++)
{
    int[] commonP = Id(8).Where(i => families[0][i].Contains(g) && families[0][i].Contains(h)).ToArray();
    int[] commonQ = Id(8).Where(i => families[1][i].Contains(g) && families[1][i].Contains(h)).ToArray();
    if (commonP.Length == 0 && commonQ.Length == 0)
        continue;
    if (commonP.Length != 2 || commonQ.Length != 2)
        throw new Exception("edge size");
    edges++;
    foreach (var (a, b) in new[] { (g, h), (h, g) })
    {
        int[] pp = Id(4).Where(i => Dot(groups[b][0].a, groups[a][i].u) != 0).Select(i => L(4 * a + i)).Order().ToArray();
        int[] qq = Id(4).Where(i => Dot(groups[a][i].v, groups[b][0].b) != 0).Select(i => R(4 * a + i)).Order().ToArray();
        if (!pp.SequenceEqual(commonP) || !qq.SequenceEqual(commonQ))
            throw new Exception("plane mismatch");
        if (Id(4).Any(i => commonP.Contains(L(4 * a + i)) == commonQ.Contains(R(4 * a + i))))
            throw new Exception("complement");
    }
    foreach (int i in commonP)
    foreach (int j in commonQ)
    if (families[0][i].Intersect(families[1][j]).Count() != 3)
        throw new Exception("triangle");
}
foreach (int side in Id(2))
{
    foreach (int i in Id(8))
    {
        foreach (int j in Id(8))
        if (j != i && families[side][i].Intersect(families[side][j]).Count() > 2)
            throw new Exception("double triangle");
        if (RefRank(Id(32).Where(t => (side == 0 ? L(t) : R(t)) == i), side) != 1)
            throw new Exception("seed");
    }
}
for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) if (families[0][i].Intersect(families[1][j]).Count() == 3) triangles++;
Console.WriteLine($"edges={edges} triangles={triangles} seed all 16 labels constant");

int[] Tr(int[] a) => Id(16).Select(i => a[i % 4 * 4 + i / 4]).ToArray();
int[] MV(int[] a, int[] b) => a.Chunk(4).Select(r => Dot(r, b)).ToArray();
int[] Sub(int[] a, int[] b, int x, int y) => Id(a.Length).Select(i => x * a[i] - y * b[i]).ToArray();
foreach (int side in Id(2))
{
    int[] B(int j) => side == 0 ? dirs[j] : Tr(dirs[j]);
    int[] X(int g) => side == 0 ? groups[g][0].a : groups[g][0].b;
    int[] Y(int g) => side == 0 ? groups[g][0].b : groups[g][0].a;
    int Label(int k) => side == 0 ? L(k) : R(k);
    var fam = families[side];
    int Slot(int g, int i) => Id(4).Select(k => k + 4 * g).Single(k => Label(k) == i);
    int[] Contrast(int g, int h, int i)
    {
        int l = Id(8).Single(j => j != i && fam[j].Contains(g) && fam[j].Contains(h));
        var a = B(labels[Slot(h, i)].j);
        var b = B(labels[Slot(h, l)].j);
        return Sub(a, b, Dot(X(h), MV(b, Y(h))), Dot(X(h), MV(a, Y(h))));
    }
    foreach (var frames in fam)
    {
        if (Rank(frames.Select(Y)) != 4)
            throw new Exception("frame basis");
    }
    var forced = new HashSet<(int i, int g, int h)>();
    foreach (int g in Id(8))
    {
        var avail = Id(16).Where(k => MV(B(k + 32), Y(g)).All(v => v == 0)).ToArray();
        var basis = avail.Select(k => B(k + 32)).ToArray();
        foreach (int i in Id(8).Where(i => fam[i].Contains(g)))
        {
            var other = fam[i].Where(h => g != h).ToArray();
            var ct = other.Select(h => Contrast(g, h, i)).ToArray();
            foreach (var h in other)
            if (Rank(basis.Append(Contrast(g, h, i))) > Rank(basis))
                forced.Add((i, g, h));
            if (Rank(basis) != 4 || Rank(basis.Concat(ct)) != 5)
                throw new Exception("contrast");
        }
    }
    foreach (int i in Id(8))
    foreach (int g in fam[i])
    foreach (int k in fam[i].Where(k => k < g))
    {
        var seen = new HashSet<int> { g };
        foreach (int pass in Id(4))
        foreach (var (l, s, t) in forced)
        {
            if (i != l || (s != g && s != k))
                continue;
            if (seen.Contains(s) || seen.Contains(t))
            { seen.Add(s); seen.Add(t); }
        }
        if (seen.Count != 4)
            throw new Exception("connectivity");
    }
    if (Rank(Id(8).Select(Y)) != 4)
        throw new Exception();
    for (int g = 0; g < 8; g++)
    for (int h = 0; h < g; h++)
    if (Rank([Y(g), Y(h)]) != 2)
        throw new Exception("directions");
}
Console.WriteLine("64 contrast tests. All 96 choices of two usable frames connect each four-element family.");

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

int[] left = [7, 2, 6, 3, 4, 1, 5, 0], right = [2, 7, 0, 5, 1, 4, 3, 6];
if (!left.Order().SequenceEqual(Id(8)) || !right.Order().SequenceEqual(Id(8))) throw new Exception("permutations");
if (!Id(8).All(i => Id(8).All(j => (i == j || (i < 4) != (j < 4) && i % 4 != j % 4) == Id(32).Any(k => L(k) == left[i] && R(k) == right[j])))) throw new Exception("ordering");
int[] keys = [0, 5, 10, 15, 8, 9, 12, 13];
int W(int x) => BitOperations.PopCount((uint)x);
var unique = new Dictionary<int, int[]>();
foreach (int m in Id(65536).Where(m => W(m) == 7))
{
    var k = Null(8, D.Where((d, j) => (m >> j & 1) != 0).Select(d => keys.Select(t => d[t]).ToArray()));
    if (k.Length != 1)
        continue;
    int[] z = new int[16];
    for (int i = 0; i < 8; i++)
        z[keys[i]] = k[0][i];
    int v = Id(16).Where(j => z.Zip(D[j], (x, y) => x * y).Sum() != 0).Sum(j => 1 << j);
    unique.TryAdd(v, z);
}
Console.WriteLine(string.Join(" ", unique.GroupBy(k => W(k.Key)).Select(g => $"{g.Key}:{g.Count()}")));

long[,] Slice(int[] z, int a, int b, bool line)
{
    long scale = 4L * b * (line ? 1L : a * (b - a + 1L));
    if (scale == 0 || line && a != 1)
        throw new Exception();
    int[][] Q = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, -1, -1, -1], [1, 0, -1, -a], [1, 1, 0, -b], [1, a, b, 0]];
    int[][] P = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, -b, a, -1], [b, 0, -1, 1], [-a, 1, 0, -1], [1, -1, 1, 0]];
    foreach (int i in Id(8))
    foreach (int j in Id(8))
        if ((Dot(P[i], Q[j]) != 0) != Id(32).Any(k => L(k) == left[i] && R(k) == right[j]))
            throw new Exception("pattern");

    var T = new long[16, 16];
    for (int r = 0; r < 16; r++)
    for (int c = 0; c < 16; c++)
    if (r / 4 == c % 4)
        T[r, c] = scale * z[4 * (r % 4) + c / 4];
    foreach (int k in Id(32))
    {
        var (j, x, y, _, _) = labels[k];
        var p = P[Array.IndexOf(left, L(k))];
        var q = Q[Array.IndexOf(right, R(k))];
        long den = (long)Dot(p, q) * Id(16).Sum(u => x[u / 4] * dirs[j][u] * y[u % 4]);
        long num = scale * Id(16).Sum(u => z[u] * dirs[j][u]);
        if (num % den != 0)
            throw new Exception("division");
        long h = num / den;
        for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++)
            T[r, c] -= h * x[r % 4] * q[r / 4] * y[c / 4] * p[c % 4];
    }
    return T;
}
BigInteger Det(long[,] T, int[] r, int[] c)
{
    int n = r.Length;
    var mat = new BigInteger[n, n];
    for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
        mat[i, j] = T[r[i], c[j]];
    BigInteger div = 1;
    int sign = 1;
    for (int i = 0; i < n - 1; i++)
    {
        int k = i;
        while (k < n && mat[k, i] == 0)
            k++;
        if (k == n)
            return 0;
        if (k != i)
        {
            sign = -sign;
            for (int j = i; j < n; j++)
                (mat[i, j], mat[k, j]) = (mat[k, j], mat[i, j]);
        }
        for (int j = i + 1; j < n; j++)
        for (int l = i + 1; l < n; l++)
        {
            var v = mat[i, i] * mat[j, l] - mat[j, i] * mat[i, l];
            mat[j, l] = BigInteger.DivRem(v, div, out var rem);
            if (rem != 0)
                throw new Exception();
        }
        div = mat[i, i];
    }
    return sign * mat[n - 1, n - 1];
}

int[] r0 = [3, 4, 8, 9, 6, 14, 2, 5], c0 = [12, 4, 10, 15, 0, 7, 2, 3];
var firstZ = unique[57856];
if (W(57856) != 4 || !firstZ.SequenceEqual(Id(16).Select(i => i is 9 or 12 ? 1 : 0))) throw new Exception();
foreach (int a in Enumerable.Range(1, 41))
foreach (int b in Enumerable.Range(42, 41))
{
    BigInteger det = Det(Slice(firstZ, a, b, false), r0, c0);
    if (det != 256 * BigInteger.Pow(a - 1, 4) * BigInteger.Pow(a, 7) * BigInteger.Pow(b, 7) * BigInteger.Pow(b - a + 1, 6))
        throw new Exception("Pfaffian");
}
Console.WriteLine($"1681 bivariate checks exact, z={string.Join(',', firstZ)}");
var random = new Random(762);
var ok = new List<int>();
int[] Perm() => Id(16).OrderBy(_ => random.Next()).ToArray();
int[] Pick(long[,] T, bool trans, int[] cols, int n)
{
    var found = new List<int>();
    foreach (int i in Perm())
    {
        if (RBig(found.Append(i).Select(j => cols.Select(k => (BigInteger)(trans ? T[k, j] : T[j, k])).ToArray())) > found.Count)
            found.Add(i);
        if (found.Count == n)
            break;
    }
    return found.ToArray();
}

foreach (var (m, z) in unique.Where(e => W(e.Key) is 6 or 7))
{
    int n = W(m);
    var T = Slice(z, 1, 17, true);
    for (int it = 0; it < 40; it++)
    {
        var r = Pick(T, false, Id(16).ToArray(), n);
        if (r.Length < n)
            break;
        var c = Pick(T, true, r, n);
        var v = Det(T, r, c);
        var y = Det(Slice(z, 1, 1, true), r, c);
        if (v == 0 || y == 0)
            continue;
        var h = Id(3 * n + 1).FirstOrDefault(i => y * BigInteger.Pow(17, i) == v, -1);
        if (h < 0 || !Id(3 * n + 1).All(x => y * BigInteger.Pow(x + 1, h) == Det(Slice(z, 1, x + 1, true), r, c)))
            continue;
        ok.Add(m);
        Console.WriteLine($"{m} {string.Join(',', z)} {string.Join(',', r)} {string.Join(',', c)} {y} {h}");
        break;
    }
}
var covered = Id(65536).Where(m => W(m) == 3 && ok.Any(e => (m & e) == m)).ToArray();
Console.WriteLine($"Certified {ok.Count} minors. Covered {covered.Length}/560 omitted triples.");
if (covered.Length != 560) throw new Exception("coverage");
