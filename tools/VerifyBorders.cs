// Recheck each negative using scalar Gaussian elimination and a quotient basis.
Directory.SetCurrentDirectory(args[0]);
static int[][] Echelon(IEnumerable<int[]> rows, int n, out int[] pivots)
{
    var a = rows.Select(r => r.ToArray()).ToArray();
    var piv = new List<int>();
    for (int j = n - 1; j >= 0; j--)
    {
        int i = piv.Count, k = Array.FindIndex(a, i, row => row[j] != 0);
        if (k < 0)
            continue;
        (a[i], a[k]) = (a[k], a[i]);
        if (a[i][j] == 2)
        for (int t = 0; t < n; t++)
            a[i][t] = 2 * a[i][t] % 3;
        for (int h = 0; h < a.Length; h++)
        if (h != i)
        {
            int f = a[h][j];
            if (f == 0)
                continue;
            for (int t = 0; t < n; t++)
                a[h][t] = (a[h][t] + 6 - f * a[i][t]) % 3;
        }
        piv.Add(j);
    }
    pivots = piv.ToArray();
    return a[..piv.Count];
}
static IEnumerable<int[]> Perp(int[][] rows, int n)
{
    var a = Echelon(rows, n, out var piv);
    foreach (int j in Enumerable.Range(0, n).Except(piv))
    {
        int[] x = new int[n];
        x[j] = 1;
        for (int i = 0; i < piv.Length; i++)
            x[piv[i]] = (3 - a[i][j]) % 3;
        yield return x;
    }
}
static IEnumerable<int[]> Projective(int n)
{
    for (int i = 1; i < (int)Math.Pow(3, n); i++)
    {
        int[] x = new int[n];
        for (int t = i, j = 0; t > 0; j++, t /= 3)
            x[j] = t % 3;
        if (x.Last(z => z != 0) == 1)
            yield return x;
    }
}
static int Dot(int[] u, int[] v) { int z = 0; for (int j = 0; j < u.Length; j++) z += u[j] * v[j]; return z % 3; }
static IEnumerable<int[][]> Extensions(int[][] original, int d, int y)
{
    yield return original.Concat(Enumerable.Range(0, d).Select(_ => new int[2 * y])).ToArray();
    if (d == 0)
        yield break;
    var nullspace = Perp(original, 2 * y).ToArray();
    Echelon(nullspace, 2 * y, out int[] indices);
    int[] Extend(int[] p)
    { int[] x = new int[2 * y]; for (int i = 0; i < p.Length; i++) x[indices[i]] = p[i]; return x; }
    var lines = Projective(indices.Length).ToArray();
    foreach (var p in lines)
    {
        int[] z = Extend(p);
        yield return d == 1 ? [.. original, z] : [.. original, z, new int[2 * y]];
        if (d == 2)
        {
            int i = Array.FindLastIndex(p, t => t != 0);
            foreach (var q in lines)
            {
                int j = Array.FindLastIndex(q, t => t != 0);
                if (j < i && p[j] == 0)
                    yield return [.. original, z, Extend(q)];
            }
        }
    }
}
static void Check(string[][] cases)
{
    var r = cases[0];
    int m = int.Parse(r[2]), x = int.Parse(r[3]), y = int.Parse(r[4]);
    bool flip = x < y;
    int[,] table = new int[2 * Math.Max(x, y), Math.Min(x, y)];
    for (int i = 0; i < x; i++)
    for (int k = 0; k < 2; k++)
    for (int j = 0; j < y; j++)
        table[2 * (flip ? j : i) + k, flip ? i : j] = r[6][(i * 2 + k) * y + j] - '0';
    if (flip)
        (x, y) = (y, x);
    int[][] mat = Enumerable.Range(0, x).Select(i => Enumerable.Range(0, 2 * y).Select(j => table[2 * i + j / y, j % y]).ToArray()).ToArray();
    var counts = cases.Select(p => p[5]).Distinct().Select(t => t.Select(v => v - '0').ToArray()).ToArray();
    foreach (var arr in Extensions(mat, m - x, y))
    {
        var stacked = arr.SelectMany(v => new[] { v[..y], v[y..] }).ToArray();
        if (Echelon(stacked, y, out _).Length < y)
            continue;
        int[][][] spaces = new int[4][][];
        for (int t = 0; t < 4; t++)
        {
            var rows = Enumerable.Range(0, y).Select(j => arr.Select(v => t switch { 0 => v[j], 1 => v[y + j], 2 => (v[j] + v[y + j]) % 3, _ => (v[j] + 2 * v[y + j]) % 3 }).ToArray()).ToArray();
            var dual = Perp(rows, m).ToArray();
            if (!dual.Any(v => Enumerable.Range(0, 2 * y).Any(j => Dot(v, arr.Select(p => p[j]).ToArray()) != 0)))
                dual = [];
            spaces[t] = dual;
        }
        foreach (var n in counts)
        {
            if (n.Where((v, i) => v > spaces[i].Length).Any())
                continue;
            bool Can(int[] need, int[][] basis)
            {
                for (int mask = 15; mask > 0; mask--)
                {
                    var types = Enumerable.Range(0, 4).Where(t => (mask >> t & 1) != 0 && need[t] > 0).ToArray();
                    int required = basis.Length + types.Sum(t => need[t]);
                    if (required > basis.Length && Echelon(types.SelectMany(t => spaces[t]).Concat(basis), m, out _).Length < required)
                        return false;
                }
                return true;
            }
            if (!Can(n, []))
                continue;
            if (m - x != 1)
                throw new Exception("Bounds insufficient for " + r[0]);
            // Two columns of the dual change must use the extra coordinate.
            var valid = spaces.Select(z => Projective(z.Length).Select(p => Enumerable.Range(0, m).Select(i => Dot(p, z.Select(v => v[i]).ToArray())).ToArray())
                .Where(v => v[^1] != 0 && Enumerable.Range(0, 2 * y).Any(j => Dot(v, arr.Select(q => q[j]).ToArray()) != 0)).ToArray()).ToArray();
            for (int i = 0; i < 4; i++)
            for (int j = i; j < 4; j++)
            {
                var need = n.ToArray();
                need[i]--;
                need[j]--;
                if (need.Any(t => t < 0))
                    continue;
                foreach (var u in valid[i])
                foreach (var v in valid[j])
                    if (!u.SequenceEqual(v) && Can(need, [u, v]))
                        throw new Exception("Possible witness " + r[0]);
            }
        }
    }
}
var excluded = File.ReadLines("classification.csv").Where(l => l.EndsWith(",excluded")).Select(l => l.Split(',')[0]).ToHashSet();
var jobs = File.ReadLines("profiles.csv").Select(l => l.Split(',')).Where(r => excluded.Contains(r[0])).GroupBy(r => (r[2], r[3], r[4], r[6])).Select(g => g.ToArray()).ToArray();
int done = 0;
Parallel.ForEach(jobs, new ParallelOptions { MaxDegreeOfParallelism = 5 }, g => { Check(g); int n = Interlocked.Add(ref done, g.Length); if (n / 1000 != (n - g.Length) / 1000) Console.WriteLine(n); });
if (done != 16782) throw new Exception("incomplete");
Console.WriteLine($"Confirmed {done} exclusions in {jobs.Length} matrix groups.");
