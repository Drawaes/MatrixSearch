using static System.Math;

internal static partial class Program
{
    static readonly int[][] pivots = [[6, 9, 26, 18, 28, 35, 32, 8, 23, 36, 12], [6, 20, 29, 33, 27, 37, 19, 13, 22, 30, 24], [25, 38, 14, 17, 19, 10, 34, 31, 7, 27, 28]];


    record Entry(int Mode, int Term, int Index, int Sign);
    record Product(int Term, int Sign, int[] Vars);
    static readonly int[] Modes = [0, 1, 2];
    static double[][][] Frame(double[][][] f) => Modes.Select(m => Coordinates(f[m], pivots[m].Select(i => i - 6).ToArray())).ToArray();

    static void Run(string[] args)
    {
        var dir = Path.GetFullPath(args.Length > 0 ? args[0] : "../Lab/next");
        string[] files = ["branch/point-4096.json", "branch/point-5120.json", "branch/point-6400.json", "escape/point-6400.json", "branch/point-8000.json", "lower/point-10000.json", "lower/point-12500.json", "lower/point-15625.json", "lower/point-19531.json", "lower/point-24414.json"];
        var template = Frame(Read(Path.Combine(dir, files[^1]), out _));
        var entries = new List<Entry>();
        var id = new int[3, 33, 11];
        foreach (int m in Modes)
            foreach (int i in Range(33))
                foreach (int j in Range(11))
                {
                    id[m, i, j] = -1;
                    if (Abs(template[m][i][j]) < .001)
                        continue;
                    id[m, i, j] = entries.Count;
                    entries.Add(new(m, i, j, Sign(template[m][i][j])));
                }
        var equations = new List<int[]>();
        var graph = Range(33).Select(i => new List<int>()).ToArray();
        foreach (int a in Range(11))
            foreach (int b in Range(11))
                foreach (int c in Range(11))
                {
                    var p = new List<Product>();
                    for (int t = 0; t < 33; t++)
                    {
                        int[] v = [id[0, t, a], id[1, t, b], id[2, t, c]];
                        if (v.Any(i => i < 0))
                            continue;
                        int sign = v.Aggregate(1, (acc, i) => acc * entries[i].Sign);
                        p.Add(new(t, sign, v));
                    }
                    if (p.Count == 0)
                        continue;
                    if (p.Count != 2 || p[0].Sign + p[1].Sign != 0)
                        throw new Exception("Unmatched monomial");
                    var eq = new int[entries.Count];
                    foreach (var prod in p)
                        foreach (int v in prod.Vars)
                            eq[v] = prod.Sign;
                    equations.Add(eq);
                    graph[p[0].Term].Add(p[1].Term);
                    graph[p[1].Term].Add(p[0].Term);
                }
        HashSet<int> visited = [];
        void Visit(int v)
        { if (visited.Add(v)) foreach (int u in graph[v]) Visit(u); }
        Visit(0);
        if (visited.Count != 33 || equations.Count != 45)
            throw new Exception("Disconnected or wrong support");
        var gauged = equations.ToList();
        var tree = new List<(int a, int b)>();
        foreach (int m in Modes)
        {
            var components = Range(11);
            foreach (int t in Range(33))
            {
                var nz = Range(11).Where(j => id[m, t, j] >= 0).ToArray();
                int root = nz.First(), first = id[m, t, root];
                if (m < 2 || t == 0)
                {
                    var fix = new int[entries.Count];
                    fix[first] = 1;
                    gauged.Add(fix);
                }
                foreach (int j in nz.Skip(1))
                {
                    int left = components[root], right = components[j];
                    if (left == right)
                        continue;
                    int other = id[m, t, j];
                    var edge = new int[entries.Count];
                    edge[first] = 1;
                    edge[other] = -1;
                    gauged.Add(edge);
                    tree.Add((first, other));
                    for (int i = 0; i < 11; i++)
                        if (components[i] == right)
                            components[i] = left;
                }
            }
            if (components.Distinct().Count() != 1)
                throw new Exception("Disconnected frame");
        }
        var (piv, free, exponents, reduced) = Eliminate(equations, entries.Count);
        var (_, parameters, powers, _) = Eliminate(gauged, entries.Count);
        Console.WriteLine($"support={entries.Count} pairs={equations.Count} connected={visited.Count} exponentRank={piv.Count} parameters={free.Length} normalized={parameters.Length}");
        if (parameters.Length != 2)
            throw new Exception("Dimension");
        var param = entries.Select((e, i) => new { mode = e.Mode, term = e.Term + 6, index = e.Index, sign = e.Sign, p = powers[i][0], q = powers[i][1] });
        if (args.Length > 1)
            File.WriteAllText(args[1], System.Text.Json.JsonSerializer.Serialize(new { dimension = 11, pivots, entries = param }) + "\n");
        var ortho = new List<double[]>();
        foreach (var eq in reduced.Take(piv.Count))
        {
            var u = eq.Select(i => (double)i).ToArray();
            foreach (var v in ortho)
                u = Add(u, v, -Dot(u, v));
            ortho.Add(Scale(u, 1 / Norm(u)));
        }
        foreach (var file in files)
            Measure(dir, file, entries, ortho, equations, tree, parameters, powers,
            args.Length > 2 && file == (args.Length > 3 ? args[3] : files[^1]) ? args[2] : null);
    }

    static (List<int>, int[], int[][], int[][]) Eliminate(List<int[]> equations, int count)
    {
        var reduced = equations.Select(x => x.ToArray()).ToArray();
        var piv = new List<int>();
        // Use only unimodular row operations so exponent equations hold over any multiplicative group.
        for (int j = 0; j < count; j++)
        {
            int k = piv.Count;
            int idx = Array.FindIndex(reduced, k, row => Abs(row[j]) == 1);
            if (idx < 0)
                continue;
            (reduced[k], reduced[idx]) = (reduced[idx], reduced[k]);
            if (reduced[k][j] < 0)
                for (int h = 0; h < count; h++)
                    reduced[k][h] *= -1;
            foreach (var row in reduced)
                if (row != reduced[k])
                {
                    int s = row[j];
                    for (int h = 0; h < count; h++)
                        row[h] = checked(row[h] - s * reduced[k][h]);
                }
            piv.Add(j);
        }
        if (reduced.Skip(piv.Count).Any(row => row.Any(z => z != 0)))
            throw new Exception("Nonunit pivot");
        var free = Range(count).Except(piv).ToArray();
        var exponents = Range(count).Select(j => free.Select(k => piv.Contains(j) ? -reduced[piv.IndexOf(j)][k] : j == k ? 1 : 0).ToArray()).ToArray();
        foreach (var eq in equations)
            foreach (int k in Range(free.Length))
                if (Range(count).Sum(i => eq[i] * exponents[i][k]) != 0)
                    throw new Exception("Laurent identity");
        return (piv, free, exponents, reduced);
    }

    static double[] Tensor(double[][][] x, double[][][] y, double[][][] z)
    {
        var r = new double[4096];
        for (int t = 0; t < x[0].Length; t++)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        r[256 * i + 16 * j + k] += x[0][t][i] * y[1][t][j] * z[2][t][k];
        return r;
    }

    static void Measure(string dir, string file, List<Entry> entries, List<double[]> ortho, List<int[]> equations, List<(int a, int b)> tree, int[] parameters, int[][] powers, string? output)
    {
        var f = Read(Path.Combine(dir, file), out var original);
        var z = Frame(f);
        var log = entries.Select(e => Log(Abs(z[e.Mode][e.Term][e.Index]) * Norm(f[e.Mode][e.Term]))).ToArray();
        var signs = entries.Select(e => Sign(z[e.Mode][e.Term][e.Index]) * e.Sign).ToArray();
        foreach (var eq in equations)
            if (Range(entries.Count).Where(i => eq[i] != 0).Aggregate(1, (sign, i) => sign * signs[i]) != 1)
                throw new Exception("sign");
        var exact = log.ToArray();
        foreach (var v in ortho)
            exact = Add(exact, v, -Dot(exact, v));
        var h = exact.ToArray();
        foreach (int m in Modes)
        {
            double?[] shifts = new double?[11];
            shifts[0] = 0;
            for (int pass = 0; pass < 11; pass++)
                foreach (var (a, b) in tree)
                    if (entries[a].Mode == m)
                    {
                        int i = entries[a].Index, j = entries[b].Index;
                        shifts[i] ??= shifts[j] + exact[b] - exact[a];
                        shifts[j] ??= shifts[i] + exact[a] - exact[b];
                    }
            for (int i = 0; i < h.Length; i++)
                if (entries[i].Mode == m)
                    h[i] += shifts[entries[i].Index]!.Value;
        }
        foreach (int t in Range(33))
            foreach (int m in new[] { 0, 1 })
            {
                var v = h[entries.FindIndex(e => e.Term == t && e.Mode == m)];
                for (int i = 0; i < h.Length; i++)
                    if (entries[i].Term == t)
                        h[i] += entries[i].Mode == m ? -v : entries[i].Mode == 2 ? v : 0;
            }
        double common = h[entries.FindIndex(e => e.Mode == 2 && e.Term == 0)];
        for (int i = 0; i < h.Length; i++)
            if (entries[i].Mode == 2)
                h[i] -= common;
        var pq = parameters.Select(i => h[i]).ToArray();
        if (Range(h.Length).Max(i => Abs(h[i] - powers[i][0] * pq[0] - powers[i][1] * pq[1])) > 1e-9)
            throw new Exception("Gauge");
        Console.Write($"p={Exp(pq[0]):G9} q={Exp(pq[1]):G9} ");
        var lead = f.Select(a => a.Select(b => new double[16]).ToArray()).ToArray();
        for (int i = 0; i < entries.Count; i++)
        {
            var e = entries[i];
            int t = e.Term, m = e.Mode;
            var v = f[m][pivots[m][e.Index] - 6];
            lead[m][t] = Add(lead[m][t], v, Exp(exact[i]) * signs[i] * e.Sign / Norm(v));
        }
        var delta = Modes.Select(m => Range(33).Select(i => Add(f[m][i], lead[m][i], -1)).ToArray()).ToArray();
        var dist = Modes.Max(m => Range(33).Max(i => Norm(delta[m][i]) / Norm(f[m][i])));
        var linear = Add(Add(Tensor(delta, lead, lead), Tensor(lead, delta, lead), 1), Tensor(lead, lead, delta), 1);
        var folded = Tensor(f, f, f);
        var zero = Tensor(lead, lead, lead);
        if (!(Norm(zero) < 1e-7))
            throw new Exception("Embedding failed");
        if (output != null)
        {
            var coefficients = entries.Select((e, i) => new
            {
                e.Mode,
                e.Term,
                e.Index,
                Value = Exp(exact[i]) * signs[i] * e.Sign / Norm(f[e.Mode][e.Term]),
                P = powers[i][0],
                Q = powers[i][1]
            });
            File.WriteAllText(output, System.Text.Json.JsonSerializer.Serialize(new { Pivots = pivots, Coefficients = coefficients }) + "\n");
        }
        var tail = Add(Add(folded, linear, -1), zero, -1);
        var total = Tensor(original, original, original);
        var approx = Add(Add(total, folded, -1), linear, 1);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    approx[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= 1;
        Console.WriteLine($"{file} maxDelta={dist:G5} logShift={Norm(Add(exact, log, -1)):G5} zero={Norm(zero):G4} linear={Norm(linear):G6} higher={Norm(tail):G6} error={Norm(approx) / 8:G7}");
    }
}
