using System.Text.Json;

partial class Search
{
    static int[] Trans(int[] x) => Range(16).Select(i => x[i % 4 * 4 + i / 4]).ToArray();
    int[] Mul(int[] a, int[] b)
    {
        var v = new int[16];
        for (int k = 0; k < 16; k++)
        {
            int t = 0;
            for (int i = 0; i < 4; i++)
                t += a[k / 4 * 4 + i] * b[4 * i + k % 4];
            v[k] = M(t);
        }
        return v;
    }
    int[]? Inverse(int[] x)
    {
        var b = new Basis(this, 4);
        for (int i = 0; i < 4; i++)
            if (!b.Add([.. x[(4 * i)..(4 * i + 4)], .. Unit(4, i)]))
                return null;
        return Range(4).SelectMany(i => Scale(b.Reduce([.. Unit(4, i), 0, 0, 0, 0])[4..], -1)).ToArray();
    }
    int[][] Points(Term[] x) => x.Where(v => Rank(v.A.Chunk(4), 4) == 1)
        .Select(v => Norm(Range(4).Select(i => v.A[i * 4 + Array.FindIndex(v.A, u => u != 0) % 4]).ToArray()))
        .DistinctBy(Line).ToArray();
    IEnumerable<int[]> Frames(int[][] pts)
    {
        foreach (int a in Range(8))
            foreach (int b in Range(8).Where(i => i != a))
                foreach (int c in Range(8).Where(i => i != a && i != b))
                    foreach (int d in Range(8).Where(i => i != a && i != b && i != c))
                    {
                        int[] m = Trans([.. pts[a], .. pts[b], .. pts[c], .. pts[d]]);
                        if (Inverse(m) is not { } u)
                            continue;
                        foreach (var v in pts)
                        {
                            int[] t = Range(4).Select(i => M(Range(4).Sum(j => u[4 * i + j] * v[j]))).ToArray();
                            if (t.All(x => x != 0))
                                yield return Range(16).Select(i => M(m[i] * t[i % 4])).ToArray();
                        }
                    }
    }
    (int[] g, int[] inv)[] Maps(Term[] r, Term[] y)
    {
        var s = Points(r);
        var t = Points(y);
        int[] inv = Inverse(Frames(s).First())!;
        var keys = t.Select(Line).ToHashSet();
        return Frames(t).Select(a => Mul(a, inv)).Where(g => s.All(v => keys.Contains(
            Line(Range(4).Select(i => M(Range(4).Sum(j => g[i * 4 + j] * v[j]))).ToArray()))))
            .Select(g => (g, Inverse(g)!)).ToArray();
    }
    void Match(Term[] y)
    {
        var r = Reference();
        var id = Range(16).Select(i => i % 5 == 0 ? 1 : 0).ToArray();
        string Key(Term t)
        {
            int u = t.B.First(a => a != 0) * t.C.First(a => a != 0);
            return string.Join(',', Scale(t.A, u)) + "|" + Line(t.B) + "|" + Line(t.C);
        }
        var ids = y.Select(Key).ToArray();
        var keys = y.Select(t => Line(t.A)).ToHashSet();
        var keysB = y.Select(t => Line(t.B)).ToHashSet();
        for (int rot = 0; rot < 6; rot++, r = Turn(r))
        {
            if (rot == 3)
                r = r.Select(t => new Term(Trans(t.C), Trans(t.B), Trans(t.A))).ToArray();
            var ma = Maps(r, y);
            var mb = Maps(Turn(r), Turn(y));
            var mc = Maps(Turn(Turn(r)), Turn(Turn(y)));
            foreach (var (a, ai) in ma)
                foreach (var (b, bi) in mb)
                {
                    if (!r.All(t => keys.Contains(Line(Mul(Mul(a, t.A), bi)))))
                        continue;
                    foreach (var (c, ci) in mc)
                    {
                        if (!r.All(t => keysB.Contains(Line(Mul(Mul(b, t.B), ci)))))
                            continue;
                        var z = r.Select(t => new Term(Mul(Mul(a, t.A), bi), Mul(Mul(b, t.B), ci), Mul(Mul(c, t.C), ai))).ToArray();
                        var map = z.Select(t => Array.IndexOf(ids, Key(t))).ToArray();
                        if (map.Min() < 0 || map.Distinct().Count() != 48)
                            continue;
                        Require(Mul(a, ai).SequenceEqual(id) && Mul(b, bi).SequenceEqual(id) && Mul(c, ci).SequenceEqual(id));
                        Require(Diff(Evaluate(z), Target()) == 0);
                        Console.WriteLine($"match rotation={rot} missing reference index={Array.IndexOf(map, 47)}");
                        if (p == 101)
                            VerifySigned(rot, map, a, b, c, ai, bi, ci, y);
                        Save($"match-{p}", new { p, rot, G0 = a, G1 = b, G2 = c, map, completed = y });
                        return;
                    }
                }
        }
        throw new InvalidDataException("No frame match");
    }
    const string PathOut = "results/discovery-audit/Segre/";
    static void Save(string name, object obj) => File.WriteAllText(PathOut + name + ".json", JsonSerializer.Serialize(obj));
}
