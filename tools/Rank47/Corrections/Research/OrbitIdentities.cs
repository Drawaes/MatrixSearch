namespace MatrixResearch;

/// <summary>Verifies idempotent trace profiles, signed stabilizer obstructions and 64 by 64 reverse-product loop identities.</summary>
public static class OrbitIdentities
{
    private static int[] Multiply4(ReadOnlySpan<int> a, ReadOnlySpan<int> b)
    {
        int[] r = new int[16];
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 4; j++)
                    r[4 * i + j] += a[4 * i + k] * b[4 * k + j];
        return r;
    }

    private static int MatrixRank(ReadOnlySpan<int> a, int p = 0)
    {
        if (p > 0)
        {
            PrimeField f = new(p);
            int[][] rows = new int[4][];
            for (int i = 0; i < 4; i++)
            {
                rows[i] = new int[4];
                for (int j = 0; j < 4; j++)
                    rows[i][j] = f.Reduce(a[4 * i + j]);
            }
            return f.Pivots(rows, 4).Length;
        }
        Elimination e = new();
        for (int i = 0; i < 4; i++)
        {
            Sparse row = [];
            for (int j = 0; j < 4; j++)
                row.Increment(j, a[4 * i + j]);
            e.Insert(row);
        }
        return e.Rank;
    }

    private static (int[][] Sixteenths, int[][][] Generators) ReadOrbitSeeds()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("src/RankOrbitSeeds.json"));
        var root = doc.RootElement;
        int[] raw = root.GetProperty("Sixteenths").Deserialize<int[]>()!;
        int[][] terms = raw.Chunk(48).Select(NormProduct).ToArray();
        var maps = root.GetProperty("Maps").EnumerateArray()
            .Select(m => m.GetProperty("Parameters").Deserialize<int[][]>()!).ToArray();
        return (terms, maps);
    }

    private static int Sign(int v) => v > 0 ? 1 : -1;

    private static int[] BuildGenerator(int[][] g)
    {
        int[] res = new int[48];
        int pos = 0;
        for (int a = 0; a < 3; a++)
            foreach (int u in g[a])
                foreach (int v in g[(a + 1) % 3])
                    res[pos++] = Sign(u * v) * (16 * a + 4 * (Math.Abs(u) - 1) + Math.Abs(v));
        return res;
    }

    private static int[] Compose(int[] x, int[] y)
    {
        int[] r = new int[48];
        for (int i = 0; i < 48; i++)
            r[i] = Sign(y[i]) * x[Math.Abs(y[i]) - 1];
        return r;
    }

    private static string NormalizeGroupElement(int[] g)
    {
        int u = Sign(g[0]), v = Sign(g[16]), w = u * v;
        int[] scales = [u, v, w];
        return string.Join(',', g.Select((x, i) => scales[i / 16] * x));
    }

    private static int[] Apply(int[] g, int[] t)
    {
        int[] v = new int[48];
        for (int i = 0; i < 48; i++)
            v[Math.Abs(g[i]) - 1] = t[i] * Sign(g[i]);
        return v;
    }

    private static int[] NormProduct(int[] t)
    {
        int a = Sign(t.Take(16).First(x => x != 0));
        int b = Sign(t.Skip(16).Take(16).First(x => x != 0));
        int[] scales = [a, b, a * b];
        return t.Select((x, i) => x * scales[i / 16]).ToArray();
    }

    /// <summary>Verifies the four 61-of-64 integer partial identities, 564 idempotent cyclic products and signed stabilizer obstructions.</summary>
    public static void Profiles()
    {
        var target = Tensor.Target.ToHashSet();
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
        int idempotents = 0;
        foreach (var row in doc.RootElement.EnumerateArray())
        {
            var terms = row.GetProperty("terms").Deserialize<int[][][]>()!;
            var missing = row.GetProperty("missing").Deserialize<int[][]>()!
                .Select(m => 256 * m[0] + 16 * m[1] + m[2]).ToHashSet();
            Check(missing.Count == 3 && missing.IsSubsetOf(target), "Partial missing entries");
            int[] tensor = new int[4096];
            int[] sums = new int[3];
            Dictionary<int, int> traces = [];
            foreach (var term in terms)
            {
                int[] x = term[0], y = term[1], z = term[2];
                for (int i = 0; i < 16; i++)
                    if (x[i] != 0)
                        for (int j = 0; j < 16; j++)
                            if (y[j] != 0)
                                for (int k = 0; k < 16; k++)
                                    if (z[k] != 0)
                                        tensor[256 * i + 16 * j + k] += x[i] * y[j] * z[k];
                for (int a = 0; a < 3; a++)
                {
                    sums[a] += MatrixRank(x);
                    var m = Multiply4(Multiply4(x, y), z);
                    Check(Multiply4(m, m).SequenceEqual(m), "Non-idempotent cyclic product");
                    idempotents++;
                    if (a == 0)
                    {
                        int tr = m[0] + m[5] + m[10] + m[15];
                        traces[tr] = traces.GetValueOrDefault(tr) + 1;
                    }
                    (x, y, z) = (y, z, x);
                }
            }
            for (int h = 0; h < 4096; h++)
                Check(tensor[h] == (target.Contains(h) && !missing.Contains(h) ? 1 : 0), "Partial tensor mismatch");
            Check(traces.Count == 3 && traces.GetValueOrDefault(1) == 35 &&
                  traces.GetValueOrDefault(2) == 11 && traces.GetValueOrDefault(4) == 1, "Trace histogram");
            Console.WriteLine($"{row.GetProperty("section").GetString()} {row.GetProperty("index").GetInt32()}: traces {{1:35, 2:11, 4:1}}, leg rank sums [{string.Join(',', sums)}]");
        }
        Check(idempotents == 564, "Expected 564 idempotent cyclic products");
        Console.WriteLine($"Idempotent cyclic matrix products checked: {idempotents}");

        foreach (var (name, r, mult) in new[] { ("Cycle", 45, 3), ("A4", 45, 3), ("SkewS3", 42, 3) })
        {
            Check(r % mult == 0 && target.Count % mult != 0, "Trace divisibility");
            Console.WriteLine($"{name} {r} needs a factor 3 in some denominator over Q");
        }

        var (_, maps) = ReadOrbitSeeds();
        int[] identity = Enumerable.Range(1, 48).ToArray();
        List<int[]> group = [identity];
        foreach (int id in new[] { 17, 18, 16 })
        {
            var g = BuildGenerator(maps[id]);
            int cur = group.Count;
            for (int k = 0; k < cur; k++)
                group.Add(Compose(g, group[k]));
            var classes = group.Select(NormalizeGroupElement).ToHashSet();
            Check(classes.Count == group.Count, "Duplicate projective element");
            foreach (var x in group)
                foreach (var y in group)
                    Check(classes.Contains(NormalizeGroupElement(Compose(x, y))), "Subgroup closure");
            Dictionary<int, int> stab = [];
            foreach (int h in Tensor.Target)
            {
                int i0 = h >> 8, j0 = (h >> 4) & 15, k0 = h & 15, s = 0;
                foreach (var elem in group)
                {
                    int u = elem[i0], v = elem[16 + j0], w = elem[32 + k0];
                    int dest = 256 * (Math.Abs(u) - 1) + 16 * (Math.Abs(v) - 17) + (Math.Abs(w) - 33);
                    Check(target.Contains(dest) && Sign(u) * Sign(v) * Sign(w) > 0, "Target invariance");
                    if (dest == h)
                        s++;
                }
                stab[s] = stab.GetValueOrDefault(s) + 1;
            }
            int expectedStab = group.Count == 8 ? 2 : 1;
            Check(stab.Count == 1 && stab.GetValueOrDefault(expectedStab) == 64, "Stabilizer size");
            Console.WriteLine($"H{group.Count} target coordinate stabilizer sizes {{{expectedStab}: 64}}");
        }
        var diag = Compose(BuildGenerator(maps[16]), BuildGenerator(maps[17]));
        Check(NormalizeGroupElement(diag) != NormalizeGroupElement(identity) &&
              diag.Select((x, j) => Math.Abs(x) == j + 1).All(v => v), "Diagonal sign involution");
    }

    /// <summary>Verifies all 3 x 2,304 Sixteenths loop identities, nested H4..H32 orbit structures and matrix-rank lower bounds across lower-rank trials.</summary>
    public static void Loops()
    {
        var (terms, maps) = ReadOrbitSeeds();
        int[] identity = Enumerable.Range(1, 48).ToArray();
        int[] tensor = new int[4096];
        foreach (var t in terms)
            for (int i = 0; i < 16; i++)
                if (t[i] != 0)
                    for (int j = 0; j < 16; j++)
                        if (t[16 + j] != 0)
                            for (int k = 0; k < 16; k++)
                                tensor[256 * i + 16 * j + k] += t[i] * t[16 + j] * t[32 + k];
        foreach (int h in Tensor.Target)
            tensor[h] -= 4096;
        Check(tensor.All(v => v == 0), "Sixteenths tensor");
        for (int a = 0; a < 3; a++)
        {
            Check(terms.Sum(t => MatrixRank(t.AsSpan(16 * a, 16))) == 64, "Saturated rank sum");
            for (int r = 0; r < 48; r++)
                for (int s = 0; s < 48; s++)
                {
                    var u = terms[r].AsSpan(16 * a, 16);
                    var v = terms[s].AsSpan(16 * ((a + 1) % 3), 16);
                    var w = terms[r].AsSpan(16 * ((a + 2) % 3), 16);
                    var h = terms[s].AsSpan(16 * a, 16);
                    var prod = Multiply4(Multiply4(u, v), Multiply4(w, h));
                    for (int i = 0; i < 16; i++)
                        Check(prod[i] == (r == s ? 4096 * u[i] : 0), "Idempotent loop identity");
                }
        }
        Console.WriteLine("Sixteenths: 3 x 2304 loop identities verified");

        int[] gens = [17, 18, 16, 2, 7];
        for (int n = 2; n <= 5; n++)
        {
            List<int[]> group = [identity];
            for (int j = 0; j < n; j++)
            {
                var g = BuildGenerator(maps[gens[j]]);
                int cur = group.Count;
                for (int k = 0; k < cur; k++)
                    group.Add(Compose(g, group[k]));
            }
            Check(group.Count == (1 << n) && group.Select(NormalizeGroupElement).Distinct().Count() == group.Count, "2-group order");
            HashSet<string> seen = [];
            Dictionary<string, int> summary = [];
            int totalTerms = 0;
            var allKeys = terms.Select(t => string.Join(',', t)).ToHashSet();
            foreach (var t in terms)
            {
                string tKey = string.Join(',', t);
                if (seen.Contains(tKey))
                    continue;
                var ims = group.Select(g => Apply(g, t)).ToArray();
                var orb = ims.Select(NormProduct).Select(p => string.Join(',', p)).ToHashSet();
                Check(orb.IsSubsetOf(allKeys), "Orbit left Sixteenths");
                seen.UnionWith(orb);
                List<string> fixes = [];
                for (int k = 1; k < ims.Length; k++)
                {
                    if (!NormProduct(ims[k]).SequenceEqual(t))
                        continue;
                    var gk = group[k];
                    Check(Compose(gk, gk).SequenceEqual(identity), "Expected involution stabilizer");
                    for (int leg = 0; leg < 48; leg += 16)
                    {
                        int tr = 0;
                        for (int j = leg; j < leg + 16; j++)
                            if (Math.Abs(gk[j]) == j + 1)
                                tr += Sign(gk[j]);
                        Check(tr == 0, "Expected trace-zero involution");
                    }
                    int mask = 0;
                    for (int j = 0; j < 3; j++)
                        if (!ims[k].AsSpan(16 * j, 16).SequenceEqual(t.AsSpan(16 * j, 16)))
                            mask |= 1 << j;
                    fixes.Add($"({k},{mask})");
                }
                string label = $"size={orb.Count}[{string.Join(';', fixes)}]";
                summary[label] = summary.GetValueOrDefault(label) + 1;
                totalTerms += orb.Count;
            }
            Check(totalTerms == 48, "Orbit partition size");
            Console.WriteLine($"Group {group.Count}: {string.Join(", ", summary.OrderBy(e => e.Key).Select(e => $"{e.Key}:{e.Value}"))}");
        }

        foreach (string name in new[] { "lower", "signed" })
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes($"fixtures/orbits/{name}.json"));
            int below = 0, equal = 0, above = 0, tight = 0, total = 0;
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                total++;
                int p = row.GetProperty("P").GetInt32(), rank = row.GetProperty("Rank").GetInt32();
                int expectedErr = row.GetProperty("Errors").GetInt32();
                int[] scores = row.GetProperty("scores").Deserialize<int[]>()!;
                byte[] bytes = Convert.FromBase64String(row.GetProperty("Factors").GetString()!);
                Check(bytes.Length == 48 * rank && bytes.All(b => b < p), "Orbit fixture bytes");
                int[] x = Array.ConvertAll(bytes, b => (int)b);
                PrimeField field = new(p);
                int errors = Tensor.Defect(x, field).Count(v => v != 0);
                int[] legSums = Enumerable.Range(0, 3).Select(a =>
                    Enumerable.Range(0, rank).Sum(t => MatrixRank(x.AsSpan(48 * t + 16 * a, 16), p))).ToArray();
                int floor = Math.Max(0, 64 - legSums.Min());
                Check(errors == expectedErr && errors == scores.Min() && errors >= floor, "Matrix-rank error lower bound");
                if (errors == floor)
                    tight++;
                foreach (int e in scores)
                {
                    if (e < 64 - rank)
                        below++;
                    else if (e == 64 - rank)
                        equal++;
                    else
                        above++;
                }
            }
            Console.WriteLine($"{name} below/equal/above 64-R: {below}/{equal}/{above}, winners at matrix-rank floor: {tight}/{total}");
            Check((name == "lower" ? (below, equal, above, tight, total) : (below, equal, above, tight, total)) ==
                  (name == "lower" ? (1, 314, 1605, 62, 240) : (0, 87, 57, 8, 18)), "Orbit summary counts");
        }
    }
}
