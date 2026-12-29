using System.Text.Json;

// Recheck exported products without using the group builder, target array,
// orbit coordinates or objective implementation.
internal static class Replay
{
    static void CheckSkew(int[] f)
    {
        if (f.Length != 49 * 48 || f.Any(x => Math.Abs(x) > 1))
            throw new Exception("Shape");
        long[] sum = new long[4096];
        List<int[]> products = [], images = [];
        for (int n = 0; n < 49; n++)
        {
            int[] original = new int[4096], transformed = new int[4096];
            int Read(int leg, int i) => f[n * 48 + 16 * leg + i];
            // J sends e_i to +/- e_(i xor 2). Under conjugation the signs
            // cancel on the diagonal 2x2 blocks and negate both off-diagonal blocks.
            int Star(int leg, int i)
            {
                int row = i / 4, col = i % 4;
                int sign = row / 2 == col / 2 ? 1 : -1;
                return sign * Read(leg, 4 * (col ^ 2) + (row ^ 2));
            }
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                    for (int c = 0; c < 16; c++)
                    {
                        int k = 256 * a + 16 * b + c;
                        original[k] = Read(0, a) * Read(1, b) * Read(2, c);
                        transformed[k] = Star(0, a) * Star(2, b) * Star(1, c);
                        sum[k] += original[k];
                    }
            products.Add(original);
            images.Add(transformed);
        }
        for (int k = 0; k < 4096; k++)
        {
            int a = k / 256, b = k / 16 % 16, c = k % 16;
            if (sum[k] != (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4 ? 1 : 0))
                throw new Exception("Integer trace coefficient");
        }
        var perm = images.Select(p => Enumerable.Range(0, 49).Single(i => p.SequenceEqual(products[i]))).ToArray();
        if (Enumerable.Range(0, 49).Any(i => perm[perm[i]] != i) || perm.Where((j, i) => i == j).Count() != 3)
            throw new Exception("Symplectic involution");
        Console.WriteLine($"Skew rank 49 verified over Z. Zero-based product permutation {string.Join(',', perm)}");
    }

    // Enumerate each witness orbit directly with the exported sparse maps.
    // Compare products, allowing reciprocal changes of scale on their legs.
    static int CheckCatalog(string dir)
    {
        int tested = 0;
        foreach (string name in new[]{"C5","C15","D5","A4","S4","Q8","D4","Z2^3",
            "Split","Skew","SplitS3","SkewS3","Cycle","Free"})
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, name + ".json")));
            var root = doc.RootElement;
            var gens = root.GetProperty("generators").Deserialize<int[][][]>()!;
            var sizes = root.GetProperty("Sizes").Deserialize<int[]>()!;
            var observed = new HashSet<int>();
            foreach (var o in root.GetProperty("types").EnumerateArray())
            {
                int expected = o.GetProperty("Size").GetInt32();
                var orbit = new List<int[]>();
                var images = new List<long[]>();
                void Insert(int[] v)
                {
                    var p = new long[4096];
                    int k = 0;
                    for (int a = 0; a < 16; a++)
                        for (int b = 16; b < 32; b++)
                            for (int c = 32; c < 48; c++)
                                p[k++] = (long)v[a] * v[b] * v[c];
                    if (p.All(x => x == 0))
                        throw new Exception("Zero product");
                    if (images.Any(q => p.SequenceEqual(q)))
                        return;
                    if (orbit.Count >= expected)
                        throw new Exception("Witness orbit too large");
                    orbit.Add(v);
                    images.Add(p);
                }
                Insert(o.GetProperty("Witness").Deserialize<int[]>()!);
                for (int i = 0; i < orbit.Count; i++)
                    foreach (var gen in gens)
                    {
                        int[] v = new int[48];
                        foreach (var e in gen)
                            v[e[0]] += orbit[i][e[1]] * e[2];
                        Insert(v);
                    }
                if (orbit.Count != expected)
                    throw new Exception("Witness orbit too small");
                observed.Add(expected);
                tested++;
            }
            if (!observed.SetEquals(sizes))
                throw new Exception("Missing size");
            foreach (int rank in new[] { 46, 47 })
            {
                var patterns = root.GetProperty("Layouts").GetProperty(rank.ToString()).Deserialize<int[][]>()!;
                var seen = new HashSet<string>();
                foreach (var p in patterns)
                    if (p.Length != sizes.Length || p.Any(x => x < 0) ||
                        p.Zip(sizes, (count, size) => count * size).Sum() != rank || !seen.Add(string.Join(',', p)))
                        throw new Exception("Invalid partition");
            }
        }
        return tested;
    }

    internal static void Check(string dir)
    {
        Console.WriteLine($"Verified {CheckCatalog(dir)} integer witness orbits and checked partition sums and uniqueness.");
        using var anchor = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "anchor-Skew.json")));
        CheckSkew(anchor.RootElement.GetProperty("Factors").Deserialize<int[]>()!);
        int count = 0;
        double min = double.PositiveInfinity;
        foreach (string glob in new[] { "best-*.json", "cut-*.json", "hit-*.json" })
            foreach (string path in Directory.EnumerateFiles(dir, glob))
            {
                var r = JsonSerializer.Deserialize<Result>(File.ReadAllText(path))!;
                if (r.Factors.Length != 48 * r.Rank)
                    throw new Exception(path);
                double total = 0;
                for (int k = 0; k < 4096; k++)
                {
                    int a = k / 256, b = k / 16 % 16, c = k % 16;
                    double diff = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4 ? -1 : 0;
                    for (int n = 0; n < r.Rank; n++)
                        diff += r.Factors[48 * n + a] * (r.Factors[48 * n + 16 + b] * r.Factors[48 * n + 32 + c]);
                    total += diff * diff;
                }
                var err = Math.Sqrt(total / 64);
                if (!(Math.Abs(err - r.Relative) < 1e-9))
                    throw new Exception(path);
                min = Math.Min(err, min);
                count++;
            }
        if (count == 0)
            throw new Exception("No numerical checkpoints");
        Console.WriteLine($"Checked {count} numerical checkpoints, minimum relative error {min:G12}.");
    }
}

