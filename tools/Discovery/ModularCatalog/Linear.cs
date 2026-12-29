using System.Diagnostics;
using System.Text.Json;

internal sealed partial class Group
{
    internal bool FixedLeg(Orbit o, int leg) =>
        Enumerable.Range(0, Order).All(i => o.Signs[i] < 0 || Source(actions[i], leg) == leg);
}

internal sealed partial class Search
{
    // Holding the other legs fixed gives a linear map even if each
    // representative's selected leg lands in different output legs.
    internal int Batch(int forcedLeg = -1)
    {
        int[] slots = Enumerable.Range(0, B.Length).ToArray();
        rng.Shuffle(slots);
        var dirs = new List<(int j, int[] d)>();
        int used = 0;
        foreach (int j in slots)
        {
            int id = B[j].Id;
            if (forcedLeg >= 0 && id != 0)
                continue;
            int[] legs = Enumerable.Range(0, 3).Where(l => field.G.FixedLeg(field.G.Types[id], l)).ToArray();
            if (legs.Length == 0)
                continue;
            int leg = forcedLeg < 0 ? legs[rng.Next(legs.Length)] : forcedLeg;
            foreach (var d in field.Maps[id].AsSpan(16 * leg, 16))
                if (d.Any(x => x != 0))
                    dirs.Add((j, d));
            if (++used == 10 && forcedLeg < 0)
                break;
        }
        int m = dirs.Count;
        if (m == 0)
            return 0;
        int[] rows = new int[4096 * (m + 1)];
        for (int c = 0; c < m; c++)
        {
            var (j, d) = dirs[c];
            var b = B[j];
            Expand(b.Factors);
            for (int a = 0; a < count; a++)
            {
                int i = keys[a];
                rows[i * (m + 1) + c] = (p - sum[i] % p) * b.Weight % p;
            }
            var next = new int[d.Length];
            for (int a = 0; a < d.Length; a++)
                next[a] = (b.Factors[a] + d[a]) % p;
            Expand(next);
            for (int a = 0; a < count; a++)
            {
                int i = keys[a], k = i * (m + 1) + c;
                rows[k] = (rows[k] + sum[i] % p * b.Weight) % p;
            }
        }
        int[] delta = Eliminate(rows, m);
        var candidate = B.Select(b => b with { Factors = (int[])b.Factors.Clone() }).ToArray();
        for (int c = 0; c < m; c++)
        {
            if (delta[c] == 0)
                continue;
            var (j, d) = dirs[c];
            var v = candidate[j].Factors;
            for (int i = 0; i < d.Length; i++)
                v[i] = (v[i] + delta[c] * d[i]) % p;
        }
        if (candidate.Any(b => !field.Valid(b.Factors)))
            return m;
        int old = Errors;
        foreach (var b in B)
            Change(b, true);
        foreach (var b in candidate)
            Change(b, false);
        if (Errors < old)
            candidate.CopyTo(B, 0);
        else
            Start(Group.Target);
        return m;
    }

    internal static void Refine(Group[] groups, string dir, int rounds)
    {
        var watch = Stopwatch.StartNew();
        var paths = Directory.GetFiles(dir, "*.json").Where(path =>
            !Path.GetFileName(path).StartsWith("linear-", StringComparison.Ordinal)).Order(StringComparer.Ordinal).ToArray();
        var lines = new string[paths.Length];
        Parallel.For(0, paths.Length, new ParallelOptions { MaxDegreeOfParallelism = 2 }, i =>
        {
            string file = Path.GetFileName(paths[i]);
            var s = JsonSerializer.Deserialize<Snapshot>(File.ReadAllText(paths[i]))!;
            var g = groups.Single(g => g.Name == s.Name);
            var f = new Field(g, s.P, s.Fifth ? new Coordinates(s.P) : null);
            var rng = new Random(1701 + i);
            bool control = s.Rank == 49;
            int perturbed = 0;
            if (control)
            {
                for (int j = 0; j < s.Blocks.Length; j++)
                {
                    var b = s.Blocks[j];
                    if (b.Id != 0)
                        continue;
                    int[] d = f.Maps[0][rng.Next(16)];
                    int[] v = b.Factors.Select((x, k) => (x + d[k]) % s.P).ToArray();
                    if (!f.Valid(v))
                        continue;
                    s.Blocks[j] = b with { Factors = v };
                    perturbed++;
                }
            }
            var search = new Search(f, s.Blocks, rng);
            search.Start(Group.Target);
            search.Verify();
            int initial = search.Errors, attempts = 0, count = 0, accepted = 0;
            if (!control && initial != s.Errors)
                throw new Exception(file);
            while (attempts < (control ? 1 : rounds) && search.Errors != 0)
            {
                int before = search.Errors;
                int m = search.Batch(control ? 0 : -1);
                if (m == 0)
                    break;
                count += m;
                attempts++;
                if (search.Errors < before)
                    accepted++;
            }
            search.Verify();
            if (control && (initial == 0 || search.Errors != 0))
                throw new Exception(file);
            if (initial > search.Errors)
            {
                File.WriteAllText(Path.Combine(dir, "linear-" + file),
                    JsonSerializer.Serialize(s with { Errors = search.Errors, Blocks = search.B }));
                if (!control && search.Errors == 0)
                    Console.WriteLine($"HIT linear-{file}");
            }
            lines[i] = $"{file},{initial},{search.Errors},{perturbed},{attempts},{count},{accepted}";
        });
        File.WriteAllLines(Path.Combine(dir, "linear.csv"),
            ["file,initial,final,perturbed,attempts,columns,accepted", .. lines]);
        string line = $"{rounds} batch rounds, 2 workers, {watch.Elapsed.TotalSeconds:F3} s excluding catalog generation";
        File.AppendAllText(Path.Combine(dir, "timing.txt"), line + Environment.NewLine);
        Console.WriteLine(line);
    }
}
