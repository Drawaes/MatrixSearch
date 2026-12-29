namespace MatrixResearch;

/// <summary>Tied orbit sums for the three prescribed permutation groups.</summary>
public sealed class OrbitSearch : FieldSearch
{
    private static readonly Dictionary<string, int[]> Designs = new()
    {
        ["D4"] = [8, 8, 8, 8, 8, 4, 2, 1],
        ["A4"] = [12, 12, 12, 6, 3, 1, 1],
        ["S3xC2"] = [12, 12, 12, 6, 3, 2]
    };
    private readonly string group;
    private readonly int[][] maps;
    private readonly Dictionary<int, List<int[][]>> stabilizers = [];
    private sealed record Variable(int Block, int Axis, int[] Entries);

    private static IEnumerable<int[]> Permute(int[] rest)
    {
        if (rest.Length == 0)
            yield return [];
        foreach (int i in rest)
            foreach (var next in Permute(rest.Where(j => j != i).ToArray()))
                yield return [i, .. next];
    }
    private static IEnumerable<int[][]> Elements(string group)
    {
        if (group == "D4")
        {
            foreach (int sign in new[] { 1, -1 })
                for (int b = 0; b < 4; b++)
                {
                    int[] g = Enumerable.Range(0, 4).Select(i => (4 + sign * i + b) % 4).ToArray();
                    yield return [g, g, g];
                }
        }
        else if (group == "A4")
        {
            foreach (int[] g in Permute([0, 1, 2, 3]))
                if (g.Select((v, i) => g.Take(i).Count(w => w > v)).Sum() % 2 == 0)
                    yield return [g, g, g];
        }
        else
        {
            foreach (int[] g in Permute([0, 1, 2]))
                foreach (int[] h in new int[][] { [0, 1, 2, 3], [1, 0, 3, 2] })
                    yield return [[.. g, 3], [.. g, 3], h];
        }
    }

    private OrbitSearch(string name, int p, int gpu, int seed) : base(p, gpu, seed)
    {
        group = name;
        maps = Elements(name).Select(g => Enumerable.Range(0, 48).Select(h =>
        {
            int a = h / 16;
            return 16 * a + 4 * g[a][h % 16 / 4] + g[(a + 1) % 3][h % 4];
        }).ToArray()).ToArray();
        Check(maps[0].SequenceEqual(Enumerable.Range(0, 48)), "Identity first");
        foreach (var g in maps)
            foreach (int h in Tensor.Target)
                Check(Tensor.Target.Contains(g[h / 256] * 256 + (g[16 + h / 16 % 16] - 16) * 16 + g[32 + h % 16] - 32), "Trace symmetry");
        var composition = maps.Select(g => maps.Select(h => Array.FindIndex(maps,
            k => k.SequenceEqual(g.Select(i => h[i])))).ToArray()).ToArray();

        // One parameter per stabilizer orbit on each leg. Expand distinct
        // cosets by taking the distinct images of these labels.
        foreach (int size in Designs[name].Distinct())
        {
            List<int[][]> choices = stabilizers[size] = [];
            for (int mask = 1; mask < (1 << maps.Length); mask += 2)
            {
                if (System.Numerics.BitOperations.PopCount((uint)mask) * size != maps.Length)
                    continue;
                int[] sub = Enumerable.Range(0, maps.Length).Where(i => (mask & (1 << i)) != 0).ToArray();
                if (sub.Any(i => sub.Any(j => !sub.Contains(composition[i][j]))))
                    continue;
                int[] labels = Enumerable.Range(0, 48).Select(i => sub.Min(j => maps[j][i])).ToArray();
                var images = maps.Select(g => g.Select(i => labels[i]).ToArray()).DistinctBy(v => string.Join(',', v)).ToArray();
                if (images.Length == size)
                    choices.Add(images);
            }
            Check(choices.Count > 0, "No subgroup of the requested index");
        }
    }

    private HashSet<string> Signatures(int[] x, int[] map)
    {
        HashSet<string> keys = [];
        for (int t = 0; t < x.Length; t += 48)
        {
            int[] term = map.Select(i => x[t + i]).ToArray();
            for (int a = 0; a < 2; a++)
            {
                int scale = term.AsSpan(16 * a, 16).IndexOfAnyExcept(0);
                if (scale < 0)
                    return [];
                int value = term[16 * a + scale], inverse = field.Inverse(value);
                for (int j = 0; j < 16; j++)
                {
                    term[16 * a + j] = term[16 * a + j] * inverse % p;
                    term[32 + j] = term[32 + j] * value % p;
                }
            }
            keys.Add(Convert.ToHexString(Array.ConvertAll(term, i => (byte)i)));
        }
        return keys;
    }

    private bool Admissible(int[] x) => Full(x) && RankSums(x).Min() >= 65 && Independent(x);
    private (int[] X, Variable[] Variables) Draw(bool sparse)
    {
        int[] x = new int[2256];
        List<Variable> vars = [];
        int offset = 0;
        foreach (int size in Designs[group])
        {
            var choices = stabilizers[size];
            var labels = choices[rng.Next(choices.Count)].SelectMany(row => row).ToArray();
            var unique = labels.Distinct().Order().ToArray();
            for (int attempt = 0; ; attempt++)
            {
                Check(attempt < 256, "Failed orbit initialization");
                int[] values = new int[48];
                if (sparse && attempt < 32)
                {
                    foreach (int a in Axes)
                    {
                        var indices = unique.Where(i => i / 16 == a).ToArray();
                        rng.Shuffle(indices);
                        foreach (int i in indices.Take(2 + attempt / 8))
                            values[i] = rng.Next(1, p);
                    }
                }
                else
                    foreach (int i in unique)
                        if (rng.NextDouble() >= .55)
                            values[i] = rng.Next(1, p);
                var block = labels.Select(i => values[i]).ToArray();
                if (!Full(block) || Signatures(block, maps[0]).Count != size)
                    continue;
                block.CopyTo(x, offset);
                break;
            }
            foreach (int id in unique)
                vars.Add(new(offset, id / 16, Enumerable.Range(0, labels.Length).Where(i => labels[i] == id).Select(i => offset + i).ToArray()));
            offset += labels.Length;
        }
        return (x, vars.ToArray());
    }

    private int[] Direction(int[] x, Variable variable)
    {
        int[] delta = new int[4096];
        int a = variable.Axis;
        foreach (int index in variable.Entries)
        {
            int t = index / 48 * 48;
            for (int j = 0; j < 16; j++)
            {
                int b = x[t + 16 * ((a + 1) % 3) + j];
                if (b == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                {
                    int h = Tensor.Index(a, index % 16, j, k);
                    delta[h] = (delta[h] + b * x[t + 16 * ((a + 2) % 3) + k]) % p;
                }
            }
        }
        return delta;
    }

    private void Shift(int[] x, Variable item, int amount)
    {
        foreach (int h in item.Entries)
            x[h] = field.Reduce(x[h] + amount);
    }

    private int[] Mode(int[] x, Variable[] vars, int a, int[]? planted = null)
    {
        var active = vars.Where(v => v.Axis == a).ToArray();
        var rhs = Tensor.Defect(x, field);
        if (planted != null)
        {
            var desired = Tensor.Defect(planted, field);
            for (int i = 0; i < rhs.Length; i++)
                rhs[i] = field.Reduce(rhs[i] - desired[i]);
        }
        var rows = Zeros(4096, active.Length + 1);
        for (int h = 0; h < 4096; h++)
            rows[h][^1] = rhs[h];
        for (int j = 0; j < active.Length; j++)
        {
            var delta = Direction(x, active[j]);
            for (int h = 0; h < 4096; h++)
                rows[h][j] = delta[h];
        }
        int[] Apply(FieldSolver.Solution solution)
        {
            int[] y = [.. x];
            for (int j = 0; j < active.Length; j++)
                Shift(y, active[j], solution.Delta[j]);
            if (planted == null)
                Check(Errors(y) == solution.Errors, "Tied solve replay");
            return y;
        }
        var step = FieldSolver.Solve(field, rows, active.Length, rng);
        var proposal = Apply(step);
        if (planted != null)
        {
            Check(step.Errors == 0 && proposal.SequenceEqual(planted), "Tied planted recovery");
            return proposal;
        }
        int score = Count(rhs);
        if (step.Errors == 0)
            return proposal;
        int[] best = x;
        if (step.Errors < score && Admissible(proposal))
            (best, score) = (proposal, step.Errors);
        if (gpu > 0)
            foreach (var candidate in FieldSolver.Shortlist(field, rows, active.Length, gpu, rng))
            {
                if (candidate.Errors >= score)
                    break;
                var y = Apply(candidate);
                if (candidate.Errors == 0 || Admissible(y))
                    return y;
            }
        return best;
    }

    private void Improve(int[] x, Variable[] vars)
    {
        int[] error = Tensor.Defect(x, field);
        var blocks = vars.GroupBy(v => (v.Block, v.Axis)).Select(g => g.ToArray()).ToArray();
        rng.Shuffle(blocks);
        foreach (var block in blocks)
        {
            var old = x.ToArray();
            rng.Shuffle(block);
            foreach (var variable in block)
            {
                int[] votes = new int[p], delta = Direction(x, variable);
                for (int h = 0; h < 4096; h++)
                    if (delta[h] != 0)
                        votes[error[h] * field.Inverse(delta[h]) % p]++;
                int step = Array.IndexOf(votes, votes.Max());
                if (step == 0)
                    continue;
                Shift(x, variable, step);
                if (votes[step] - votes[0] == Count(error))
                {
                    Check(Errors(x) == 0, "Tied exact sweep");
                    return;
                }
                if (!Full(x) || RankSums(x).Min() < 65)
                    Shift(x, variable, -step);
                else
                    field.AddMultiple(error, delta, -step);
            }
            if (!Independent(x))
            {
                old.CopyTo(x, 0);
                error = Tensor.Defect(x, field);
            }
        }
        Check(Tensor.Defect(x, field).SequenceEqual(error), "Tied sweep replay");
    }

    /// <summary>Runs the orbit designs and optionally saves the best point per group and prime.</summary>
    public static void Run(string[] args)
    {
        var options = new Options(args);
        var groups = options.Values("group", Designs.Keys.ToArray());
        var primes = options.Values("prime", "7", "11", "13").Select(int.Parse).ToArray();
        int seed = options.Number("seed", 47), gpu = options.Number("gpu", 0, 0, 131072);
        int trials = options.Number("trials", 2, 1), sweeps = options.Number("sweeps", 2, 1);
        string? save = options.Text("save");
        options.Finish();
        foreach (string name in groups)
        {
            Check(Designs.ContainsKey(name), "Unknown group");
            foreach (int p in primes)
                new OrbitSearch(name, p, gpu, seed + 31 * p + Array.IndexOf(Designs.Keys.ToArray(), name)).Search(trials, sweeps, save);
        }
    }

    private void Search(int trials, int sweeps, string? save)
    {
        int[]? best = null;
        int record = 4097, variables = 0, escapes = 0;
        for (int trial = 0; trial < trials && record != 0; trial++)
        {
            for (int attempt = 0; attempt < 40; attempt++)
            {
                var (x, vars) = Draw(trial % 2 == 1 && attempt < 24);
                if (!Admissible(x))
                    continue;
                if (best == null)
                    foreach (int axis in Axes)
                    {
                        var damaged = x.ToArray();
                        for (int i = 0; i < 47; i++)
                            Array.Clear(damaged, 48 * i + 16 * axis, 16);
                        Mode(damaged, vars, axis, x);
                    }
                for (int i = 0; i < sweeps; i++)
                {
                    int before = Errors(x);
                    foreach (int axis in Order(3))
                    {
                        x = Mode(x, vars, axis);
                        if (Errors(x) == 0)
                            break;
                    }
                    if (Errors(x) != 0)
                        Improve(x, vars);
                    int score = Errors(x);
                    if (score < record)
                    {
                        if (score == 0)
                            Pad(x, 0);
                        else
                        {
                            var keys = Signatures(x, maps[0]);
                            Check(keys.Count == 47 && maps.All(g => keys.SetEquals(Signatures(x, g))), "Broken orbit");
                        }
                        best = x.ToArray();
                        record = score;
                        variables = vars.Length;
                    }
                    if (score == 0)
                        break;
                    if (score >= before && i + 1 < sweeps)
                    {
                        int[] y = [.. x];
                        foreach (int j in Order(vars.Length).Take(3))
                            Shift(y, vars[j], rng.Next(1, p));
                        if (Admissible(y))
                        { x = y; escapes++; }
                    }
                }
                break;
            }
        }
        Record(best ?? throw new InvalidDataException("No independent orbit designs"), record,
            save == null ? null : Path.Combine(save, group));
        Console.WriteLine($"{group} p={p} variables={variables} ranks={string.Join(',', RankSums(best))} best={record} escapes={escapes}");
    }
}
