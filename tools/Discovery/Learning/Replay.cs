using System.Text.Json;

internal static class Replay
{
    internal static void Cycle(string input, string output)
    {
        if (Directory.Exists(output) && Directory.EnumerateFileSystemEntries(output).Any())
            throw new IOException("Choose an empty output directory");
        Directory.CreateDirectory(output);
        foreach (string mode in new[] { "residual", "penalty" })
        {
            bool penalty = mode == "penalty";
            var rows = File.ReadLines(Path.Combine(input, $"{mode}-held.jsonl"))
                .Select(line => JsonSerializer.Deserialize<Experiment.Row>(line)!).ToArray();
            var trials = File.ReadAllLines(Path.Combine(input, $"{mode}-training.jsonl"));
            var learned = new Dictionary<(int, int), Learner>();
            foreach (string line in trials)
            {
                using var doc = JsonDocument.Parse(line);
                var data = doc.RootElement;
                if (data.GetProperty("method").GetString() != "q")
                    continue;
                var q = new Learner(penalty);
                q.Restore(data.GetProperty("q").GetRawText());
                learned.Add((data.GetProperty("rank").GetInt32(), data.GetProperty("fold").GetInt32()), q);
            }
            var starts = learned.Keys.SelectMany(k => Start.Batch(k.Item1, 100000 * k.Item1 + 1000 * k.Item2 + 500, Experiment.Test))
                .ToDictionary(s => s.Seed);
            Parallel.For(0, rows.Length, new ParallelOptions { MaxDegreeOfParallelism = 2 }, i =>
            {
                var row = rows[i];
                var start = starts[row.Seed];
                var solver = new Solver(start.Factors);
                var m = start.Initial;
                var actions = new List<int>();
                Step? constant = row.Method == "static" ? Enumerable.Range(0, Experiment.Budget)
                    .Select(Experiment.Constant).Single(s => s.ToString() == row.Actions) : null;
                for (int cycle = 0; cycle < 10; cycle++)
                {
                    for (int t = 0; t < Experiment.Phases; t++)
                    {
                        int a = row.Method == "q" ? learned[(row.Rank, row.Fold)].Choose(t, m, null, 0)
                            : constant.HasValue ? 0 : row.Actions[t] - '0';
                        actions.Add(a);
                        for (int j = 0; j < Experiment.Sweeps; j++)
                            solver.Sweep(constant ?? Step.Menu[a]);
                        m = solver.Measure();
                    }
                    if (cycle == 0 && (Math.Abs(m.Error - row.End.Error) > 1e-10 ||
                        (!constant.HasValue && string.Concat(actions) != row.Actions)))
                        throw new InvalidDataException("First cycle differs");
                }
                Verify.CheckError(solver.X, m);
                rows[i] = row with
                {
                    Actions = constant.HasValue ? row.Actions : string.Concat(actions),
                    Polished = m,
                    Hits = Verify.TryRecover(solver.X, output) ? 1 : 0
                };
            });
            File.WriteAllLines(Path.Combine(output, $"{mode}-held.jsonl"), rows.Select(r => JsonSerializer.Serialize(r)));
            Summary.Write(output, mode, penalty, rows, trials);
        }
    }

    internal static void Run(string held, int seed, string folder)
    {
        var rows = File.ReadLines(held).Select(line => JsonSerializer.Deserialize<Experiment.Row>(line)!)
            .Where(row => row.Seed == seed).ToArray();
        if (rows.Length != 5)
            throw new InvalidDataException("Expected five methods for one seed");
        if (Directory.Exists(folder) && Directory.EnumerateFileSystemEntries(folder).Any())
            throw new IOException("Choose an empty output directory");
        Directory.CreateDirectory(folder);
        using var file = File.CreateText(Path.Combine(folder, $"replay-{seed}.csv"));
        file.WriteLine("seed,method,sweep,ridge,error,normRatio,exact");
        foreach (var row in rows)
        {
            int first = 100000 * row.Rank + 1000 * row.Fold + 500;
            var start = Start.Batch(row.Rank, first, Experiment.Test).Single(s => s.Seed == seed);
            var solver = new Solver(start.Factors);
            for (int t = 0; t < Experiment.Phases; t++)
            {
                Step step = row.Method == "static"
                    ? Enumerable.Range(0, Experiment.Budget).Select(Experiment.Constant).Single(s => s.ToString() == row.Actions)
                    : Step.Menu[row.Actions[t] - '0'];
                for (int i = 0; i < Experiment.Sweeps; i++)
                    solver.Sweep(step);
            }

            void Save(Solver s, int sweep, double ridge, Metrics? expected = null)
            {
                var metrics = s.Measure();
                Verify.CheckError(s.X, metrics);
                if (expected is Metrics reference && (Math.Abs(reference.Error - metrics.Error) > 1e-10 ||
                    Math.Abs(reference.Ratio - metrics.Ratio) > 1e-8))
                    throw new InvalidDataException("Replay disagrees with held-out record");
                bool hit = Verify.TryRecover(s.X, folder);
                file.WriteLine($"{seed},{row.Method},{sweep},{ridge},{metrics.Error},{metrics.Ratio},{hit}");
            }

            Save(solver, 30, 0, row.End);
            for (int i = 31; i <= 300; i++)
            {
                solver.Sweep(Step.Menu[2]);
                if (i == 100)
                    Save(solver, i, 0);
            }
            Save(solver, 300, 0, row.Polished);
            foreach (double ridge in new[] { 0, .001 })
            {
                var branch = new Solver(solver.X);
                for (int i = 301; i <= 10000; i++)
                {
                    branch.Sweep(new Step(1.5, 0, ridge));
                    if (i is 1000 or 3000 or 10000)
                        Save(branch, i, ridge);
                }
            }
        }
        Console.WriteLine($"Replayed {rows.Length} schedules for seed {seed}");
    }
}
