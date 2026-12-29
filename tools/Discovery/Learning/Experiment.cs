using System.Diagnostics;
using System.Text.Json;

internal sealed class Experiment(int rank, int fold, string output, bool penalize)
{
    internal const int Phases = 6, Sweeps = 5, Polish = 270, Budget = 128, Train = 9, Test = 24;
    internal static double Log(Metrics m, bool penalty = false) => Math.Log(Math.Max(1e-15, m.Error))
        + (penalty ? .5 * Math.Log(Math.Max(1, m.Ratio / 24)) : 0);
    internal readonly List<string> Training = [];

    internal static Step Constant(int id)
    {
        double[] omega = [1, 1.1, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85];
        double w = omega[id % 16];
        return (id / 16) switch
        {
            0 => new(w),
            1 => new(w, .002),
            2 => new(w, .02),
            3 => new(w, .1),
            4 => new(w, 0, .0001),
            5 => new(w, 0, .001),
            6 => new(w, 0, .003),
            _ => new(w, 0, .03)
        };
    }

    sealed record Candidate(int[]? Schedule, Step? Fixed)
    {
        public override string ToString() => Schedule == null ? Fixed?.ToString() ?? "Q" : string.Concat(Schedule);
    }

    sealed record Result(string Actions, Metrics End, Metrics? Polished, int Hits);
    sealed record Trial(int Iteration, string Plan, double Score, double Error, int Hits);
    internal sealed record Row(int Rank, int Fold, string Method, string Family, int Seed, string Actions,
        Metrics Initial, Metrics End, Metrics Polished, int Hits);

    Result Run(Start start, Candidate plan, Learner learner, Random? rng, double epsilon)
    {
        var solver = new Solver(start.Factors);
        Metrics m = start.Initial;
        int[] actions = new int[Phases];
        for (int phase = 0; phase < Phases; phase++)
        {
            Step step;
            if (plan.Fixed is Step fixedStep)
                step = fixedStep;
            else
            {
                actions[phase] = plan.Schedule?[phase] ?? learner.Choose(phase, m, rng, epsilon);
                step = Step.Menu[actions[phase]];
            }
            for (int sweep = 0; sweep < Sweeps; sweep++)
                solver.Sweep(step);
            m = solver.Measure();
        }
        if (rng != null && plan.Fixed == null && plan.Schedule == null)
            learner.Update(m);
        int hits = Verify.TryRecover(solver.X, output) ? 1 : 0;
        Metrics? polished = null;
        if (rng == null)
        {
            Verify.CheckError(solver.X, m);
            for (int i = 0; i < Polish; i++)
                solver.Sweep(Step.Menu[2]);
            polished = solver.Measure();
            Verify.CheckError(solver.X, polished.Value);
            if (Verify.TryRecover(solver.X, output))
                hits++;
        }
        return new(plan.Fixed == null ? string.Concat(actions) : plan.ToString(), m, polished, hits);
    }

    internal List<Row> Execute()
    {
        int seed = 100000 * rank + fold * 1000;
        var train = Start.Batch(rank, seed, Train);
        var test = Start.Batch(rank, seed + 500, Test);
        List<Row> rows = [];
        string[] methods = ["static", "random", "uct", "evolution", "q"];
        foreach (string method in methods.Skip(fold % methods.Length).Concat(methods.Take(fold % methods.Length)))
        {
            var timer = Stopwatch.StartNew();
            var rng = new Random(seed + 900);
            var tree = new Tree();
            var evolution = new Evolution();
            var learner = new Learner(penalize);
            var history = new List<Trial>();
            Candidate? selected = null;
            double best = double.NegativeInfinity;
            for (int i = 0; i < Budget; i++)
            {
                Candidate candidate = method switch
                {
                    "static" => new(null, Constant(i)),
                    "random" => new(Evolution.Uniform(rng), null),
                    "uct" => new(tree.Propose(rng), null),
                    "evolution" => new(evolution.Propose(rng), null),
                    _ => new(null, null)
                };
                double epsilon = .45 - .4 * i / (Budget - 1);
                var batch = train.Select(s => Run(s, candidate, learner, rng, epsilon)).ToArray();
                double reward = -batch.Average(r => Log(r.End, penalize));
                if (method == "uct")
                    tree.Update(reward);
                if (method == "evolution")
                    evolution.Update(candidate.Schedule!, reward);
                if (reward > best)
                {
                    best = reward;
                    selected = candidate;
                }
                string label = method == "q" ? string.Join("/", batch.Select(r => r.Actions)) : candidate.ToString();
                history.Add(new(i, label, Math.Exp(-reward), Math.Exp(batch.Average(r => Log(r.End))), batch.Sum(r => r.Hits)));
            }
            double trainSeconds = timer.Elapsed.TotalSeconds;
            timer.Restart();
            foreach (var start in test)
            {
                var result = Run(start, selected!, learner, null, 0);
                rows.Add(new(rank, fold, method, start.Family, start.Seed, result.Actions, start.Initial, result.End, result.Polished!.Value, result.Hits));
            }
            double testSeconds = timer.Elapsed.TotalSeconds;
            var record = new
            {
                rank,
                fold,
                seed,
                method,
                penalize,
                trainSeconds,
                testSeconds,
                selected = selected!.ToString(),
                tree = method == "uct" ? tree.Snapshot() : null,
                q = method == "q" ? learner.Snapshot() : null,
                history
            };
            Training.Add(JsonSerializer.Serialize(record));
            var current = rows.Where(r => r.Method == method).ToArray();
            Console.WriteLine($"{rank}/{fold} {method} {selected} train {trainSeconds:F2}s held {Math.Exp(current.Average(r => Log(r.End))):F6} hits {history.Sum(h => h.Hits) + current.Sum(r => r.Hits)}");
        }
        return rows;
    }
}
