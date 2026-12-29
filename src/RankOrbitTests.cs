internal static partial class RankGpu
{
    // Quantise the two known legs in projective coordinates and solve for
    // the third. Never use the reference coefficient values during recovery.
    private static int[]? SnapOrbit(double[] f)
    {
        int[] q = new int[f.Length];
        foreach (int d in new[] { 1, 2, 4, 8, 16 })
        {
            for (int i = 0; i < f.Length; i += 16)
            {
                double peak = 0;
                for (int j = i; j < i + 16; j++)
                    peak = Math.Max(peak, Math.Abs(f[j]));
                if (!(peak > 0) || !double.IsFinite(peak))
                    return null;
                for (int j = i; j < i + 16; j++)
                    q[j] = (int)Math.Round(f[j] / peak * d) * (Scale / d);
            }
            for (int leg = 0; leg < 3; leg++)
            {
                int[] trial = (int[])q.Clone();
                if (CompleteLeg(trial, leg) && HasProducts(trial) && Exact(trial))
                    return trial;
            }
        }
        return null;
    }

    private static void CheckSymmetryTrial()
    {
        foreach (int groups in new[] { 16, 24 })
        {
            var fresh = new HashSet<(int, int)>();
            var revisit = new HashSet<(int, int)>();
            for (int visit = 0; visit < 3; visit++)
                for (int i = 0; i < OrbitSamples; i++)
                {
                    var draw = OrbitDraw(groups, visit, i);
                    if (draw.Parent < 0)
                        fresh.Add((draw.Group, draw.Level));
                    else
                        revisit.Add((draw.Parent, draw.Level));
                }
            if (fresh.Count != 4 * groups || revisit.Count != 8)
                throw new InvalidOperationException("Correlated deletion and noise choices");
        }
        var trial = new SymmetryTrial(DateTime.UnixEpoch, 180);
        var actions = new int[19];
        for (int i = 0; i < 51; i++)
        {
            actions[trial.NextPlan]++;
            trial.Complete(1);
        }
        if (actions[0] != 17 || actions[1] != 17 || actions.Skip(2).Any(count => count != 1) ||
            trial.Results.Any(r => r.GpuMs != 17) || trial.NextPlan != 1)
            throw new InvalidOperationException("Unequal symmetry trial rotation");

        // Small wins and ties stay out of the one-percent counts. The last arm
        // loses to the projected baseline even though it beats the free fit.
        var batch = Batch.Create(8, 1);
        Array.Fill(batch.Factors, 1.0);
        double[] errors = [1, .90, .999, .95, 1, 1, 1.02, .92];
        for (int i = 0; i < errors.Length; i++)
            batch.Losses[i] = 64 * errors[i] * errors[i];
        var results = trial.Results[0];
        results.Measure(batch, Width);
        if (results.Matched != 2 || !results.Wins.SequenceEqual([0L, 1, 1, 1]) ||
            !results.ImprovedOnePercent.SequenceEqual([0L, 1, 0, 1]) ||
            !results.WorseOnePercent.SequenceEqual([0L, 0, 1, 1]) || results.BestBounded[1] != .90)
            throw new InvalidOperationException("Incorrect matched comparison");
    }

    private static void CheckResidualPairs()
    {
        var residual = new double[4096];
        var terms = new double[2 * Width];
        for (int i = 0; i < 2; i++)
            for (int leg = 0; leg < 3; leg++)
            {
                int off = i * Width + leg * 16;
                terms[off] = 1;
                terms[off + 1] = i == 0 ? 0 : 1;
            }
        AccumulateTerm(residual, terms.AsSpan(0, Width), 1);
        AccumulateTerm(residual, terms.AsSpan(Width), 1);
        static void Check(double[] r, double minimum)
        {
            double loss = Inner(r, r);
            var fit = FitResidual((double[])r.Clone(), loss, 2);
            for (int i = 0; i < fit.Products.Length; i += Width)
                AccumulateTerm(r, fit.Products.AsSpan(i, Width), -1);
            double share = 1 - Inner(r, r) / loss;
            if (!(share >= minimum && Math.Abs(share - fit.Share) < 1e-9))
                throw new InvalidOperationException($"Pair residual coverage {share} vs {fit.Share}");
        }
        Check(residual, .999999999);
        const string replay = "results/symmetry-trial-20261215/records";
        if (!Directory.Exists(replay))
            return;
        int checkedLeaders = 0;
        foreach (string path in Directory.EnumerateFiles(replay, "r46-action-*.json"))
        {
            if (path.EndsWith(".previous.json"))
                continue;
            using var file = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(path));
            var payload = file.RootElement.GetProperty("Payload").GetBytesFromBase64();
            if (Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(payload)) != file.RootElement.GetProperty("Hash").GetString())
                throw new InvalidDataException("Bad symmetry replay hash");
            var fit = System.Text.Json.JsonSerializer.Deserialize<OrbitFits>(payload)!;
            if (fit.Plan < 2)
                continue;
            foreach (var c in fit.Leaders)
            {
                Loss(c!.Factors, residual);
                Check(residual, .998);
                checkedLeaders++;
            }
        }
        Console.WriteLine($"Paired residuals replayed: {checkedLeaders}");
    }

    internal static void OrbitTests()
    {
        CheckSymmetryTrial();
        var schedule = Enumerable.Range(0, 85).Select(i => SelectOrbitPlan(46, i)).ToArray();
        if (schedule.Count(id => id == 0) != 17 || schedule.Distinct().Count() != 18 || schedule.Contains(1) ||
            schedule.Where(id => id >= 2).GroupBy(id => id).Any(g => g.Count() != 4))
            throw new InvalidOperationException("Incomplete adaptive symmetry rotation");
        CheckResidualPairs();
        foreach (int prime in FieldPrimes)
        {
            var sample = FieldSeed(RecursiveSeed, prime)!;
            var lifted = LiftOrbit(sample, prime, out _, out bool blocked);
            if (blocked || lifted == null || !HasProducts(lifted) || !Exact(lifted))
                throw new InvalidOperationException($"Rank-49 orbit lifting failed mod {prime}");
        }
        TestRecordRecovery();
        var h = new Progress();
        for (int i = 0; i < 102; i++)
        {
            int[]? hit = OrbitFieldTrial(h, 3927);
            if (hit != null && !Exact(hit))
                throw new InvalidOperationException("Bad lift");
        }
        if (h.OrbitFields.Length != 40 || h.OrbitFields.Sum(x => x.Flips) == 0 || h.OrbitFields.Sum(x => x.Plus) == 0)
            throw new InvalidOperationException("Missing orbit field coverage");
        Console.WriteLine($"40 modular walks, {h.OrbitFields.Sum(x => x.Flips)} flips, {h.OrbitFields.Sum(x => x.Plus)} splits, {h.OrbitFields.Sum(x => x.Reductions)} reductions");
        var results = new List<Candidate>();
        foreach (var p in OrbitPlans.Value)
        {
            results.Clear();
            var fit = FitPartition(p, null, 39581, 0, results);
            ValidateOrbitFits(new() { SymmetricFits = [fit] }, p.Target);
            if (fit.Followup is not
                {
                    Sample.Trials: 4, Selected.Trials: 4, BeforeSample.Trials: 4,
                    BeforeSelected.Trials: 4, Immediate: not null, Leader: not null, Ms: > 0
                })
                throw new InvalidOperationException("Missing release refinement");
            if (fit.Release is not { Pairs: 2 * OrbitSamples, Cells: { Length: 4 }, BestFixed: not null, BestFree: not null, GpuMs: > 0 })
                throw new InvalidOperationException("Missing orbit release comparison");
            if (fit.Release.Cells[0].Trials != OrbitSamples || fit.Release.Cells[1].Trials != OrbitSamples ||
                fit.Release.Cells.Take(2).Any(c => c.BestImmediate == null || c.BestSmooth == null))
                throw new InvalidOperationException("Unpaired release levels");
            if (p.Id <= 1)
            {
                var resumed = FitPartition(p, fit, 39581, 1, results);
                var restored = System.Text.Json.JsonSerializer.Deserialize<OrbitFits>(
                    System.Text.Json.JsonSerializer.Serialize(resumed))!;
                var state = new Progress { SymmetricFits = [restored] };
                ValidateOrbitFits(state, p.Target);
                var restart = Batch.Create(1, p.Target);
                if (restored.Followup?.Sample.Trials != 8 || !SeedReleased(state, restart, 0, restart.Factors, 10) ||
                    !double.IsFinite(Loss(restart.Factors)))
                    throw new InvalidOperationException("Release restart failed");
                if (resumed.Release?.Cells is not { } cells || cells[2].Trials != 32 || cells[3].Trials != 32 ||
                    cells[0].Trials != 96 || cells[1].Trials != 96 ||
                    cells.Sum(c => c.Trials) != resumed.Release.Pairs)
                    throw new InvalidOperationException("Unmatched retained-parent release");
                // Unrestricted descendants keep the root id and sweep number.
                // Only the direct endpoint must still obey the projection.
                var final = results.Last(c => c.Trace?.Recent[^1].Operation == "orbit-fixed" && c.Sweep == 72);
                var projected = (double[])final.Factors.Clone();
                p.Project(projected, p.Projection(p.Target));
                if (!projected.Zip(final.Factors).All(x => Math.Abs(x.First - x.Second) < 1e-10))
                    throw new InvalidOperationException("Fixed continuation left symmetry");
            }
            foreach (int arm in new[] { 1, 3 })
            {
                var c = fit.Leaders[arm]!;
                double[] f = (double[])c.Factors.Clone();
                p.Project(f, p.Projection(c.Rank));
                if (!f.Zip(c.Factors).All(pair => Math.Abs(pair.First - pair.Second) < 1e-10))
                    throw new InvalidOperationException("Lost orbit symmetry");
            }
            Console.WriteLine($"{p.Name} {fit.GpuMs:F2} ms 64 matched, best relative errors " + string.Join(" ", fit.Arms.Select(x => x.Best?.ToString("G5"))));
        }
        var plan = OrbitPlans.Value[2];
        var map = plan.Projection(48);
        var rng = new Random(77443);
        int total = 0;
        foreach (double level in new[] { .05, .10, .15 })
        {
            int count = 16;
            Batch batch = Batch.Create(count, 48);
            // Start with general perturbations and project into the known action.
            for (int i = 0; i < count; i++)
            {
                var f = OrbitNoise(BalanceOrbit(plan.Seed), rng, level, null, map);
                plan.Project(f, map);
                f.CopyTo(batch.Factors, i * map.Length);
                batch.Policies[i] = 32768;
            }
            SolveOrbitBatch(batch, 48, 256, map);
            var pool = Enumerable.Range(0, count).Select(i => Inspect(batch, i, 48, 0)).ToArray();
            // Use projected steps for every calibration point.
            OrbitPolish(pool, plan, map, 12, 0, true);
            int lifted = 0;
            foreach (var c in pool)
            {
                int[]? exact = Reconstruct(c.Factors) ?? SnapOrbit(c.Factors);
                if (exact == null)
                    continue;
                if (!Exact(exact))
                    throw new InvalidOperationException("Invalid reconstruction");
                if (total == 0)
                    SaveSolution("results/rank-orbit-calibration", c, exact);
                lifted++;
                total++;
            }
            if (lifted < 12)
                throw new InvalidOperationException($"Only {lifted}/16 recovered at {level:P0} noise");
            Console.WriteLine($"Noisy control {level:P0}: {lifted}/{count} exact, minimum relative error {Math.Sqrt(pool.Min(c => c.Loss)) / 8:G6}");
        }
        if (total == 0)
            throw new InvalidOperationException("No noisy control recovered");
    }
}
