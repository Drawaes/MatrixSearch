using System.Diagnostics;
using System.Text.Json;

internal static partial class RankGpu
{
    private static void TestRepair(double[] source)
    {
        TestGroups(source);
        int[] control = RepairControl(source, 0, out int d) ?? throw new InvalidDataException("Expected quarter-grid control");
        for (int variant = 1; variant <= 72; variant++)
            if (RepairControl(source, variant, out _) == null)
                throw new InvalidOperationException($"Invalid basis {variant}");
        Random random = new(441);
        Progress h = new();
        int[] f = DropProducts(control, d, 47, random, false);
        TestEscape(f, d);
        TestTransfers(control, d);
        TestCompletionBounds(control, d);
        WalkRepairs(h, f, d, 1, random, 1, true);
        if (h.RepairPool[0].Energy >= SplitCost(GridResidual(new int[f.Length], d)).Energy(d) ||
            h.RepairTriple == 0 || h.RepairDouble == 0 || h.RepairPairs == 0)
            throw new InvalidOperationException($"Incomplete coverage {h.RepairTriple}/{h.RepairDouble}/{h.RepairPairs}");
        Progress saved = h.Snapshot();
        var transformed = RepairControl(source, 42, out int alternate)!;
        WalkRepairs(h, DropProducts(transformed, alternate, 47, random, true), alternate, 2, random, 1, true);
        ValidateGrids(saved, 47);
        ValidateGrids(h, 47);
        if (saved.RepairBatches != 1 || h.RepairBatches != 2 || saved.RepairPool == h.RepairPool)
            throw new InvalidOperationException("Neighborhood snapshot failure");
        saved.RepairPool[0] = saved.RepairPool[0] with { Pattern = 0 };
        try
        {
            ValidateRepair(saved, 47);
            throw new InvalidOperationException("Accepted corrupted pattern");
        }
        catch (InvalidDataException) { }
        var damaged = DamageControl(control, 1, random);
        if (WalkRepairs(new(), damaged, d, 0, random, 8) is not { } exact || !Exact(exact))
            throw new InvalidOperationException("Single-site recovery failed");
        Console.WriteLine($"Verified {h.RepairTrials} CPU/CUDA scores, 72 changes of basis and discrete recovery.");
    }

    private static void TestEscape(int[] f, int d)
    {
        Random rng = new(526);
        double[] x = Array.ConvertAll(f, v => (double)v / d);
        Candidate seed = Link(new(47, 1, 0, 0, 0, "rebuild", Loss(x), x), null, "local-2");
        double[] reordered = [.. x[Width..], .. x[..Width]];
        // Permutations alone share a fingerprint. Perturb a coefficient too.
        reordered[32] += .0001;
        if (Loss(reordered) < seed.Loss)
            reordered[32] -= .0002;
        Candidate other = seed with { Factors = reordered, Loss = Loss(reordered), Trace = null };
        var first = new LocalMember(seed, 1, 2, [0, 1]);
        var h = new Progress { LocalPool = [first, new(other, 2, 1, [1, 2])] };
        RestoreLocal(h);
        if (h.LocalPool.Length != 1 || h.ResidualMerges != 1 || Shape(seed).Share < .999999 ||
            h.BestGroupLoss != seed.Loss || !SameError(other, seed))
            throw new InvalidOperationException("Residual clustering or saved-best migration failed");
        var frozen = h.Snapshot();
        double ms = 0;
        RevisitLocal(h, 2, rng, ref ms);
        if (h.EscapeAttempts != 1 || h.EscapeStarts != 32 || h.Routes[2].EscapeTrials != 1 ||
            frozen.Routes[2].EscapeTrials != 0 || h.LocalPool.Any(m => m.Seed != seed && SameError(seed, m.Seed)) ||
            h.LocalPool.Any(m => m.Seed.DeletedTerm is >= 47))
            throw new InvalidOperationException("Forced deletion, attribution or snapshot failed");
        if (h.MatchedEscapes != 1 || h.LocalContinued != 1 || h.TrapControls != 0)
            throw new InvalidOperationException("Missing first same-parent comparison");
        h.TrapFlags = 9;
        h.LocalPool = [first];
        RevisitLocal(h, 3, rng, ref ms);
        if (h.TrapControls != 1 || h.LocalContinued != 2 || h.MatchedEscapes != 1)
            throw new InvalidOperationException("Missing trap control");
        ValidateGroups(h, 47);
        var lower = new Progress();
        var dropped = f[..^Width];
        RememberRepair(lower, dropped, d, GridResidual(dropped, d), 1);
        int[] lifted = LiftGrid(lower, h, out int grid) ?? throw new InvalidOperationException("No integer transfer");
        if (grid != d || lifted.Length != f.Length || !HasProducts(lifted) ||
            SplitCost(GridResidual(lifted, d)).Energy(d) >= lower.RepairPool[0].Energy || LiftGrid(lower, h, out _) != null)
            throw new InvalidOperationException("Invalid or repeated integer transfer");
        int[] r = GridResidual(dropped, d);
        var moves = new RepairMoves(dropped, d, r);
        moves.Generate(rng);
        if (moves.Coordinated == 0)
            throw new InvalidOperationException("No coordinated moves");
        moves.Evaluate();
        for (int j = 0; j < moves.Coordinated; j++)
        {
            int[] trial = GridResidual(moves.Apply(j), d);
            if (SplitCost(trial) != moves.Cost(j) || Enumerable.Range(0, r.Length).Count(i => r[i] != 0 && trial[i] == 0) < 2)
                throw new InvalidOperationException("Incorrect simultaneous repair");
        }
        Console.WriteLine($"Validated residual clustering, escape and control routing, rank transfer and {moves.Coordinated} paired repairs.");
    }

    private static int[] DamageControl(int[] f, int sites, Random random)
    {
        int[] broken = (int[])f.Clone();
        int start = random.Next(48);
        for (int i = 0; i < sites; i++)
        {
            int t = sites <= 3 ? start : (start + i) % 48;
            int offset = t * Width + 16 * (i % 3);
            int j = random.Next(16);
            while (f[offset + j] == 0)
                j = (j + 1) % 16;
            int index = offset + j;
            broken[index] = Math.Abs(f[index]) == 1 ? -f[index] : f[index] - Math.Sign(f[index]);
        }
        return broken;
    }

    internal static void RepairBenchmark(string[] args)
    {
        double[] source = Load(args.Length > 1 ? args[1] : DefaultSource);
        const int cases = 12, steps = 16;
        List<object> rows = [];
        foreach (int sites in new[] { 1, 2, 3, 6 })
        {
            Progress h = new();
            int recovered = 0;
            Stopwatch watch = Stopwatch.StartNew();
            for (int trial = 0; trial < cases; trial++)
            {
                var control = RepairControl(source, trial % 2 == 0 ? 0 : 1 + trial * 5, out int d)
                    ?? throw new InvalidDataException("Unsupported control");
                int[] broken = DamageControl(control, sites, new Random(12345 + trial));
                if (VerifiedGrid(broken, d) != null)
                    throw new InvalidOperationException("Undamaged fixture");
                // No control, edits or prior successes are exposed to the walk.
                Progress isolated = new();
                var candidate = WalkRepairs(isolated, broken, d, 0, new Random(67890 + trial), steps);
                if (candidate != null)
                {
                    if (!Exact(candidate))
                        throw new InvalidOperationException("False recovery");
                    recovered++;
                }
                h.RepairTrials += isolated.RepairTrials;
                h.RepairGpuMs += isolated.RepairGpuMs;
                h.RepairUphill += isolated.RepairUphill;
            }
            rows.Add(new
            {
                sites,
                products = sites <= 3 ? 1 : sites,
                recovered,
                cases,
                steps,
                h.RepairTrials,
                h.RepairGpuMs,
                h.RepairUphill,
                elapsedMs = watch.Elapsed.TotalMilliseconds
            });
        }
        BenchmarkGroups(source, rows);
        Console.WriteLine(JsonSerializer.Serialize(rows, new JsonSerializerOptions { WriteIndented = true }));
    }
}
