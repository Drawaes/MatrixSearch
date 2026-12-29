using System.Text.Json;
using static RankGpu;
using static RankGpu.LiveState;

internal static unsafe partial class PipelineChecks
{
    private static void CheckPipeline(bool ok, string reason)
    {
        if (!ok)
            throw new InvalidDataException(reason);
    }

    public static void ExpansionControl(JsonElement snapshot, Candidate[] leaders, int slot, bool gpu)
    {
        using var state = new LiveState();
        var bank = snapshot.Deserialize<Portfolio>()!;
        state.Portfolios[slot] = bank;
        var saved = bank.Champions.OfType<Candidate>().ToArray();
        if (saved.Length < 5 || saved.Select(RootOf).Distinct().Count() != 1)
            return;
        var input = state.CaptureExpansion(slot, leaders, 0);
        CheckPipeline(input.Family.Length == 5 && state.CaptureExpansion(slot, leaders, 1).Family.Length == (slot == 0 ? 5 : 0),
            "incorrect reconstruction priority");
        var job = AnalyzeExpansion(input, 735);
        List<Candidate> fresh = [];
        state.RecordExpansion(slot, 1, job, fresh);
        CheckPipeline(state.Expansions[slot] is { Models: 1, Fits: >= 3, Skipped: 0, PairSearches: 1 } &&
            fresh.All(c => c.Rank == 47 - slot && NormRatio(c.Factors) <= 4096 && c.Loss == Loss(c.Factors)),
            "expansion replay");
        using var resumed = state.Freeze();
        var model = resumed.ExpansionModels[slot]!;
        CheckPipeline(model.Leading.Length == 4096 && model.Leading.SequenceEqual(job.Model!.Leading)
            && model.Report.Orders.SequenceEqual(LiveBorder.FamilyOrders(model.Fit)), "expansion restart");
        var next = resumed.CaptureExpansion(slot, leaders, 2);
        CheckPipeline(next.MinLeadingCosine is >= -1.000001 and <= 1.000001 && next.Pairs.Length <= 20,
            "saved leading tensor missing from donor selection");
        var seeds = resumed.PolishParents(slot, leaders);
        CheckPipeline(fresh.All(c => seeds.Any(x => Id(x) == Id(c))) && resumed.ExpansionStarts.All(c => c == null),
            "expansion seed lost or repeated");
        Console.WriteLine($"rank {47 - slot} persisted {model.Report.Fits} fits, {fresh.Count} bounded seeds, {state.Expansions[slot].PairWins} pair wins");
        if (gpu && fresh.Count > 0)
        {
            var selected = seeds.Where(c => fresh.Any(s => Id(c) == Id(s))).ToArray();
            List<Candidate> polished = [];
            resumed.Batches[4 + slot] = 1;
            double ms = resumed.Polish(slot, 2, 735, selected, polished);
            CheckPipeline(ms > 0 && polished.Count > 0 && polished.All(c => c.Rank == 47 - slot &&
                NormRatio(c.Factors) <= 4096 && c.Loss == Loss(c.Factors)), "CUDA expansion polishing");
            Console.WriteLine($"rank {47 - slot} expansion-only CUDA polishing replayed {polished.Count} winners");
        }
    }

    public static void ReplayPortfolio(JsonElement snapshot)
    {
        var bank = snapshot.Deserialize<Portfolio>()!;
        if (bank.Entries.Count < 3)
            return;
        // Force leader churn during a full cycle, including a restart.
        bank.Selected = 30;
        var anchor = bank.Entries.MinBy(e => e.Parent.Loss)!.Parent;
        var keys = new string[15];
        for (int i = 0; i < keys.Length; i++)
        {
            var f = anchor.Factors.Select(x => x * (1 - .00001 * (i + 1))).ToArray();
            var leader = anchor with { Factors = f, Loss = Loss(f) };
            bank.Admit(leader, [Id(leader)]);
            keys[i] = bank.Choose().Key;
            if (i == 6)
                bank = JsonSerializer.Deserialize<Portfolio>(JsonSerializer.Serialize(bank))!;
        }
        CheckPipeline(keys[0] != keys[1] && keys.Where((_, i) => i % 5 != 4).Select((k, i) => k == keys[i % 2]).All(b => b),
            "changing leaders interrupted a continuation");
        CheckPipeline(keys.Where((_, i) => i % 5 == 4).All(k => k != keys[0] && k != keys[1]), "lost exploration");
        Console.WriteLine($"rank {anchor.Rank} retained two six-visit paths across leader churn and restart");
    }

    public static void PipelineControl(Candidate[] leaders, int slot, bool gpu)
    {
        LiveState state = new();
        try
        {
            for (int turn = 0; turn < 4; turn++)
            {
                int round = 1000 + turn;
                state.Visits[slot] = round * 400;
                state.StartAnalysis(slot, 411 + turn, leaders);
                List<Candidate> fresh = [];
                state.CollectAnalysis(slot, round, fresh, true);
                var stats = state.Branches[slot];
                CheckPipeline(stats.Calls == turn + 1 && state.Portfolios[slot].Selected == turn + 1 && state.Tracks[slot].Dispatches > 0, "lost dispatch");
                CheckPipeline(fresh.All(x => x.Rank == 47 - slot && NormRatio(x.Factors) <= 4096 &&
                    Math.Abs(x.Loss - Loss(x.Factors)) < 1e-12), "finite replay");
                using var snapshot = JsonDocument.Parse(JsonSerializer.SerializeToUtf8Bytes(state.ResearchSummary()));
                var resumed = state.Freeze();
                state.Dispose();
                state = resumed;
                var portfolio = state.Portfolios[slot];
                CheckPipeline(portfolio.Entries.Count >= 3 && portfolio.Entries.Sum(e => e.Visits) == turn + 1,
                    "trajectory history after resume");
                CheckPipeline(portfolio.Entries.Select(e => e.Key).Distinct().Count() == portfolio.Entries.Count,
                    "duplicate trajectory");
                var parents = state.PolishParents(slot, leaders);
                CheckPipeline(state.BranchStarts.OfType<Candidate>().All(c => parents.Any(p =>
                    Fingerprint(p.Factors) == Fingerprint(c.Factors))), "lost seed after restart");
                int pending = state.BranchStarts.OfType<Candidate>().Count();
                var f = parents.SelectMany(p => p.Factors).ToArray();
                var losses = parents.Select(p => p.Loss).ToArray();
                state.MeasureBranchPolish(slot, parents, losses, f, leaders[0].Factors.Length);
                CheckPipeline(!state.BranchStarts.OfType<Candidate>().Any(), "duplicate queue");
                CheckPipeline(state.Branches[slot].GpuGains.Count == 0, "equal loss credited");
                Console.WriteLine($"rank {47 - slot} turn {turn} track={state.Tracks[slot].Samples.Length} pending={pending} group={stats.LastGroup.Length} models={stats.Models} poles={stats.PoleTrials} joint={stats.JointWins} skipped={stats.Skipped} ms={stats.CpuWallMs:F1}");
            }
            var result = state.Branches[slot];
            CheckPipeline(result.Groups > 0 && result.PoleTrials > 0 && result.NullTrials > 0 &&
                result.GpuStarts.Count > 0 && result.Models > 0, "missing branch");
            var bank = state.Portfolios[slot];
            CheckPipeline(bank.Crossings == 4 && bank.ArcSteps > 0 && bank.ArcAccepted > 0,
                "missing crossing or arclength correction");
            CheckPipeline(bank.RepeatedSteps > 0 && bank.DeepestArc >= 2, "continuation never resumed");
            if (gpu)
            {
                for (int i = 0; i < 3; i++)
                {
                    List<Candidate> batch = [];
                    double ms = state.TrajectoryBatch(slot, 1010 + i, 11 + i, leaders, batch);
                    CheckPipeline(ms > 0 && batch.Count > 0 && batch.All(c => NormRatio(c.Factors) <= 4096 &&
                        Math.Abs(c.Loss - Loss(c.Factors)) < 1e-12), "trajectory CUDA replay");
                }
                var d = bank.Device;
                CheckPipeline(d.Batches == 3 && d.Lanes.Sum() == 384 && d.Gains.All(n => n > 0)
                    && d.GroupMasks > 0 && d.Joint > 0, "missing CUDA mode");
                Console.WriteLine(JsonSerializer.Serialize(d));
            }
            // A saturated population may not discard the seed of a job
            // in progress. A different source identity is not a new rank.
            var anchor = leaders.MinBy(c => c.Loss)!;
            for (int i = 0; i < 50; i++)
            {
                var f = anchor.Factors.ToArray();
                f[i] += (i + 1) * 1e-6;
                for (int j = 0; j < f.Length; j++)
                    f[j] *= .999;
                bank.Admit(anchor with { Factors = f, Loss = Loss(f), Trace = null }, []);
            }
            CheckPipeline(bank.Entries.Count == PoolSize && bank.Entries.Any(e => e.Arc.Accepted > 0),
                "capacity or trajectory retention");
            foreach (var fit in state.PoleFits.OfType<LiveBorder.Fit>())
                CheckPipeline(double.IsFinite(LiveBranch.FormalError(fit)), "nonfinite pole fit");
        }
        finally { state.Dispose(); }
    }

    private static void CheckStatus()
    {
        string folder = Directory.CreateTempSubdirectory("matrix-status-").FullName;
        string path = Path.Combine(folder, "status.json");
        try
        {
            CheckPipeline(Program.SaveStatus(path, 1, false), "initial status");
            if (OperatingSystem.IsWindows())
            {
                using var reader = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read);
                CheckPipeline(!Program.SaveStatus(path, 2, true) && File.ReadAllText(path).Trim() == "1", "locked status");
            }
            CheckPipeline(Program.SaveStatus(path, 3, false) && File.ReadAllText(path).Trim() == "3", "final status");
        }
        finally
        {
            File.Delete(path);
            File.Delete(path + ".tmp");
            Directory.Delete(folder);
        }
    }

    private static void Main(string[] args)
    {
        if (args is ["--lower", var path])
        {
            ReplayLowerRanks(path);
            return;
        }
        if (args is ["--lab", var checkpoint])
        {
            LabControl(checkpoint);
            return;
        }
        LabControl();
        CheckStatus();
        CheckOrdinarySchedule();
        PromotionControl();
        // Analytic polynomial in a narrow scale window, including a held-out point.
        double[] t = [1, 1.01, 1.018, 1.04, 1.05];
        var f = t.Select(x => Enumerable.Repeat(1 + 2 * x - 3 * x * x + 4 * x * x * x, 48).ToArray()).ToArray();
        var coefficients = LiveFamily.Interpolate(f, t, 3);
        for (int j = 0; j < 4; j++)
            CheckPipeline(Math.Abs(coefficients[48 * j] - new[] { 1, 2, -3, 4 }[j]) < 1e-7, "local QR basis");
        if (args.Length == 0)
            return;
        using var stream = new FileStream(args[0], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var doc = JsonDocument.Parse(stream);
        if (doc.RootElement.GetProperty("Live").TryGetProperty("Portfolios", out var saved))
            foreach (var bank in saved.EnumerateArray())
                ReplayPortfolio(bank);
        var all = doc.RootElement.GetProperty("Live").GetProperty("Leaders").Deserialize<Candidate?[]>()!;
        foreach (int slot in new[] { 0, 1 })
        {
            var leaders = all.OfType<Candidate>().Where(c => c.Rank == 47 - slot).ToArray();
            if (saved.ValueKind == JsonValueKind.Array)
                ExpansionControl(saved[slot], leaders, slot, args.Contains("--gpu"));
            PipelineControl(leaders, slot, args.Contains("--gpu"));
        }
    }
}
