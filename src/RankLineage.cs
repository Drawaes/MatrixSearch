internal static partial class RankGpu
{
    internal sealed record Origin(string Id, string Operation, int Rank, int Round, int Lane, int Policy, string? Donor = null);
    internal sealed record Ancestry(Origin Root, Origin[] Recent, int Depth, int Arm, int ArmRank, int ArmRound, int Engines = 0);
    private static int EngineBit(string name) => name switch
    {
        "live ALS seed" => 1 << 4,
        "regularized GPU L-BFGS" => 1 << 2,
        "GPU complex projection" => 1 << 5,
        _ when name.StartsWith("projected ", StringComparison.Ordinal) => 1 << 3,
        _ => 0
    };
    private static int Provenance(Ancestry? trace)
    {
        if (trace == null)
            return 0;
        if (trace.Engines != 0)
            return trace.Engines;
        int mask = EngineBit(trace.Root.Operation);
        foreach (var op in trace.Recent)
            mask |= EngineBit(op.Operation);
        return mask;
    }
    internal sealed record Wave(Candidate Seed, int Round, double Gain, int Remaining = 3);

    internal sealed partial class Progress
    {
        public Wave? PendingWave { get; set; }
        public long LastWave { get; set; } = -1;
        public long Breakthroughs { get; set; }
        public long WaveStarts { get; set; }
        public long WaveWins { get; set; }
        public long Extensions { get; set; }
        public double LongYield { get; set; }
        public long Escalations { get; set; }
        public long ReconstructionTrials { get; set; }
        public long PeakAttempts { get; set; }
        public long LastPeakVisit { get; set; }
        public long PeakConversions { get; set; }
        public Refinement Secondary { get; set; } = new();
        public long JacobianBatches { get; set; }
        public double JacobianMs { get; set; }
    }

    internal static string Id(Candidate c) => Fingerprint(c.Factors).ToString("X16");

    internal static bool ValidTrace(Candidate c)
    {
        if (c.Trace is not Ancestry trace)
            return true;
        return trace.Root != null && trace.Recent is { Length: >= 1 and <= 6 } &&
            trace.Recent.All(x => x != null && x.Operation != null) && trace.Recent[^1].Rank == c.Rank &&
            trace.Recent[^1].Id == Id(c) && trace.Depth >= trace.Recent.Length - 1 &&
            trace.Arm is >= 0 and <= 3 && (trace.Arm == 0 || trace.ArmRank is >= 34 and <= 47);
    }

    internal static Candidate Link(Candidate child, Candidate? parent, string operation, int arm = 0, Candidate? donor = null)
    {
        Ancestry? prior = parent?.Trace;
        Origin last = new(Id(child), operation, child.Rank, child.Round, child.Lane, child.Policy,
            donor == null ? null : Id(donor));
        Origin root = prior?.Root ?? (parent == null ? last :
            new(Id(parent), parent.Mode, parent.Rank, parent.Round, parent.Lane, parent.Policy));
        Origin[] tail = prior?.Recent ?? [];
        return child with
        {
            ParentRound = parent?.Round ?? child.ParentRound,
            Trace = new(root, [.. tail.TakeLast(5), last], (prior?.Depth ?? (parent == null ? -1 : 0)) + 1,
                arm != 0 ? arm : prior?.Arm ?? 0, arm != 0 ? child.Rank : prior?.ArmRank ?? 0,
                arm != 0 ? child.Round : prior?.ArmRound ?? -1,
                Provenance(prior) | Provenance(donor?.Trace) | EngineBit(operation))
        };
    }

    private static void RecordGains(Progress[] history, int[] ranks, int slot, Candidate[] before, Candidate[] after, int round, int ceiling = 48)
    {
        if (before.Length == 0)
            return;
        Progress state = history[slot];
        Candidate? winner = null;
        double gain = 0;
        HashSet<(int Slot, int Arm)> credited = [];
        HashSet<int> localCredit = [];
        HashSet<string> overtakes = [];
        HashSet<int> routeCredit = [];
        Candidate? refined = null;
        double waveGain = 0;
        void Compare(Candidate? old, Candidate? current)
        {
            if (old == null || current == null || current.Loss >= old.Loss)
                return;
            if (current.Trace is Ancestry trace)
            {
                int routeId = Array.FindIndex(state.SeedRoutes, x => x.Name == trace.Root.Operation ||
                    x.Name == "release-revisit" && trace.Recent.Any(o => o.Operation == x.Name));
                if (routeId >= 0 && trace.Root.Id != RootOf(old) && routeCredit.Add(routeId))
                {
                    var routeRow = state.SeedRoutes[routeId];
                    state.SeedRoutes = (SeedRoute[])state.SeedRoutes.Clone();
                    state.SeedRoutes[routeId] = routeRow with
                    {
                        Overtakes = routeRow.Overtakes + 1,
                        MeasuredOvertakes = routeRow.MeasuredOvertakes + 1,
                        LastRecord = routeRow.Measured
                    };
                }
                if (trace.Root.Operation is "bound-pool" or "bound-rebuild" && trace.Root.Id != RootOf(old) && overtakes.Add(trace.Root.Id))
                {
                    state.AlternativeOvertakes++;
                    if (!state.SuccessfulRoots.Contains(trace.Root.Id))
                        state.SuccessfulRoots = [.. state.SuccessfulRoots.TakeLast(63), trace.Root.Id];
                }
                if (trace.Root.Operation.StartsWith("local-", StringComparison.Ordinal) && trace.Root.Rank == current.Rank &&
                    int.TryParse(trace.Root.Operation.AsSpan(6), out int route) && route is >= 0 and < 4 && localCredit.Add(route))
                {
                    var updated = (Route[])state.Routes.Clone();
                    var originRoute = updated[route];
                    updated[route] = originRoute with
                    {
                        Descendants = originRoute.Descendants + 1,
                        Reward = originRoute.Reward + Math.Min(1, 10 * (1 - current.Loss / old.Loss))
                    };
                    state.Routes = updated;
                    state.DescendantGains++;
                }
                if (trace.Recent.Any(x => x.Operation is "wave" or "wave-seed" && x.Round == round) &&
                    1 - current.Loss / old.Loss > waveGain)
                    (refined, waveGain) = (current, 1 - current.Loss / old.Loss);
                if (trace.Arm is >= 1 and <= 3 && round - trace.ArmRound is >= 0 and <= 128 &&
                    trace.Recent[^1].Operation != ArmNames[trace.Arm - 1])
                {
                    int index = Array.IndexOf(ranks, trace.ArmRank);
                    if (index >= 0 && credited.Add((index, trace.Arm)))
                    {
                        Arm origin = history[index].Arms[trace.Arm - 1];
                        origin.DescendantWins++;
                        origin.DryStarts = 0;
                        origin.Reward = Math.Min(1, origin.Reward + .05);
                        origin.LongReward += (1 - origin.LongReward) / 4096;
                    }
                }
            }
            double improvement = 1 - current.Loss / old.Loss;
            if (improvement > gain)
                (gain, winner) = (improvement, current);
        }
        Compare(before[0], after[0]);
        Compare(before.FirstOrDefault(c => FitsScale(c.Factors)), after.FirstOrDefault(c => FitsScale(c.Factors)));
        foreach (var (old, current) in NormLeaders(before).Zip(NormLeaders(after)))
            Compare(old, current);
        if (refined != null)
        {
            state.WaveWins++;
            if (waveGain > 1e-5)
            {
                state.PendingWave = new(refined, round, waveGain);
                state.Extensions++;
            }
        }
        if (winner == null || gain < .01 || state.LastWave >= 0 && state.Visits - state.LastWave < 6)
            return;
        state.LastWave = state.Visits;
        state.Breakthroughs++;
        for (int i = 0; i < ranks.Length; i++)
        {
            if (ranks[i] >= ceiling || Math.Abs(ranks[i] - winner.Rank) > 1)
                continue;
            if (history[i].PendingWave is { } pending && pending.Gain > gain)
                continue;
            Candidate? seed = i == slot ? winner : Bridge(winner, ranks[i], round);
            if (seed != null)
                history[i].PendingWave = new(seed, round, gain);
        }
    }

    private static int WaveSlot(Progress[] history, int round)
    {
        if (round % 3 != 0)
            return -1;
        return Enumerable.Range(0, history.Length).Where(i => history[i].PendingWave != null)
            .OrderBy(i => history[i].PendingWave!.Round)
            .ThenByDescending(i => history[i].PendingWave!.Remaining).FirstOrDefault(-1);
    }

    private static readonly string[] ArmNames = ["exchange", "transfer", "cancellation"];
}
