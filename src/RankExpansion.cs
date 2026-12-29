internal static partial class RankGpu
{
    internal sealed record LocalMember(Candidate Seed, ulong Key, int Route, int[] Slots, int Age = 0);
    internal sealed partial class Progress
    {
        public LocalMember[] LocalPool { get; set; } = [];
        public int ActiveRoute { get; set; }
        public int MaxActive { get; set; }
        public long FullFits { get; set; }
        public long Refrozen { get; set; }
        public long BranchesTried { get; set; }
        public long LocalCrosses { get; set; }
        public long LocalContinued { get; set; }
        public long DescendantGains { get; set; }
        public long StepAttempts { get; set; }
        public double LocalReduction { get; set; }
        public double ReleaseReduction { get; set; }
        public double StepReduction { get; set; }
        public double LocalDamping { get; set; } = .001;
    }

    private static void ValidateExpansion(Progress h, int rank)
    {
        if (h.Positions.Length > 128 || h.Positions.DistinctBy(p => p.Id).Count() != h.Positions.Length ||
           h.Positions.Any(p => p.Next.Length != 26 || p.Next.Where((v, i) => v < 0 || v > ChooseCount(rank, i + 7)).Any()) ||
           h.Coordinates.Length > 10 || h.WideBlocks.Length != 2 || h.DenominatorStats.Length != Grids.Length ||
           h.WideBlocks.Concat(h.DenominatorStats).Any(b => b.Calls < 0 || b.Wins < 0 || b.Wins > b.Calls || b.Tested < 0 || b.Ms < 0 || !double.IsFinite(b.Ms)) ||
           h.Protected.Length > 4 || h.Protected.Any(p => p.Remaining is < 1 or > 3 || p.QualitySteps < 0 || p.QualitySteps > 3 - p.Remaining) ||
           h.ProtectedVisits < h.ProtectedGains || h.ProtectedGains < 0 || h.MultiEscapes < 0 || h.MultiEscapes > h.EscapeAttempts ||
           h.EscapeRecords < 0 || h.EscapeRecords > h.EscapeGains || h.EscapeScored < 0 || h.EscapeScored > h.EscapeStarts ||
           h.EscapeDistinct < 0 || h.EscapeDistinct > h.EscapeNovel || h.EscapeOutsideTopEight < 0 ||
           h.EscapeOutsideTopEight > h.AlternateScored || h.AlternateScored > h.EscapeAttempts ||
           h.AlternateDispersed < 0 || h.AlternateDispersed > h.AlternateScored ||
           h.MatchedEscapeWins < 0 || h.MatchedControlWins < 0 || h.MatchedEscapes > h.EscapeAttempts ||
           h.MatchedEscapeWins + h.MatchedControlWins > h.MatchedEscapes ||
           h.LocalPool.Length > 8 || h.LocalPool.Concat(h.Protected.Select(p => p.Member)).Any(m => !ValidCandidate(m.Seed, rank) || !FitsScale(m.Seed.Factors) ||
           m.Route is < 0 or > 3 || m.Age < 0 || m.Slots.Length < 1 || m.Slots.Any(i => i < 0 || i >= rank) || m.Slots.Distinct().Count() != m.Slots.Length) ||
           h.LocalDamping is < 1e-8 or > .1 || !double.IsFinite(h.LocalDamping) || h.MaxActive > rank || h.ActiveRoute is < 0 or > 3 ||
           h.ResidualMerges < 0 || h.TrapFlags < h.TrapControls || h.TrapControls < h.TrapControlGains || h.TrapControlGains < 0 ||
           h.EscapeAttempts < h.EscapeNovel || h.EscapeNovel < h.EscapeGains || h.EscapeGains < 0 || h.EscapeReturns < 0 ||
           h.EscapeStarts < h.EscapeAttempts || h.EscapeDispersed < 0 || h.EscapeDispersed > h.EscapeNovel ||
           h.ContinuedGains < 0 || h.ContinuedGains > h.LocalContinued ||
           new[] { h.BestGroupLoss, h.BestContinuedLoss, h.BestEscapeLoss }.Any(x => x is double v && (!double.IsFinite(v) || v < 0)) ||
           h.Routes.Any(x => !double.IsFinite(x.Reward) || !double.IsFinite(x.RewardMs) || x.Descendants < 0 ||
               !double.IsFinite(x.FollowupMs) || x.FollowupMs < 0 || x.LocalRecords < 0 || x.LocalGains < 0 ||
               x.Escapes < 0 || x.EscapeTrials < x.Escapes))
            throw new InvalidDataException("Invalid local population or cursor");
    }

    private static double FitReward(LocalFit fit, RepairPoint p, double? previous, RepairPoint record, int structural, int wins)
    {
        if (fit.Exact != null)
            return 10;
        double value = 2 * structural + .5 * wins;
        if (fit.Grid != null)
        {
            var cost = SplitCost(GridResidual(fit.Grid, p.D));
            int recovered = Wrong(record) - cost.RequiredMisses - cost.Extra;
            if (recovered > 0)
                value += .1 * Math.Min(10, recovered);
            if (cost.Energy(p.D) <= record.Energy)
                value += .05 / (1 + fit.Grid.Sum(x => Math.Abs((double)x)) / p.D);
        }
        if (fit.Seed == null)
            return value;
        double reference = previous ?? SquaredLoss(record);
        double quality = 1 / (1 + fit.Loss);
        double ratio = reference > 0 ? Math.Clamp(1 - fit.Loss / reference, 0, 1) : 0;
        return value + ratio + .02 * quality * quality + .002 * quality / (1 + NormRatio(fit.Seed));
    }

    private static void SaveLocal(Progress h, Candidate c, RepairPoint p, int route, int[] slots)
    {
        ulong key = CoordinateId(p);
        LocalMember entry = new(c, key, route, slots);
        SelectLocal(h, h.LocalPool.Select(m => m with { Age = m.Age + 1 }).Append(entry));
    }

    private static double[] ImproveLocal(double[] start, int[] slots, Progress? h, ref double ms)
    {
        int rank = start.Length / Width;
        double[] seed = start;
        int[] active = slots;
        double best = Loss(seed);
        for (int stage = 0; stage <= 6 && best > 1e-15; stage++)
        {
            if (h != null)
            {
                h.MaxActive = Math.Max(h.MaxActive, active.Length);
                if (active.Length == rank)
                    h.FullFits++;
            }
            double entering = best;
            int steps = active.Length == rank ? 5 : stage == 0 ? 3 : 2;
            for (int step = 0; step < steps; step++)
            {
                double previous = best;
                seed = LocalNewton(seed, active, h, ref ms, stage != 0);
                best = Loss(seed);
                if (best >= previous * .9995 || best < 1e-15)
                    break;
            }
            if (active.Length == rank || best < 1e-15)
                break;
            if (stage > 0 && best >= entering * .998 && best > .01)
                break;
            int target = new[] { 22, 26, 32, 38, 42, rank }.FirstOrDefault(v => v > active.Length, rank);
            active = ReleaseByGradient(seed, active, Math.Min(rank, target) - active.Length);
        }
        return seed;
    }

    private static double[] ExploreLocal(double[] original, int[] slots, Progress? h, ref double ms)
    {
        double[] winner = ImproveLocal(original, slots, h, ref ms);
        if (h == null || h.LocalSteps % 3 == 0)
        {
            int size = Math.Min(original.Length / Width, slots.Length + 4);
            var other = Pursue(original, size);
            var alternate = LocalNewton(original, other, h, ref ms, true);
            if (h != null)
                h.BranchesTried++;
            if (Loss(alternate) < Loss(winner) || h != null && h.BranchesTried % 8 == 0)
            {
                alternate = ImproveLocal(alternate, other, h, ref ms);
                if (Loss(alternate) < Loss(winner))
                    winner = alternate;
            }
        }
        return winner;
    }

    private static void ChargeFollowup(Progress h, int route, long start, bool escape)
    {
        double elapsed = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        var routes = (Route[])h.Routes.Clone();
        var r = routes[route];
        routes[route] = r with
        {
            EscapeTrials = r.EscapeTrials + (escape ? 1 : 0),
            FollowupMs = r.FollowupMs + elapsed,
            RewardMs = r.RewardMs + elapsed
        };
        h.Routes = routes;
    }

    private static int[]? RevisitLocal(Progress h, int round, Random rng, ref double ms, bool prioritizeTrap = false)
    {
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        var pool = h.LocalPool;
        var first = pool[rng.Next(pool.Length)];
        if (prioritizeTrap)
        {
            var traps = pool.Where(m => m.Seed.Loss >= Near && Shape(m.Seed).Share >= .95).ToArray();
            if (traps.Length != 0)
                first = traps[rng.Next(traps.Length)];
        }
        double share = first.Seed.Loss < Near ? 0 : Shape(first.Seed).Share;
        bool flagged = share >= .95;
        if (flagged)
            h.TrapFlags++;
        // Keep matched exploratory trials. Expand their share only if they
        // actually beat same-parent refinement.
        int period = h.MatchedEscapes >= 8 && h.MatchedEscapeWins * 5 < h.MatchedControlWins ? 12 :
            h.MatchedEscapes >= 8 && h.MatchedEscapeWins > h.MatchedControlWins ? 2 : 4;
        bool control = flagged && (h.TrapFlags % 10 == 0 || (h.TrapFlags - 1) % period != 0);
        if (control && h.TrapFlags % 10 != 0)
            h.EscapeDeferred++;
        if (control)
            h.TrapControls++;
        bool escape = flagged && !control && (share >= .999 || rng.NextDouble() < (share >= .99 ? .85 : .5));
        var child = escape ? EscapeLocal(h, first, rng, round, ref ms) : ContinueMember(h, first, round, rng, ref ms, control);
        ChargeFollowup(h, first.Route, start, escape);
        // Compare the two methods from the identical parent and keep useful
        // children from either arm. Costs are charged to the originating route.
        if (escape && (period >= 4 || h.MatchedEscapes < 64 || h.EscapeAttempts % 8 == 0))
        {
            long begin = System.Diagnostics.Stopwatch.GetTimestamp();
            var baseline = ContinueMember(h, first, round, rng, ref ms, true);
            ChargeFollowup(h, first.Route, begin, false);
            double a = child?.Loss ?? first.Seed.Loss, b = baseline?.Loss ?? first.Seed.Loss;
            h.MatchedEscapes++;
            if (a < b)
                h.MatchedEscapeWins++;
            if (b < a)
                h.MatchedControlWins++;
            if (baseline != null)
            {
                CreditLocal(h, first, baseline, false, false);
                if (baseline.Loss < Near && (Reconstruct(baseline.Factors) ?? Complete(baseline.Factors)) is { } exact)
                    return exact;
            }
        }
        if (child == null)
            return null;
        CreditLocal(h, first, child, escape, control);
        if (child.Loss < Near)
            return Reconstruct(child.Factors) ?? Complete(child.Factors);
        return null;
    }

    private static Candidate? ContinueMember(Progress h, LocalMember first, int round, Random rng, ref double ms, bool control)
    {
        var pool = h.LocalPool;
        var second = pool.FirstOrDefault(m => m.Key == first.Key && m != first);
        double[] trial = first.Seed.Factors;
        if (!control && second != null && h.LocalContinued % 2 == 0)
        {
            trial = (double[])trial.Clone();
            foreach (int t in second.Slots)
                if (rng.Next(2) == 0)
                    Array.Copy(second.Seed.Factors, t * Width, trial, t * Width, Width);
            h.LocalCrosses++;
        }
        else
            second = null;
        int rank = trial.Length / Width;
        // Freeze low projected gradients again before re-expanding.
        int[] hot = ReleaseByGradient(trial, [], Math.Min(rank - 1, Math.Max(12, first.Slots.Length)));
        h.Refrozen += rank - hot.Length;
        h.LocalContinued++;
        var next = LocalNewton(trial, hot, h, ref ms, true);
        if (Loss(next) < first.Seed.Loss * .999)
            next = ImproveLocal(next, hot, h, ref ms);
        double loss = Loss(next);
        return loss < first.Seed.Loss && FitsScale(next)
            ? Link(first.Seed with { Round = round, Factors = next, Loss = loss }, first.Seed, "local-continue", donor: second?.Seed)
            : null;
    }
}
