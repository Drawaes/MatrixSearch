internal static partial class RankGpu
{
    internal sealed record GroupLane(int Size, long Cursor = 0, long Screened = 0, long Rejected = 0,
        long SliceRejected = 0, long Fitted = 0, long Wins = 0, long Visits = 0, int Dry = 0,
        double Yield = 0, long Repeats = 0, long Singular = 0, long Exterior = 0, long Guided = 0,
        long StructuralWins = 0, long Promising = 0, long BoundPruned = 0);

    internal sealed record WindowStats(int Size, long Visits = 0, long Screened = 0, long Passed = 0, long Fits = 0,
        long Promising = 0, long Structural = 0, double Ms = 0, long Dry = 0,
        double? BestLoss = null, long Records = 0, long Pursuit = 0);
    private static int ChooseWindow(Progress h, int low)
    {
        var open = h.Windows.Where(w => w.Size >= low).ToArray();
        if (open.FirstOrDefault(w => w.Visits == 0) is { } fresh)
            return fresh.Size;
        if (h.WindowVisits % 3 == 0)
            return open[(h.WindowVisits / 3) % open.Length].Size;
        // A size that merely passes the screen gets diminishing credit.
        // Time-normalised structural and promising results dominate the score.
        return open.MaxBy(w =>
        {
            double dry = w.Promising + w.Structural == 0 ? w.Visits : w.Dry;
            double evidence = (32 * w.Structural + 4 * w.Promising + .1 * w.Records) / (1 + w.Ms / 100);
            double viability = Math.Min(1, (w.Fits + .05 * w.Passed) / Math.Max(1.0, w.Visits));
            return (evidence + .03 * viability) / (1 + dry / 6) + .04 / Math.Sqrt(1 + w.Visits);
        })!.Size;
    }
    internal sealed partial class Progress
    {
        public long AuditedWindowSkips { get; set; }
        public long SurvivorProposals { get; set; }
        public WindowStats[] Windows { get; set; } = Enumerable.Range(11, 12).Select(k => new WindowStats(k)).ToArray();
        public GroupLane[] GroupLanes { get; set; } = Enumerable.Range(7, 26).Select(k => new GroupLane(k)).ToArray();
        public long GroupVisits { get; set; }
        public int GroupBaseRound { get; set; } = -1;
        public ulong GroupBaseKey { get; set; }
        public long GroupStarts { get; set; }
        public double GroupMs { get; set; }
        public int LocalVolume { get; set; }
        public long StructureRepeats { get; set; }
        public long UniqueStructures { get; set; }
        public long CompoundSeeds { get; set; }
        public int DryRepairs { get; set; }
        public long DivertedRepairs { get; set; }
        public Candidate? PendingLocal { get; set; }
        public long GroupRefits { get; set; }
    }

    private static object GroupSummary(Progress h) => new
    {
        h.GroupVisits,
        h.WideBlocks,
        h.TensorDeletions,
        h.DenominatorStats,
        h.SkippedLinear,
        h.TieUpgrades,
        h.PriorityVisits,
        h.CursorRestores,
        h.FullFits,
        h.Refrozen,
        h.BranchesTried,
        h.LocalCrosses,
        h.LocalContinued,
        h.LocalReduction,
        h.ReleaseReduction,
        h.DescendantGains,
        h.StepAttempts,
        h.StepReduction,
        h.MaxActive,
        h.ResidualMerges,
        h.TrapFlags,
        h.TrapControls,
        h.TrapControlGains,
        h.EscapeDeferred,
        h.WindowVisits,
        h.WindowFits,
        h.Windows,
        h.AuditedWindowSkips,
        h.SurvivorProposals,
        h.CoordinatedTrials,
        h.CoordinatedWins,
        h.CoordinatedStructural,
        h.LiftVisits,
        h.LiftRecords,
        h.LiftStructural,
        h.EscapeAttempts,
        h.EscapeStarts,
        h.EscapeReturns,
        h.EscapeNovel,
        h.EscapeDispersed,
        h.EscapeGains,
        h.ContinuedGains,
        h.BestContinuedLoss,
        h.BestEscapeLoss,
        h.ProtectedVisits,
        h.ProtectedGains,
        protectedCount = h.Protected.Length,
        h.DryGroups,
        h.RedirectedGroups,
        h.ObjectiveVisits,
        objectives = ObjectiveSummary(h),
        feasibility = FeasibilitySummary(h),
        h.GuidedReconstructions,
        h.SharedPatterns,
        h.CancellingPatterns,
        h.RepeatedPatterns,
        h.GuidedLegChecks,
        h.GuidedRecords,
        h.GuidedStructural,
        h.EscapeScored,
        h.MultiEscapes,
        h.EscapeRecords,
        h.EscapeDistinct,
        h.EscapeOutsideTopEight,
        h.AlternateScored,
        h.AlternateDispersed,
        h.MatchedEscapes,
        h.MatchedEscapeWins,
        h.MatchedControlWins,
        localPool = h.LocalPool.Select(x => new
        {
            x.Seed.Round,
            x.Seed.Loss,
            x.Route,
            x.Key,
            x.Age,
            productShare = Shape(x.Seed).Single,
            jointShare = Shape(x.Seed).Share,
            products = Shape(x.Seed).Products.Length / Width
        }),
        coordinates = h.Coordinates.Select(x => new
        {
            x.Point.Round,
            x.Score,
            x.Key,
            errors = Wrong(x.Point),
            loss = SquaredLoss(x.Point),
            nnz = Sparsity(x.Point),
            complexity = Simplicity(x.Point)
        }),
        h.Routes,
        h.CompatibilityWins,
        h.ContinuationTrials,
        h.ContinuationWins,
        h.ContinuationMs,
        h.LocalSteps,
        h.LocalGains,
        h.StepMs,
        h.Releases,
        h.ReleaseGains,
        h.ReleaseMs,
        h.TighteningTrials,
        h.TighteningGains,
        h.ModularBlocks,
        h.ModularMatches,
        h.ModularLifts,
        h.ModularImprovements,
        repairInvariantWins = h.InvariantWins - h.GroupLanes.Sum(l => l.StructuralWins),
        h.MatchedDirectWins,
        h.MatchedTrials,
        h.MatchedDirectMs,
        h.GroupBaseRound,
        h.GroupStarts,
        h.GroupMs,
        h.LocalVolume,
        h.StructureRepeats,
        h.UniqueStructures,
        h.CompoundSeeds,
        h.DryRepairs,
        h.DivertedRepairs,
        h.GroupRefits,
        h.GuidedGroups,
        h.GuidedVisits,
        h.AlternateVisits,
        h.InvariantWins,
        h.BaseChanges,
        h.AuditedSkips,
        bases = h.Bases.Select(b => new { b.Point.Round, b.Score, b.Key, errors = Wrong(b.Point), loss = SquaredLoss(b.Point), cover = PoolFor(b.Point).Cover }),
        h.DeepFits,
        h.ExtraSweeps,
        h.SubspaceFits,
        h.BestGroupLoss,
        lanes = h.GroupLanes
    };

    private static void ValidateGroups(Progress h, int rank)
    {
        ValidateBases(h, rank);
        if (h.GroupLanes.Length is 6 or 14)
            h.GroupLanes = [.. h.GroupLanes, .. Enumerable.Range(7 + h.GroupLanes.Length, 26 - h.GroupLanes.Length).Select(k => new GroupLane(k))];
        ValidateExpansion(h, rank);
        if (!h.Windows.Select(w => w.Size).SequenceEqual(Enumerable.Range(11, 12)) ||
            h.Windows.Any(w => w.Passed > w.Screened || w.Fits > w.Visits || w.Fits > w.Passed || w.Ms < 0 || w.Dry < 0 || w.Pursuit > w.Visits || w.Records > w.Fits || w.BestLoss < 0))
            throw new InvalidDataException("Invalid coordinated window");
        if (h.GroupRefits < 0 || h.PendingLocal != null && !ValidCandidate(h.PendingLocal, rank) ||
            h.GroupLanes.Length != 26 || h.GroupVisits < 0 || h.GroupBaseRound < -1 || h.GroupStarts < 0 ||
            h.DeepFits < 0 || h.ExtraSweeps < 0 || h.SubspaceFits < 0 || h.BestGroupLoss is < 0 ||
            !double.IsFinite(h.GroupMs) || h.GroupMs < 0 || h.LocalVolume is < 0 or > 4096 ||
            h.StructureRepeats < 0 || h.UniqueStructures < 0 || h.CompoundSeeds < 0 || h.DryRepairs < 0 || h.DivertedRepairs < 0)
            throw new InvalidDataException("Invalid group counters");
        for (int i = 0; i < h.GroupLanes.Length; i++)
        {
            GroupLane a = h.GroupLanes[i];
            if (a.Size != 7 + i || a.Cursor < 0 || a.Cursor > ChooseCount(rank, a.Size) || a.Screened < a.Cursor ||
                a.Visits < 0 || a.Dry < 0 || a.Wins < 0 || a.Wins > a.Fitted || a.Rejected < 0 || a.SliceRejected < 0 ||
                a.Fitted < 0 || a.Repeats < 0 || !double.IsFinite(a.Yield) || a.Yield < 0 ||
                a.Guided < 0 || a.Guided > a.Screened || a.Exterior < 0 || a.StructuralWins < 0 || a.Promising < 0 ||
                a.Singular < 0 || a.BoundPruned < 0 || a.Screened != a.Rejected + a.SliceRejected + a.Fitted + a.Repeats + a.Singular + a.Exterior + a.BoundPruned)
                throw new InvalidDataException("Invalid group lane");
        }
    }

    private static int ChooseGroup(Progress h, int rank, RepairPoint p)
    {
        ApplyAudit(h, p);
        int minimum = Profile(p).Minimum;
        if (minimum > 7)
            h.AuditedSkips++;
        var open = h.GroupLanes.Where(a => a.Size <= (rank <= 41 ? 32 : rank <= 44 ? 26 : 22) &&
            a.Size >= minimum && a.Cursor < ChooseCount(rank, a.Size)).ToArray();
        if (open.Length == 0)
            return -1;
        // Reserve systematic coverage, then favor new viable structures per GPU millisecond.
        if (open.FirstOrDefault(a => a.Visits == 0) is { } fresh)
            return fresh.Size - 7;
        if (h.GroupVisits % 4 == 0)
            return open[(int)(h.GroupVisits / 4 % open.Length)].Size - 7;
        if (h.GroupVisits % 4 == 1)
            return open.MinBy(a => a.Visits)!.Size - 7;
        return open.MaxBy(a => a.Yield / (1 + a.Dry / 8.0) + .002 / Math.Sqrt(1 + a.Visits))!.Size - 7;
    }

    private static int[]? SearchGroups(Progress h, int rank, int round, Random rng, ref double ms, RepairPoint? window = null)
    {
        ImportAnchors(h);
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        int route = window == null ? PickRoute(h) : 2;
        bool guided = route != 0;
        RepairPoint p = window ?? SelectAnchor(h, route, rng);
        if (!guided)
        {
            if (rank == 47)
                p = Representative(h, p);
            SwitchCursor(h, p);
        }
        int index = ChooseGroup(h, rank, p);
        var audit = window == null ? null : ApplyAudit(h, p);
        // A stopped scan retains the surviving subset last. Keep its term
        // ordering tied to the audited representative, including after resume.
        ulong survivor = audit is { Stopped: true, Supports.Length: > 0 } &&
            System.Numerics.BitOperations.PopCount(audit.Supports[^1]) == audit.Size ? audit.Supports[^1] : 0;
        if (window != null)
        {
            int low = Math.Max(11, Profile(p).Minimum);
            if (low > 22)
                return null;
            index = (survivor != 0 && audit!.Size >= low && audit.Size <= 22 && h.WindowVisits % 3 == 0
                ? audit.Size : ChooseWindow(h, low)) - 7;
            // Alternate proposal generators independently within each size.
            route = h.Windows[index - 4].Visits % 2 == 0 ? 2 : 3;
            h.WindowVisits++;
        }
        else if (route >= 2)
        {
            int low = Math.Max(Profile(p).Minimum, rank <= 41 ? 22 : rank <= 44 ? 18 : 16);
            int high = rank <= 41 ? 32 : rank <= 44 ? 26 : 22;
            if (low > high)
                return null;
            index = low - 7 + (int)(h.Routes[route].Visits % (high - low + 1));
        }
        if (index < 0)
            return null;
        GroupLane lane = h.GroupLanes[index];
        int k = lane.Size;
        var (offset, chunk) = GroupChunk(rank, k, guided ? 0 : lane.Cursor);
        int[] residual = GridResidual(p.Values, p.D);
        if (guided)
        {
            h.GuidedVisits++;
            if (CoordinateId(p) != CoordinateId(h.Bases[0].Point))
                h.AlternateVisits++;
            chunk = Math.Min(chunk, 1024);
        }
        int[] groups = route == 3 ? PursuitGroups(p, k, chunk, rng) : route == 2 ? ThreeWay(p, k, chunk, rng) : guided ? GuidedRange(p.Values, residual, k, chunk, rng) : GroupRange(rank, k, offset, chunk);
        if ((route == 2 || window != null) && ApplyAudit(h, p)?.Supports is { Length: > 0 } supports)
        {
            int[] seeded = GrowSupports(supports, rank, k, chunk / (route == 2 ? 2 : 4), rng);
            h.SupportSeeds += seeded.Length / k;
            groups = [.. seeded, .. groups.Take(Math.Max(0, chunk * k - seeded.Length))];
        }
        if (route == 2 && groups.Length == 0)
        {
            CountRoute(h, route, 0, 0, 0, 0, null, 0, start);
            route = 1;
            groups = GuidedRange(p.Values, residual, k, chunk, rng);
        }
        if (audit != null && audit.Id == AuditId(p) && k == audit.Size && audit.Offset > 0)
        {
            ulong boundary = ReleasedMask(GroupRange(rank, k, audit.Offset, 1));
            int before = groups.Length;
            groups = groups.Chunk(k).Where(g => !Earlier(ReleasedMask(g), boundary)).SelectMany(g => g).ToArray();
            h.AuditedWindowSkips += (before - groups.Length) / k;
        }
        if (survivor != 0 && k >= audit!.Size)
        {
            int[] priority = GrowSupports([survivor], rank, k, k == audit.Size ? 1 : 32, rng);
            h.SurvivorProposals += priority.Length / k;
            groups = [.. priority, .. groups.Take(Math.Max(0, chunk * k - priority.Length))];
        }
        if (groups.Length == 0)
        {
            CountRoute(h, route, 0, 0, 0, 0, null, 0, start);
            return null;
        }
        chunk = groups.Length / k;
        double? evaluated = null;
        double baseline = GridScore(residual).Squared / Math.Pow(p.D, 6);
        int[]? missing = MissingDirections(residual);
        float filterMs = 0;
        int[] rejected = k < 16 ? ScreenGroups(ProjectGroups(p.Values, residual), groups, rank, k, out filterMs) : new int[chunk];
        double cost = filterMs + (k < 24 ? ScreenExterior(p.Values, residual, groups, k, rejected) : 0);
        int exterior = 0, structural = 0, promising = 0, bounded = 0;
        int processed = 0, pruned = 0, slice = 0, repeats = 0, fitted = 0, wins = 0, singular = 0;
        int[]? exact = null;
        double merit = 0;
        RepairPoint incumbent = h.RepairPool[0];
        ulong coordinateKey = 0;
        if (h.SpecificIds.Length != 0)
        {
            ulong id = CoordinateId(p);
            if (h.SpecificIds.Contains(id))
                coordinateKey = id;
        }
        for (int i = 0; i < chunk; i++)
        {
            processed++;
            if (rejected[i] != 0)
            {
                if (rejected[i] > 3)
                    exterior++;
                else
                    pruned++;
                continue;
            }
            int[] group = groups.AsSpan(i * k, k).ToArray();
            int[] local = LocalTensor(p.Values, residual, group);
            if (k <= 20 && ExcludeFrozen(h, p, local, group, 0, 5))
                bounded++;
            else if (k <= 16 && ViolatesSlices(local, k))
                slice++;
            else if (k <= 16 && missing != null && SingularGroup(p.Values, missing, group, local))
                singular++;
            else if (!NewStructure(h, p.Values, p.D, group, coordinateKey))
                repeats++;
            else
            {
                int starts = k <= 20 ? 2048 : k <= 23 ? 768 : 256;
                double? previousBest = h.BestGroupLoss;
                h.ActiveRoute = route;
                LocalFit fit = FitLocal(p.Values, p.D, group, local, rng, starts, 24, h);
                if (fit.Loss < .01)
                    promising++;
                if (double.IsFinite(fit.Loss) && fit.Loss < double.MaxValue)
                    evaluated = fit.Loss;
                cost += fit.Milliseconds;
                h.LocalVolume = fit.Volume;
                if (fit.Volume != 0)
                    h.GroupStarts += starts;
                if (fit.Seed != null)
                {
                    var c = Link(new(rank, round, -1, 0, 24, "rebuild", fit.Loss, fit.Seed), null, "local-" + route);
                    SaveLocal(h, c, p, route, group);
                    if ((h.PendingLocal == null || c.Loss < h.PendingLocal.Loss) &&
                        (c.Loss < Near || Shape(c).Share < .99 || rng.Next(10) == 0))
                        h.PendingLocal = c;
                }
                fitted++;
                if (window != null)
                    h.WindowFits++;
                exact = fit.Exact;
                if (fit.Grid is { } f && HasProducts(f))
                {
                    double prior = h.RepairPool[0].Energy;
                    long record = h.InvariantWins;
                    var updated = RememberRepair(h, f, p.D, GridResidual(f, p.D), round);
                    if (h.InvariantWins > record)
                        structural++;
                    if (updated.Energy < prior)
                        wins++;
                    if (updated.Energy < prior || rng.Next(4) == 0)
                        h.Walker = updated;
                }
                merit = FitReward(fit, p, previousBest, incumbent, structural, wins);
                break;
            }
            // Continue from the first unprocessed subset on the next visit.
            if (slice + repeats + singular >= 48 || bounded >= 8)
                break;
        }
        CountRoute(h, route, chunk, processed, fitted, structural, evaluated, baseline, start, merit);
        if (fitted > 0 && exact == null && h.GroupVisits % 3 != 0 && h.LocalPool.Length > 0)
            exact = h.Protected.Length > 0 && h.GroupVisits % 3 == 1
                ? GrowProtected(h, rng, round, ref cost) : RevisitLocal(h, round, rng, ref cost);
        if (structural + promising + wins > 0 || exact != null)
            h.DryGroups = 0;
        else if (fitted > 0)
            h.DryGroups++;
        ms += cost;
        h.GroupMs += cost;
        h.GroupVisits++;
        if (guided)
            h.GuidedGroups += processed;
        var lanes = (GroupLane[])h.GroupLanes.Clone();
        lanes[index] = lane with
        {
            Cursor = lane.Cursor + (guided ? 0 : processed),
            Exterior = lane.Exterior + exterior,
            BoundPruned = lane.BoundPruned + bounded,
            Guided = lane.Guided + (guided ? processed : 0),
            StructuralWins = lane.StructuralWins + structural,
            Promising = lane.Promising + promising,
            Visits = lane.Visits + 1,
            Screened = lane.Screened + processed,
            Rejected = lane.Rejected + pruned,
            SliceRejected = lane.SliceRejected + slice,
            Repeats = lane.Repeats + repeats,
            Singular = lane.Singular + singular,
            Fitted = lane.Fitted + fitted,
            Wins = lane.Wins + wins,
            Dry = structural + promising > 0 ? 0 : lane.Dry + 1,
            Yield = .9 * lane.Yield + .1 * merit / Math.Max(1, cost)
        };
        if (window != null)
        {
            var w = h.Windows[k - 11];
            h.Windows = (WindowStats[])h.Windows.Clone();
            bool improved = evaluated.HasValue && (w.BestLoss == null || evaluated.Value < w.BestLoss * .99);
            h.Windows[k - 11] = w with
            {
                BestLoss = evaluated.HasValue ? Math.Min(w.BestLoss ?? double.MaxValue, evaluated.Value) : w.BestLoss,
                Records = w.Records + (improved && w.BestLoss != null ? 1 : 0),
                Pursuit = w.Pursuit + (route == 3 ? 1 : 0),
                Dry = structural + promising > 0 ? 0 : w.Dry + 1,
                Visits = w.Visits + 1,
                Screened = w.Screened + chunk,
                Passed = w.Passed + rejected.Count(v => v == 0),
                Fits = w.Fits + fitted,
                Promising = w.Promising + promising,
                Structural = w.Structural + structural,
                Ms = w.Ms + Math.Max(.01, System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds)
            };
        }
        h.GroupLanes = lanes;
        return exact;
    }

    // Walk the complete chunks using a coprime stride to vary the leading
    // indices. Finish any partial final chunk after the complete permutation.
    private static (long Offset, int Count) GroupChunk(int rank, int k, long cursor)
    {
        int size = k >= 16 ? 128 : k >= 13 ? 1024 : rank >= 45 ? 32768 : 8192;
        long total = ChooseCount(rank, k), blocks = total / size;
        long which = cursor / size;
        if (which == blocks)
            return (cursor, (int)(total - cursor));
        long stride = Math.Max(1, blocks * 618 / 1000);
        while (System.Numerics.BigInteger.GreatestCommonDivisor(stride, blocks) != 1)
            stride++;
        int partial = (int)(cursor % size);
        return ((long)((Int128)which * stride % blocks) * size + partial, size - partial);
    }
}
