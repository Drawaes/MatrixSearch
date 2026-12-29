using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public RepairPoint[] Frontier { get; set; } = [];
        public long BoundChecks { get; set; }
        public long BoundRejected { get; set; }
        public long SubsetHits { get; set; }
        public long GuidedExpansions { get; set; }
        public long ResidualVisits { get; set; }
        public long ResidualFits { get; set; }
        public long ResidualStarts { get; set; }
        public long ReplacementFits { get; set; }
        public long ResidualPromising { get; set; }
        public double? BestResidualLoss { get; set; }
        public int ResidualTarget { get; set; }
        public long ResidualRefits { get; set; }
        public long GuidedSkipped { get; set; }
        public long ProtectedQuality { get; set; }
        public long ProtectedSurvived { get; set; }
        public long IntermediateSaves { get; set; }
        public long DeepOrders { get; set; }
    }

    // A certificate applies to the exact ordered coefficients, never just a
    // structure hash. Rebuild these in-memory witnesses after a restart.
    private sealed class Certificate
    {
        internal int Bound;
        internal bool Strong;
        internal int Minimum;
        internal string? Id;
        internal readonly List<(ulong Mask, int Extra)> Excluded = [];
    }
    private static readonly ConditionalWeakTable<RepairPoint, Certificate> Certificates = new();
    private static Certificate Profile(RepairPoint p, bool strong = false)
    {
        var q = Certificates.GetValue(p, static x => new Certificate
        {
            Bound = ModeSupports(GridResidual(x.Values, x.D)).Max(s => s.Length)
        });
        if (strong && !q.Strong)
        {
            q.Bound = CompletionBound(GridResidual(p.Values, p.D), 47 - p.Values.Length / Width);
            q.Strong = true;
        }
        // Removing m products lowers any flattening bound by at most m,
        // while the number of available replacements grows by m.
        int excess = q.Bound + p.Values.Length / Width - 47;
        q.Minimum = Math.Max(q.Minimum, (excess + 1) / 2);
        return q;
    }

    private static void OfferFrontier(Progress h, RepairPoint p)
    {
        if (p.Cost.Squared == 0 || h.Frontier.Any(x => x.D == p.D && x.Values.AsSpan().SequenceEqual(p.Values)))
            return;
        var q = Profile(p);
        if (h.Frontier.Length == 6 && q.Bound > Profile(h.Frontier[^1]).Bound)
            return;
        // Spend the larger projections only on contenders that pass the
        // inexpensive unfolding screen. Other entries can still seed releases.
        if (q.Bound <= 47 - p.Values.Length / Width)
            Profile(p, true);
        h.Frontier = h.Frontier.Append(p).OrderBy(x => Profile(x).Bound)
            .ThenBy(x => x.Energy).ThenBy(Simplicity).DistinctBy(x => x.Pattern).Take(6).ToArray();
    }

    private static void RestoreFrontier(Progress h)
    {
        var saved = h.Frontier.Concat(h.Bases.Select(b => b.Point)).Concat(h.Fewest).Concat(h.LeastLoss)
                     .Concat(h.RepairPool).DistinctBy(CoordinateId).ToArray();
        h.Frontier = [];
        foreach (var p in saved)
            OfferFrontier(h, p);
    }

    private static object FeasibilitySummary(Progress h) => new
    {
        h.ExactWalks,
        h.RecursiveWalks,
        h.ExactSplits,
        h.AlignedSplits,
        h.ExactFlips,
        h.ExactMerges,
        h.Returned48,
        h.Distinct48,
        h.AuditTrials,
        h.ImportedSubsets,
        h.WalkScreens,
        h.WalkFits,
        h.WalkStarts,
        h.WalkPromising,
        h.WalkRecovered,
        h.ExactSeeds,
        h.Heights,
        h.StructuralRedirects,
        h.RepeatFitsSkipped,
        h.FamilySelections,
        h.FamilyTies,
        h.ConfirmedMaps,
        h.SharedMaps,
        h.SharedSupports,
        h.SymmetrySkips,
        h.PrefixSkips,
        h.TenChecks,
        h.TenFits,
        h.ImportedTen,
        h.ElevenChecks,
        h.ElevenSymmetry,
        h.ElevenPrefixes,
        h.ElevenFits,
        h.TwelveChecks,
        h.TwelveSymmetry,
        h.TwelvePrefixes,
        h.TwelveFits,
        h.DriftRoutes,
        h.HybridWalks,
        h.LongWalks,
        h.Reversals,
        h.Enqueued,
        h.ResumedBranches,
        queued = h.Unexplored.Length,
        h.TangentRuns,
        h.TangentRank,
        h.GaugeRank,
        h.FreeDirections,
        h.LiftedDirections,
        h.ContinuedDirections,
        h.TangentPoints,
        h.TangentStarts,
        h.NovelCurves,
        h.FitsTo47,
        h.Promising47,
        h.Promising48,
        h.Reconstruction,
        h.CurveDeletionStarts,
        rationalSeeds = h.CurveArchive.Count + h.RationalSeeds.Length,
        h.MergeChecks,
        h.CurveMerges,
        h.CurveCycles,
        h.CurveRedirects,
        h.CurveSlots,
        coverage = h.CurveQueues.Select(q => q.TryPeek(out _, out var p) ? p.Ordinal : 0),
        h.CurveRetry,
        h.CurveProposals,
        h.CurveDuplicateSeeds,
        h.CurveFallback,
        h.ReleaseRevisits,
        seedRoutes = SeedSummary(h),
        h.FamilyRuns,
        h.MixedTrials,
        h.MixedContinued,
        h.MixedPoints,
        representatives = h.Representatives.Length,
        symmetries = h.Symmetries.Count,
        h.Rechecked,
        h.AuditSubsets,
        h.AuditDependent,
        h.AuditLevels,
        h.AuditSurvivors,
        h.SupportSeeds,
        h.AuditRestarts,
        h.BoundChecks,
        h.BoundRejected,
        h.SubsetHits,
        h.GuidedExpansions,
        h.ResidualVisits,
        h.ResidualFits,
        h.ResidualStarts,
        h.ReplacementFits,
        h.ResidualPromising,
        h.BestResidualLoss,
        h.ResidualTarget,
        h.ResidualRefits,
        h.GuidedSkipped,
        h.ProtectedQuality,
        h.ProtectedSurvived,
        h.IntermediateSaves,
        h.DeepOrders,
        frontier = h.Frontier.Select(p =>
        {
            var audit = ApplyAudit(h, p);
            var q = Profile(p);
            int rank = p.Values.Length / Width;
            return new
            {
                p.Round,
                representative = Representative(h, p).Round,
                q.Bound,
                q.Strong,
                q.Minimum,
                audited = audit?.Offset,
                stopped = audit?.Stopped,
                remaining47 = 47 - rank - q.Bound,
                wrong = Wrong(p)
            };
        })
    };

    private static ulong ReleasedMask(ReadOnlySpan<int> slots)
    {
        ulong mask = 0;
        foreach (int slot in slots)
            mask |= 1UL << slot;
        return mask;
    }

    private static bool Excluded(Certificate q, ulong mask, int extra)
    {
        foreach (var prior in q.Excluded)
            if (extra <= prior.Extra && (mask & ~prior.Mask) == 0)
                return true;
        return false;
    }

    private static void RememberExclusion(Certificate q, ulong mask, int extra)
    {
        if (Excluded(q, mask, extra))
            return;
        q.Excluded.RemoveAll(old => old.Extra <= extra && (old.Mask & ~mask) == 0);
        if (q.Excluded.Count >= 256)
            q.Excluded.RemoveAt(0);
        q.Excluded.Add((mask, extra));
    }

    private static bool ExcludeFrozen(Progress h, RepairPoint p, int[] local, int[] slots, int extra, int size)
    {
        var q = Profile(p);
        ulong mask = ReleasedMask(slots);
        h.BoundChecks++;
        if (Excluded(q, mask, extra))
        {
            h.SubsetHits++;
            h.BoundRejected++;
            return true;
        }
        int available = slots.Length + extra;
        if (CompletionBound(local, available, size) <= available)
            return false;
        h.BoundRejected++;
        RememberExclusion(q, mask, extra);
        return true;
    }

    // Grow an excluded subset by trying several terms and minimizing the
    // remaining obstruction across all three mode ranks. Only a certificate
    // for the enlarged subset itself can rule it out.
    private static int[]? ExpandWitness(Progress h, RepairPoint p, int[] residual, int extra, Random rng)
    {
        int rank = p.Values.Length / Width;
        var q = Profile(p, true);
        int[] order = Enumerable.Range(0, rank).ToArray();
        rng.Shuffle(order);
        int n = Math.Clamp(Math.Max(q.Minimum, (q.Bound - extra + 1) / 2), 1, rank);
        var supports = ApplyAudit(h, p)?.Supports;
        n = Math.Max(n, q.Minimum);
        if (supports is { Length: > 0 } && rng.Next(5) != 0)
        {
            ulong support = rng.Next(3) == 0 ? supports[^1] : supports[rng.Next(supports.Length)];
            order = order.OrderBy(i => (support & (1UL << i)) == 0).ToArray();
            n = Math.Max(n, System.Numerics.BitOperations.PopCount(support));
            h.SupportSeeds++;
            if (AuditId(Representative(h, p)) != AuditId(p))
                h.SharedSupports++;
        }
        var slots = order[..n];
        int limit = Math.Min(28 - extra, rank);
        for (; slots.Length <= limit;)
        {
            int[] local = LocalTensor(p.Values, residual, slots);
            if (!ExcludeFrozen(h, p, local, slots, extra, 5))
                return slots;
            if (slots.Length == limit)
                break;
            int best = int.MaxValue, next = -1;
            foreach (int i in order.Except(slots).Take(5))
            {
                int[] add = LocalTensor(p.Values, local, [i]);
                var modes = ModeSupports(add);
                int score = 64 * modes.Max(x => x.Length) + modes.Sum(x => x.Length);
                if (score < best)
                {
                    best = score;
                    next = i;
                }
            }
            if (next < 0)
                break;
            slots = [.. slots, next];
            h.GuidedExpansions++;
        }
        return null;
    }
}
