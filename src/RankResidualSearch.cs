internal static partial class RankGpu
{
    // Fit only the missing products and any explicitly released originals.
    // Neither ALS nor the Jacobian nor integer polishing may move the complement.
    private static LocalFit FitFrozen(RepairPoint point, int[] released, int extra, Random rng, int starts)
    {
        int rank = point.Values.Length / Width;
        var f = new int[(rank + extra) * Width];
        point.Values.CopyTo(f, 0);
        var residual = GridResidual(point.Values, point.D);
        int[] target = LocalTensor(point.Values, residual, released);
        int[] slots = [.. released, .. Enumerable.Range(rank, extra)];
        // The appended factors begin at zero. Seed the first lane with a
        // residual decomposition whenever it has enough nonzero terms.
        if (extra > 0)
        {
            double scale = Math.Pow(point.D, 3);
            var r = Array.ConvertAll(residual, x => x / scale);
            var shape = FitResidual(r, Inner(r, r), extra);
            if (shape.Products.Length == extra * Width && CanonicalGridInput(shape.Products) is { } normalized)
                RoundGrid(normalized, point.D).CopyTo(f, rank * Width);
        }
        return FitLocal(f, point.D, slots, target, rng, starts, 48, frozen: true);
    }

    private static int[]? SearchResidual(Progress h, int rank, int round, Random rng, int ceiling,
        int[] ranks, Progress[] history, ref double ms, bool preferDirect)
    {
        // A busy high rank can lend its slot to another rank's residual.
        // Balance direct trials across eligible sources, independent of the
        // ordinary numerical scheduler's preference for the highest ranks.
        RepairPoint? direct = null;
        int cycle = 1;
        int[]? audited = null;
        if (ceiling == 48 && ranks.Contains(47))
        {
            foreach (int i in Enumerable.Range(0, ranks.Length).Where(i => ranks[i] < 48))
            {
                var source = history[i];
                while (source.ReadyAudits.Length > 0)
                {
                    string id = source.ReadyAudits[0];
                    source.ReadyAudits = source.ReadyAudits[1..];
                    var entry = source.Audits.FirstOrDefault(a => a.Id == id);
                    if (entry?.Supports is not { Length: > 0 })
                        continue;
                    direct = source.Representatives.Concat(source.Frontier).Concat(source.Bases.Select(x => x.Point)).Concat(source.Fewest)
                        .FirstOrDefault(x => AuditId(x) == id);
                    if (direct == null)
                        continue;
                    rank = ranks[i];
                    h = source;
                    audited = Enumerable.Range(0, rank).Where(x => (entry.Supports[^1] & (1UL << x)) != 0).ToArray();
                    h.AuditTrials++;
                    if (rank == 47 && audited.Length == 10)
                        h.TenFits++;
                    if (rank == 47 && audited.Length == 11)
                        h.ElevenFits++;
                    if (rank == 47 && audited.Length == 12)
                        h.TwelveFits++;
                    break;
                }
                if (direct != null)
                    break;
            }
        }
        if (preferDirect && direct == null)
        {
            int target = ranks.Where(n => n < ceiling).DefaultIfEmpty(rank).Max();
            foreach (int i in Enumerable.Range(0, ranks.Length).Where(i => ranks[i] < target)
                         .OrderBy(i => history[i].ResidualFits))
            {
                var source = history[i];
                var eligible = source.Frontier.Where(x => Profile(x, true).Bound <= target - ranks[i]).ToArray();
                if (eligible.Length == 0)
                    continue;
                direct = DiverseParent(source, eligible);
                cycle = eligible.Length;
                h = source;
                rank = ranks[i];
                break;
            }
        }
        long visit = h.ResidualVisits++;
        int goal = Math.Min(47, ceiling - 1);
        while (goal > rank && !ranks.Contains(goal))
            goal--;
        var pool = h.Frontier.Concat(h.Bases.Select(b => b.Point)).DistinctBy(CoordinateId).ToArray();
        if (pool.Length == 0 && direct == null)
            return null;
        var p = direct ?? (visit % 4 == 3 ? pool[(int)(visit / 4 % pool.Length)] : DiverseParent(h, pool));
        var q = Profile(p, true);
        int[] residual = GridResidual(p.Values, p.D);
        ApplyAudit(h, p);
        if (audited == null && goal > rank && q.Bound <= goal - rank)
        {
            // Rotate through budgets that have survived the necessary tests.
            var targets = ranks.Where(n => n > rank && n <= goal && n >= rank + q.Bound).OrderDescending().ToArray();
            goal = targets[(int)(h.ResidualFits / cycle % targets.Length)];
        }
        int extra = goal - rank;
        int[]? release = audited ?? (extra > 0 && q.Bound <= extra ? [] : ExpandWitness(h, p, residual, extra, rng));
        if (release == null || release.Length + extra == 0)
            return null;
        ulong key = MixGroup(CoordinateId(p) ^ MixGroup(ReleasedMask(release)) ^ (ulong)goal);
        bool repeated = h.RecentTargets.Contains(key);
        if (repeated && release.Length == 0 && h.ResidualPromising == 0 && visit % 8 != 0)
        {
            // Releasing a different subset can change a stalled direct target.
            h.RepeatFitsSkipped++;
            release = ExpandWitness(h, p, residual, extra, rng);
            if (release == null)
                return null;
            key = MixGroup(CoordinateId(p) ^ MixGroup(ReleasedMask(release)) ^ (ulong)goal);
            repeated = h.RecentTargets.Contains(key);
        }
        h.RecentTargets = [.. h.RecentTargets.TakeLast(255), key];
        int count = repeated ? 128 : release.Length == 0 ? 1024 : release.Length + extra > 20 ? 256 : 512;
        LocalFit fit = FitFrozen(p, release, extra, rng, count);
        ms += fit.Milliseconds;
        if (fit.Volume != 0)
        {
            h.ResidualStarts += count;
            if (release.Length == 0)
                h.ResidualFits++;
            else
                h.ReplacementFits++;
        }
        if (fit.Loss < .01)
            h.ResidualPromising++;
        if (fit.Exact != null)
            return fit.Exact;
        var destination = history[Array.IndexOf(ranks, goal)];
        if (fit.Seed != null && double.IsFinite(fit.Loss) && FitsScale(fit.Seed))
        {
            if (fit.Loss < (h.BestResidualLoss ?? double.MaxValue))
            {
                h.BestResidualLoss = fit.Loss;
                h.ResidualTarget = goal;
            }
            // A separate main-search lane may release the fixed complement.
            if (destination.PendingLocal == null || fit.Loss < destination.PendingLocal.Loss)
            {
                destination.PendingLocal = Link(new(goal, round, -1, 0, 48, "rebuild", fit.Loss, fit.Seed),
                    null, "residual-" + rank);
                h.ResidualRefits++;
            }
        }
        if (fit.Grid is { } grid && HasProducts(grid))
        {
            int[] r = GridResidual(grid, p.D);
            if (!r.AsSpan().ContainsAnyExcept(0))
                return VerifiedGrid(grid, p.D);
            RememberRepair(destination, grid, p.D, r, round);
        }
        return null;
    }
}
