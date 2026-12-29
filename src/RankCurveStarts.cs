internal static partial class RankGpu
{
    internal sealed record SeedRoute(string Name, long Starts = 0, long Promising = 0, double? Best = null,
        double? BestBounded = null, long Overtakes = 0, Candidate? Leader = null, double EstimatedMs = 0,
        long Measured = 0, long Traps = 0, long Escapes = 0, long EscapeWins = 0, Candidate? Dispersed = null,
        long MeasuredOvertakes = 0, long LastRecord = 0);
    internal sealed partial class Progress
    {
        public SeedRoute[] SeedRoutes { get; set; } = [new("curve-single"),new("curve-pair"),new("curve-triple"),
            new("curve-absorb"),new("release-revisit")];
        public long CurveRetry { get; set; }
        public long CurveFallback { get; set; }
        public long CurveDuplicateSeeds { get; set; }
        public long ReleaseRevisits { get; set; }
        public long CurveProposals { get; set; }
        public long ReleaseSlots { get; set; }
    }

    // Apportion the shared CUDA solve by lane count. Count only downstream
    // records since timing began and reserve control draws even on dry routes.
    private static double RouteRate(SeedRoute r) => 60000 * r.MeasuredOvertakes / Math.Max(.001, r.EstimatedMs);
    private static bool Productive(SeedRoute r) => r.Measured - r.LastRecord < 256 || r.Promising > 0 && r.Measured - r.LastRecord < 512;

    private static int CurveRoute(Progress h)
    {
        long slot = h.CurveSlots++;
        int index = (int)(slot % 4);
        if (h.CurveQueues[index].TryPeek(out _, out var next) && next.Ordinal < 4)
            return index;
        if (slot / 4 % 4 == 0 || Productive(h.SeedRoutes[index]))
            return index;
        int best = Enumerable.Range(0, 4).MaxBy(i => Productive(h.SeedRoutes[i]) ? RouteRate(h.SeedRoutes[i]) : 0);
        if (Productive(h.SeedRoutes[best]) && RouteRate(h.SeedRoutes[best]) > 0)
            return best;
        h.CurveRedirects++;
        return -1;
    }

    private static void PerturbStart(Span<double> f, Random rng, double level)
    {
        double amplitude = level * Math.Sqrt(3 * Inner(f, f) / f.Length);
        for (int i = 0; i < f.Length; i++)
            f[i] += amplitude * (2 * rng.NextDouble() - 1);
    }

    // Replace k exact products by k-1 fitted products before releasing the
    // entire decomposition. Route, seed and subset advance independently.
    private static void SeedCurve(Progress h, Batch batch, int lane, Span<double> values, int round, int selected = -1, bool retry = false)
    {
        long cursor = h.CurveProposals++;
        int route = selected < 0 ? (int)(cursor % 4) : selected;
        var row = h.SeedRoutes[route];
        Random rng = new(unchecked(round * 71287 + lane * 157 + (int)cursor));
        batch.Operations[lane] = row.Name;
        batch.Repeatable[lane] = true;
        batch.Families[lane] = 0;
        batch.Parents[lane] = null;
        // Use a small matched-budget escape lane. A concentrated result
        // must improve on its parent and disperse to count as an escape win.
        if (!retry && row.Measured >= 16 && (cursor / 4) % 5 == 1 && row.Leader is { } leader &&
            leader.Loss > Near && Shape(leader).Share >= .95 && Shape(leader).Products.Length == Width)
        {
            EscapeSeed(leader, values, [rng.Next(47)], rng);
            batch.Parents[lane] = leader;
            return;
        }
        var (seed, ordinal) = DrawCurve(h, route);
        var source = Array.ConvertAll(seed, x => x / (double)Scale);
        int removed = route == 3 ? 1 : route + 1;
        int kept = (48 - removed) * Width;
        bool repeated = DeleteTerms(source, values[..kept], ordinal, route == 3);
        if (removed > 1)
        {
            Span<double> residual = stackalloc double[4096];
            Loss(values[..kept], residual);
            for (int j = kept; j < values.Length; j += Width)
            {
                var term = values.Slice(j, Width);
                if (!FitProduct(residual, term))
                {
                    // Degenerate cell. Preserve the rest of the parent.
                    Rebuild(term, rng, 1);
                    h.CurveFallback++;
                }
                if (j + Width < values.Length)
                    for (int i = 0; i < 4096; i++)
                        residual[i] -= term[i / 256] * term[16 + i / 16 % 16] * term[32 + i % 16];
            }
        }
        if (repeated)
        {
            h.CurveCycles++;
            PerturbStart(values, rng, (ordinal / Choose(48, removed)) % 2 == 0 ? .003 : .03);
        }
    }

    private static bool SeedReleased(Progress h, Batch batch, int lane, Span<double> values, int round)
    {
        var available = h.SymmetricFits.Where(x => x.Followup?.Leader != null).OrderBy(x => x.Plan).ToArray();
        if (available.Length == 0)
            return false;
        if (h.ReleaseSlots++ % 4 != 0 && !Productive(h.SeedRoutes[4]))
            return false;
        long visit = h.ReleaseRevisits++;
        int plan = SelectOrbitPlan(values.Length / Width, visit);
        var fit = available.FirstOrDefault(f => f.Plan == plan)
            ?? available[visit % available.Length];
        int draw = (int)(visit % 6);
        var parent = fit.Plan >= 2 && draw < 4 && fit.Followup!.Immediate is { } immediate ? immediate :
            draw == 5 && h.SeedRoutes[4].Dispersed is { } leader ? leader :
            draw % 2 == 1 && fit.Followup!.Bounded != null ? fit.Followup.Bounded : fit.Followup!.Leader!;
        parent.Factors.CopyTo(values);
        var rng = new Random(unchecked(round * 7963 + lane * 473));
        if (draw >= 4)
            Rebuild(values, rng, rng.Next(2, 5));
        else
            PerturbStart(values, rng, draw < 2 ? .003 : .03);
        batch.Parents[lane] = parent;
        batch.Families[lane] = Modes.Length - 1;
        batch.Operations[lane] = h.SeedRoutes[4].Name;
        batch.Policies[lane] = draw % 2 == 1 ? 16 | BoundaryPolicy : 0;
        return true;
    }

    private static void RecordSeedRoutes(Progress h, Batch batch, int rank, int round, List<Candidate> output)
    {
        if (rank is not (46 or 47))
            return;
        var routes = (SeedRoute[])h.SeedRoutes.Clone();
        for (int k = 0; k < routes.Length; k++)
        {
            var route = routes[k];
            var lanes = Enumerable.Range(0, batch.MainCount).Where(i => batch.Operations[i] == route.Name).ToArray();
            if (lanes.Length == 0)
                continue;
            int lane = lanes.MinBy(i => batch.Losses[i]);
            var c = output.FirstOrDefault(c => c.Lane == lane && c.Sweep == batch.Steps[lane]) ?? Inspect(batch, lane, rank, round);
            if (!output.Contains(c))
                output.Add(c);
            double? bounded = route.BestBounded;
            foreach (int i in lanes)
            {
                if (!FitsScale(batch.Factors.AsSpan(i * rank * Width, rank * Width)))
                    continue;
                double error = Math.Sqrt(batch.Losses[i]) / 8;
                if (bounded != null && error >= bounded)
                    continue;
                bounded = error;
                if (i != lane && !output.Any(x => x.Lane == i && x.Sweep == batch.Steps[i]))
                    output.Add(Inspect(batch, i, rank, round));
            }
            var leader = route.Leader == null || c.Loss < route.Leader.Loss ? c : route.Leader;
            var dispersed = route.Dispersed;
            long traps = 0, escapes = 0, wins = 0;
            foreach (int i in lanes)
            {
                var child = output.FirstOrDefault(x => x.Lane == i && x.Sweep == batch.Steps[i]) ?? Inspect(batch, i, rank, round);
                bool escape = k < 4 && batch.Parents[i] != null;
                if (escape)
                    escapes++;
                if (child.Loss > Near && Shape(child).Share >= .95)
                {
                    traps++;
                    continue;
                }
                if (escape && child.Loss < batch.Parents[i]!.Loss)
                    wins++;
                if (dispersed == null || child.Loss < dispersed.Loss)
                    dispersed = child;
            }
            if (dispersed != null && dispersed != route.Dispersed && !output.Contains(dispersed))
                output.Add(dispersed);
            routes[k] = route with
            {
                Starts = route.Starts + lanes.Length,
                Best = Math.Sqrt(leader.Loss) / 8,
                Leader = leader,
                EstimatedMs = route.EstimatedMs + batch.SolverMs * lanes.Length / batch.Masks.Length,
                Measured = route.Measured + lanes.Length,
                Traps = route.Traps + traps,
                Dispersed = dispersed,
                Escapes = route.Escapes + escapes,
                EscapeWins = route.EscapeWins + wins,
                BestBounded = bounded,
                Promising = route.Promising + lanes.Count(i => batch.Losses[i] < .01)
            };
            if (k < 4)
                h.CurveDeletionStarts += lanes.Length;
        }
        h.SeedRoutes = routes;
    }

    private static object SeedSummary(Progress h) => h.SeedRoutes.Select(x => new
    {
        x.Name,
        x.Starts,
        x.Promising,
        x.Best,
        x.BestBounded,
        x.Overtakes,
        x.Measured,
        x.EstimatedMs,
        x.Traps,
        x.Escapes,
        x.EscapeWins,
        x.MeasuredOvertakes,
        recordsPerEstimatedGpuMinute = RouteRate(x),
        dispersed = x.Dispersed == null ? (double?)null : Math.Sqrt(x.Dispersed.Loss) / 8,
        origin = x.Leader?.Trace?.Root.Operation
    });
}
