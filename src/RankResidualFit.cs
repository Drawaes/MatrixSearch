internal static partial class RankGpu
{
    private sealed record ErrorShape(double[] Direction, double[] Products, double Single, double Share);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Candidate, ErrorShape> Shapes = new();
    private static ErrorShape Shape(Candidate seed) => Shapes.GetValue(seed, static c =>
    {
        double[] r = new double[4096];
        double loss = Loss(c.Factors, r);
        return FitResidual(r, loss, Math.Clamp(48 - c.Rank, 1, 14));
    });

    private static void AccumulateTerm(Span<double> r, ReadOnlySpan<double> term, int sign)
    {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                double w = sign * term[i] * term[16 + j];
                if (w == 0)
                    continue;
                int start = 256 * i + 16 * j;
                for (int k = 0; k < 16; k++)
                    r[start + k] += w * term[32 + k];
            }
    }

    // Estimate the fraction of squared error reproducible with at most 48-r
    // products. Refine each product against the residual of all the others.
    private static ErrorShape FitResidual(double[] original, double loss, int limit)
    {
        if (loss < 1e-16)
            return new(original, [], 0, 0);
        double[] r = (double[])original.Clone();
        double norm = Math.Sqrt(loss);
        for (int i = 0; i < original.Length; i++)
            original[i] /= norm;
        double[] terms = new double[limit * Width];
        double remaining = loss, single = 0;
        int n = 0;
        while (n < terms.Length && remaining > loss * 1e-12)
        {
            var t = terms.AsSpan(n, Width);
            if (!FitProduct(r, t))
                break;
            AccumulateTerm(r, t, -1);
            double next = Inner(r, r);
            if (!(next < remaining))
            {
                AccumulateTerm(r, t, 1);
                break;
            }
            n += Width;
            remaining = next;
            if (n == Width)
                single = Math.Clamp(1 - remaining / loss, 0, 1);
        }
        Span<double> update = stackalloc double[Width];
        for (int sweep = 0; n > Width && remaining <= .25 * loss && remaining > 1e-12 * loss && sweep < 6; sweep++)
        {
            double before = remaining;
            for (int t = 0; t < n; t += Width)
            {
                var prior = terms.AsSpan(t, Width);
                AccumulateTerm(r, prior, 1);
                if (FitProduct(r, update))
                {
                    AccumulateTerm(r, update, -1);
                    double next = Inner(r, r);
                    if (next < remaining)
                    {
                        update.CopyTo(prior);
                        remaining = next;
                        continue;
                    }
                    AccumulateTerm(r, update, 1);
                }
                AccumulateTerm(r, prior, -1);
            }
            if (before - remaining < loss * 1e-6)
                break;
        }
        var shape = new ErrorShape(original, terms[..n], single, Math.Clamp(1 - remaining / loss, 0, 1));
        return limit >= 2 && shape.Share < .999999 ? JointPair(shape, norm) : shape;
    }

    internal sealed record ProtectedFit(LocalMember Member, int Remaining, int QualitySteps = 0);
    private sealed record Quality(int Bound, double Share, double Complexity, double Loss);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Candidate, Quality> Qualities = new();
    private static Quality ProtectedScore(Candidate c) => Qualities.GetValue(c, static seed =>
    {
        // Bounds apply to the rounded grid point only. Floating-point seeds
        // are never rejected by a certificate for their rounded coefficients.
        var x = CanonicalGridInput(seed.Factors);
        if (x == null)
            return new(64, 1, double.MaxValue, seed.Loss);
        int[] f = RoundGrid(x, 4);
        int bound = CompletionBound(GridResidual(f, 4), 47 - seed.Rank, 5);
        double complexity = f.Count(v => v != 0) + f.Sum(v => Math.Abs((double)v)) / (64 * 4);
        return new(bound, Shape(seed).Share, complexity, seed.Loss);
    });

    private static double QualityCost(Quality q) =>
        .1 * q.Bound + 2 * q.Share + .0005 * q.Complexity + Math.Log(1 + q.Loss);
    internal sealed partial class Progress
    {
        public ProtectedFit[] Protected { get; set; } = [];
        public long ProtectedVisits { get; set; }
        public long ProtectedGains { get; set; }
        public long EscapeScored { get; set; }
        public long MultiEscapes { get; set; }
        public long EscapeRecords { get; set; }
        public long EscapeDistinct { get; set; }
        public long EscapeOutsideTopEight { get; set; }
        public long AlternateScored { get; set; }
        public long AlternateDispersed { get; set; }
        public long MatchedEscapes { get; set; }
        public long MatchedEscapeWins { get; set; }
        public long MatchedControlWins { get; set; }
    }

    private static void ProtectFit(Progress h, LocalMember entry)
    {
        if (h.Protected.Length >= 4 || h.Protected.Any(p => SameError(p.Member.Seed, entry.Seed)))
            return;
        h.Protected = h.Protected.Append(new(entry, 3))
            .OrderBy(x => x.Remaining).ThenBy(x => QualityCost(ProtectedScore(x.Member.Seed))).ToArray();
    }

    private static int[]? GrowProtected(Progress h, Random rng, int round, ref double ms)
    {
        var p = h.Protected[0];
        h.Protected = h.Protected[1..];
        h.ProtectedVisits++;
        var parent = p.Member;
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        var child = ContinueMember(h, parent, round, rng, ref ms, true);
        ChargeFollowup(h, parent.Route, start, false);
        if (child != null)
        {
            h.ProtectedGains++;
            var previous = ProtectedScore(parent.Seed);
            var current = ProtectedScore(child);
            bool better = current.Bound < previous.Bound || current.Share < previous.Share - .001 ||
                current.Complexity < previous.Complexity * .995;
            if (better && QualityCost(current) < QualityCost(previous))
            {
                h.ProtectedQuality++;
                p = p with { QualitySteps = p.QualitySteps + 1 };
            }
            CreditLocal(h, parent, child, false, false);
            parent = parent with { Seed = child, Age = 0 };
            if (child.Loss < Near && (Reconstruct(child.Factors) ?? Complete(child.Factors)) is { } exact)
                return exact;
        }
        if (p.Remaining > 1)
            h.Protected = [.. h.Protected, new(parent, p.Remaining - 1, p.QualitySteps)];
        else if (p.QualitySteps >= 2 && Shape(parent.Seed).Share < .95)
        {
            h.ProtectedSurvived++;
            var routes = (Route[])h.Routes.Clone();
            var r = routes[parent.Route];
            routes[parent.Route] = r with { Reward = r.Reward + .25 };
            h.Routes = routes;
            if (h.PendingLocal == null || Shape(h.PendingLocal).Share >= .95)
                h.PendingLocal = parent.Seed;
        }
        return null;
    }
}
