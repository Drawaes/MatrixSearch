internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public Island Blocks { get; set; } = new();
        public Island Merged { get; set; } = new();
        public int Drift { get; set; }
        public double SampleRatio { get; set; }
        public double SampleLoss { get; set; }
        public string? SampleRoot { get; set; }
        public int Samples { get; set; }
        public bool Throttled => Drift >= 3;
        public long Redirected { get; set; }
        public long QualityWins { get; set; }
        public double StructuralCredit { get; set; }
        public long WindowVisits { get; set; }
        public long WindowFits { get; set; }
        public long EscapeDeferred { get; set; }
        public long DiscreteTrials { get; set; }
        public long DiscreteMatches { get; set; }
        public long BorderTrials { get; set; }
        public long BorderGains { get; set; }
        public BorderFamily? Border { get; set; }
    }

    private static object ResearchSummary(Progress h) => new
    {
        blocks = h.Blocks.Report(),
        merged = h.Merged.Report(),
        h.AlternativeStarts,
        h.EligibleStarts,
        h.AlternativeRefinements,
        h.AlternativeOvertakes,
        h.SuccessfulRoots,
        pools = h.BoundPools.Select(p => new
        {
            limit = NormLimits[p.Tier],
            p.Starts,
            p.Wins,
            p.Refinements,
            p.Returns,
            p.Admissions,
            p.Remaining,
            p.ProtectedRoot,
            roots = p.Members.Length,
            loss = p.Members.FirstOrDefault()?.Loss
        }),
        h.Drift,
        h.SampleRatio,
        h.Throttled,
        h.Redirected,
        h.QualityWins,
        h.StructuralCredit,
        h.DiscreteTrials,
        h.DiscreteMatches,
        h.BorderTrials,
        h.BorderGains,
        grid = GridSummary(h),
        groups = GroupSummary(h),
        limits = new
        {
            h.LimitAttempts,
            h.LimitRejected,
            h.PeakRatio,
            h.SymbolicRefits,
            h.SymbolicWins,
            h.SymbolicEquationWins,
            h.SymbolicSkips,
            rational = h.Symbolic is { } q ? new { q.Round, q.D, q.Cost, zeroConstantResidual = q.Cost.Squared == 0 } : null
        },
        border = h.Border is { } b ? new { b.Round, b.First, b.Second, b.LimitLoss, b.BaseLoss } : null
    };

    private static void ValidateResearch(Progress h, int rank)
    {
        if (h.AlternativeStarts < 0 || h.AlternativeStarts > h.EligibleStarts || h.SuccessfulRoots.Length > 64 ||
            h.BoundPools.Any(p => p.Remaining is < 0 or > 6 || p.Returns > p.Refinements ||
                p.Remaining > 0 && !p.Members.Any(c => RootOf(c) == p.ProtectedRoot)) ||
            !h.BoundPools.Select(p => p.Tier).SequenceEqual(new[] { 2, 5, 8 }) || h.BoundPools.Any(p => p.Members.Length > 4 || p.Members.Any(c => !ValidCandidate(c, rank) || !FitsScale(c.Factors) || NormRatio(c.Factors) > NormLimits[p.Tier])) ||
            h.ModularBlocks < 0 || h.ModularLifts > h.ModularMatches || h.ModularImprovements > h.ModularBlocks ||
            h.ContinuationWins > h.ContinuationTrials || h.LocalGains > h.LocalSteps || h.ReleaseGains > h.Releases ||
            h.TighteningGains > h.TighteningTrials || !double.IsFinite(h.TighteningCredit))
            throw new InvalidDataException("Invalid bounded pool or recovery statistics");
        if (!h.SeedRoutes.Select(x => x.Name).SequenceEqual(new[] { "curve-single", "curve-pair", "curve-triple", "curve-absorb", "release-revisit" }) ||
            h.CurveProposals < 0 || h.CurveRetry < 0 || h.ReleaseRevisits < 0 ||
            h.SeedRoutes.Any(x => x.Starts < 0 || x.Promising > x.Starts || x.Leader != null && !ValidCandidate(x.Leader, rank) ||
                x.Dispersed != null && !ValidCandidate(x.Dispersed, rank) || !double.IsFinite(x.EstimatedMs) ||
                x.EstimatedMs < 0 || x.Measured < 0 || x.Measured > x.Starts || x.LastRecord > x.Measured ||
                x.EscapeWins > x.Escapes || x.Escapes > x.Measured || x.Traps > x.Measured))
            throw new InvalidDataException("Invalid continuation seed records");
        ValidateGrids(h, rank);
        ValidateGroups(h, rank);
        ValidateSymbolic(h, rank);
        if (!ValidIsland(h.Blocks, rank, 16) || !ValidIsland(h.Merged, rank, 17) ||
            h.Drift is < 0 or > 6 || h.Samples is < 0 or >= 16 ||
            !double.IsFinite(h.SampleRatio) || h.SampleRatio < 0 || !double.IsFinite(h.SampleLoss) || h.SampleLoss < 0 ||
            h.DiscreteTrials < 0 || h.DiscreteMatches < 0 || h.DiscreteMatches > h.DiscreteTrials ||
            h.BorderTrials < 0 || h.BorderGains < 0 || h.BorderGains > h.BorderTrials ||
            h.Redirected < 0 || h.QualityWins < 0 || h.Border is { } b && !ValidBorder(b, rank))
            throw new InvalidDataException("Invalid research checkpoint");
    }

    // Two isolated populations. Each fresh lane chooses its own permutation of the matrix indices.
    private static void SeedStructured(Batch batch, int lane, Span<double> values, Island pool, bool merge, Random rng)
    {
        int index = lane / 32;
        pool.Starts++;
        batch.Operations[lane] = "independent";
        batch.Families[lane] = merge ? 17 : 16;
        batch.Policies[lane] = index % 3 == 1 ? 16 | BoundaryPolicy : index % 3 == 2 ? 8 : 0;
        if (pool.Leaders.Length > 0 && index % 3 != 0 && pool.Stale < 16)
        {
            Candidate parent = pool.Leaders[rng.Next(pool.Leaders.Length)];
            parent.Factors.CopyTo(values);
            batch.Parents[lane] = parent;
            if (index % 3 == 2)
                Rebuild(values, rng, rng.Next(2, 8));
        }
        else if (index % 12 != 9)
        {
            SeedTensorProduct(values, merge, rng);
        }
        else
        {
            int rank = values.Length / Width;
            int[] order = Enumerable.Range(0, 64).ToArray();
            rng.Shuffle(order);
            if (merge)
            {
                // Merge disjoint pairs of the 64 classical monomials into single products.
                for (int t = 0; t < 64; t++)
                {
                    int pos = t % rank * Width, x = order[t];
                    int i = x / 16, j = x / 4 % 4, k = x % 4;
                    values[pos + 4 * i + j] = 1;
                    values[pos + 16 + 4 * j + k] = 1;
                    values[pos + 32 + 4 * k + i] = 1;
                }
            }
            else
            {
                // Cover the eight 2x2x2 block products, including non-contiguous partitions.
                int[] a = [0, 1, 2, 3], b = [0, 1, 2, 3], c = [0, 1, 2, 3];
                rng.Shuffle(a);
                rng.Shuffle(b);
                rng.Shuffle(c);
                for (int t = 0; t < rank; t++)
                    for (int u = 0; u < 2; u++)
                        for (int v = 0; v < 2; v++)
                        {
                            int pos = t * Width, label = order[t];
                            int i = label >> 2 & 1, j = label >> 1 & 1, k = label & 1;
                            values[pos + a[2 * i + u] * 4 + b[2 * j + v]] = rng.NextDouble() - .5;
                            values[pos + 16 + b[2 * j + u] * 4 + c[2 * k + v]] = rng.NextDouble() - .5;
                            values[pos + 32 + c[2 * k + u] * 4 + a[2 * i + v]] = rng.NextDouble() - .5;
                        }
            }
        }
        for (int i = 0; i < values.Length; i++)
            values[i] += .001 * (rng.NextDouble() - .5);
    }

    private static void ObserveDrift(Progress h, Candidate best)
    {
        if (++h.Samples < 16)
            return;
        h.Samples = 0;
        double ratio = NormRatio(best.Factors);
        string? root = best.Trace?.Root.Id;
        if (h.SampleRoot != root || ratio < 512 || FitsScale(best.Factors))
            h.Drift = 0;
        else if (h.SampleRatio > 0 && ratio > h.SampleRatio * 1.00001 && best.Loss < h.SampleLoss)
            h.Drift = Math.Min(6, h.Drift + 1);
        else if (ratio < h.SampleRatio * .999 || best.Loss < h.SampleLoss)
            h.Drift = Math.Max(0, h.Drift - 1);
        h.SampleRoot = root;
        h.SampleLoss = best.Loss;
        h.SampleRatio = ratio;
    }

    // Compare scale-invariant leg shapes on small rational grids. Penalize growth in the sum of term norms.
    private static double QualityCost(Candidate c)
    {
        double distance = 0;
        for (int pos = 0; pos < c.Factors.Length; pos += 16)
        {
            double peak = 0;
            for (int j = 0; j < 16; j++)
                peak = Math.Max(peak, Math.Abs(c.Factors[pos + j]));
            if (!(peak > 0))
                return double.PositiveInfinity;
            for (int j = 0; j < 16; j++)
            {
                double x = c.Factors[pos + j] / peak;
                double d = Math.Abs(x - Math.Round(x * 8) / 8);
                for (int q = 3; q <= 6; q += 3)
                    d = Math.Min(d, Math.Abs(x - Math.Round(x * q) / q));
                distance += d;
            }
        }
        return c.Loss * (1 + 8 * distance / c.Factors.Length) * Math.Sqrt(1 + NormRatio(c.Factors));
    }

    private static Candidate? QualityLeader(Candidate[] ranked, Candidate bounded) =>
        ranked.TakeWhile(c => c.Loss <= 1.35 * bounded.Loss).Where(c => FitsScale(c.Factors)).Take(24).MinBy(QualityCost);

    private static double QualityGain(Progress h, Candidate[] before, Candidate[] after)
    {
        ObserveDrift(h, after[0]);
        Candidate? a = before.FirstOrDefault(c => FitsScale(c.Factors));
        Candidate? b = after.FirstOrDefault(c => FitsScale(c.Factors));
        if (a == null || b == null)
            return 0;
        double prior = QualityCost(QualityLeader(before, a)!);
        double next = QualityCost(QualityLeader(after, b)!);
        if (!(prior > next && double.IsFinite(prior)))
            return 0;
        h.QualityWins++;
        return .5 * (1 - next / prior);
    }

    private static int[]? ExploreExact(Candidate[] ranked, Progress h, int round, List<Candidate> candidates)
    {
        if (h.Visits % (h.Throttled ? 8 : 16) == 0 && NormRatio(ranked[0].Factors) > 512)
            ProbeBorder(ranked[0], h, round, candidates);
        if (h.Visits % 8 != 0 && ranked[0].Loss > Near)
            return null;
        Candidate? bound = ranked.FirstOrDefault(c => FitsScale(c.Factors));
        if (bound == null)
            return null;
        Candidate parent = (h.DiscreteTrials % 3) switch
        {
            0 => QualityLeader(ranked, bound)!,
            1 => bound,
            _ => ranked.Where(c => FitsScale(c.Factors)).Take(12).MinBy(c => CompactScore(c.Factors, c.Loss))!
        };
        if (h.DiscreteTrials / Grids.Length % 6 is 2 or 5)
        {
            Island island = h.DiscreteTrials / Grids.Length % 6 == 2 ? h.Blocks : h.Merged;
            parent = island.Leaders.FirstOrDefault(c => FitsScale(c.Factors)) ?? parent;
        }
        return DiscreteSolve(parent.Factors, h, round, h.DiscreteTrials / Grids.Length % 3 == 0 ? ranked : null);
    }
}
