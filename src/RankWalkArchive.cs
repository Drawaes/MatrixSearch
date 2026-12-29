internal static partial class RankGpu
{
    internal sealed record Branch(int[] Values, ulong Key, int Distance, int Round);
    internal sealed partial class Progress
    {
        public Branch[] Unexplored { get; set; } = [];
        public ulong[] WalkHistory { get; set; } = [];
        public long Enqueued { get; set; }
        public long ResumedBranches { get; set; }
        public long Reversals { get; set; }
        public long HybridWalks { get; set; }
        public long LongWalks { get; set; }
        public long DriftRoutes { get; set; }
        public long TangentRuns { get; set; }
        public long MixedTrials { get; set; }
        public long MixedContinued { get; set; }
        public long MixedPoints { get; set; }
        public long FamilyRuns { get; set; }
        public int TangentRank { get; set; }
        public int GaugeRank { get; set; }
        public int FreeDirections { get; set; }
        public int LiftedDirections { get; set; }
        public int ContinuedDirections { get; set; }
        public long TangentPoints { get; set; }
        public long TangentStarts { get; set; }
        public int[][] CurveSeeds { get; set; } = [];
        public long NovelCurves { get; set; }
        public long FitsTo47 { get; set; }
        public long Promising47 { get; set; }
        public long Promising48 { get; set; }
    }

    // Each of seven outer products contains an independent 2x2 multiplication.
    // Mix seven- and eight-product inner formulas without touching the tensor.
    private static int[] HybridControl(int height, Random rng)
    {
        int[] bases = Enumerable.Range(0, 7).ToArray();
        rng.Shuffle(bases);
        int[] f = new int[height * Width];
        int pos = 0;
        for (int i = 0; i < 7; i++)
        {
            bool wide = i < height - 49;
            int stride = (wide ? 8 : 7) * Width;
            var src = wide ? MixedSeed : RecursiveSeed;
            for (int j = 0; j < stride; j++)
                f[pos++] = (int)(src[bases[i] * stride + j] * WalkGrid);
        }
        return f;
    }

    // A tabu list is local to the walk. Hash collisions can only cost a
    // proposal. A candidate below the ceiling always gets the exact test.
    private static ulong TermHash(int[] f, int start)
    {
        ulong h = 14695981039346656037UL;
        for (int j = start; j < start + Width; j++)
            h = unchecked((h ^ (uint)f[j]) * 1099511628211UL);
        return MixGroup(h);
    }
    private static ulong StateHash(int[] f)
    {
        ulong h = 0;
        for (int j = 0; j < f.Length; j += Width)
            h = unchecked(h + TermHash(f, j));
        return h;
    }
    private static bool FreshMove(Progress h, HashSet<ulong> visited, int[] f)
    {
        if (f.Length < 48 * Width || visited.Add(StateHash(f)))
            return true;
        h.Reversals++;
        return false;
    }

    private static void OfferBranch(Progress h, int[] f, int[] parent)
    {
        if (f.Length <= 48 * Width || !ValidNode(f))
            return;
        ulong key = WalkKey(f);
        if (h.WalkHistory.Contains(key) || h.ExactPool.Any(x => x.Key == key))
            return;
        var old = Enumerable.Range(0, parent.Length / Width).Select(i => TermHash(parent, i * Width)).ToHashSet();
        int distance = Enumerable.Range(0, f.Length / Width).Count(i => !old.Contains(TermHash(f, i * Width)));
        var entry = new Branch(f, key, distance, (int)h.ExactWalks);
        // Keep promising departures and a quota for recently reached regions.
        var pool = h.Unexplored.Append(entry).DistinctBy(x => x.Key).ToArray();
        h.Unexplored = pool.OrderByDescending(x => x.Distance).ThenByDescending(x => x.Round).Take(24)
            .Concat(pool.OrderByDescending(x => x.Round)).DistinctBy(x => x.Key).Take(32).ToArray();
        h.WalkHistory = [.. h.WalkHistory.TakeLast(2047), key];
        h.Enqueued++;
    }

    private static int[]? ExploreTangent(Progress h, int[] f, Random rng)
    {
        int variant = h.FamilyRuns % 3 == 0 ? 0 : (int)(h.TangentRuns % 8);
        long pairOffset = 12 * (h.FamilyRuns / 3);
        h.TangentRuns++;
        h.FamilyRuns++;
        var t = AnalyzeTangent(f, variant, pairOffset, h.Reconstruction);
        h.Reconstruction = t.Stats;
        h.MixedTrials += t.MixedTrials;
        h.MixedContinued += t.MixedContinued;
        h.MixedPoints += t.MixedPoints;
        h.TangentRank = t.Rank;
        h.GaugeRank = t.Gauge;
        h.FreeDirections = t.Free;
        h.LiftedDirections = t.Directions.Length;
        h.ContinuedDirections = t.Orders.Count(x => x == 8);
        foreach (var g in t.Rational.OrderBy(a => a.Length))
        {
            if (g.Length < 48 * Width)
                return g;
            // Check even equivalent scalings: a merged coefficient can be
            // representable in one scaling but outside the bounds in another.
            h.MergeChecks++;
            if (RationalMerge(g) is { } reduced)
            {
                h.CurveMerges++;
                return reduced;
            }
            StoreCurve(h, g);
            h.CheckedSeeds = h.CurveArchive.Count;
        }
        foreach (var candidate in t.Seeds)
        {
            int[] g = candidate;
            if (g.Length < 48 * Width)
                return VerifiedGrid(g, WalkGrid) ?? throw new InvalidOperationException("Bad curve reduction");
            if (!ValidNode(g))
                throw new InvalidOperationException("Bad curve point");
            h.MergeChecks++;
            if (RationalMerge(Array.ConvertAll(g, x => x * (Scale / WalkGrid))) is { } joined)
            {
                h.CurveMerges++;
                return joined;
            }
            if (h.CurveSeeds.Any(x => x.AsSpan().SequenceEqual(g)))
                continue;
            h.TangentPoints++;
            h.CurveSeeds = [.. h.CurveSeeds.TakeLast(23), g];
            if (!h.ExactPool.Any(x => x.Key == WalkKey(g)))
            {
                h.NovelCurves++;
                RetainExact(h, g, false);
            }
            if (WalkMerge(g, rng) is { } reduced)
                return VerifiedGrid(reduced, WalkGrid) ?? throw new InvalidOperationException("Bad curve merge");
        }
        return null;
    }
}
