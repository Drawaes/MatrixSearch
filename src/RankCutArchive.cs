using System.Diagnostics;

internal static partial class RankGpu
{
    internal sealed record CutWalkStats(long Batches = 0, long Clean = 0, long Full = 0, long Novel = 0, long Added = 0, long Close = 0,
        long Hits = 0, long Lifts = 0, long Skipped = 0, int Best = 4097, long BestAt = 0, double Ms = 0,
        long DefectSamples = 0, long DefectSum = 0, int BestDefect = 49, long LowDefect = 0, long LowClose = 0,
        long NovelLow = 0, long NovelClose = 0);

    internal sealed record CutWalk
    {
        public CutWalkStats Stats { get; init; } = new();
        public FullEntry[] Bank { get; init; } = [];
    }

    private static IEnumerable<string> CutRows()
    {
        using var reader = new StreamReader(SolverTables.Embedded("RankCutStarts.txt"));
        while (reader.ReadLine() is { } line)
            yield return line;
    }

    internal static FullEntry[] CutSeeds()
    {
        var list = new List<FullEntry>();
        foreach (string line in CutRows())
        {
            int[] x = line.Select(c => c - '0').ToArray();
            if (x.Length != 2256 || x.Any(c => (uint)c >= 3) || !HasProducts(x))
                throw new InvalidDataException("Cut seed");
            var e = FieldResidual(x, 3);
            list.Add(new(3, x, e.Count(c => c != 0), ErrorKey(e)));
        }
        if (list.Count != 12 || list[0].Errors != 23 || list[^1].Errors != 26)
            throw new InvalidDataException("Cut seeds");
        return list.ToArray();
    }

    private static void ValidateCutWalk(CutWalk walk)
    {
        var s = walk.Stats;
        if (s.Batches < 0 || s.Clean < 0 || s.Clean > 12 * s.Batches || s.Full < 0 || s.Full > s.Clean ||
           s.Novel < 0 || s.Novel > s.Full || s.Added < 0 || s.Added > s.Full || s.Close < 0 || s.Close > s.Full ||
           s.Hits < 0 || s.Hits > s.Clean || s.Lifts < 0 || s.Lifts > s.Hits || s.Skipped < 0 || s.Skipped > 648 * s.Batches ||
           s.BestAt < 0 || s.BestAt > s.Batches || s.Best is < 0 or > 4097 || !double.IsFinite(s.Ms) || s.Ms < 0 ||
           walk.Bank.Length != (s.Batches == 0 ? 0 : 12) || walk.Bank.DistinctBy(v => v.Key).Count() != walk.Bank.Length)
            throw new InvalidDataException("Cut counters");
        if (s.DefectSamples < 0 || s.DefectSamples > s.Full || s.DefectSum < 0 || s.DefectSum > 48 * s.DefectSamples ||
           s.BestDefect is < 0 or > 49 || (s.DefectSamples == 0) != (s.BestDefect == 49) ||
           s.DefectSum < s.BestDefect * s.DefectSamples || s.LowDefect < 0 || s.LowDefect > s.DefectSamples ||
           s.LowClose < 0 || s.LowClose > s.LowDefect || s.LowClose > s.Close || s.NovelLow < 0 || s.NovelLow > s.Novel ||
           s.NovelLow > s.LowDefect || s.NovelClose < 0 || s.NovelClose > s.Novel || s.NovelClose > s.Close ||
           s.NovelClose > s.DefectSamples)
            throw new InvalidDataException("Cut slice counters");
        int last = 1;
        foreach (var entry in walk.Bank)
        {
            var x = entry.Terms;
            if (entry.P != 3 || x.Length != 2256 || x.Any(t => (uint)t >= 3) || !HasProducts(x) || entry.Errors < last ||
               entry.Errors < s.Best || SupportCuts.Total(x) != 0)
                throw new InvalidDataException("Cut candidate");
            var e = FieldResidual(x, 3);
            if (entry.Errors != e.Count(t => t != 0) || ErrorKey(e) != entry.Key)
                throw new InvalidDataException("Cut residual");
            last = entry.Errors;
        }
    }

    private static int[]? CutRound(ref CutWalk state, Random rng)
    {
        var watch = Stopwatch.StartNew();
        var s = state.Stats;
        var source = state.Bank.Length == 0 ? CutSeeds() : state.Bank;
        int seed = rng.Next(1, int.MaxValue);
        var start = new int[12][];
        var bias = new SupportDisplacement?[12];
        var profiles = new Dictionary<int[], string>();
        string Key(int[] x)
        {
            if (!profiles.TryGetValue(x, out string? id))
                profiles[x] = id = SupportProfile.Key(x);
            return id;
        }
        var defects = new Dictionary<int[], int>();
        int Defect(int[] x)
        {
            if (!defects.TryGetValue(x, out int d))
                defects[x] = d = SliceRecode.Sum(x);
            return d;
        }
        var existing = source.Select(v => Key(v.Terms)).ToHashSet();
        var bank = source.ToList();
        // Admit independently rechecked pilot entries once when an older
        // archive has no candidate as good as the embedded leader.
        if (source[0].Errors > 23)
        {
            bank.AddRange(CutSeeds());
            s = s with { Best = Math.Min(s.Best, 23), BestAt = s.Batches + 1 };
        }
        int iteration = (int)(s.Batches % 12);
        for (int k = 0; k < 12; k++)
        {
            int[] x = source[k].Terms;
            if ((iteration + k) % 3 == 0)
                x = SupportExchange.Move(x, new Random(unchecked(seed + 97 * k)), 12, 24);
            start[k] = SupportProfile.Shifted(x, seed, k);
            if (k % 3 == 0)
                bias[k] = new(start[k].ToArray(), 5, new[] { 9, 18, 27 }[(iteration + k / 3) % 3]);
        }
        int skipped = 0;
        var pass = iteration % 3 == 2 ? null : new RankSupport47.ExchangePass(iteration % 3 == 0);
        var result = iteration % 4 == 1 ? RankSupport47.Guided(start, seed, 9, 2, out skipped, bias, pass, true)
            : RankSupport47.Explore(start, seed, 54, 9, 3, bias, pass, true);
        s = s with { Batches = s.Batches + 1, Skipped = s.Skipped + skipped, Best = Math.Min(s.Best, source[0].Errors) };
        int[]? proof = null;
        foreach (var candidate in result)
        {
            if (candidate == null)
                continue;
            int[] x = candidate.Terms, e = FieldResidual(x, 3);
            int score = e.Count(t => t != 0);
            if (score != candidate.Errors)
                throw new InvalidDataException("Cut walk residual");
            s = s with { Clean = s.Clean + 1 };
            int[]? exact = score == 0 ? x : null;
            for (int a = 0; a < 3 && exact == null; a++)
                exact = CompleteAxis(x, e, 3, a);
            if (exact != null)
            {
                if (FieldResidual(exact, 3).Any(t => t != 0))
                    throw new InvalidDataException("Cut walk completion");
                proof = LiftField(HasProducts(exact) ? exact : FillProducts(exact, 3), 3, out _);
                s = s with { Hits = s.Hits + 1, Lifts = s.Lifts + (proof == null ? 0 : 1) };
                if (proof != null)
                    break;
            }
            if (score == 0 || !HasProducts(x) || SupportCuts.Total(x) != 0)
                continue;
            string profile = Key(x);
            int d = Defect(x);
            bool fresh = existing.Add(profile), low = d <= 14, close = score <= 32;
            s = s with
            {
                Full = s.Full + 1,
                Novel = s.Novel + (fresh ? 1 : 0),
                Close = s.Close + (close ? 1 : 0),
                DefectSamples = s.DefectSamples + 1,
                DefectSum = s.DefectSum + d,
                BestDefect = Math.Min(s.BestDefect, d),
                LowDefect = s.LowDefect + (low ? 1 : 0),
                LowClose = s.LowClose + (low && close ? 1 : 0),
                NovelLow = s.NovelLow + (low && fresh ? 1 : 0),
                NovelClose = s.NovelClose + (close && fresh ? 1 : 0)
            };
            if (score < s.Best)
                s = s with { Best = score, BestAt = s.Batches };
            bank.Add(new(3, x, score, ErrorKey(e)));
        }
        // Keep nine low-error profiles. For the other three prefer fresh
        // profiles within 15 errors of the leader, breaking ties by the
        // lower bound on changed products. Reserve two slots inside this cap
        // for the fewest missing slices across the three orientations.
        var diverse = bank.OrderBy(v => v.Errors).DistinctBy(v => Key(v.Terms)).DistinctBy(v => v.Key).ToArray();
        var head = diverse.Take(9).ToArray();
        int limit = Math.Max(head[^1].Errors, head[0].Errors + 15);
        var keys = source.Select(v => v.Key).ToHashSet();
        if (source[0].Errors > 23)
            keys.UnionWith(CutSeeds().Select(v => v.Key));
        var tail = diverse.Skip(9).OrderBy(v => Math.Max(0, v.Errors - limit))
            .ThenBy(v => keys.Contains(v.Key))
            .ThenByDescending(v => SupportDistance.LowerBound(v.Terms));
        var preferred = diverse.Skip(9).Where(v => v.Errors <= limit)
            .OrderBy(v => Defect(v.Terms)).ThenBy(v => keys.Contains(v.Key))
            .ThenBy(v => v.Errors).ThenByDescending(v => SupportDistance.LowerBound(v.Terms));
        var selected = head.Concat(preferred.Take(2).Concat(tail).DistinctBy(v => v.Key).Take(3))
            .Concat(source).DistinctBy(v => v.Key).Take(12).OrderBy(v => v.Errors).ToArray();
        s = s with { Added = s.Added + selected.Count(v => !keys.Contains(v.Key)), Ms = s.Ms + watch.Elapsed.TotalMilliseconds };
        state = new() { Stats = s, Bank = selected };
        return proof;
    }

    private static void CutControls()
    {
        var bank = CutSeeds();
        ValidateCutWalk(new() { Bank = bank, Stats = new(Batches: 1, Best: 23) });
        var starts = bank.Select(v => v.Terms).ToArray();
        for (int a = 0; a < 3; a++)
        {
            var scan = RankSupport47.Inspect(starts, a);
            if (Enumerable.Range(0, 12).Any(i => scan[1506 * i] != 0))
                throw new InvalidDataException("Cut seed support");
        }
        SupportCuts.Check(starts[0]);
        var deletion = SupportDistance.Deletion(173, 0, 32, out var frame);
        if (SupportCuts.Total(frame) != 0 || SupportCuts.Total(deletion) != 12)
            throw new InvalidDataException("Cut reference");
        SupportCuts.Check(deletion);
        if (SliceRecode.Sum(deletion) != 3)
            throw new InvalidDataException("Missing product");
        var zeros = new int[2256];
        if (SliceRecode.Sum(zeros) != 48)
            throw new InvalidDataException("Missing target");
        var opposed = new double[96];
        opposed[0] = opposed[16] = opposed[32] = opposed[48] = opposed[64] = 1;
        opposed[80] = -2;
        if (Geometry(opposed) != new ProductGeometry(1, 1, 0, 1))
            throw new InvalidDataException("Opposing geometry");
        opposed[48] = opposed[64] = opposed[80] = 0;
        opposed[49] = opposed[65] = opposed[81] = 1;
        if (Geometry(opposed) != new ProductGeometry(0, 0, -1, -1))
            throw new InvalidDataException("Disjoint geometry");
        var random = new Random(433);
        SupportCuts.Check(Enumerable.Range(0, 2256).Select(_ => random.Next(3)).ToArray());
    }
}
