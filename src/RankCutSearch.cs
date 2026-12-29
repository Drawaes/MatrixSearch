using System.Security.Cryptography;

internal static partial class RankGpu
{
    internal sealed record CutStats(int P, long Probes = 0, long New = 0, long Dependent = 0, long Done = 0,
        long Nodes = 0, long Survivors = 0, long Excluded = 0, long Open = 0, long Directions = 0, long Overflow = 0,
        long Reduced = 0, long Unique = 0, long Saved = 0, long Modular = 0, long Lifts = 0, int Best = 53, double Ms = 0, double Due = 0,
        long CertifiedProbes = 0, long MinorBranches = 0, long DirectProbes = 0, long DirectNodes = 0,
        long DirectSurvivors = 0, long DirectExcluded = 0, long DirectOpen = 0, long DirectSolved = 0,
        long KnownElsewhere = 0, long KoszulCuts = 0, long QuadraticCuts = 0);
    internal sealed record CutJob(int P, int[] Fixed, string Tag, int Target, int Release, ulong After);
    internal sealed record CutRun
    {
        public CutStats[] Fields { get; init; } = [new(3), new(5), new(7)];
        public CutJob[] Jobs { get; init; } = [];
        public string[] Seen { get; init; } = [];
        public string[] Results { get; init; } = [];
    }
    private static string CutTag(int[] f, int p, int target)
    {
        var text = PivotKey(f, p);
        if (text.Length == 0)
            throw new InvalidDataException("Empty cut");
        return Convert.ToHexString(SHA256.HashData(System.Text.Encoding.ASCII.GetBytes($"{p}/{target}/" + text)));
    }
    private static int[] CommonProducts(int[] left, int[] right, int p)
    {
        var terms = right.Chunk(48).Select(t => PivotKey(t, p)).ToHashSet(StringComparer.Ordinal);
        return left.Chunk(48).Where(t => terms.Contains(PivotKey(t, p))).SelectMany(t => t).ToArray();
    }
    private static CutJob? MakeCut(CorePlan plan, List<PivotPoint> pool, int p, Random rng, string[] seen, bool allowBridge, bool need48)
    {
        var entries = plan.Full.Intact.Concat(plan.Full.Pool).Where(t => t.P == p).ToArray();
        var exact = pool.Where(t => t.P == p).OrderByDescending(t => t.Terms.Length).ToArray();
        for (int trial = 0; trial < 8; trial++)
        {
            int[] f;
            int target = 47;
            if (entries.Length > 0 && (!need48 || trial >= 4) && rng.Next(5) < 2)
            {
                var options = entries.Where(t => t.Supported == (trial % 2 == 0)).ToArray();
                if (options.Length < 2)
                    options = entries;
                int i = rng.Next(options.Length);
                f = options[i].Terms;
                if (options.Length > 1 && rng.Next(4) != 0)
                {
                    var v = options[(i + rng.Next(1, options.Length)) % options.Length].Terms;
                    f = CommonProducts(f, v, p);
                }
            }
            else if (exact.Length > 0)
            {
                var seeds = need48 && trial < 4 ? exact.Where(v => v.Terms.Length == 48 * 48).ToArray() : exact;
                if (seeds.Length == 0)
                    continue;
                f = seeds[rng.Next(seeds.Length)].Terms;
                // Pivot inputs are exact. Always process any compression
                // to 47 or less in the verification path.
                var reduced = RankSmallTensor.Compress(f, p, rng);
                if (reduced.Length < 48 * 48)
                    return new(p, reduced, "", 47, 0, 0);
                f = reduced;
                if (allowBridge && f.Length > 48 * 48 && rng.Next(3) == 0)
                    target = f.Length / 48 - 1;
            }
            else
                continue;
            int h = f.Length / 48;
            if (h < 40 || h > 52)
                continue;
            string id = CutTag(f, p, target);
            if (seen.Contains(id))
                continue;
            return new(p, f.ToArray(), id, target, Math.Max(1, h - target + 1), 0);
        }
        return null;
    }
    private static int[]? CutRound(CorePlan plan, List<PivotPoint> pool, int slot, double clock, Random rng, ref CutRun run)
    {
        var s = run.Fields[slot];
        if (clock < s.Due)
            return null;
        var timer = System.Diagnostics.Stopwatch.StartNew();
        int p = s.P;
        var jobs = run.Jobs.ToList();
        var seen = run.Seen;
        var results = run.Results;
        var work = jobs.FirstOrDefault(t => t.P == p);
        bool bridge = !jobs.Any(t => t.P == p && t.Target > 47);
        bool need48 = !jobs.Any(t => t.P == p && t.Target == 47 && t.Fixed.Length == 48 * 48);
        if (jobs.Count(t => t.P == p) < 5 && (work == null || s.Probes % 4 == 0) && MakeCut(plan, pool, p, rng, seen, bridge, need48) is { } next)
        {
            if (next.Release == 0)
            {
                var exact = next.Fixed.ToArray();
                if (!HasProducts(exact) || FieldResidual(exact, p).Any(x => x != 0))
                    throw new InvalidDataException("Bad compression");
                int size = exact.Length / 48;
                Array.Resize(ref exact, 2256);
                var lifted = LiftField(size == 47 ? exact : FillProducts(exact, p), p, out _);
                var fs = run.Fields.ToArray();
                fs[slot] = s with
                {
                    Reduced = s.Reduced + 1,
                    Modular = s.Modular + 1,
                    Lifts = s.Lifts + (lifted != null ? 1 : 0),
                    Best = Math.Min(size, s.Best),
                    Due = clock + 500,
                    Ms = s.Ms + timer.Elapsed.TotalMilliseconds,
                    Probes = s.Probes + 1
                };
                run = run with { Fields = fs };
                return lifted;
            }
            work = next;
            seen = [.. seen, next.Tag];
            s = s with { New = s.New + 1 };
        }
        else if (work != null)
            jobs.Remove(work);
        int[]? proof = null;
        if (work != null)
        {
            var f = work.Fixed;
            int k = work.Release;
            var scan = RankLineCover.Scan(f, FieldResidual(f, p), p, k, work.Target, work.After, 120000, 24, true);
            if (scan.Rigid != 0)
                s = s with { CertifiedProbes = s.CertifiedProbes + 1, MinorBranches = s.MinorBranches + scan.MinorPrunes };
            if (work.Target == 47)
                s = s with
                {
                    DirectProbes = s.DirectProbes + 1,
                    DirectNodes = s.DirectNodes + scan.Nodes,
                    DirectSurvivors = s.DirectSurvivors + scan.Survivors,
                    DirectExcluded = s.DirectExcluded + scan.Excluded,
                    DirectOpen = s.DirectOpen + scan.Open,
                    DirectSolved = s.DirectSolved + scan.Solutions.Length
                };
            if (!scan.Done && scan.After <= work.After)
                throw new InvalidDataException("Cut cursor stopped");
            int release = k + (scan.Done ? 1 : 0);
            bool done = !scan.Independent || work.Target - f.Length / 48 + release > (p == 7 ? 8 : 10);
            if (!done)
                jobs.Add(work with { Release = release, After = scan.Done ? 0 : scan.After });
            s = s with
            {
                QuadraticCuts = s.QuadraticCuts + scan.QuadraticCuts,
                KoszulCuts = s.KoszulCuts + scan.KoszulCuts,
                Dependent = s.Dependent + (scan.Independent ? 0 : 1),
                Done = s.Done + (done ? 1 : 0),
                Nodes = s.Nodes + scan.Nodes,
                Survivors = s.Survivors + scan.Survivors,
                Excluded = s.Excluded + scan.Excluded,
                Open = s.Open + scan.Open,
                Directions = s.Directions + scan.Directions,
                Overflow = s.Overflow + scan.Overflows
            };
            foreach (var result in scan.Solutions.OrderBy(x => x.Length))
            {
                if (proof != null)
                    break;
                int[] point = RankSmallTensor.Compress(result, p, rng);
                int length = point.Length / 48;
                if (length > work.Target || !HasProducts(point) || FieldResidual(point, p).Any(x => x != 0))
                    throw new InvalidDataException("Invalid cut reconstruction");
                s = s with { Reduced = s.Reduced + 1, Best = Math.Min(s.Best, length) };
                string id = CutTag(point, p, length);
                bool known = results.Contains(id);
                if (!known)
                {
                    results = [.. results, id];
                    s = s with { Unique = s.Unique + 1 };
                }
                if (length <= 47)
                {
                    Array.Resize(ref point, 2256);
                    proof = LiftField(length == 47 ? point : FillProducts(point, p), p, out _);
                    s = s with { Modular = s.Modular + 1, Lifts = s.Lifts + (proof == null ? 0 : 1) };
                }
                else
                {
                    if (known)
                        continue;
                    var peers = pool.Where(t => t.P == p).ToArray();
                    string key = PivotKey(point, p);
                    if (plan.Full.Identities.Contains(id) || peers.Any(t => PivotKey(t.Terms, p) == key) ||
                        plan.Pivots.Motion.Pool.Any(t => t.P == p && PivotKey(t.Terms, p) == key))
                    {
                        s = s with { KnownElsewhere = s.KnownElsewhere + 1 };
                        continue;
                    }
                    if (
                        (peers.Length < 8 || peers.Any(t => t.Terms.Length >= point.Length)))
                    {
                        if (peers.Length >= 8)
                            pool.Remove(peers.MaxBy(t => t.Terms.Length)!);
                        pool.Add(new(p, point));
                        s = s with { Saved = s.Saved + 1 };
                    }
                }
            }
        }
        double used = timer.Elapsed.TotalMilliseconds;
        var fields = run.Fields.ToArray();
        fields[slot] = s with
        {
            Probes = s.Probes + 1,
            Ms = s.Ms + used,
            Due = clock + Math.Max(work == null ? 500 : 8, Math.Min(120, 3 * used))
        };
        run = new() { Fields = fields, Jobs = jobs.ToArray(), Seen = seen, Results = results };
        return proof;
    }
    private static void TestCuts(int p)
    {
        RankLineCover.ValidatePacking(p);
        RankLineCover.TestQuadratic(p);
        int[] e = new int[4096];
        e[1] = e[16] = e[256] = 1;
        var w = RankLineCover.Analyze([RankLineCover.Prepare(e, p, 2)!, RankLineCover.Prepare(e, p, 3)!], true);
        if (!w[0].Excluded || w[1].Terms is not { } t || t.Length != 144)
            throw new Exception("W bounds");
        for (int i = 0; i < 4096; i++)
        {
            int sum = 0;
            for (int j = 0; j < t.Length; j += 48)
                sum += t[j + i / 256] * t[j + 16 + i / 16 % 16] * t[j + 32 + i % 16];
            if (sum % p != e[i])
                throw new Exception("W reconstruction");
        }
        int[] f = new int[480], zero = new int[4096];
        for (int i = 0; i < 10; i++)
            for (int a = 0; a < 3; a++)
                f[i * 48 + a * 16 + i] = 1;
        var neg = RankLineCover.Scan(f, zero, p, 3, 9, useMinors: true);
        if (neg.Rigid != 7 || neg.MinorPrunes == 0)
            throw new Exception("Missing minor exclusion");
        f = f.ToArray();
        if (!neg.Done || !neg.Independent || neg.Survivors != 0)
            throw new Exception("Diagonal false positive");
        f[1] = 1;
        f[64] = p - 1;
        Array.Clear(f, 96, 48);
        f[97] = f[112] = f[129] = 1;
        f[128] = p - 1;
        var found = RankLineCover.Scan(f, zero, p, 3, 9, 0, 100, 1, true);
        if (found.Terms is not { } g || g.Length != 432 || found.Done || found.After == 0)
            throw new Exception("Missed cut");
        for (int i = 0; i < 4096; i++)
        {
            int sum = 0;
            for (int j = 0; j < g.Length; j += 48)
                sum += g[j + i / 256] * g[j + 16 + i / 16 % 16] * g[j + 32 + i % 16];
            if (sum % p != (i % 273 == 0 && i / 273 < 10 && i / 273 != 2 ? 1 : 0))
                throw new Exception("Cut reconstruction");
        }
        var rest = RankLineCover.Scan(f, zero, p, 3, 9, found.After);
        if (!rest.Done || rest.Survivors != 0)
            throw new Exception("Replayed cut");
        Console.WriteLine($"F{p} CUDA slice lines, W and diagonal controls, reduction and cursor passed.");
    }
    private static void ValidateCuts(CutRun run)
    {
        if (!run.Fields.Select(x => x.P).SequenceEqual(new[] { 3, 5, 7 }) || run.Fields.Any(x =>
            x.QuadraticCuts < 0 || x.KoszulCuts + x.QuadraticCuts > x.Excluded || x.CertifiedProbes > x.Probes || x.MinorBranches > x.Nodes || x.DirectProbes > x.Probes || x.DirectNodes > x.Nodes ||
            x.DirectSurvivors > x.Survivors || x.DirectExcluded + x.DirectSolved + x.DirectOpen != x.DirectSurvivors ||
            x.KnownElsewhere + x.Saved > x.Unique || x.New < x.Done || x.Done < x.Dependent || x.Excluded + x.Open > x.Survivors ||
            x.Saved + x.Modular > x.Reduced || x.Lifts > x.Modular || x.Nodes < 0 || x.Directions < 0 ||
            !double.IsFinite(x.Due + x.Ms) || x.New - x.Done != run.Jobs.Count(j => j.P == x.P)) ||
            run.Fields.Sum(x => x.Unique) != run.Results.Length || run.Results.Distinct().Count() != run.Results.Length ||
            run.Fields.Sum(x => x.New) != run.Seen.Length || run.Seen.Distinct().Count() != run.Seen.Length ||
            run.Jobs.GroupBy(j => j.P).Any(g => g.Count() > 5) || run.Jobs.DistinctBy(j => j.Tag).Count() != run.Jobs.Length)
            throw new InvalidDataException("Cut ledger");
        foreach (var job in run.Jobs)
        {
            int h = job.Fixed.Length / 48, limit = job.Release + job.Target - h;
            if (h is < 40 or > 52 || job.Fixed.Length != h * 48 || job.P is not (3 or 5 or 7) ||
                job.Fixed.Any(x => x < 0 || x >= job.P) || job.Target is < 47 or > 51 || job.Release < 1 ||
                limit < 1 || limit > (job.P == 7 ? 8 : 10) || job.After >= (1UL << h) ||
                !run.Seen.Contains(job.Tag) || CutTag(job.Fixed, job.P, job.Target) != job.Tag)
                throw new InvalidDataException("Corrupt cut");
        }
    }
}
