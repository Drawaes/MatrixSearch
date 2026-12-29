internal static partial class RankGpu
{
    internal sealed record MotionStats(int P, long Attempts = 0, long Directions = 0, long Poles = 0, long Evaluated = 0,
        long Linear = 0, long Rational = 0, long Changed = 0, long Different = 0, long Admitted = 0, long Feeds = 0,
        long Shorter = 0, int Dimension = 0, double Ms = 0, double Due = 0);
    internal sealed record MotionSeed(int P, int[] Terms, string Profile);
    internal sealed record MotionRun
    {
        public MotionStats[] Fields { get; init; } = [new(3), new(5), new(7)];
        public MotionSeed[] Pool { get; init; } = [];
        public string[] Seen { get; init; } = [];
    }

    // A curve step consumes part of the existing pivot budget. Use the
    // time spent in that field since the last call to control its rate.
    private static int[]? MovePencils(int[] parent, int slot, int axis, double clock, Random rng, ref MotionRun run)
    {
        var s = run.Fields[slot];
        if (clock < s.Due || parent.Length != 2304)
            return null;
        var started = System.Diagnostics.Stopwatch.StartNew();
        int p = s.P;
        var trial = RankRationalCurve.Walk(parent, p, axis, rng, (int)(s.Attempts % 3));
        var pool = run.Pool.ToList();
        var seen = run.Seen.ToHashSet(StringComparer.Ordinal);
        string? source = null;
        int[]? best = null;
        foreach (var v in trial.Points)
        {
            int[] next = RankSmallTensor.Compress(v, p, rng);
            if (!HasProducts(next) || FieldResidual(next, p).Any(e => e != 0))
                throw new InvalidDataException("Bad rational step");
            if (next.Length < 2304)
            {
                if (best == null || next.Length < best.Length)
                    best = next;
                continue;
            }
            if (PivotKey(next, p) == PivotKey(parent, p))
                continue;
            s = s with { Changed = s.Changed + 1 };
            source ??= RankRationalCurve.Profile(parent, p);
            string profile = RankRationalCurve.Profile(next, p);
            if (source == profile)
                continue;
            s = s with { Different = s.Different + 1 };
            if (!seen.Add(p + "-" + profile))
                continue;
            if (pool.Count(t => t.P == p) >= 8)
                pool.Remove(pool.First(t => t.P == p));
            pool.Add(new(p, next, profile));
            s = s with { Admitted = s.Admitted + 1 };
        }
        double used = started.Elapsed.TotalMilliseconds;
        var fields = run.Fields.ToArray();
        fields[slot] = s with
        {
            Attempts = s.Attempts + 1,
            Directions = s.Directions + trial.Directions,
            Poles = s.Poles + trial.Poles,
            Evaluated = s.Evaluated + trial.Evaluated,
            Linear = s.Linear + trial.Linear,
            Rational = s.Rational + trial.Rational,
            Dimension = trial.Dimension,
            Shorter = s.Shorter + (best != null ? 1 : 0),
            Ms = s.Ms + used,
            Due = clock + Math.Max(200, used * (p == 3 ? 16 : 5))
        };
        run = new() { Fields = fields, Pool = pool.ToArray(), Seen = seen.ToArray() };
        return best;
    }

    private static void ValidateMotion(MotionRun run)
    {
        if (!run.Fields.Select(s => s.P).SequenceEqual(new[] { 3, 5, 7 }) ||
            run.Fields.Any(s => s.Linear + s.Rational > s.Evaluated || s.Changed > s.Linear + s.Rational ||
                s.Admitted > s.Different || s.Different > s.Changed || s.Shorter > s.Attempts ||
                s.Attempts < 0 || s.Admitted < 0 || s.Ms < 0 || s.Due < 0 || !double.IsFinite(s.Ms + s.Due)) ||
            run.Seen.Length != run.Fields.Sum(s => s.Admitted) || run.Seen.Distinct().Count() != run.Seen.Length ||
            run.Pool.GroupBy(t => t.P).Any(g => g.Count() > 8 || g.DistinctBy(t => t.Profile).Count() != g.Count()))
            throw new InvalidDataException("Bad pencil motion counters");
        foreach (var t in run.Pool)
            if (t.P is not (3 or 5 or 7) || t.Terms.Length != 2304 || t.Terms.Any(x => x < 0 || x >= t.P) ||
                !HasProducts(t.Terms) || FieldResidual(t.Terms, t.P).Any(x => x != 0) ||
                !run.Seen.Contains(t.P + "-" + t.Profile) || RankRationalCurve.Profile(t.Terms, t.P) != t.Profile)
                throw new InvalidDataException("Corrupt pencil motion point");
    }
}
