using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_corner47")]
    private static unsafe partial int CornerKernel(byte* source, byte* starts, int* scores, int p, int count, int sweeps,
        uint seed, byte* locks, byte* weights, int bonus);

    [LibraryImport("matrix_repair", EntryPoint = "rank_matched47")]
    private static unsafe partial int MatchedCornerKernel(byte* source, byte* starts, int* scores, int p, int count, int sweeps,
        uint seed, byte* locks, byte* weights, int bonus);

    [LibraryImport("matrix_repair", EntryPoint = "rank_modes47")]
    private static unsafe partial int ModeKernel(byte* source, byte* starts, int* scores, int p, int count, int sweeps,
        uint seed, byte* locks, byte* weights, int bonus, int matched, int* modes);

    internal sealed record CornerStats(
        int Prime,
        int LastBonus,
        long Pairs = 0,
        long Wins = 0,
        long Losses = 0,
        long JointGains = 0,
        long TrialIntact = 0,
        long ControlIntact = 0,
        long TrialValid = 0,
        long ControlValid = 0,
        int TrialBest = 4097,
        int ControlBest = 4097,
        long Admitted = 0,
        long FromIntact = 0,
        long Hits = 0,
        long Lifts = 0,
        double Ms = 0,
        long Exposed = 0,
        long FromSupported = 0,
        long SupportChecks = 0,
        long SupportPass = 0,
        int TrialSupported = 4097,
        int ControlSupported = 4097,
        long SupportSaves = 0,
        long Audits = 0,
        long Passed = 0,
        int Fewest = 64570081,
        int SmallestGap = 17,
        long Matched = 0,
        long Lower = 0,
        long Higher = 0,
        long TrialPass = 0,
        long ControlPass = 0,
        long TrialErrors = 0,
        long ControlErrors = 0,
        long DirectionPairs = 0,
        long DirectionWins = 0,
        long DirectionLosses = 0,
        long RankWins = 0,
        long RankLosses = 0,
        long Penalty = 0,
        long ControlPenalty = 0,
        long WatchPairs = 0,
        long WatchTrial = 0,
        long WatchControl = 0,
        long WatchFinals = 0,
        long WatchWins = 0,
        long WatchLosses = 0,
        long WatchTrialErrors = 0,
        long WatchControlErrors = 0,
        long WatchTrialRank = 0,
        long WatchControlRank = 0,
        long SampleAudits = 0,
        long SampleTested = 0,
        long SampleFailed = 0,
        long SampleClear = 0,
        long SampleSaves = 0,
        long Retested = 0,
        long RecheckTested = 0,
        long RecheckFailed = 0,
        long RecheckClear = 0,
        long GapRaised = 0,
        long ClearRejected = 0,
        long RecheckSaved = 0,
        long SpanAttempts = 0,
        long SpanPairs = 0,
        long SpanWide = 0,
        long SpanWins = 0,
        long SpanLosses = 0,
        long SpanErrors = 0,
        long SpanControlErrors = 0,
        long SpanHits = 0,
        double SpanMs = 0,
        long ModeBatches = 0,
        long ModeCount = 0,
        long ModeExtra = 0,
        long ModeGain = 0,
        long ModeCost = 0,
        long ModeUnits = 0,
        long UnitOffers = 0,
        long UnitNovel = 0,
        long ModeFits = 0,
        long ModeNew = 0,
        long SpanEligible = 0,
        long SpanBetter = 0,
        long SpanWorse = 0,
        long SpanUnits = 0,
        long SpanControlUnits = 0,
        long GaugeAttempts = 0,
        long GaugePairs = 0,
        long GaugeEligible = 0,
        long GaugeWins = 0,
        long GaugeLosses = 0,
        long GaugeErrors = 0,
        long GaugeControlErrors = 0,
        long GaugeUnits = 0,
        long GaugeControlUnits = 0,
        double GaugeMs = 0,
        long ProjectionSaves = 0,
        long ProjectionStarts = 0,
        long ProjectionHits = 0,
        long CoverAttempts = 0,
        long CoverChecked = 0,
        long CoverClear = 0,
        long CoverWords = 0,
        double CoverMs = 0,
        long SpanEligibleErrors = 0,
        long SpanEligibleControlErrors = 0);

    // Each axis has 16 coordinate slices with a 4x4 identity on a known
    // submatrix. Recompute those restrictions from the full CPU residual.
    private static int SingularCorners(int[] residual, int p)
    {
        int bad = 0;
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < 16; i++)
            {
                var span = new ModularRows(4, p);
                for (int j = 0; j < 4; j++)
                {
                    var row = new int[4];
                    for (int k = 0; k < 4; k++)
                    {
                        int id = Index47(a, i, 16 * (4 * (i % 4) + j) + 4 * k + i / 4);
                        row[k] = Mod((j == k ? 1 : 0) - residual[id], p);
                    }
                    if (!span.Add(row))
                    {
                        bad++;
                        break;
                    }
                }
            }
        return bad;
    }

    private static int[] CornerScores(byte[] target, byte[] starts, int p, int sweeps, uint seed,
        byte[] locks, byte[] weights, int bonus, int[] failures, bool matched = false)
        => RankedCorners(target, starts, p, sweeps, seed, locks, weights, bonus, failures, matched, null);

    private static int ModeSum(int m) => (m & 31) + (m >> 5 & 31) + (m >> 10);
    private static unsafe int[] RankedCorners(byte[] target, byte[] starts, int p, int sweeps, uint seed,
        byte[] locks, byte[] weights, int bonus, int[] failures, bool matched, int[]? modes)
    {
        int n = starts.Length / 2256;
        if (n < 2 || n % 2 != 0 || starts.Length != n * 2256 || target.Length != 4096 || locks.Length != 2256 || weights.Length != 4096 || failures.Length != n || modes != null && modes.Length != n)
            throw new ArgumentException("Invalid corner dimensions");
        var scores = new int[n];
        fixed (byte* a = target, b = starts, l = locks, w = weights)
        fixed (int* c = scores, r = modes)
        {
            int status = modes != null ? ModeKernel(a, b, c, p, n, sweeps, seed, l, w, bonus, matched ? 1 : 0, r) :
                matched ? MatchedCornerKernel(a, b, c, p, n, sweeps, seed, l, w, bonus) : CornerKernel(a, b, c, p, n, sweeps, seed, l, w, bonus);
            if (status != 0)
                throw new InvalidOperationException("CUDA corner failure " + status);
        }
        for (int i = 0; i < n; i++)
        {
            failures[i] = scores[i] / 4097;
            scores[i] %= 4097;
            if (modes != null)
            {
                for (int j = 0; j < 3; j++)
                {
                    int dim = modes[i] >> (5 * j) & 31;
                    if (dim > 16 || (dim == 0) != (scores[i] == 0))
                        throw new InvalidDataException("Invalid residual dimensions");
                }
            }
            if (failures[i] is < 0 or > 48 || scores[i] < 0 || scores[i] == 0 && failures[i] != 0)
                throw new InvalidDataException("Invalid projected score");
        }
        return scores;
    }
    private static int CpuModes(int[] residual, int p)
    {
        int packed = 0;
        for (int a = 0; a < 3; a++)
        {
            var basis = new ModularRows(256, p);
            for (int i = 0; i < 16; i++)
            {
                var row = new int[256];
                for (int j = 0; j < 256; j++)
                    row[j] = residual[Index47(a, i, j)];
                basis.Add(row);
            }
            packed += basis.Count << (5 * a);
        }
        return packed;
    }
    private static void TestCorners(int[] point, int p, byte[] target)
    {
        if (SingularCorners(FieldResidual(point, p), p) != 0)
            throw new Exception("Lost exact corner");
        var probe = new Random(4921 + p);
        for (int a = 0; a < 3; a++)
        {
            var q = point.ToArray();
            RankGauge47.Shift(q, p, a, 1, 3, p - 1);
            if (FieldResidual(q, p).Any(t => t != 0))
                throw new Exception("Gauge symmetry lost");
            RankGauge47.Shift(q, p, a, 1, 3, 1);
            if (!point.SequenceEqual(q))
                throw new Exception("Gauge inverse");
        }
        var moved = point[..2256];
        for (int k = 0; k < 9; k++)
            moved[probe.Next(2256)] = probe.Next(p);
        var sparse = RankGauge47.Reduce(moved, p, probe, 6, true, out _);
        if (RankSpanProjection.Sum(sparse, p) != RankSpanProjection.Sum(moved, p) ||
           RankSpanProjection.Wrong(sparse, p) > RankSpanProjection.Wrong(moved, p) ||
           !RankGauge47.Error(sparse, p).SequenceEqual(FieldResidual(sparse, p)))
            throw new Exception("Gauge reduction");
        if (RankSpanProjection.Sum(point, p) != 0 || RankSpanProjection.Wrong(point, p) != 0)
            throw new Exception("Exact span control");
        for (int a = 0; a < 3; a++)
        {
            var broken = point.ToArray();
            broken[16 * a] = (broken[16 * a] + 1) % p;
            if (RankSpanProjection.Wrong(broken, p) == 0 || RankSpanProjection.Axis(broken, p, a, probe) != 0 ||
                FieldResidual(broken, p).Any(x => x != 0))
                throw new Exception("Span repair control");
            var shortForm = point[..2256];
            if (RankSpanProjection.Axis(shortForm, p, a) != SliceDeficit(shortForm, p, a))
                throw new Exception("Span deficit disagreement");
        }
        var e = new int[4096];
        e[0] = 1;
        if (SingularCorners(e, p) != 3)
            throw new Exception("Missing three corrupted corners");
        if (RankDirection.Find(point, p) != null)
            throw new Exception("Full formula failed direction code");
        if (RankDirection.Find(new int[2256], p) is not { Support: 0 })
            throw new Exception("Collapsed support missed");
        var rng = new Random(p + 811);
        for (int axis = 0; axis < 3; axis++)
        {
            var change = new RankDirection.Witness(axis, [0, 1, 2, 1], [1, p - 1, 2, 0], 0);
            var g = point.ToArray();
            RankDirection.Expose(g, p, change);
            if (FieldResidual(g, p).Any(t => t != 0))
                throw new Exception("Target symmetry lost");
            RankDirection.Expose(g, p, change, true);
            if (!point.SequenceEqual(g))
                throw new Exception("Bad direction inverse");
            for (int i = 0; i < g.Length; i += 48)
                g[i + 16 * axis] = 0;
            if (RankDirection.Find(g, p, axis) is not { } h || h.Support != 0 || h.Axis != axis)
                throw new Exception("Lost projected deficiency");
        }
        var src = new byte[12 * 2256];
        for (int i = 0; i < 12; i += 2)
        {
            var x = src.AsSpan(i * 2256, 2256);
            int drop = rng.Next(48);
            for (int k = 0; k < 2256; k++)
                x[k] = (byte)point[k + (k >= drop * 48 ? 48 : 0)];
            for (int j = 0; j < 12 * i; j++)
                x[rng.Next(2256)] = (byte)rng.Next(p);
            x.CopyTo(src.AsSpan((i + 1) * 2256, 2256));
        }
        var weights = Enumerable.Repeat((byte)1, 4096).ToArray();
        var locks = new byte[2256];
        foreach (bool match in new[] { false, true })
        {
            var x = src.ToArray();
            var y = src.ToArray();
            int[] bx = new int[12], by = new int[12], modes = new int[12];
            var check = CornerScores(target, x, p, 2, 911, locks, weights, 128, bx, match);
            var ranked = RankedCorners(target, y, p, 2, 911, locks, weights, 128, by, match, modes);
            if (!x.SequenceEqual(y) || !bx.SequenceEqual(by) || !check.SequenceEqual(ranked))
                throw new Exception("Changed corner trajectory");
            for (int i = 0; i < 12; i++)
            {
                var f = Array.ConvertAll(y[(i * 2256)..(i * 2256 + 2256)], v => (int)v);
                if (modes[i] != CpuModes(FieldResidual(f, p), p))
                    throw new Exception("Residual dimension mismatch");
            }
        }
        foreach (int reward in new[] { 12, 128 })
        {
            var copy = src.ToArray();
            int[] bad = new int[12];
            var scores = CornerScores(target, copy, p, 2, 951, locks, weights, reward, bad);
            for (int i = 0; i < 12; i++)
            {
                var f = Array.ConvertAll(copy[(i * 2256)..(i * 2256 + 2256)], v => (int)v);
                var err = FieldResidual(f, p);
                if (err.Count(z => z != 0) != scores[i] || SingularCorners(err, p) != bad[i])
                    throw new Exception("Bad corner scores");
                if (i is 0 or 1 or 11)
                    CheckPairedLane(target, copy, src, i, p, 2, 951, scores[i], locks, weights, reward);
            }
        }
        var paired = src.ToArray();
        var total = CornerScores(target, paired, p, 2, 333, locks, weights, 128, new int[12], true);
        for (int i = 0; i < 12; i += 2)
            if (total[i] != total[i + 1] ||
                !paired.AsSpan(i * 2256, 2256).SequenceEqual(paired.AsSpan((i + 1) * 2256, 2256)))
                throw new Exception("Matched control divergence");
        if (p == 3)
            TestWatch(point, target);
        int[] defect = new int[4096];
        for (int j = 0; j < 4; j++)
            defect[(j % 3) * 256 + (j / 2 + j % 2) * 16 + j] = 1;
        var solution = RankSmallTensor.Solve(defect, p, rng);
        if (solution.Terms is not { Length: 192 } fitted || !solution.Dimensions.SequenceEqual([3, 3, 4]))
            throw new Exception("Compact rank-four recovery failed");
        int[] extra = [.. fitted, .. fitted[..48], .. fitted[..48]];
        for (int i = 0; i < 16; i++)
            extra[240 + i] = (p - extra[240 + i]) % p;
        var reduced = RankSmallTensor.Compress(extra, p, rng);
        bool Match(int[] terms) => Enumerable.Range(0, 4096).All(i =>
            Enumerable.Range(0, terms.Length / 48).Sum(t => terms[t * 48 + i / 256] * terms[t * 48 + 16 + i / 16 % 16] * terms[t * 48 + 32 + i % 16]) % p == defect[i]);
        if (reduced.Length != 192 || !Match(reduced))
            throw new Exception("Compression changed defect");
        defect[4095] = 1;
        if (Match(reduced) || RankSmallTensor.Solve(defect, p, rng).Complete)
            throw new Exception("Invalid compact defect accepted");
        foreach (var (d, width) in new[] { (2, 4), (2, 5), (3, 4) })
        {
            Array.Clear(defect);
            for (int j = 0; j < width; j++)
                defect[(j % d) * 256 + j * 17] = 1;
            var recovered = RankSmallTensor.Solve(defect, p, rng);
            if (recovered.Terms == null || recovered.Terms.Length != 48 * width || !Match(recovered.Terms))
                throw new Exception("Rectangular repair control");
            defect[4095] = 1;
            if (Match(recovered.Terms))
                throw new Exception("Rectangular corruption passed");
        }
        if (RankSmallTensor.Fits([4, 4, 5]) || RankSmallTensor.Fits([2, 6, 6]))
            throw new Exception("Oversized repair");
        Console.WriteLine($"F{p} protected 4x4 projections, corruption and exhaustive pair controls passed.");
    }
}
