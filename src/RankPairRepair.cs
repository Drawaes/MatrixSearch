using System.Runtime.InteropServices;
using System.Security.Cryptography;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_pair_repair")]
    private static unsafe partial int PairKernel(byte* source, byte* starts, int* scores, int p, int count, int sweeps, uint seed);

    internal sealed record PairedField(
        int Prime,
        bool Mixed,
        long Visits = 0,
        long Poles = 0,
        long Pruned = 0,
        long Repeats = 0,
        long Batches = 0,
        long Matched = 0,
        long Wins = 0,
        long Losses = 0,
        long BothStalled = 0,
        long SingleGains = 0,
        long PairGains = 0,
        long CpuChecks = 0,
        long UnitDefects = 0,
        long Hits = 0,
        long Degenerate = 0,
        long Lifts = 0,
        int Depth = 0,
        int SingleBest = 4097,
        int PairBest = 4097,
        int OriginalBest = 4097,
        int DispersedBest = 4097,
        long Retried = 0,
        long RetryGains = 0,
        long Rational = 0,
        long ZeroTerms = 0,
        double Ms = 0,
        long GuidedRetries = 0,
        long GuidedGains = 0,
        long Forced = 0,
        long Exchanges = 0,
        long ExchangeGains = 0,
        long ShiftTrials = 0,
        long KernelShifts = 0,
        long FlipTrials = 0,
        long ModFlips = 0,
        long ShiftGains = 0,
        long FlipGains = 0,
        int ShiftBest = 4097,
        int FlipBest = 4097,
        long Collapsed = 0,
        long FullChecks = 0,
        int FullBest = 4097,
        long MobileRetries = 0,
        long MobileGains = 0);
    internal sealed record RepairParent(int P, int[] Fixed, int[] Terms, int Errors);
    internal sealed record RepairSearch
    {
        public PairedField[] Fields { get; init; } = [new(3, false), new(5, false), new(3, true), new(5, true)];
        public RepairParent?[] Leaders { get; init; } = new RepairParent?[4];
        public RepairParent?[] Mobile { get; init; } = new RepairParent?[4];
        public long Covered { get; init; }
    }

    // Cancel the p-part of the denominator across all three legs of each
    // product. A pole makes this chart unusable over p, not over Q.
    internal static int[]? FieldPoint(int[] point, int divisor, int p, out int zero)
    {
        zero = 0;
        int order = 0;
        while (divisor % p == 0)
        {
            divisor /= p;
            order++;
        }
        int inv = Reciprocal(divisor % p, p);
        int[] dst = new int[point.Length];
        for (int j = 0; j < point.Length; j += Width)
        {
            int power = -3 * order;
            for (int k = j; k < j + Width; k += 16)
            {
                long scale = 1;
                while (true)
                {
                    bool all = true;
                    for (int i = k; i < k + 16; i++)
                        if (point[i] / scale % p != 0)
                        {
                            all = false;
                            break;
                        }
                    if (!all)
                        break;
                    if (scale > int.MaxValue)
                        return null;
                    power++;
                    scale *= p;
                }
                for (int i = k; i < k + 16; i++)
                    dst[i] = Mod(point[i] / scale * inv, p);
            }
            if (power < 0)
                return null;
            if (power > 0)
            {
                Array.Clear(dst, j, 16);
                zero++;
            }
        }
        return dst;
    }

    private readonly record struct AxisShear(int Into, int From, int Weight);
    private static AxisShear[] MixAxes(Random rng, int p)
    {
        var ops = new AxisShear[48];
        for (int i = 0; i < ops.Length; i++)
            ops[i] = new(i, i / 16 * 16 + (i + rng.Next(1, 16)) % 16, rng.Next(1, p));
        return ops;
    }
    private static void ChangeAxes(int[] factors, AxisShear[] ops, int p, bool inverse)
    {
        for (int j = 0; j < ops.Length; j++)
        {
            var op = ops[inverse ? ops.Length - 1 - j : j];
            int c = inverse ? p - op.Weight : op.Weight;
            for (int t = 0; t < factors.Length; t += Width)
                factors[t + op.Into] = (factors[t + op.Into] + c * factors[t + op.From]) % p;
        }
    }
    private static byte[] FieldImage(int[] terms, int p)
    {
        var target = Formulas.Target(4);
        var e = FieldResidual(terms, p);
        return Array.ConvertAll(Enumerable.Range(0, 4096).ToArray(), i => (byte)Mod(target[i] - e[i], p));
    }

    private static unsafe int[] RunPairs(byte[] target, byte[] starts, int p, int sweeps, uint seed)
    {
        int n = starts.Length / 720;
        if (n == 0 || n % 2 != 0 || starts.Length != n * 720 || target.Length != 4096)
            throw new ArgumentException("Repair shape");
        var scores = new int[n];
        fixed (byte* a = target, b = starts)
        fixed (int* c = scores)
        {
            int status = PairKernel(a, b, c, p, n, sweeps, seed);
            if (status != 0)
                throw new InvalidOperationException("CUDA paired repair failure " + status);
        }
        return scores;
    }

    private static bool SingleDefect(int[] error, int p)
    {
        int i = Array.FindIndex(error, x => x != 0);
        if (i < 0)
            return false;
        int scale = Reciprocal(error[i], p);
        for (int k = 0; k < 4096; k++)
        {
            int a = error[(k & 3840) | (i & 255)], b = error[(k & 240) | (i & 3855)], c = error[(k & 15) | (i & 4080)];
            if (a * b * c * scale * scale % p != error[k])
                return false;
        }
        return true;
    }

    // Set one coefficient so that a sampled wrong equation holds exactly.
    // Keep the other 4095 equations in the objective during every sweep.
    private static void ForceEntry(Span<byte> f, int row, int value, int p, Random rng)
    {
        Span<int> pos = stackalloc int[] { row >> 8, 16 + (row >> 4 & 15), 32 + (row & 15) };
        int chosen = rng.Next(15) * 48;
        for (int t = 0; t < 720; t += 48)
            if (t != chosen)
                value -= f[t + pos[0]] * f[t + pos[1]] * f[t + pos[2]];
        int a = rng.Next(3), b = chosen + pos[(a + 1) % 3], c = chosen + pos[(a + 2) % 3];
        if (f[b] == 0)
            f[b] = (byte)rng.Next(1, p);
        if (f[c] == 0)
            f[c] = (byte)rng.Next(1, p);
        f[chosen + pos[a]] = (byte)Mod(value * Reciprocal(f[b] * f[c] % p, p), p);
    }

    // Repeated slots share the same seed and the same update order. Vary
    // the deleted term, product order and perturbation across pairs.
    private static byte[] RepairSeeds(int[] source, int p, int count, Random rng, int[] initial, byte[]? focus = null)
    {
        var starts = new byte[count * 720];
        int[] wrong = [];
        if (focus != null)
        {
            var got = FieldImage(source, p);
            wrong = Enumerable.Range(0, 4096).Where(j => got[j] != focus[j]).ToArray();
            if (wrong.Length == 0)
                throw new InvalidDataException("Empty repair target");
        }
        int[] slots = Enumerable.Range(0, source.Length / 48).ToArray();
        for (int i = 0; i < count; i += 2)
        {
            rng.Shuffle(slots);
            int off = i * 720;
            for (int j = 0; j < 15; j++)
                for (int k = 0; k < 48; k++)
                    starts[off + 48 * j + k] = (byte)source[slots[j] * 48 + k];
            int changes = (i % 8) switch { 0 => 0, 2 => 3, 4 => 8, _ => 18 };
            for (int j = 0; j < changes; j++)
            {
                int t = off + rng.Next(720);
                starts[t] = (byte)((starts[t] + rng.Next(1, p)) % p);
            }
            if (focus != null)
            {
                int row = wrong[rng.Next(wrong.Length)];
                ForceEntry(starts.AsSpan(off, 720), row, focus[row], p, rng);
            }
            Array.Copy(starts, off, starts, off + 720, 720);
            initial[i / 2] = slots.Length == 16 ? slots[15] : -1;
        }
        return starts;
    }

    private static int[]? NewRepair(ref CorePlan plan, Progress[] history, Random rng, ref CoreArm arm, int count)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var search = plan.Repair;
        var fields = search.Fields.ToArray();
        var leaders = search.Leaders.ToArray();
        int slot = (int)(arm.Visits % fields.Length);
        var s = fields[slot];
        int p = s.Prime;
        var mobile = search.Mobile.ToArray();
        var parent = mobile[slot] ?? leaders[slot];
        bool retry = parent != null && s.Visits % 12 == 11;
        int[] complement = [], source = [];
        long covered = search.Covered;
        bool ready = false, shifted = false, kernel = false, exchange = false;
        if (retry)
        {
            complement = parent!.Fixed;
            source = parent.Terms.ToArray();
            s = s with { Retried = s.Retried + 1, MobileRetries = s.MobileRetries + (mobile[slot] != null ? 1 : 0) };
            ready = true;
            exchange = s.Retried % 4 >= 2;
            if (exchange)
            {
                complement = complement.ToArray();
                ExchangeFixed(source, complement, rng);
                s = s with { Exchanges = s.Exchanges + 1 };
            }
        }
        else
        {
            var (f, divisor) = EndpointSource(ref plan, history, rng);
            var point = FieldPoint(f, divisor, p, out int zero);
            if (point == null)
                s = s with { Poles = s.Poles + 1 };
            else
            {
                if (FieldResidual(point, p).Any(x => x != 0))
                    throw new InvalidDataException("Invalid modular endpoint");
                ulong mask = CompactMask(f, rng);
                if (rng.Next(3) == 0)
                    mask = SupportMask(f, mask, rng, out _);
                if (CompletionBound(ResidueTensor(f, mask), 15, 3) > 15)
                    s = s with { Pruned = s.Pruned + 1 };
                else
                {
                    int[] Extract(ulong selection) => CoreSlots(selection).SelectMany(i => point[(48 * i)..(48 * i + 48)]).ToArray();
                    source = Extract(mask);
                    complement = Extract(~mask);
                    int move = rng.Next(4);
                    if (move < 2)
                    {
                        kernel = move == 0;
                        shifted = ShiftFixed(source, complement, p, rng, kernel);
                        s = s with { ShiftTrials = s.ShiftTrials + (kernel ? 1 : 0), FlipTrials = s.FlipTrials + (kernel ? 0 : 1) };
                    }
                    byte[] residual = Array.ConvertAll(FieldResidual(complement, p), v => (byte)v);
                    var key = SHA256.HashData([.. residual, (byte)slot, 81]);
                    var db = history[0].Index;
                    if (!residual.AsSpan().ContainsAnyExcept((byte)0) || db != null && !db.Admit(key))
                        s = s with { Repeats = s.Repeats + 1 };
                    else
                    {
                        if (db != null)
                            covered++;
                        ready = true;
                        s = s with
                        {
                            KernelShifts = s.KernelShifts + (shifted && kernel ? 1 : 0),
                            ModFlips = s.ModFlips + (shifted && !kernel ? 1 : 0),
                            Rational = s.Rational + (divisor == Scale ? 1 : 0),
                            ZeroTerms = s.ZeroTerms + zero
                        };
                    }
                }
            }
        }
        int[]? proof = null;
        if (ready)
        {
            int n = Math.Min(512, count);
            var ops = s.Mixed ? MixAxes(rng, p) : Array.Empty<AxisShear>();
            ChangeAxes(source, ops, p, false);
            byte[] target = retry || shifted ? TransformedTarget(complement, p, ops) : FieldImage(source, p);
            var drops = new int[n / 2];
            bool guided = retry && s.Retried % 2 == 1;
            var seeds = RepairSeeds(source, p, n, rng, drops, guided ? target : null);
            if (guided)
                s = s with { GuidedRetries = s.GuidedRetries + 1, Forced = s.Forced + n / 2 };
            var scores = RunPairs(target, seeds, p, 4, (uint)rng.Next());
            int wins = 0, losses = 0, ties = 0, singleGain = 0, pairGain = 0;
            int[] benchmark = new int[16];
            if (shifted)
            {
                var baseImage = FieldImage(source, p);
                for (int t = 0; t < 16; t++)
                    for (int k = 0; k < 4096; k++)
                    {
                        int off = t * 48;
                        int term = source[off + (k >> 8)] * source[off + 16 + (k >> 4 & 15)] * source[off + 32 + (k & 15)];
                        if (Mod(baseImage[k] - term, p) != target[k])
                            benchmark[t]++;
                    }
            }
            else if (!retry)
                for (int t = 0; t < 16; t++)
                {
                    int size = 1;
                    for (int a = 0; a < 3; a++)
                    {
                        int leg = 48 * t + 16 * a;
                        size *= source[leg..(leg + 16)].Count(v => v != 0);
                    }
                    benchmark[t] = size;
                }
            int[] best = [0, 1];
            for (int i = 0; i < n; i += 2)
            {
                if (scores[i + 1] < scores[i])
                    wins++;
                else if (scores[i] < scores[i + 1])
                    losses++;
                for (int j = 0; j <= 1; j++)
                    if (scores[i + j] < scores[best[j]])
                        best[j] = i + j;
                if (!retry)
                {
                    int old = benchmark[drops[i / 2]];
                    if (scores[i] < old)
                        singleGain++;
                    if (scores[i + 1] < old)
                        pairGain++;
                    if (scores[i] >= old && scores[i + 1] >= old)
                        ties++;
                }
            }
            s = s with
            {
                Batches = s.Batches + 1,
                Matched = s.Matched + n / 2,
                Wins = s.Wins + wins,
                Losses = s.Losses + losses,
                SingleGains = s.SingleGains + singleGain,
                PairGains = s.PairGains + pairGain,
                BothStalled = s.BothStalled + ties,
                SingleBest = Math.Min(s.SingleBest, scores[best[0]]),
                PairBest = Math.Min(s.PairBest, scores[best[1]])
            };
            var visited = new HashSet<string>();
            int prior = s.DispersedBest, priorFull = s.FullBest;
            foreach (int lane in Enumerable.Range(0, n).Where(i => scores[i] == 0).Union(best).Union(
                    Enumerable.Range(0, n).OrderBy(i => scores[i]).Take(6)))
            {
                var local = Array.ConvertAll(seeds[(lane * 720)..(lane * 720 + 720)], v => (int)v);
                if (!visited.Add(Convert.ToHexString(SHA256.HashData(seeds.AsSpan(lane * 720, 720)))))
                    continue;
                int actual = FieldImage(local, p).Zip(target).Count(t => t.First != t.Second);
                if (actual != scores[lane])
                    throw new InvalidDataException("Paired CUDA score mismatch");
                ChangeAxes(local, ops, p, true);
                int[] full = [.. complement, .. local];
                var error = FieldResidual(full, p);
                int wrong = error.Count(x => x != 0);
                if ((actual == 0) != (wrong == 0) || !s.Mixed && actual != wrong)
                    throw new InvalidDataException("Invalid pair expansion");
                s = s with { CpuChecks = s.CpuChecks + 1, OriginalBest = Math.Min(s.OriginalBest, wrong) };
                if (!HasProducts(full))
                {
                    if (wrong != 0)
                        continue;
                    s = s with { Degenerate = s.Degenerate + 1 };
                    full = FillProducts(full, p);
                }
                if (shifted && wrong > 0)
                    s = kernel ? s with { ShiftBest = Math.Min(s.ShiftBest, wrong) } : s with { FlipBest = Math.Min(s.FlipBest, wrong) };
                if (wrong == 0)
                {
                    proof = LiftField(full, p, out int depth);
                    s = s with { Hits = s.Hits + 1, Depth = Math.Max(depth, s.Depth), Lifts = s.Lifts + (proof == null ? 0 : 1) };
                    if (proof != null)
                        break;
                }
                else if (SingleDefect(error, p))
                    s = s with { UnitDefects = s.UnitDefects + 1 };
                else
                {
                    if (FullImage(error, p))
                    {
                        s = s with { FullChecks = s.FullChecks + 1 };
                        if (wrong < s.FullBest)
                        {
                            mobile[slot] = new(p, complement, local, wrong);
                            s = s with { FullBest = wrong };
                        }
                    }
                    else
                        s = s with { Collapsed = s.Collapsed + 1 };
                    if (wrong >= s.DispersedBest)
                        continue;
                    leaders[slot] = new(p, complement, local, wrong);
                    s = s with { DispersedBest = wrong };
                }
            }
            if (retry && s.FullBest < priorFull)
                s = s with { MobileGains = s.MobileGains + 1 };
            bool improved = s.DispersedBest < prior;
            if (shifted && improved)
                s = kernel ? s with { ShiftGains = s.ShiftGains + 1 } : s with { FlipGains = s.FlipGains + 1 };
            if (retry && improved)
                s = s with
                {
                    ExchangeGains = s.ExchangeGains + (exchange ? 1 : 0),
                    RetryGains = s.RetryGains + 1,
                    GuidedGains = s.GuidedGains + (guided ? 1 : 0)
                };
            arm = arm with
            {
                Starts = arm.Starts + n,
                Records = arm.Records + (improved ? 1 : 0),
                LastRecord = improved ? arm.Visits + 1 : arm.LastRecord
            };
        }
        fields[slot] = s with { Visits = s.Visits + 1, Ms = s.Ms + timer.Elapsed.TotalMilliseconds };
        plan = plan with { Repair = new() { Fields = fields, Leaders = leaders, Mobile = mobile, Covered = covered } };
        return proof;
    }

    private static byte[] TransformedTarget(int[] fixedTerms, int p, AxisShear[] ops)
    {
        int[] target = FieldResidual(fixedTerms, p);
        foreach (var op in ops)
        {
            int stride = 256 >> (4 * (op.Into / 16));
            for (int i = 0; i < 4096; i++)
                if (i / stride % 16 == op.Into % 16)
                    target[i] = (target[i] + op.Weight * target[i + (op.From - op.Into) * stride]) % p;
        }
        return Array.ConvertAll(target, x => (byte)x);
    }

    private static void ValidateRepair(CorePlan plan)
    {
        var run = plan.Repair;
        var arm = plan.Arms[21];
        if (run.Fields.Length != 4 || run.Leaders.Length != 4 || run.Mobile.Length != 4 || run.Covered < 0 || run.Covered > run.Fields.Sum(f => f.Batches - f.Retried) ||
            run.Fields.Sum(f => f.Visits) != arm.Visits || run.Fields.Sum(f => 2 * f.Matched) != arm.Starts)
            throw new InvalidDataException("Paired repair ledger");
        for (int j = 0; j < 4; j++)
        {
            var s = run.Fields[j];
            if (s.Prime != (j % 2 == 0 ? 3 : 5) || s.Mixed != (j >= 2) || s.Wins + s.Losses > s.Matched || s.Matched < 0 || s.Lifts > s.Hits ||
               s.Exchanges > s.Retried || s.ExchangeGains > s.RetryGains || s.KernelShifts > s.ShiftTrials || s.ModFlips > s.FlipTrials || s.GuidedRetries > s.Retried || s.GuidedGains > s.RetryGains || s.Batches + s.Repeats + s.Poles + s.Pruned != s.Visits || !double.IsFinite(s.Ms) || s.Ms < 0)
                throw new InvalidDataException("Paired repair counters");
            if (run.Mobile[j] is { } fresh)
            {
                int[] merged = [.. fresh.Fixed, .. fresh.Terms];
                if (fresh.P != s.Prime || fresh.Fixed.Length != 1536 || fresh.Terms.Length != 720 || fresh.Errors != s.FullBest ||
                   merged.Any(v => v < 0 || v >= s.Prime) || !HasProducts(merged))
                    throw new InvalidDataException("Invalid mobile source");
                var er = FieldResidual(merged, s.Prime);
                if (er.Count(x => x != 0) != s.FullBest || !FullImage(er, s.Prime) || SingleDefect(er, s.Prime))
                    throw new InvalidDataException("Invalid mobile score");
            }
            else if (s.FullBest != 4097)
                throw new InvalidDataException("Missing mobile source");
            if (run.Leaders[j] is { } parent)
            {
                int[] full = [.. parent.Fixed, .. parent.Terms];
                if (parent.P != s.Prime || parent.Fixed.Length != 32 * Width || parent.Terms.Length != 15 * Width ||
                    full.Any(v => v < 0 || v >= s.Prime) || !HasProducts(full) || parent.Errors != s.DispersedBest)
                    throw new InvalidDataException("Invalid paired repair parent");
                var e = FieldResidual(full, s.Prime);
                if (e.Count(x => x != 0) != parent.Errors || SingleDefect(e, s.Prime))
                    throw new InvalidDataException("Paired repair audit failed");
            }
            else if (s.DispersedBest != 4097)
                throw new InvalidDataException("Missing paired parent");
        }
    }
}
