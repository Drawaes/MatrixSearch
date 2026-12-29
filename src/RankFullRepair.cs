using System.Runtime.InteropServices;
using System.Security.Cryptography;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_free47")]
    private static unsafe partial int FreeKernel(byte* source, byte* starts, int* scores, int p, int count, int sweeps,
        uint seed, byte* locks, byte* weights);

    internal sealed record FullCell(
        int Prime,
        string Method,
        long Visits = 0,
        long Pairs = 0,
        long Wins = 0,
        long Losses = 0,
        long LiftedSeeds = 0,
        long FromPool = 0,
        long Fresh = 0,
        long FromRepair = 0,
        long Skipped = 0,
        long ControlChecked = 0,
        long TrialChecked = 0,
        long ControlDropped = 0,
        long TrialDropped = 0,
        long ControlUnits = 0,
        long TrialUnits = 0,
        long Empty = 0,
        long TrialEligible = 0,
        long ControlEligible = 0,
        int TrialBest = 4097,
        int ControlBest = 4097,
        long Records = 0,
        long Admitted = 0,
        long Duplicate = 0,
        long CoverPairs = 0,
        long CoverGood = 0,
        long CoverBase = 0,
        long CoverLow = 0,
        long CoverLowBase = 0,
        long CoverHits = 0,
        long AxisTests = 0,
        long AxisHits = 0,
        long Hits = 0,
        long Lifts = 0,
        int Depth = 0,
        double Ms = 0,
        long BridgeSeeds = 0,
        long BridgeChecks = 0,
        int Leakage = 257,
        int Deficit = 17,
        long Improvements = 0,
        long AlternateSpans = 0,
        long AlternateHits = 0,
        long MotionSeeds = 0,
        long Truncations = 0,
        long UnitTests = 0,
        long UnitHits = 0,
        long CrossBatches = 0,
        long CrossSamples = 0,
        long CrossNear = 0,
        long CrossBetter = 0,
        long BaseSamples = 0,
        long BaseNear = 0,
        long BaseBetter = 0,
        long CrossAudits = 0,
        long CrossOutside = 0,
        long BaseOutside = 0,
        long CrossKept = 0,
        long BaseKept = 0,
        double CrossMs = 0,
        long DirMenus = 0,
        long DirBatches = 0,
        long DirSamples = 0,
        long DirNear = 0,
        long DirBetter = 0,
        long DirAudits = 0,
        long DirChecked = 0,
        long DirCrossChecked = 0,
        long DirBaseChecked = 0,
        long DirGood = 0,
        long DirCrossGood = 0,
        long DirBaseGood = 0,
        long DirTight = 0,
        long DirCrossTight = 0,
        long DirBaseTight = 0,
        int DirBest = 4097,
        int DirCrossBest = 4097,
        int DirBaseBest = 4097,
        long SecondPairs = 0,
        long SecondChecked = 0,
        long SecondGood = 0,
        long SameGood = 0,
        long SecondTight = 0,
        long SameTight = 0,
        long SecondTie = 0,
        long SameTie = 0,
        int SecondBest = 4097,
        int SameBest = 4097,
        long PolishInput = 0,
        long PolishTrials = 0,
        long PolishWins = 0,
        long PolishGain = 0,
        long PolishNear = 0,
        long PolishTight = 0,
        long PolishTie = 0,
        long PolishEligible = 0,
        long PolishSaved = 0,
        long PolishHits = 0,
        long PolishOffers = 0,
        long PolishComplete = 0,
        long PolishNovel = 0,
        double PolishMs = 0,
        long TailTrials = 0,
        long TailMinors = 0,
        long TailRepeated = 0,
        long TailDecided = 0,
        long TailSplitTests = 0,
        long TailHits = 0,
        double TailMs = 0,
        long SparseMenus = 0,
        long SparseBatches = 0,
        long SparseLanes = 0,
        long SparseChecks = 0,
        long SparseFar = 0,
        long SparseClose = 0,
        long SparseTies = 0,
        long SparsePolish = 0,
        long SparseWins = 0,
        int SparseBest = 4097,
        double SparseMs = 0,
        long GridBatches = 0,
        long GridLanes = 0,
        long GridChecks = 0,
        long GridFar = 0,
        long GridClose = 0,
        long GridTies = 0,
        long GridPolish = 0,
        long GridWins = 0,
        int GridBest = 4097,
        long SparseRowTests = 0,
        long SparseRowPass = 0,
        long GridRowPass = 0,
        long SparseRowTies = 0,
        long PolishDeferred = 0,
        long PolishProbes = 0,
        long ProbeWins = 0);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<FullEntry, RankSparseGrid.Move[]> SparseMoveGrids = new();
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<FullEntry, RankSparseBatch.Pair[]> SparseMenus = new();
    internal sealed record FullEntry(int P, int[] Terms, int Errors, string Key, bool Supported = false, DirectionAudit? Audit = null,
        bool? Truncated = null, RankSampleAudit.Result? Sample = null, RankSampleAudit.Result? Confirmation = null,
        RankSampleAudit.Coverage? Coverage = null);
    internal sealed record FullRun
    {
        public SupportStats Support { get; init; } = new();
        public CutWalk Ranks64 { get; init; } = new();
        public FullEntry[] Supported { get; init; } = [];
        public FullCell[] Cells { get; init; } = [new(3, "basis"), new(5, "basis"), new(3, "weighted"), new(5, "weighted"), new(3, "bridge"), new(5, "bridge")];
        public CornerStats[] Corners { get; init; } = [new(3, 128), new(5, 128), new(3, 12), new(5, 12)];
        public CompletionStats Completion { get; init; } = new();
        public string[] TailKeys { get; init; } = [];
        public string[] Identities { get; init; } = [];
        public RankWitness[] Witnesses { get; init; } = [];
        public FullEntry[] Intact { get; init; } = [];
        public ProjectionParent[] Projected { get; init; } = [];
        public CubicStats Cubic { get; init; } = new();
        public FullEntry[] Pool { get; init; } = [];
        public int ExtensionVersion { get; init; }
    }
    private static unsafe int[] FullScores(byte[] target, byte[] starts, int p, int sweeps, uint seed, byte[] locks, byte[] weights)
    {
        int n = starts.Length / 2256;
        if (n < 2 || n % 2 != 0 || starts.Length != n * 2256 || target.Length != 4096 || locks.Length != 2256 || weights.Length != 4096)
            throw new ArgumentException("Full CUDA dimensions");
        var scores = new int[n];
        fixed (byte* a = target, b = starts, l = locks, w = weights)
        fixed (int* c = scores)
        {
            int status = FreeKernel(a, b, c, p, n, sweeps, seed, l, w);
            if (status != 0)
                throw new InvalidOperationException("CUDA full repair failure " + status);
        }
        return scores;
    }

    private static string ErrorKey(int[] error) => Convert.ToHexString(SHA256.HashData(Array.ConvertAll(error, x => (byte)x)));
    private static int[]? TryPencilTail(FullEntry entry, ref FullCell cell, ref string[] keys)
    {
        var watch = System.Diagnostics.Stopwatch.StartNew();
        int p = entry.P;
        var rng = new Random(unchecked((int)(cell.Visits * 1327217885L + p)));
        int axis = rng.Next(3), n = cell.TailTrials % 4 == 0 ? 15 : 16;
        int[] x = new int[2256];
        for (int t = 0; t < 2256; t += 48)
            for (int a = 0; a < 3; a++)
                Array.Copy(entry.Terms, t + 16 * ((a + axis) % 3), x, t + 16 * a, 16);
        int[] z = new int[16];
        int[]? minor = null;
        for (int attempt = 0; attempt < 5 && minor == null; attempt++)
        {
            if (attempt == 0 && rng.Next(4) == 0)
            {
                for (int j = 0; j < 16; j += 5)
                    z[j] = 1;
            }
            else
                for (int i = 0; i < 16; i++)
                    z[i] = rng.Next(p);
            minor = RankPencilTail.SelectMinor(x, p, z, rng);
        }
        int[]? proof = null;
        cell = cell with { TailTrials = cell.TailTrials + 1 };
        if (minor != null)
        {
            cell = cell with { TailMinors = cell.TailMinors + 1 };
            ulong mask = 0;
            foreach (int i in minor.Take(n))
                mask |= 1UL << i;
            var head = new int[(47 - n) * 48];
            int pos = 0;
            for (int i = 0; i < 47; i++)
                if ((mask >> i & 1) == 0)
                {
                    Array.Copy(x, 48 * i, head, pos, 48);
                    pos += 48;
                }
            var residual = FieldResidual(head, p);
            string key = $"{p}{n}" + ErrorKey(residual);
            if (keys.Contains(key))
                cell = cell with { TailRepeated = cell.TailRepeated + 1 };
            else
            {
                var answer = RankPencilTail.Recover(residual, p, n, z, out int stage);
                // A deficient reference slice gives no certificate. Never cache it.
                if (stage != 0)
                {
                    cell = cell with { TailDecided = cell.TailDecided + 1, TailSplitTests = cell.TailSplitTests + (stage >= 2 ? 1 : 0) };
                    if (answer == null)
                        keys = [.. keys, key];
                    else
                    {
                        int[] f = [.. head, .. answer];
                        if (!HasProducts(f) || FieldResidual(f, p).Any(v => v != 0))
                            throw new InvalidDataException("Pencil reconstruction");
                        proof = LiftField(f, p, out int depth);
                        cell = cell with
                        {
                            Hits = cell.Hits + 1,
                            TailHits = cell.TailHits + 1,
                            Depth = Math.Max(depth, cell.Depth),
                            Lifts = cell.Lifts + (proof != null ? 1 : 0)
                        };
                    }
                }
            }
        }
        cell = cell with { TailMs = cell.TailMs + watch.Elapsed.TotalMilliseconds };
        return proof;
    }

    // A single matrix entry contracts the target to a rank-four map.
    // This test concerns the current factors. A repair may change a deficient row.
    internal static bool EntrySupport(ReadOnlySpan<byte> factors)
    {
        if (factors.Length % 48 != 0)
            throw new ArgumentException("Expected complete products");
        for (int i = 0; i < 48; i++)
        {
            int count = 0;
            for (int j = i; j < factors.Length; j += 48)
                if (factors[j] != 0 && ++count == 4)
                    break;
            if (count < 4)
                return false;
        }
        return true;
    }

    internal static bool BackOffPolish(long trials, long wins, long saves, long hits, int score, int parentScore, bool supported)
        => !supported && score >= parentScore && trials >= 512 && wins * 100 < trials && saves == 0 && hits == 0;

    private static int[]? PolishPair(byte[] state, int score, byte[] source, ModularRows[] spans, int p,
        int parentScore, ref FullCell s, List<ProjectionParent> bank,
        ref CorePlan plan, ref CompletionStats completion, ref string[] identities)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        bool probe = BackOffPolish(s.PolishTrials, s.PolishWins, s.PolishSaved, s.PolishHits, score, parentScore, EntrySupport(state));
        if (probe)
        {
            if ((s.PolishDeferred + s.PolishProbes) % 7 != 0)
            {
                s = s with { PolishDeferred = s.PolishDeferred + 1 };
                return null;
            }
            s = s with { PolishProbes = s.PolishProbes + 1 };
        }
        int initial = score;
        var rng = new Random(unchecked((int)s.DirBatches));
        var seen = new HashSet<string> { Convert.ToHexString(state) };
        int[] full = Array.ConvertAll(state, b => (int)b);
        int[] residual = FieldResidual(full, p);
        if (CountNonzero(residual) != score)
            throw new InvalidDataException("Pair repair seed score");
        for (int step = 0; step < 10 && score > 0 && timer.ElapsedMilliseconds < 200; step++)
        {
            bool advanced = false;
            var moves = RankNearPair.Choices(state, residual, p);
            foreach (var move in moves.OrderBy(m => m.Score).ThenBy(_ => rng.Next()).Take(64))
            {
                if (step == 9 && move.Score >= score)
                    break;
                var next = state.ToArray();
                move.Apply(next, p);
                if (!seen.Add(Convert.ToHexString(next)))
                    continue;
                if (move.Score != 0 && (!RankSecondLeg.ChangedTwice(source, next, p) || !TwoDirections(spans, source, next, p)))
                    continue;
                full = Array.ConvertAll(next, b => (int)b);
                residual = FieldResidual(full, p);
                if (CountNonzero(residual) != move.Score)
                    throw new InvalidDataException("Pair repair score");
                score = move.Score;
                state = next;
                advanced = true;
                break;
            }
            if (!advanced)
                break;
        }
        int[]? proof = null;
        if (score < initial)
        {
            s = s with
            {
                PolishWins = s.PolishWins + 1,
                ProbeWins = s.ProbeWins + (probe ? 1 : 0),
                PolishGain = s.PolishGain + initial - score,
                PolishNear = s.PolishNear + (score <= parentScore + 4 ? 1 : 0),
                PolishTight = s.PolishTight + (score <= parentScore + 2 ? 1 : 0),
                PolishTie = s.PolishTie + (score <= parentScore ? 1 : 0)
            };
            int[]? solved = score == 0 ? full : null;
            for (int axis = 0; axis < 3 && solved == null; axis++)
            {
                s = s with { AxisTests = s.AxisTests + 1 };
                solved = CompleteAxis(full, residual, p, axis);
            }
            if (solved != null)
            {
                proof = LiftField(HasProducts(solved) ? solved : FillProducts(solved, p), p, out int depth);
                s = s with
                {
                    Hits = s.Hits + 1,
                    PolishHits = s.PolishHits + 1,
                    AxisHits = s.AxisHits + (score > 0 ? 1 : 0),
                    Depth = Math.Max(depth, s.Depth),
                    Lifts = s.Lifts + (proof != null ? 1 : 0)
                };
            }
            else if (HasProducts(full) && !SingleDefect(residual, p) && FullImage(residual, p))
            {
                s = s with { PolishEligible = s.PolishEligible + 1 };
                int shape = CpuModes(residual, p);
                FullEntry entry = new(p, full, score, ErrorKey(residual));
                if (SaveProjection(bank, entry, shape))
                    s = s with { PolishSaved = s.PolishSaved + 1 };
                if (RankSmallTensor.Fits([shape & 31, shape >> 5 & 31, shape >> 10]))
                {
                    var before = completion;
                    proof = CompleteDefect(ref plan, entry, rng, ref completion, ref identities);
                    s = s with
                    {
                        PolishOffers = s.PolishOffers + 1,
                        PolishComplete = s.PolishComplete + (completion.Complete - before.Complete),
                        PolishNovel = s.PolishNovel + (completion.Distinct - before.Distinct)
                    };
                }
            }
        }
        s = s with
        {
            PolishInput = s.PolishInput + initial - parentScore,
            PolishTrials = s.PolishTrials + 1,
            PolishMs = s.PolishMs + timer.Elapsed.TotalMilliseconds
        };
        return proof;
    }

    private static int[]? FullRound(ref CorePlan plan, Progress[] history, ref CoreArm arm, Random rng, int count)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var run = plan.Full;
        FullCell[] cells = run.Cells.Length == 4 ? [.. run.Cells, new FullCell(3, "bridge"), new FullCell(5, "bridge")] : run.Cells.ToArray();
        if (cells.Length == 6)
            cells = [.. cells, new FullCell(3, "corner"), new FullCell(5, "corner")];
        var corners = run.Corners.ToArray();
        var witnesses = run.Witnesses.ToList();
        var completion = run.Completion;
        var identities = run.Identities;
        var projectedPool = run.Projected.ToList();
        bool fromProjection = false;
        var intact = run.Intact.GroupBy(x => (x.P, x.Supported)).SelectMany(g => g.OrderBy(x => x.Errors)
            .Take(g.Key.Supported ? 4 : 2)).ToList();
        int slot = (int)(arm.Visits % cells.Length);
        // Retain occasional paired controls on consistently losing variants.
        if (slot is 4 or 5 && cells[slot].Pairs >= 8192 && cells[slot].Wins * 4 < cells[slot].Losses &&
           cells[slot].Hits == 0 && (arm.Visits / cells.Length) % 16 != 0)
            slot %= 2;
        if (slot is 2 or 3 && cells[slot].Pairs >= 8192 && cells[slot].Wins * 2 < cells[slot].Losses &&
           cells[slot].TrialBest >= cells[slot].ControlBest && cells[slot].Hits == 0 && (arm.Visits / cells.Length) % 8 != 0)
            slot %= 2;
        var s = cells[slot];
        int p = s.Prime;
        bool corner = s.Method == "corner";
        DirectionAudit? witness = null;
        int ci = slot % 2 + 2 * (int)((s.Visits / 6) % 2);
        var cs = corners[ci];
        long priorHits = s.Hits, priorLifts = s.Lifts;
        var archive = plan.Pivots.Pool;
        var pool = run.Pool.Select(v => run.ExtensionVersion == 1 && v.Truncated.HasValue ? v : v with
        {
            Truncated = ShiftedTruncation(v.Terms, FieldResidual(v.Terms, v.P), v.P, archive)
        }).ToList();
        var eligible = pool.Where(t => t.P == p).ToArray();
        int[]? seed = null;
        long phase = s.Visits % 6;
        RankSampleAudit.Coverage Cover(int[] terms)
        {
            double start = timer.Elapsed.TotalMilliseconds;
            var v = RankSampleAudit.Exhaust(terms, 5);
            cs = cs with
            {
                CoverAttempts = cs.CoverAttempts + 1,
                CoverChecked = cs.CoverChecked + (v.Complete ? 1 : 0),
                CoverClear = cs.CoverClear + (v.Complete && v.Failed == 0 ? 1 : 0),
                CoverWords = cs.CoverWords + (v.Complete ? v.Tested : 0),
                CoverMs = cs.CoverMs + timer.Elapsed.TotalMilliseconds - start
            };
            return v;
        }
        if (corner && p == 5)
        {
            // Score the archived parents once with the same budget as challengers.
            for (int i = 0; i < intact.Count; i++)
            {
                var entry = intact[i];
                if (entry.P == 5 && entry.Supported && entry.Confirmation == null)
                    entry = entry with
                    {
                        Sample = entry.Sample ?? RankSampleAudit.Measure(entry.Terms, 5, 4),
                        Confirmation = RankSampleAudit.Confirm(entry.Terms)
                    };
                if (entry.P == 5 && entry.Supported && entry.Coverage == null)
                    entry = entry with { Coverage = Cover(entry.Terms) };
                intact[i] = entry;
            }
        }
        if (corner && phase is 1 or 3 or 5)
        {
            var bank = intact.Where(t => t.P == p).ToArray();
            if (bank.Length > 0)
            {
                var picks = bank.Where(t => t.Supported == (phase != 3)).ToArray();
                if (picks.Length == 0)
                    picks = bank;
                var chosen = picks[rng.Next(picks.Length)];
                seed = chosen.Terms.ToArray();
                if (phase == 5 && p == 3 && chosen.Supported && chosen.Audit is { Gap: > 0 } info && cs.LastBonus == 128 &&
                    (cs.WatchFinals < 32 || cs.WatchWins > cs.WatchLosses && cs.WatchTrialRank <= cs.WatchControlRank || s.Visits / 12 % 8 == 0))
                    witness = info;
                cs = cs with { FromIntact = cs.FromIntact + 1, FromSupported = cs.FromSupported + (chosen.Supported ? 1 : 0) };
                if (!chosen.Supported && phase != 1 && RankDirection.Find(seed, p, rng.Next(3)) is { } hit)
                {
                    int off = RankDirection.Expose(seed, p, hit);
                    if (Enumerable.Range(0, 47).Count(t => seed[48 * t + off] != 0) != hit.Support)
                        throw new InvalidDataException("Projection direction mismatch");
                    cs = cs with { Exposed = cs.Exposed + 1 };
                }
                s = s with { FromPool = s.FromPool + 1 };
            }
        }
        if (corner && phase == 2 && s.Visits / 12 % 2 == 0)
        {
            var options = projectedPool.Where(t => t.Entry.P == p).ToArray();
            if (options.Length > 0)
            {
                seed = options[rng.Next(options.Length)].Entry.Terms.ToArray();
                fromProjection = true;
                cs = cs with { ProjectionStarts = cs.ProjectionStarts + 1 };
                s = s with { FromPool = s.FromPool + 1 };
            }
        }
        if (seed == null && s.Method != "bridge" && (phase == 0 || phase == 3 || phase == 5))
        {
            var sources = plan.Pivots.Motion.Pool.Where(t => t.P == p).ToArray();
            int[]? fresh;
            if (sources.Length > 0 && rng.Next(4) == 0)
            {
                fresh = sources[rng.Next(sources.Length)].Terms;
                s = s with { MotionSeeds = s.MotionSeeds + 1 };
            }
            else
            {
                var (f, divisor) = EndpointSource(ref plan, history, rng);
                fresh = FieldPoint(f, divisor, p, out _);
            }
            if (fresh is { } exact)
            {
                if (FieldResidual(exact, p).Any(v => v != 0))
                    throw new InvalidDataException("Bad 48 control");
                int off = rng.Next(48) * 48;
                seed = [.. exact.AsSpan(0, off), .. exact.AsSpan(off + 48)];
                s = s with { Fresh = s.Fresh + 1 };
            }
        }
        FullEntry? poolEntry = null;
        if (seed == null && eligible.Length > 0 && phase != 1 && (s.Method != "bridge" || phase % 2 == 0))
        {
            var freshPool = eligible.Where(v => v.Truncated != true).ToArray();
            var options = freshPool.Length > 0 && rng.Next(8) != 0 ? freshPool : eligible;
            poolEntry = options[rng.Next(options.Length)];
            seed = poolEntry.Terms.ToArray();
            s = s with { FromPool = s.FromPool + 1 };
        }
        if (seed == null)
        {
            int j = slot % 2 + 2 * rng.Next(2);
            var parent = s.Method == "bridge" ? plan.Repair.Leaders[j] : plan.Repair.Mobile[j] ?? plan.Repair.Leaders[j];
            if (parent != null)
            {
                seed = [.. parent.Fixed, .. parent.Terms];
                s = s with { FromRepair = s.FromRepair + 1 };
            }
        }
        int[]? proof = null;
        if (seed == null)
            s = s with { Skipped = s.Skipped + 1 };
        else
        {
            int n = Math.Min(256, count) & ~1;
            int axis = 0, index = 0, filled = 0;
            var locks = new byte[2256];
            bool bridge = s.Method == "bridge" && SeedBridge(seed, p, rng, locks, out axis, out index);
            if (bridge)
                s = s with { BridgeSeeds = s.BridgeSeeds + 1 };
            else if (!corner)
                locks = ExpandLocks(LockBases(seed, p, rng, out filled));
            if (filled > 0)
                s = s with { LiftedSeeds = s.LiftedSeeds + 1 };
            var target = Array.ConvertAll(Formulas.Target(4), v => (byte)v);
            var error = FieldResidual(seed, p);
            var weights = Enumerable.Repeat((byte)1, 4096).ToArray();
            var wrong = Enumerable.Range(0, 4096).Where(i => error[i] != 0).ToArray();
            if (s.Method == "weighted")
            {
                Array.Clear(locks);
                foreach (int i in wrong)
                    weights[i] = (byte)(3 + rng.Next(6));
                for (int i = 0; i < 4096; i++)
                    if (target[i] != 0)
                        weights[i] = Math.Max(weights[i], (byte)3);
            }
            bool matched = witness != null;
            var changing = Enumerable.Range(0, 141).Where(i => locks.AsSpan(i * 16, 16).Contains((byte)0)).ToArray();
            var starts = new byte[2256 * n];
            var source = Array.ConvertAll(seed, x => (byte)x);
            bool explore = s.CoverPairs < 8192 || s.CoverGood > s.CoverBase || s.Visits / 6 % 8 == 0;
            var missing = corner && phase == 4 && explore && wrong.Length is > 0 and <= 9
                ? wrong.Where(i => target[i] != 0 && !Enumerable.Range(0, 47).Any(t =>
                    source[t * 48 + (i >> 8)] * source[t * 48 + 16 + (i >> 4 & 15)] * source[t * 48 + 32 + (i & 15)] != 0)).ToArray()
                : Array.Empty<int>();
            bool fillMissing = missing.Length > 0 && n >= 4 && !matched;
            // Compare coupled changes with ordinary mutations on the same parent.
            // A rotation balances the three nonzero mutation depths across batches.
            double crossStart = timer.Elapsed.TotalMilliseconds;
            var moves = s.Method == "basis" && wrong.Length is > 0 and <= 24 && n >= 32 ?
                RankCrossChange.Choices(seed, error, wrong, p, locks, rng, 24) : null;
            bool crossed = moves is { Count: > 0 };
            int rotation = crossed ? rng.Next(3) : 0;
            bool Coupled(int i) => crossed && i % 8 >= 2 && ((i / 8 + rotation) % 3 == (i % 8) / 2 - 1);
            IndependentPair[] pairs = [];
            if (crossed && poolEntry != null)
            {
                if (!DirectionMenus.TryGetValue(poolEntry, out var menu))
                {
                    menu = IndependentChanges(source, error, p);
                    DirectionMenus.Add(poolEntry, menu);
                    s = s with { DirMenus = s.DirMenus + 1 };
                }
                pairs = AvailableChanges(menu, locks);
                if (pairs.Length > 0)
                    s = s with { DirBatches = s.DirBatches + 1 };
            }
            bool Independent(int i) => pairs.Length > 0 && i % 8 >= 2 && (i / 8 + rotation + 1) % 3 == (i % 8) / 2 - 1;
            byte[] second = p == 3 && pairs.Length > 0 ? new byte[n] : [];
            int matchedPairs = 0;
            if (fillMissing)
                SeedCoverage(source, starts, p, wrong, missing, rng);
            else
                for (int i = 0; i < n; i += 2)
                {
                    var lane = starts.AsSpan(i * 2256, 2256);
                    if (second.Length != 0 && second[i] != 0)
                        continue;
                    source.CopyTo(lane);
                    int changes = (i % 8) switch { 0 => 0, 2 => 3, 4 => 8, _ => 18 };
                    if (Independent(i))
                    {
                        var pick = pairs[rng.Next(pairs.Length)];
                        RankCrossChange.Apply(lane, pick.First, p);
                        RankCrossChange.Apply(lane, pick.Second, p);
                        // Match adjacent groups on the parent, basis, moves and sweep count.
                        if (second.Length != 0 && i % 16 < 8 && i - i % 16 + 16 <= n)
                        {
                            int otherPair = i - i % 16 + 10 + 2 * ((i / 8 + rotation + 2) % 3);
                            var next = starts.AsSpan(otherPair * 2256, 2256);
                            lane.CopyTo(next);
                            if (RankSecondLeg.Apply(next, pick.First, pick.Second, wrong, locks, p, rng))
                            {
                                matchedPairs++;
                                second[i] = second[i + 1] = 1;
                                second[otherPair] = second[otherPair + 1] = 2;
                            }
                        }
                        changes = rng.Next(4) == 0 ? 2 : 0;
                    }
                    else if (Coupled(i))
                    {
                        var choice = moves![rng.Next(moves.Count)];
                        RankCrossChange.Apply(lane, choice, p);
                        if (moves.Count > 1)
                            RankCrossChange.Apply(lane, moves[rng.Next(moves.Count)], p);
                        changes = rng.Next(4) == 0 ? 2 : 0;
                    }
                    for (int j = 0; j < changes; j++)
                    {
                        int leg = changing[rng.Next(changing.Length)];
                        int k = wrong.Length == 0 || j % 3 == 2 ? rng.Next(16) : wrong[rng.Next(wrong.Length)] >> (8 - 4 * (leg % 3)) & 15;
                        if (locks[leg * 16 + k] != 0)
                            continue;
                        lane[leg * 16 + k] = (byte)((lane[leg * 16 + k] + rng.Next(1, p)) % p);
                    }
                    var other = starts.AsSpan((i + 1) * 2256, 2256);
                    if (second.Length != 0 && second[i] != 0)
                    {
                        int j = i - i % 16 + 10 + 2 * ((i / 8 + rotation + 2) % 3);
                        var next = starts.AsSpan(j * 2256, 2256);
                        if (rng.Next(2) == 0)
                        {
                            lane.CopyTo(other);
                            next.CopyTo(lane);
                            other.CopyTo(next);
                            second[i] = second[i + 1] = 2;
                            second[j] = second[j + 1] = 1;
                        }
                        next.CopyTo(starts.AsSpan((j + 1) * 2256, 2256));
                    }
                    lane.CopyTo(other);
                }
            // Keep the unmodified pair and the existing paired comparisons.
            // Replace repeated zero-depth starts by coordinated updates on two legs.
            int sparseCount = 0;
            bool useGrid = false;
            if (poolEntry != null && s.Method == "basis" && n >= 32 && wrong.Length is > 0 and <= 12)
            {
                double mark = timer.Elapsed.TotalMilliseconds;
                if (!SparseMenus.TryGetValue(poolEntry, out var basisMoves))
                {
                    basisMoves = RankSparseBatch.Build(source, p, 24, new Random(rng.Next()));
                    SparseMenus.Add(poolEntry, basisMoves);
                    s = s with { SparseMenus = s.SparseMenus + 1 };
                }
                if (basisMoves.Length > 0)
                {
                    RankSparseGrid.Move[] picks = [];
                    if (p is 3 or 5 && s.SparseBatches % 4 != 0)
                    {
                        picks = SparseMoveGrids.GetValue(poolEntry, _ => RankSparseGrid.Best(basisMoves, p, error, wrong, rng, 192));
                        useGrid = picks.Length > 0;
                    }
                    int first = useGrid ? rng.Next(picks.Length) : 0;
                    for (int i = 8; i < n; i += 8)
                    {
                        var state = starts.AsSpan(2256 * i, 2256);
                        source.CopyTo(state);
                        int delta;
                        if (useGrid)
                        {
                            var m = picks[(first + i / 8 - 1) % picks.Length];
                            delta = RankSparseBatch.Apply(state, basisMoves[m.Id], p, m.X, m.Y, m.U, m.V, error);
                            if (delta != m.Cost)
                                throw new InvalidDataException("Sparse grid score mismatch");
                        }
                        else
                            delta = RankSparseBatch.Draw(state, basisMoves, p, error, wrong, rng);
                        if (i == 8 && RankSpanProjection.Wrong(Array.ConvertAll(state.ToArray(), v => (int)v), p) != wrong.Length + delta)
                            throw new InvalidDataException("Sparse update mismatch");
                        state.CopyTo(starts.AsSpan(2256 * (i + 1), 2256));
                        sparseCount += 2;
                    }
                    s = s with { SparseBatches = s.SparseBatches + 1, SparseLanes = s.SparseLanes + sparseCount };
                    if (useGrid)
                        s = s with { GridBatches = s.GridBatches + 1, GridLanes = s.GridLanes + sparseCount };
                }
                s = s with { SparseMs = s.SparseMs + timer.Elapsed.TotalMilliseconds - mark };
            }
            if (matchedPairs > 0)
                s = s with { SecondPairs = s.SecondPairs + matchedPairs };
            if (crossed)
                s = s with { CrossBatches = s.CrossBatches + 1, CrossMs = s.CrossMs + timer.Elapsed.TotalMilliseconds - crossStart };
            int[] scores;
            int[] bad = corner ? new int[n] : [];
            int[]? modes = null;
            if (corner)
            {
                CornerScores(target, starts, p, 4, (uint)rng.Next(), locks, weights, 128, bad, matched || fillMissing);
                // The watched treatment performs another sweep, invalidating the ranks.
                if (!matched && (cs.ModeBatches < 256 || 32 * cs.ModeNew >= cs.ModeBatches || s.Visits / 12 % 4 == 0))
                    modes = new int[n];
                scores = RankedCorners(target, starts, p, 4, (uint)rng.Next(), locks, weights, cs.LastBonus, bad, matched || fillMissing, modes);
                if (fillMissing)
                {
                    if (!starts.AsSpan(0, 2256).SequenceEqual(starts.AsSpan(2256, 2256)))
                        throw new InvalidDataException("Unequal coverage controls");
                    int Count(int side, int threshold) => Enumerable.Range(1, n / 2 - 1).Count(k => bad[2 * k + side] == 0 && scores[2 * k + side] <= threshold);
                    s = s with
                    {
                        CoverPairs = s.CoverPairs + n / 2 - 1,
                        CoverGood = s.CoverGood + Count(1, 64),
                        CoverBase = s.CoverBase + Count(0, 64),
                        CoverLow = s.CoverLow + Count(1, 16),
                        CoverLowBase = s.CoverLowBase + Count(0, 16),
                        CoverHits = s.CoverHits + scores.Count(v => v == 0)
                    };
                }
                if (matched)
                {
                    scores = WatchedScores(seed, target, starts, (uint)rng.Next(), -4, bad, out int[] costs);
                    cs = cs with
                    {
                        WatchPairs = cs.WatchPairs + n / 2,
                        WatchTrial = cs.WatchTrial + Enumerable.Range(0, n / 2).Sum(j => costs[2 * j + 1]),
                        WatchControl = cs.WatchControl + Enumerable.Range(0, n / 2).Sum(j => costs[2 * j]),
                        WatchTrialErrors = cs.WatchTrialErrors + Enumerable.Range(0, n / 2).Sum(j => scores[2 * j + 1]),
                        WatchControlErrors = cs.WatchControlErrors + Enumerable.Range(0, n / 2).Sum(j => scores[2 * j])
                    };
                }
                long better = 0, worse = 0, together = 0, left = 0, right = 0;
                for (int j = 0; j < n; j += 2)
                {
                    if (bad[j + 1] < bad[j])
                    {
                        better++;
                        if (scores[j + 1] <= scores[j])
                            together++;
                    }
                    if (bad[j + 1] > bad[j])
                        worse++;
                    if (bad[j + 1] == 0)
                        left++;
                    if (bad[j] == 0)
                        right++;
                }
                if (matched)
                {
                    long lower = 0, higher = 0;
                    for (int j = 0; j < n; j += 2)
                    {
                        if (scores[j + 1] < scores[j])
                            lower++;
                        if (scores[j + 1] > scores[j])
                            higher++;
                    }
                    // Compare one best intact nonzero finalist per side.
                    int[] penalty = new int[2];
                    DirectionAudit? Finalist(int side)
                    {
                        foreach (int i in Enumerable.Range(0, n / 2).Select(t => 2 * t + side).Where(i => bad[i] == 0).OrderBy(i => scores[i]).Take(6))
                        {
                            var f = Array.ConvertAll(starts[(i * 2256)..(i * 2256 + 2256)], v => (int)v);
                            var e = FieldResidual(f, p);
                            if (HasProducts(f) && !SingleDefect(e, p) && FullImage(e, p))
                            {
                                penalty[side] = RankPenalty(f, witnesses);
                                return AuditSupports(f);
                            }
                        }
                        return null;
                    }
                    var c0 = Finalist(0);
                    var c1 = Finalist(1);
                    bool pair = c0 != null && c1 != null;
                    if (pair)
                        cs = cs with
                        {
                            WatchFinals = cs.WatchFinals + 1,
                            WatchWins = cs.WatchWins + (c1!.Violations < c0!.Violations ? 1 : 0),
                            WatchLosses = cs.WatchLosses + (c1.Violations > c0.Violations ? 1 : 0),
                            WatchTrialRank = cs.WatchTrialRank + penalty[1],
                            WatchControlRank = cs.WatchControlRank + penalty[0]
                        };
                    cs = cs with
                    {
                        Matched = cs.Matched + n / 2,
                        Lower = cs.Lower + lower,
                        Higher = cs.Higher + higher,
                        TrialPass = cs.TrialPass + left,
                        ControlPass = cs.ControlPass + right,
                        TrialErrors = cs.TrialErrors + Enumerable.Range(0, n / 2).Sum(t => scores[2 * t + 1]),
                        ControlErrors = cs.ControlErrors + Enumerable.Range(0, n / 2).Sum(t => scores[2 * t]),
                        DirectionPairs = cs.DirectionPairs + (pair ? 1 : 0),
                        RankWins = cs.RankWins + (pair && penalty[1] < penalty[0] ? 1 : 0),
                        RankLosses = cs.RankLosses + (pair && penalty[1] > penalty[0] ? 1 : 0),
                        Penalty = cs.Penalty + (pair ? penalty[1] : 0),
                        ControlPenalty = cs.ControlPenalty + (pair ? penalty[0] : 0),
                        DirectionWins = cs.DirectionWins + (pair && c1!.Violations < c0!.Violations ? 1 : 0),
                        DirectionLosses = cs.DirectionLosses + (pair && c1!.Violations > c0!.Violations ? 1 : 0)
                    };
                }
                cs = cs with
                {
                    Pairs = cs.Pairs + n / 2,
                    Wins = cs.Wins + better,
                    Losses = cs.Losses + worse,
                    JointGains = cs.JointGains + together,
                    TrialIntact = cs.TrialIntact + left,
                    ControlIntact = cs.ControlIntact + right
                };
            }
            else
                scores = FullScores(target, starts, p, 4, (uint)rng.Next(), locks, weights);
            int wins = 0, losses = 0;
            for (int j = 0; j < n; j += 2)
            {
                if (scores[j + 1] < scores[j])
                    wins++;
                if (scores[j + 1] > scores[j])
                    losses++;
            }
            s = s with { Pairs = s.Pairs + n / 2, Wins = s.Wins + wins, Losses = s.Losses + losses };
            // A separate matched pair keeps the ordinary corner treatment unchanged.
            int originalCount = n;
            bool gauge = corner && p == 5 && phase is 3 or 5 &&
                (cs.GaugeAttempts < 256 || cs.GaugeWins > cs.GaugeLosses && cs.GaugeErrors <= cs.GaugeControlErrors || s.Visits / 12 % 8 == 0);
            if (gauge || corner && phase is 1 or 2 &&
               (cs.SpanEligible < 128 || cs.SpanBetter > cs.SpanWorse && cs.SpanEligibleErrors <= 1.15 * cs.SpanEligibleControlErrors ||
                s.Visits / 12 % 8 == 0))
            {
                double before = timer.Elapsed.TotalMilliseconds;
                int changed;
                var projected = gauge ? RankGauge47.Reduce(seed, p, rng, 12, true, out changed) :
                    RankSpanProjection.Improve(seed, p, rng, out changed);
                if (changed == 0)
                    projected = null;
                if (projected != null)
                {
                    byte[] pair = [.. source, .. Array.ConvertAll(projected, v => (byte)v)];
                    int[] invalid = new int[2], loss = new int[2];
                    if (RankSpanProjection.Wrong(projected, p) == 0)
                    {
                        invalid[0] = SingularCorners(error, p);
                        loss[0] = wrong.Length;
                    }
                    else
                    {
                        CornerScores(target, pair, p, 4, (uint)rng.Next(), locks, weights, 128, invalid, true);
                        loss = CornerScores(target, pair, p, 4, (uint)rng.Next(), locks, weights, cs.LastBonus, invalid, true);
                    }
                    cs = MeasureProjection(cs, pair, loss, p, changed, gauge);
                    starts = [.. starts, .. pair];
                    scores = [.. scores, .. loss];
                    bad = [.. bad, .. invalid];
                    s = s with { Pairs = s.Pairs + 1 };
                    n += 2;
                }
                double elapsed = timer.Elapsed.TotalMilliseconds - before;
                cs = gauge ? cs with { GaugeAttempts = cs.GaugeAttempts + 1, GaugeMs = cs.GaugeMs + elapsed } :
                    cs with { SpanAttempts = cs.SpanAttempts + 1, SpanMs = cs.SpanMs + elapsed };
            }
            long prior = s.Records;
            var seen = new HashSet<string>();
            var shortlist = Enumerable.Range(0, n).Where(i => scores[i] == 0).Concat(
                Enumerable.Range(0, 2).SelectMany(side => Enumerable.Range(0, n / 2).Select(i => 2 * i + side).OrderBy(i => scores[i]).Take(6)));
            if (corner)
                shortlist = shortlist.Concat(Enumerable.Range(0, 2).SelectMany(side => Enumerable.Range(0, n / 2)
                .Select(i => 2 * i + side).Where(i => bad[i] == 0).OrderBy(i => scores[i]).Take(6)));
            var extra = new List<int>();
            if (modes != null)
            {
                cs = cs with
                {
                    ModeBatches = cs.ModeBatches + 1,
                    ModeCount = cs.ModeCount + originalCount,
                    ModeUnits = cs.ModeUnits + modes.Count(m => ModeSum(m) == 3)
                };
                for (int side = 0; side < 2; side++)
                {
                    var ids = Enumerable.Range(0, originalCount / 2).Select(j => 2 * j + side).OrderBy(i => scores[i]).ToArray();
                    extra.AddRange(ids.Where(i => ModeSum(modes[i]) == 3).TakeLast(1));
                    var nonunit = ids.Where(i => ModeSum(modes[i]) > 3).ToArray();
                    if (nonunit.Length == 0)
                        continue;
                    var best = nonunit.OrderBy(i => ModeSum(modes[i])).Take(3).ToArray();
                    cs = cs with
                    {
                        ModeGain = cs.ModeGain + ModeSum(modes[nonunit[0]]) - ModeSum(modes[best[0]]),
                        ModeCost = cs.ModeCost + scores[best[0]] - scores[nonunit[0]]
                    };
                    extra.AddRange(best);
                }
            }
            int sparsePick = -1, clearPick = -1;
            if (sparseCount > 0)
            {
                double mark = timer.Elapsed.TotalMilliseconds;
                var spans = CrossSpans(source, p);
                foreach (int i in Enumerable.Range(8, originalCount - 8).Where(i => i % 8 < 2 && scores[i] <= wrong.Length + 8)
                    .OrderBy(i => scores[i]).Take(8))
                {
                    s = s with { SparseChecks = s.SparseChecks + 1, GridChecks = s.GridChecks + (useGrid ? 1 : 0) };
                    var state = starts.AsSpan(i * 2256, 2256);
                    if (!RankSecondLeg.ChangedTwice(source, state, p) || !TwoDirections(spans, source, state, p) ||
                        !RankSparseBatch.Far(source, state, p))
                        continue;
                    s = s with
                    {
                        SparseFar = s.SparseFar + 1,
                        SparseBest = Math.Min(s.SparseBest, scores[i]),
                        SparseClose = s.SparseClose + (scores[i] <= wrong.Length + 4 ? 1 : 0),
                        SparseTies = s.SparseTies + (scores[i] <= wrong.Length ? 1 : 0)
                    };
                    if (useGrid)
                        s = s with
                        {
                            GridFar = s.GridFar + 1,
                            GridBest = Math.Min(s.GridBest, scores[i]),
                            GridClose = s.GridClose + (scores[i] <= wrong.Length + 4 ? 1 : 0),
                            GridTies = s.GridTies + (scores[i] <= wrong.Length ? 1 : 0)
                        };
                    bool clear = EntrySupport(state);
                    s = s with
                    {
                        SparseRowTests = s.SparseRowTests + 1,
                        SparseRowPass = s.SparseRowPass + (clear ? 1 : 0),
                        GridRowPass = s.GridRowPass + (clear && useGrid ? 1 : 0),
                        SparseRowTies = s.SparseRowTies + (clear && scores[i] <= wrong.Length ? 1 : 0)
                    };
                    if (clear && clearPick < 0)
                        clearPick = i;
                    if (sparsePick < 0)
                    {
                        extra.Add(i);
                        sparsePick = i;
                    }
                }
                if (clearPick >= 0 && clearPick != sparsePick)
                {
                    extra.Add(clearPick);
                    if (scores[clearPick] == scores[sparsePick])
                        sparsePick = clearPick;
                }
                s = s with { SparseMs = s.SparseMs + timer.Elapsed.TotalMilliseconds - mark };
            }
            if (crossed)
            {
                double auditStart = timer.Elapsed.TotalMilliseconds;
                int dir = 0, nearDir = 0, betterDir = 0;
                int countCross = 0, countBase = 0, nearCross = 0, nearBase = 0, betterCross = 0, betterBase = 0;
                for (int i = 0; i < originalCount; i++)
                {
                    if (i % 8 < 2)
                        continue;
                    if (Independent(i))
                    {
                        dir++;
                        if (scores[i] <= wrong.Length + 2)
                            nearDir++;
                        if (scores[i] < wrong.Length)
                            betterDir++;
                        continue;
                    }
                    bool trial = Coupled(i);
                    if (trial)
                        countCross++;
                    else
                        countBase++;
                    if (scores[i] <= wrong.Length + 2)
                    { if (trial) nearCross++; else nearBase++; }
                    if (scores[i] < wrong.Length)
                    { if (trial) betterCross++; else betterBase++; }
                }
                s = s with
                {
                    DirSamples = s.DirSamples + dir,
                    DirNear = s.DirNear + nearDir,
                    DirBetter = s.DirBetter + betterDir,
                    CrossSamples = s.CrossSamples + countCross,
                    BaseSamples = s.BaseSamples + countBase,
                    CrossNear = s.CrossNear + nearCross,
                    BaseNear = s.BaseNear + nearBase,
                    CrossBetter = s.CrossBetter + betterCross,
                    BaseBetter = s.BaseBetter + betterBase
                };
                if (s.CrossBatches % 16 == 1)
                {
                    var spans = CrossSpans(source, p);
                    int outside = 0, ordinaryOutside = 0, kept = 0, ordinaryKept = 0;
                    for (int i = 0; i < originalCount; i++)
                    {
                        if (i % 8 < 2 || Independent(i) || scores[i] > wrong.Length + 2)
                            continue;
                        var item = starts.AsSpan(i * 2256, 2256);
                        if (!CrossOutsideAll(spans, source, item, p))
                            continue;
                        if (Coupled(i))
                        {
                            outside++;
                            if (scores[i] <= wrong.Length)
                                kept++;
                        }
                        else
                        {
                            ordinaryOutside++;
                            if (scores[i] <= wrong.Length)
                                ordinaryKept++;
                        }
                        if ((Coupled(i) ? outside : ordinaryOutside) <= 2)
                            extra.Add(i);
                    }
                    s = s with
                    {
                        CrossAudits = s.CrossAudits + 1,
                        CrossOutside = s.CrossOutside + outside,
                        BaseOutside = s.BaseOutside + ordinaryOutside,
                        CrossKept = s.CrossKept + kept,
                        BaseKept = s.BaseKept + ordinaryKept
                    };
                }
                // Equal-parent comparison. Count each byte-distinct state once per arm and batch.
                if (pairs.Length > 0 && s.DirBatches % 4 == 1)
                {
                    var spans = CrossSpans(source, p);
                    int[] samples = new int[3], hits = new int[3], tight = new int[3], best = [s.DirBest, s.DirCrossBest, s.DirBaseBest];
                    var unique = new HashSet<(int, string)>();
                    int[] good2 = new int[3], tight2 = new int[3], tie2 = new int[3], best2 = [4097, s.SameBest, s.SecondBest];
                    for (int i = 0; i < originalCount; i++)
                    {
                        if (i % 8 < 2)
                            continue;
                        int group = Independent(i) ? 0 : Coupled(i) ? 1 : 2;
                        samples[group]++;
                        if (scores[i] > wrong.Length + 4)
                            continue;
                        var item = starts.AsSpan(i * 2256, 2256);
                        if (item.SequenceEqual(source))
                            continue;
                        var hash = Convert.ToHexString(SHA256.HashData(item));
                        int arm2 = second.Length == 0 ? 0 : second[i];
                        bool fresh = unique.Add((group, hash));
                        bool fresh2 = arm2 > 0 && unique.Add((3 + arm2, hash));
                        if (!(fresh || fresh2) || !TwoDirections(spans, source, item, p))
                            continue;
                        if (fresh2 && RankSecondLeg.ChangedTwice(source, item, p))
                        {
                            if (++good2[arm2] <= 2)
                                extra.Add(i);
                            if (scores[i] <= wrong.Length + 2)
                                tight2[arm2]++;
                            if (scores[i] <= wrong.Length)
                                tie2[arm2]++;
                            best2[arm2] = Math.Min(best2[arm2], scores[i]);
                        }
                        if (!fresh)
                            continue;
                        if (++hits[group] <= 2)
                            extra.Add(i);
                        if (scores[i] <= wrong.Length + 2)
                            tight[group]++;
                        best[group] = Math.Min(best[group], scores[i]);
                    }
                    s = s with
                    {
                        SecondChecked = s.SecondChecked + 2 * matchedPairs,
                        SameGood = s.SameGood + good2[1],
                        SecondGood = s.SecondGood + good2[2],
                        SameTight = s.SameTight + tight2[1],
                        SecondTight = s.SecondTight + tight2[2],
                        SameTie = s.SameTie + tie2[1],
                        SecondTie = s.SecondTie + tie2[2],
                        SameBest = best2[1],
                        SecondBest = best2[2]
                    };
                    s = s with
                    {
                        DirAudits = s.DirAudits + 1,
                        DirChecked = s.DirChecked + samples[0],
                        DirCrossChecked = s.DirCrossChecked + samples[1],
                        DirBaseChecked = s.DirBaseChecked + samples[2],
                        DirGood = s.DirGood + hits[0],
                        DirCrossGood = s.DirCrossGood + hits[1],
                        DirBaseGood = s.DirBaseGood + hits[2],
                        DirTight = s.DirTight + tight[0],
                        DirCrossTight = s.DirCrossTight + tight[1],
                        DirBaseTight = s.DirBaseTight + tight[2],
                        DirBest = best[0],
                        DirCrossBest = best[1],
                        DirBaseBest = best[2]
                    };
                }
                // Leave matched scores intact. Rotate the target gap to include candidates
                // which have more room for a two-coordinate improvement.
                if (pairs.Length > 0 && sparsePick >= 0 && scores[sparsePick] > 0 && s.SparseBatches % 3 != 0)
                {
                    long priorWins = s.PolishWins, priorTrials = s.PolishTrials;
                    var item = starts.AsSpan(2256 * sparsePick, 2256).ToArray();
                    proof = PolishPair(item, scores[sparsePick], source, CrossSpans(source, p), p, wrong.Length, ref s, projectedPool,
                        ref plan, ref completion, ref identities);
                    s = s with
                    {
                        SparsePolish = s.SparsePolish + (s.PolishTrials - priorTrials),
                        SparseWins = s.SparseWins + s.PolishWins - priorWins
                    };
                    if (useGrid)
                        s = s with { GridPolish = s.GridPolish + (s.PolishTrials - priorTrials), GridWins = s.GridWins + s.PolishWins - priorWins };
                }
                else if (pairs.Length > 0 && p is 3 or 5)
                {
                    int goal = wrong.Length + ((s.DirBatches % 4) switch { 0 => 3, 1 => 5, 2 => 6, _ => 7 });
                    ModularRows[]? spans = null;
                    foreach (int i in Enumerable.Range(0, originalCount)
                        .Where(i => Independent(i) && scores[i] > 0 && scores[i] <= wrong.Length + 8)
                        .OrderBy(i => Math.Abs(scores[i] - goal)))
                    {
                        var item = starts.AsSpan(i * 2256, 2256);
                        if (!RankSecondLeg.ChangedTwice(source, item, p))
                            continue;
                        spans ??= CrossSpans(source, p);
                        if (!TwoDirections(spans, source, item, p))
                            continue;
                        proof = PolishPair(item.ToArray(), scores[i], source, spans, p, wrong.Length, ref s, projectedPool,
                            ref plan, ref completion, ref identities);
                        break;
                    }
                }
                s = s with { CrossMs = s.CrossMs + timer.Elapsed.TotalMilliseconds - auditStart };
            }
            bool offered = false, compact = false;
            var ordinary = shortlist.Concat(Enumerable.Range(originalCount, n - originalCount)).Distinct().ToArray();
            foreach (int i in ordinary.Concat(extra.Except(ordinary)))
            {
                if (proof != null)
                    break;
                bool variant = (i & 1) != 0;
                var bytes = starts.AsSpan(i * 2256, 2256);
                if (!seen.Add((variant ? "1" : "0") + Convert.ToHexString(SHA256.HashData(bytes))))
                    continue;
                int[] full = Array.ConvertAll(bytes.ToArray(), x => (int)x);
                var residual = FieldResidual(full, p);
                int score = CountNonzero(residual);
                if (!ordinary.Contains(i))
                    cs = cs with { ModeExtra = cs.ModeExtra + 1 };
                if (corner && SingularCorners(residual, p) != bad[i])
                    throw new InvalidDataException("Mismatched projected blocks");
                if (variant && bridge)
                {
                    int leak = BridgeLeak(residual, axis, index);
                    s = s with { BridgeChecks = s.BridgeChecks + 1, Leakage = Math.Min(leak, s.Leakage) };
                    if (s.BridgeChecks % 8 == 1 || leak == 0)
                    {
                        int d = SliceDeficit(full, p, axis);
                        s = s with { Deficit = Math.Min(d, s.Deficit), Improvements = s.Improvements + (d < s.Deficit ? 1 : 0) };
                        if (d == 0 && score > 0)
                        {
                            var fixedPoint = CompleteAxis(full, residual, p, axis) ?? throw new Exception("Bridge span mismatch");
                            full = fixedPoint;
                            score = 0;
                            s = s with { AxisTests = s.AxisTests + 1, AxisHits = s.AxisHits + 1 };
                        }
                    }
                }
                if (scores[i] != CountNonzero(residual))
                    throw new InvalidDataException("Bad CUDA free score");
                s = variant ? s with { TrialChecked = s.TrialChecked + 1 } : s with { ControlChecked = s.ControlChecked + 1 };
                if (score != 0 && SingleDefect(residual, p) && HasProducts(full))
                {
                    int[]? repair = null;
                    for (int a = 0; a < 3 && repair == null; a++)
                        repair = CompleteAxis(full, residual, p, a);
                    s = s with { UnitTests = s.UnitTests + 1, UnitHits = s.UnitHits + (repair == null ? 0 : 1) };
                    if (repair != null)
                    {
                        full = repair;
                        score = 0;
                    }
                }
                if (score != 0)
                {
                    if (!HasProducts(full))
                    {
                        s = s with { Empty = s.Empty + 1 };
                        continue;
                    }
                    if (SingleDefect(residual, p))
                    {
                        s = variant ? s with { TrialUnits = s.TrialUnits + 1 } : s with { ControlUnits = s.ControlUnits + 1 };
                        if (modes != null && i < originalCount && !offered &&
                            (cs.UnitOffers < 128 || cs.UnitNovel * 16 >= cs.UnitOffers || cs.ModeBatches % 8 == 0))
                        {
                            offered = true;
                            long before = completion.Distinct;
                            proof = CompleteDefect(ref plan, new(p, full, score, ErrorKey(residual)), rng, ref completion, ref identities);
                            cs = cs with { UnitOffers = cs.UnitOffers + 1, UnitNovel = cs.UnitNovel + completion.Distinct - before };
                            if (proof != null)
                                break;
                        }
                        continue;
                    }
                    if (!FullImage(residual, p))
                    {
                        s = variant ? s with { TrialDropped = s.TrialDropped + 1 } : s with { ControlDropped = s.ControlDropped + 1 };
                        continue;
                    }
                    bool record = score < (variant ? s.TrialBest : s.ControlBest);
                    s = variant ? s with { TrialEligible = s.TrialEligible + 1, TrialBest = Math.Min(score, s.TrialBest) } :
                        s with { ControlEligible = s.ControlEligible + 1, ControlBest = Math.Min(score, s.ControlBest) };
                    if (record)
                        s = s with { Records = s.Records + 1 };
                    string key = ErrorKey(residual);
                    if ((i >= originalCount || modes != null && extra.Contains(i)) &&
                        SaveProjection(projectedPool, new(p, full, score, key), i < originalCount ? modes![i] : CpuModes(residual, p)))
                        cs = cs with { ProjectionSaves = cs.ProjectionSaves + 1 };
                    if (modes != null && i < originalCount && !compact && extra.Contains(i))
                    {
                        int m = modes[i];
                        if (RankSmallTensor.Fits([m & 31, m >> 5 & 31, m >> 10]))
                        {
                            compact = true;
                            long before = completion.Distinct;
                            proof = CompleteDefect(ref plan, new(p, full, score, key), rng, ref completion, ref identities);
                            cs = cs with { ModeFits = cs.ModeFits + 1, ModeNew = cs.ModeNew + completion.Distinct - before };
                            if (proof != null)
                                break;
                        }
                    }
                    bool newIntact = false;
                    if (corner && bad[i] == 0 && i < originalCount)
                    {
                        cs = variant ? cs with { TrialValid = cs.TrialValid + 1, TrialBest = Math.Min(score, cs.TrialBest) } :
                            cs with { ControlValid = cs.ControlValid + 1, ControlBest = Math.Min(score, cs.ControlBest) };
                        bool supported = RankDirection.Find(full, p) == null;
                        cs = cs with
                        {
                            SupportChecks = cs.SupportChecks + 1,
                            SupportPass = cs.SupportPass + (supported ? 1 : 0),
                            TrialSupported = variant && supported ? Math.Min(score, cs.TrialSupported) : cs.TrialSupported,
                            ControlSupported = !variant && supported ? Math.Min(score, cs.ControlSupported) : cs.ControlSupported
                        };
                        // Separate budgets keep both low-support witnesses and supported parents.
                        var group = intact.Where(x => x.P == p && x.Supported == supported).OrderByDescending(x => x.Errors).ToArray();
                        var same = intact.FirstOrDefault(x => x.P == p && x.Key == key);
                        var old = group.Length >= (supported ? 4 : 2) ? group[0] : null;
                        bool competitive = old == null || score <= old.Errors;
                        DirectionAudit? audit = null;
                        if (supported && p == 3 && (same == null || !same.Supported))
                        {
                            audit = AuditSupports(full);
                            if (audit.Gap != 0)
                            {
                                RankWitness test = new(audit.Axis, audit.Id);
                                if (!witnesses.Contains(test))
                                {
                                    if (witnesses.Count == 48)
                                        witnesses.RemoveAt(0);
                                    witnesses.Add(test);
                                }
                            }
                            if (audit.RankOne != 0)
                                throw new InvalidDataException("Inconsistent support sieve");
                            cs = cs with
                            {
                                Audits = cs.Audits + 1,
                                Passed = cs.Passed + (audit.Gap == 0 ? 1 : 0),
                                Fewest = Math.Min(cs.Fewest, audit.Violations),
                                SmallestGap = Math.Min(cs.SmallestGap, audit.Gap)
                            };
                            // Retain two lowest Hamming scores and two entries
                            // selected by the full ternary code audit.
                            if (group.Length >= 4)
                            {
                                var protectedPair = group.OrderBy(v => v.Errors).ThenBy(v => v.Audit?.Violations ?? int.MaxValue).Take(2).ToArray();
                                old = group.Except(protectedPair).MaxBy(v => v.Audit?.Violations ?? int.MaxValue);
                                competitive = score < protectedPair[1].Errors ||
                                    score <= Math.Max(64, protectedPair[1].Errors * 3) && audit.Violations < (old!.Audit?.Violations ?? int.MaxValue);
                            }
                        }
                        RankSampleAudit.Result? sample = null, confirmation = null;
                        RankSampleAudit.Coverage? coverage = null;
                        if (supported && p == 5 && (same == null || !same.Supported))
                        {
                            sample = RankSampleAudit.Measure(full, p, 4);
                            cs = cs with
                            {
                                SampleAudits = cs.SampleAudits + 1,
                                SampleTested = cs.SampleTested + sample.Tested,
                                SampleFailed = cs.SampleFailed + sample.Failed,
                                SampleClear = cs.SampleClear + (sample.Gap == 0 ? 1 : 0)
                            };
                            var low = group.OrderBy(v => v.Errors).ThenBy(v => v.Sample?.Gap ?? 17).Take(2).ToArray();
                            bool protect = group.Length < 4 || score < low[1].Errors;
                            bool promising = sample.Gap <= 1 || sample.Failed <= 32 || sample.Gap == 2 && sample.Failed <= 64;
                            bool within = score <= Math.Max(64, low.LastOrDefault()?.Errors * 3 ?? 0);
                            competitive = false;
                            if (protect || sample.Gap == 0 || within && promising)
                            {
                                confirmation = RankSampleAudit.Confirm(full);
                                cs = cs with
                                {
                                    Retested = cs.Retested + 1,
                                    RecheckTested = cs.RecheckTested + confirmation.Tested,
                                    RecheckFailed = cs.RecheckFailed + confirmation.Failed,
                                    GapRaised = cs.GapRaised + (confirmation.Gap > sample.Gap ? 1 : 0),
                                    RecheckClear = cs.RecheckClear + (confirmation.Gap == 0 && sample.Gap == 0 ? 1 : 0),
                                    ClearRejected = cs.ClearRejected + (confirmation.Gap > 0 && sample.Gap == 0 ? 1 : 0)
                                };
                                // The two passes need not see the same words. Either may expose a
                                // worse gap. Count encounters at equal effort, including rediscoveries.
                                static (int Gap, int Failures, int Errors) Quality(RankSampleAudit.Result first,
                                    RankSampleAudit.Result second, int errors) =>
                                    (Math.Max(first.Gap, second.Gap), first.Failed + second.Failed, errors);
                                if (group.Length >= 4)
                                    old = group.Except(low).MaxBy(v => Quality(v.Sample!, v.Confirmation!, v.Errors))!;
                                competitive = protect || (within || sample.Gap == 0 && confirmation.Gap == 0) &&
                                    Quality(sample, confirmation, score).CompareTo(Quality(old!.Sample!, old.Confirmation!, old.Errors)) < 0;
                                if (competitive)
                                {
                                    coverage = Cover(full);
                                    if (!protect && sample.Gap == 0 && confirmation.Gap == 0 &&
                                       (coverage.Failed != 0 || !coverage.Complete) && old?.Coverage is { Complete: true, Failed: 0 })
                                        competitive = false;
                                }
                            }
                        }
                        if (competitive && (same == null || supported && !same.Supported))
                        {
                            if (same != null)
                                intact.Remove(same);
                            if (old != null)
                                intact.Remove(old);
                            intact.Add(new(p, full, score, key, supported, audit, Sample: sample, Confirmation: confirmation, Coverage: coverage));
                            newIntact = true;
                            if (sample != null)
                                cs = cs with { SampleSaves = cs.SampleSaves + 1, RecheckSaved = cs.RecheckSaved + 1 };
                            cs = cs with { Admitted = cs.Admitted + 1, SupportSaves = cs.SupportSaves + (supported ? 1 : 0) };
                        }
                    }
                    bool duplicate = pool.Any(x => x.P == p && x.Key == key);
                    bool alternate = duplicate && !newIntact;
                    if (alternate)
                    {
                        s = s with { Duplicate = s.Duplicate + 1 };
                        if ((s.Duplicate & 15) != 0 || PivotKey(full, p) == PivotKey(pool.First(x => x.P == p && x.Key == key).Terms, p))
                            continue;
                        s = s with { AlternateSpans = s.AlternateSpans + 1 };
                    }
                    var groupPool = pool.Where(x => x.P == p).ToArray();
                    var worst = groupPool.OrderByDescending(x => x.Truncated == true).ThenByDescending(x => x.Errors).FirstOrDefault();
                    bool room = groupPool.Length < 12;
                    if (!room && score > Math.Max(worst!.Errors, worst.Truncated == true ? 24 : 0) && !record && !newIntact)
                        continue;
                    int[]? solved = null;
                    for (int a = 0; a < 3 && solved == null; a++)
                    {
                        s = s with { AxisTests = s.AxisTests + 1 };
                        solved = CompleteAxis(full, residual, p, a);
                    }
                    if (solved == null)
                    {
                        if (duplicate)
                            continue;
                        bool truncated = ShiftedTruncation(full, residual, p, archive);
                        if (truncated)
                            s = s with { Truncations = s.Truncations + 1 };
                        if (room || (truncated == worst!.Truncated ? score <= worst.Errors : !truncated))
                        {
                            if (!room)
                                pool.Remove(worst!);
                            pool.Add(new(p, full, score, key, Truncated: truncated));
                            s = s with { Admitted = s.Admitted + 1 };
                        }
                        continue;
                    }
                    s = s with { AxisHits = s.AxisHits + 1, AlternateHits = s.AlternateHits + (alternate ? 1 : 0) };
                    full = solved;
                }
                if (!HasProducts(full))
                    full = FillProducts(full, p);
                proof = LiftField(full, p, out int depth);
                s = s with { Hits = s.Hits + 1, Depth = Math.Max(depth, s.Depth), Lifts = s.Lifts + (proof != null ? 1 : 0) };
                if (proof != null)
                    break;
            }
            arm = arm with
            {
                Starts = arm.Starts + n,
                Records = arm.Records + s.Records - prior,
                LastRecord = s.Records > prior ? arm.Visits + 1 : arm.LastRecord
            };
        }
        var cutWalk = run.Ranks64;
        if (proof == null && arm.Visits % 128 == 64)
            proof = CutRound(ref cutWalk, rng);
        var support = run.Support;
        var retained = run.Supported;
        if (proof == null && SupportDue(arm.Visits, support.Batches, support.BestAt))
        {
            var seeds = pool.Where(x => x.P == 3).ToArray();
            if (seeds.Length != 0)
                proof = SupportRound(seeds, ref retained, ref support, rng);
        }
        var tailKeys = run.TailKeys;
        if (proof == null && poolEntry != null && s.Method == "basis" && s.FromPool % 8 == 1)
            proof = TryPencilTail(poolEntry, ref s, ref tailKeys);
        var cubic = run.Cubic;
        int period = cubic.Probes >= 16 && cubic.Improved == 0 ? 2048 : 256;
        if (proof == null && arm.Visits % period == 0 && pool.Count != 0)
        {
            var parent = intact.Count != 0 && cubic.Probes % 2 != 0 ? intact[rng.Next(intact.Count)] : pool[rng.Next(pool.Count)];
            int prime = parent.P;
            var chosen = CubicMask(parent.Terms, prime, rng, new[] { 13, 17, 24 }[(int)(cubic.Probes % 3)]);
            var next = CubicRepair(parent.Terms, prime, chosen, ref cubic);
            if (next != null)
            {
                var diff = FieldResidual(next, prime);
                if (diff.All(z => z == 0))
                {
                    proof = LiftField(HasProducts(next) ? next : FillProducts(next, prime), prime, out _);
                    if (proof != null)
                        cubic = cubic with { Lifts = cubic.Lifts + 1 };
                }
                else
                {
                    var key = ErrorKey(diff);
                    if (intact.Contains(parent))
                    {
                        if (SingularCorners(diff, prime) == 0 && !intact.Any(q => q.P == prime && q.Key == key))
                        {
                            if ((RankDirection.Find(next, prime) == null) == parent.Supported)
                            {
                                intact.Remove(parent);
                                intact.Add(new(prime, next, diff.Count(t => t != 0), key, parent.Supported));
                            }
                        }
                    }
                    else if (!pool.Any(q => q.P == prime && q.Key == key))
                    {
                        pool.Remove(parent);
                        pool.Add(new(prime, next, diff.Count(t => t != 0), key));
                    }
                }
            }
        }
        if (corner && proof == null && s.Visits % 8 == 0)
        {
            // Retest the small residuals as well as parents that pass the corner restrictions.
            long source = s.Visits / 8 % 4;
            var options = source is 0 or 2 ? pool.Where(v => v.P == p).ToArray() :
                intact.Where(v => v.P == p && v.Supported == (source == 1)).ToArray();
            if (options.Length > 0)
            {
                var parent = options[rng.Next(options.Length)];
                completion = completion with
                {
                    FromErrorPool = completion.FromErrorPool + (source is 0 or 2 ? 1 : 0),
                    FromExposed = completion.FromExposed + (source == 3 ? 1 : 0)
                };
                proof = CompleteDefect(ref plan, parent, rng, ref completion, ref identities);
            }
        }
        if (corner)
            corners[ci] = cs with
            {
                Ms = cs.Ms + timer.Elapsed.TotalMilliseconds,
                Hits = cs.Hits + s.Hits - priorHits,
                Lifts = cs.Lifts + s.Lifts - priorLifts,
                ProjectionHits = cs.ProjectionHits + (fromProjection ? s.Hits - priorHits : 0)
            };
        cells[slot] = s with { Visits = s.Visits + 1, Ms = s.Ms + timer.Elapsed.TotalMilliseconds };
        plan = plan with
        {
            Full = new()
            {
                Ranks64 = cutWalk,
                Support = support,
                Supported = retained,
                ExtensionVersion = 1,
                TailKeys = tailKeys,
                Cells = cells,
                Pool = pool.ToArray(),
                Cubic = cubic,
                Corners = corners,
                Intact = intact.ToArray(),
                Projected = projectedPool.ToArray(),
                Completion = completion,
                Identities = identities,
                Witnesses = witnesses.ToArray()
            }
        };
        return proof;
    }

    private static void ValidateFull(CorePlan plan)
    {
        var run = plan.Full;
        var a = plan.Arms[22];
        ValidateSupport(run);
        ValidateCutWalk(run.Ranks64);
        if (run.Cubic.Linear + run.Cubic.Homogeneous != run.Cubic.Probes || run.Cubic.Hits < run.Cubic.Lifts || run.Cells.Length is not (4 or 6 or 8) || run.Cells.Sum(v => v.Pairs * 2) != a.Starts || run.Cells.Sum(v => v.Visits) != a.Visits ||
           run.Cells.Where((v, i) => v.Prime != (i % 2 == 0 ? 3 : 5) || v.Method != (i < 2 ? "basis" : i < 4 ? "weighted" : i < 6 ? "bridge" : "corner") ||
              v.Visits != v.Skipped + v.Fresh + v.FromPool + v.FromRepair || v.Wins + v.Losses > v.Pairs ||
              v.CoverPairs > v.Pairs || v.CoverLow < 0 || v.CoverLowBase < 0 || v.CoverGood < v.CoverLow ||
              v.CoverBase < v.CoverLowBase || v.CoverGood > v.CoverPairs || v.CoverBase > v.CoverPairs || v.CoverHits < 0 ||
              v.CrossBatches > v.Visits || v.CrossAudits > v.CrossBatches || v.CrossBetter > v.CrossNear || v.CrossNear > v.CrossSamples ||
              v.BaseBetter > v.BaseNear || v.BaseNear > v.BaseSamples || v.CrossKept > v.CrossOutside || v.CrossOutside > v.CrossNear ||
              v.BaseKept > v.BaseOutside || v.BaseOutside > v.BaseNear || v.CrossSamples + v.BaseSamples + v.DirSamples > 2 * v.Pairs ||
              v.TailTrials < 0 || v.TailTrials > v.FromPool || v.TailMinors > v.TailTrials || v.TailRepeated < 0 ||
              v.TailDecided > v.TailMinors - v.TailRepeated || v.TailSplitTests > v.TailDecided ||
              v.TailHits < 0 || v.TailHits > v.TailSplitTests || v.TailHits > v.Hits || !double.IsFinite(v.TailMs) || v.TailMs < 0 ||
              v.SparseMenus < 0 || v.SparseMenus > v.FromPool || v.SparseBatches < 0 || v.SparseBatches > v.FromPool ||
              v.SparseLanes < 0 || v.SparseLanes > 2 * v.Pairs || v.SparseChecks < 0 || v.SparseChecks > v.SparseLanes ||
              v.SparseFar < 0 || v.SparseFar > v.SparseChecks || v.SparseClose < 0 || v.SparseClose > v.SparseFar ||
              v.SparseTies < 0 || v.SparseTies > v.SparseClose || v.SparsePolish < 0 || v.SparsePolish > v.PolishTrials ||
              v.GridBatches < 0 || v.GridBatches > v.SparseBatches || v.GridLanes < 0 || v.GridLanes > v.SparseLanes ||
              v.GridChecks < 0 || v.GridChecks > v.SparseChecks || v.GridFar < 0 || v.GridFar > v.GridChecks || v.GridFar > v.SparseFar ||
              v.GridClose < 0 || v.GridClose > v.GridFar || v.GridClose > v.SparseClose || v.GridTies < 0 || v.GridTies > v.GridClose ||
              v.GridTies > v.SparseTies || v.GridPolish < 0 || v.GridPolish > v.SparsePolish || v.GridWins < 0 || v.GridWins > v.GridPolish ||
              v.SparseRowTests < 0 || v.SparseRowTests > v.SparseFar || v.SparseRowPass < 0 || v.SparseRowPass > v.SparseRowTests ||
              v.GridRowPass < 0 || v.GridRowPass > v.SparseRowPass || v.GridRowPass > v.GridFar ||
              v.SparseRowTies < 0 || v.SparseRowTies > v.SparseRowPass || v.SparseRowTies > v.SparseTies ||
              v.PolishDeferred < 0 || v.PolishDeferred > v.DirBatches - v.PolishTrials || v.PolishProbes < 0 || v.PolishProbes > v.PolishTrials ||
              v.ProbeWins < 0 || v.ProbeWins > v.PolishProbes || v.ProbeWins > v.PolishWins ||
              v.GridWins > v.SparseWins || v.GridBest is < 0 or > 4097 ||
              v.SparseWins < 0 || v.SparseWins > v.SparsePolish || v.SparseMs < 0 || !double.IsFinite(v.SparseMs) ||
              v.PolishTrials < 0 || v.PolishTrials > v.DirBatches || v.PolishWins > v.PolishTrials || v.PolishGain < v.PolishWins ||
              v.PolishTie < 0 || v.PolishTie > v.PolishTight || v.PolishTight > v.PolishNear || v.PolishNear > v.PolishWins ||
              v.PolishSaved < 0 || v.PolishSaved > v.PolishEligible || v.PolishEligible > v.PolishWins ||
              v.PolishNovel < 0 || v.PolishNovel > v.PolishComplete || v.PolishComplete > v.PolishOffers || v.PolishOffers > v.PolishEligible ||
              v.PolishHits < 0 || v.PolishHits > v.Hits || v.PolishHits > v.PolishWins - v.PolishEligible ||
              !double.IsFinite(v.PolishMs) || v.PolishMs < 0 ||
              v.SecondPairs < 0 || 4 * v.SecondPairs > v.DirSamples || v.SecondChecked > 2 * v.SecondPairs || 2 * v.SecondChecked > v.DirChecked ||
              v.SecondTie < 0 || v.SecondTie > v.SecondTight || v.SecondTight > v.SecondGood || v.SecondGood > v.SecondChecked ||
              v.SameTie < 0 || v.SameTie > v.SameTight || v.SameTight > v.SameGood || v.SameGood > v.SecondChecked ||
              v.DirBatches > v.CrossBatches || v.DirAudits > v.DirBatches || v.DirBetter > v.DirNear || v.DirNear > v.DirSamples ||
              v.DirTight > v.DirGood || v.DirGood > v.DirChecked || v.DirChecked > v.DirSamples ||
              v.DirCrossTight > v.DirCrossGood || v.DirCrossGood > v.DirCrossChecked || v.DirCrossChecked > v.CrossSamples ||
              v.DirBaseTight > v.DirBaseGood || v.DirBaseGood > v.DirBaseChecked || v.DirBaseChecked > v.BaseSamples ||
              !double.IsFinite(v.CrossMs) || v.CrossMs < 0 || v.UnitHits > v.UnitTests || v.MotionSeeds > v.Fresh || v.Hits < v.Lifts || v.AxisHits > v.Hits || v.AlternateHits > v.AxisHits || v.AlternateSpans > v.Duplicate || !double.IsFinite(v.Ms) || v.Ms < 0).Any() ||
           run.Pool.GroupBy(t => t.P).Any(g => g.Count() > 12 || g.Select(v => v.Key).Distinct().Count() != g.Count()))
            throw new InvalidDataException("Free repair ledger");
        if (run.Completion.FromErrorPool + run.Completion.FromExposed > run.Completion.Tested ||
            run.Completion.ExpandedSolved > run.Completion.Expanded || run.Completion.Expanded > run.Completion.Compact ||
            run.Completion.Complete > run.Completion.Compact || run.Completion.Compact > run.Completion.Tested ||
            run.Completion.Lifts > run.Completion.Hits || run.Witnesses.Length > 48 ||
            run.Witnesses.Any(w => w.Axis is < 0 or > 2 || w.Id is <= 0 or >= 43046721) ||
            run.Corners.Length != 4 || run.Corners.Sum(c => c.Pairs + c.SpanPairs + c.GaugePairs) != run.Cells.Skip(6).Sum(c => c.Pairs) ||
            run.Corners.Where((c, i) => c.Prime != (i % 2 == 0 ? 3 : 5) || c.LastBonus != (i < 2 ? 128 : 12) ||
                c.Wins + c.Losses > c.Pairs || c.JointGains > c.Wins || c.ControlIntact > c.Pairs || c.TrialIntact > c.Pairs ||
                c.WatchWins + c.WatchLosses > c.WatchFinals || c.WatchPairs > c.Matched || c.RankWins + c.RankLosses > c.DirectionPairs || c.Matched > c.Pairs || c.Lower + c.Higher > c.Matched || c.DirectionWins + c.DirectionLosses > c.DirectionPairs ||
                c.SpanPairs > c.SpanAttempts || c.SpanWins + c.SpanLosses > c.SpanPairs || c.SpanWide > c.SpanPairs ||
                c.SpanHits > c.SpanPairs || !double.IsFinite(c.SpanMs) || c.SpanMs < 0 ||
                c.SpanBetter + c.SpanWorse > c.SpanEligible || c.SpanEligible > c.SpanPairs ||
                c.SpanEligibleErrors > c.SpanErrors || c.SpanEligibleControlErrors > c.SpanControlErrors ||
                c.CoverClear > c.CoverChecked || c.CoverChecked > c.CoverAttempts || !double.IsFinite(c.CoverMs) || c.CoverMs < 0 ||
                c.GaugePairs > c.GaugeAttempts || c.GaugeEligible > c.GaugePairs || c.GaugeWins + c.GaugeLosses > c.GaugeEligible ||
                !double.IsFinite(c.GaugeMs) || c.GaugeMs < 0 ||
                c.ModeUnits > c.ModeCount || c.ModeCount > 2 * c.Pairs || c.ModeExtra > c.ModeCount ||
                c.UnitNovel > c.UnitOffers || c.UnitOffers > c.ModeBatches || c.ModeNew > c.ModeFits || c.ModeFits > c.ModeBatches ||
                c.Retested > c.SampleAudits || c.RecheckFailed > c.RecheckTested || c.GapRaised > c.Retested ||
                c.ClearRejected + c.RecheckClear > c.SampleClear || c.RecheckSaved > c.Retested || c.SampleSaves > c.SampleAudits || c.SampleClear > c.SampleAudits || c.SampleAudits > c.SupportPass || c.SampleFailed > c.SampleTested ||
                c.Passed > c.Audits || c.Audits > c.SupportPass || c.SupportPass > c.SupportChecks || c.SupportSaves > c.SupportPass || c.Exposed + c.FromSupported > c.FromIntact ||
                c.ControlValid > c.ControlIntact || c.TrialValid > c.TrialIntact || c.Lifts > c.Hits || !double.IsFinite(c.Ms)).Any() ||
            run.Intact.GroupBy(v => v.P).Any(g => g.Count() > 6 || g.Select(v => v.Key).Distinct().Count() != g.Count()))
            throw new InvalidDataException("Corner ledger");
        if (run.TailKeys.Length != run.Cells.Sum(v => v.TailDecided - v.TailHits) ||
            run.TailKeys.Distinct().Count() != run.TailKeys.Length || run.TailKeys.Any(k => k.Length != 67 ||
                k[..3] is not ("315" or "316" or "515" or "516") || !k[3..].All(Uri.IsHexDigit)))
            throw new InvalidDataException("Pencil exclusions");
        if (run.Completion.PriorCut > run.Completion.Distinct || run.Identities.Length != run.Completion.Distinct || run.Identities.Distinct().Count() != run.Identities.Length ||
            run.Completion.Distinct + run.Completion.Repeated > run.Completion.Complete)
            throw new InvalidDataException("Completion keys");
        if (run.Projected.GroupBy(v => v.Entry.P).Any(g => g.Count() > 4 || g.Select(x => x.Modes).Distinct().Count() != g.Count() ||
            g.Select(x => x.Entry.Key).Distinct().Count() != g.Count()))
            throw new InvalidDataException("Projection archive");
        foreach (var parent in run.Pool.Concat(run.Intact).Concat(run.Projected.Select(v => v.Entry)))
        {
            if (parent.P is not (3 or 5) || parent.Terms.Length != 2256 || !HasProducts(parent.Terms) ||
               parent.Terms.Any(z => z < 0 || z >= parent.P))
                throw new InvalidDataException("Invalid full repair source");
            var r = FieldResidual(parent.Terms, parent.P);
            if (parent.Coverage is { } audit && (parent.P != 5 || !parent.Supported ||
                audit != RankSampleAudit.Exhaust(parent.Terms, 5)))
                throw new InvalidDataException("Contraction coverage");
            if (run.Projected.FirstOrDefault(x => x.Entry == parent) is { } item &&
                (CpuModes(r, parent.P) != item.Modes || RankSpanProjection.Sum(parent.Terms, parent.P) != item.Deficit))
                throw new InvalidDataException("Projection dimensions");
            if (parent.Errors == 0 || r.Count(z => z != 0) != parent.Errors || ErrorKey(r) != parent.Key ||
                SingleDefect(r, parent.P) || !FullImage(r, parent.P) || run.Intact.Contains(parent) && SingularCorners(r, parent.P) != 0 || parent.Supported && RankDirection.Find(parent.Terms, parent.P) != null)
                throw new InvalidDataException("Invalid full repair survivor");
        }
    }
}
