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

    internal static int[]? FullRound(ref CorePlan plan, Progress[] history, ref CoreArm arm, Random rng, int count)
    {
        var round = new FullRepairRound(plan, arm.Visits, rng);
        var proof = round.Search(ref plan, history, ref arm, count);
        return round.Finish(ref plan, arm.Visits, proof);
    }

    private static int SelectFullRepairSlot(FullCell[] cells, long visits)
    {
        int slot = (int)(visits % cells.Length);
        // Retain occasional paired controls on consistently losing variants.
        if (slot is 4 or 5 && cells[slot].Pairs >= 8192 && cells[slot].Wins * 4 < cells[slot].Losses &&
           cells[slot].Hits == 0 && (visits / cells.Length) % 16 != 0)
            slot %= 2;
        if (slot is 2 or 3 && cells[slot].Pairs >= 8192 && cells[slot].Wins * 2 < cells[slot].Losses &&
           cells[slot].TrialBest >= cells[slot].ControlBest && cells[slot].Hits == 0 && (visits / cells.Length) % 8 != 0)
            slot %= 2;
        return slot;
    }

    // Only the active cell and its corner statistics change during a round.
    // Keep them and the working archives separate from the incoming checkpoint.
    private sealed partial class FullRepairRound
    {
        private readonly System.Diagnostics.Stopwatch timer = System.Diagnostics.Stopwatch.StartNew();
        private readonly FullRun run;
        private readonly Random rng;
        private readonly FullCell[] cells;
        private readonly CornerStats[] corners;
        private readonly int slot;
        private readonly int cornerIndex;
        private readonly bool corner;
        private readonly int prime;
        private readonly long phase;
        private readonly PivotPoint[] archive;
        private readonly List<FullEntry> pool;
        private readonly List<FullEntry> intact;
        private readonly List<ProjectionParent> projectedPool;
        private readonly List<RankWitness> witnesses;
        private FullCell cell;
        private CornerStats cornerStats;
        private CompletionStats completion;
        private string[] identities;
        private FullEntry? poolEntry;
        private bool fromProjection;

        internal FullRepairRound(CorePlan plan, long visits, Random rng)
        {
            this.rng = rng;
            run = plan.Full;
            cells = run.Cells.Length == 4 ? [.. run.Cells, new FullCell(3, "bridge"), new FullCell(5, "bridge")] : run.Cells.ToArray();
            if (cells.Length == 6)
                cells = [.. cells, new FullCell(3, "corner"), new FullCell(5, "corner")];
            corners = run.Corners.ToArray();
            witnesses = run.Witnesses.ToList();
            completion = run.Completion;
            identities = run.Identities;
            projectedPool = run.Projected.ToList();
            intact = run.Intact.GroupBy(x => (x.P, x.Supported)).SelectMany(g => g.OrderBy(x => x.Errors)
                .Take(g.Key.Supported ? 4 : 2)).ToList();
            slot = SelectFullRepairSlot(cells, visits);
            cell = cells[slot];
            prime = cell.Prime;
            corner = cell.Method == "corner";
            cornerIndex = slot % 2 + 2 * (int)((cell.Visits / 6) % 2);
            cornerStats = corners[cornerIndex];
            phase = cell.Visits % 6;
            archive = plan.Pivots.Pool;
            pool = run.Pool.Select(v => run.ExtensionVersion == 1 && v.Truncated.HasValue ? v : v with
            {
                Truncated = ShiftedTruncation(v.Terms, FieldResidual(v.Terms, v.P), v.P, archive)
            }).ToList();
        }

        internal int[]? Search(ref CorePlan plan, Progress[] history, ref CoreArm arm, int count)
        {
            var seed = SelectSeed(ref plan, history, out bool watched);
            if (seed == null)
            {
                cell = cell with { Skipped = cell.Skipped + 1 };
                return null;
            }

            var batch = PrepareBatch(seed, count, watched);
            ScoreBatch(batch);
            long prior = cell.Records;
            var extra = new List<int>();
            SelectModeFinalists(batch, extra);
            int sparsePick = SelectSparseFinalist(batch, extra);
            var proof = batch.Crossed ? AuditCrossChanges(ref plan, batch, extra, sparsePick) : null;
            proof ??= ReplayFinalists(ref plan, batch, extra);
            arm = arm with
            {
                Starts = arm.Starts + batch.Count,
                Records = arm.Records + cell.Records - prior,
                LastRecord = cell.Records > prior ? arm.Visits + 1 : arm.LastRecord
            };
            return proof;
        }

        internal int[]? Finish(ref CorePlan plan, long visits, int[]? proof)
        {
            var cutWalk = run.Ranks64;
            if (proof == null && visits % 128 == 64)
                proof = CutRound(ref cutWalk, rng);
            var support = run.Support;
            var retained = run.Supported;
            if (proof == null && SupportDue(visits, support.Batches, support.BestAt))
            {
                var seeds = pool.Where(x => x.P == 3).ToArray();
                if (seeds.Length != 0)
                    proof = SupportRound(seeds, ref retained, ref support, rng);
            }
            var tailKeys = run.TailKeys;
            if (proof == null && poolEntry != null && cell.Method == "basis" && cell.FromPool % 8 == 1)
                proof = TryPencilTail(poolEntry, ref cell, ref tailKeys);
            var cubic = run.Cubic;
            int period = cubic.Probes >= 16 && cubic.Improved == 0 ? 2048 : 256;
            if (proof == null && visits % period == 0 && pool.Count != 0)
                proof = ProbeCubic(ref cubic);
            if (corner && proof == null && cell.Visits % 8 == 0)
            {
                // Retest the small residuals as well as parents that pass the corner restrictions.
                long source = cell.Visits / 8 % 4;
                var options = source is 0 or 2 ? pool.Where(v => v.P == prime).ToArray() :
                    intact.Where(v => v.P == prime && v.Supported == (source == 1)).ToArray();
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

            var prior = cells[slot];
            if (corner)
                corners[cornerIndex] = cornerStats with
                {
                    Ms = cornerStats.Ms + timer.Elapsed.TotalMilliseconds,
                    Hits = cornerStats.Hits + cell.Hits - prior.Hits,
                    Lifts = cornerStats.Lifts + cell.Lifts - prior.Lifts,
                    ProjectionHits = cornerStats.ProjectionHits + (fromProjection ? cell.Hits - prior.Hits : 0)
                };
            cells[slot] = cell with { Visits = cell.Visits + 1, Ms = cell.Ms + timer.Elapsed.TotalMilliseconds };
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

        private int[]? ProbeCubic(ref CubicStats cubic)
        {
            int[]? proof = null;
            var parent = intact.Count != 0 && cubic.Probes % 2 != 0 ? intact[rng.Next(intact.Count)] : pool[rng.Next(pool.Count)];
            int parentPrime = parent.P;
            var chosen = CubicMask(parent.Terms, parentPrime, rng, new[] { 13, 17, 24 }[(int)(cubic.Probes % 3)]);
            var next = CubicRepair(parent.Terms, parentPrime, chosen, ref cubic);
            if (next != null)
            {
                var diff = FieldResidual(next, parentPrime);
                if (diff.All(z => z == 0))
                {
                    proof = LiftField(HasProducts(next) ? next : FillProducts(next, parentPrime), parentPrime, out _);
                    if (proof != null)
                        cubic = cubic with { Lifts = cubic.Lifts + 1 };
                }
                else
                {
                    var key = ErrorKey(diff);
                    if (intact.Contains(parent))
                    {
                        if (SingularCorners(diff, parentPrime) == 0 && !intact.Any(q => q.P == parentPrime && q.Key == key))
                        {
                            if ((RankDirection.Find(next, parentPrime) == null) == parent.Supported)
                            {
                                intact.Remove(parent);
                                intact.Add(new(parentPrime, next, diff.Count(t => t != 0), key, parent.Supported));
                            }
                        }
                    }
                    else if (!pool.Any(q => q.P == parentPrime && q.Key == key))
                    {
                        pool.Remove(parent);
                        pool.Add(new(parentPrime, next, diff.Count(t => t != 0), key));
                    }
                }
            }
            return proof;
        }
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
