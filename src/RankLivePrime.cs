using System.Buffers;
using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;

internal static unsafe partial class RankGpu
{
    internal sealed partial class LiveState
    {
        private static readonly int[] TargetTensor4 = Formulas.Target(4);
        private static readonly int[] TargetMonomialIds = Enumerable.Range(0, 4096).Where(u => TargetTensor4[u] != 0).ToArray();

        internal static int CountTargetHoles(ReadOnlySpan<int> res)
        {
            int holes = 0;
            foreach (int u in TargetMonomialIds)
                if (res[u] != 0) holes++;
            return holes;
        }

        internal static int CleanErrorCeiling(int rank) => rank >= 47 ? 96 : 112 + 12 * (47 - rank);
        internal static int BlockErrorCeiling(int rank) => rank >= 47 ? 72 : 72 + 10 * (47 - rank);
        internal static int CrossErrorCeiling(int rank) => rank >= 47 ? 36 : 44 + 8 * (47 - rank);
        internal static int RepairErrorCeiling(int rank) => rank >= 47 ? 40 : 40 + 6 * (47 - rank);

        internal static bool IsBetterBlockChampion(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            if (errors > BlockErrorCeiling(lane.Rank)) return false;
            if (lane.BlockBest.Length != lane.Rank * Width) return true;
            return sub.DeficientBlocks < lane.BlockBestDeficient ||
                (sub.DeficientBlocks == lane.BlockBestDeficient && (sub.TotalDeficit < lane.BlockBestDeficit ||
                    (sub.TotalDeficit == lane.BlockBestDeficit && (sub.SpanDeficientBlocks < lane.BlockBestSpanDeficient ||
                        (sub.SpanDeficientBlocks == lane.BlockBestSpanDeficient && (sub.SpanTotalDeficit < lane.BlockBestSpanDeficit ||
                            (sub.SpanTotalDeficit == lane.BlockBestSpanDeficit && (sub.PairedDeficientBlocks < lane.BlockBestPairedDeficient ||
                                (sub.PairedDeficientBlocks == lane.BlockBestPairedDeficient && (sub.LocalRankSumDeficientBlocks < lane.BlockBestLocalRankSumDeficient ||
                                    (sub.LocalRankSumDeficientBlocks == lane.BlockBestLocalRankSumDeficient && (sub.ExactBlocks > lane.BlockBestExactBlocks ||
                                        (sub.ExactBlocks == lane.BlockBestExactBlocks && (sub.MinActive > lane.BlockBestMinActive ||
                                            (sub.MinActive == lane.BlockBestMinActive && errors < lane.BlockBestErrors)))))))))))))));
        }

        internal static bool IsBetterExactBlockChampion(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            if (errors > BlockErrorCeiling(lane.Rank) || sub.ExactBlocks <= 0) return false;
            if (lane.ExactBlockBest.Length != lane.Rank * Width) return true;
            return sub.ExactBlocks > lane.ExactBlockBestCount ||
                (sub.ExactBlocks == lane.ExactBlockBestCount && (sub.DeficientBlocks < lane.ExactBlockBestDeficient ||
                    (sub.DeficientBlocks == lane.ExactBlockBestDeficient && (sub.SpanDeficientBlocks < lane.ExactBlockBestSpanDeficient ||
                        (sub.SpanDeficientBlocks == lane.ExactBlockBestSpanDeficient && (sub.PairedDeficientBlocks < lane.ExactBlockBestPairedDeficient ||
                            (sub.PairedDeficientBlocks == lane.ExactBlockBestPairedDeficient && (sub.LocalRankSumDeficientBlocks < lane.ExactBlockBestLocalRankSumDeficient ||
                                (sub.LocalRankSumDeficientBlocks == lane.ExactBlockBestLocalRankSumDeficient && errors < lane.ExactBlockBestErrors)))))))));
        }

        internal static bool IsParetoEligible(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            int paretoBase = Math.Max(48, CrossErrorCeiling(lane.Rank));
            if (errors <= paretoBase) return true;
            return errors <= BlockErrorCeiling(lane.Rank) &&
                (sub.DeficientBlocks < lane.FeasibleDeficientBlocks ||
                 sub.SpanDeficientBlocks < lane.FeasibleSpanDeficient ||
                 sub.PairedDeficientBlocks < lane.FeasiblePairedDeficient ||
                 sub.LocalRankSumDeficientBlocks < lane.FeasibleLocalRankSumDeficient ||
                 sub.ExactBlocks > lane.FeasibleExactBlocks);
        }

        internal static bool MayImproveAnyChampionOrPareto(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            int w = lane.Rank * Width;
            if (lane.FeasibleBest.Length != w || errors <= lane.FeasibleErrors) return true;
            if (errors <= CrossErrorCeiling(lane.Rank) || errors <= RepairErrorCeiling(lane.Rank)) return true;
            return IsBetterBlockChampion(lane, in sub, errors) ||
                IsBetterExactBlockChampion(lane, in sub, errors) ||
                IsParetoEligible(lane, in sub, errors);
        }

        // Keep six independent champions plus a bounded Pareto frontier per origin:
        // (1) Best / Errors: minimum raw tensor errors (preserving partial identities),
        // (2) FeasibleBest / FeasibleErrors: minimum errors under FullFeasible (>=64 matrix-rank sums),
        // (3) RepairBest / MinRepairBound: minimum local replacement lower bound under FullFeasible,
        // (4) CrossBest / CrossBestMinRank: maximum 64x64 cross-flattening rank and net target-monomial recovery,
        // (5) BlockBest / BlockBestDeficient: minimum deficient & 4D-span-deficient 2x2x2 subproblems under FullFeasible,
        // (6) ExactBlockBest / ExactBlockBestCount: maximum exact 2x2x2 multiplication blocks under FullFeasible.
        public sealed class PrimeLane
        {
            public sealed record ParetoPoint(
                int[] Factors,
                int Errors,
                int MinCrossRank,
                int RepairBound,
                int DeficientBlocks,
                int BlockDeficit,
                int TargetHoles,
                int SpanDeficientBlocks = 216,
                int ExactBlocks = 0,
                int PairedDeficientBlocks = 216,
                int LocalRankSumDeficientBlocks = 216);

            public int P { get; init; }
            public int Rank { get; init; }
            public string Origin { get; init; } = "";
            public int[] BasisInv { get; set; } = [];
            public int[] Best { get; set; } = [];
            public int[] Current
            {
                get;
                set
                {
                    if (!ReferenceEquals(field, value))
                    {
                        field = value;
                        CurrentGeneration++;
                    }
                }
            } = [];
            public int Errors { get; set; }

            [JsonIgnore]
            internal LiveState? OwnerState;
            [JsonIgnore]
            internal long CurrentGeneration;
            [JsonIgnore]
            internal long BaselinePrimeVisits = -1;
            [JsonIgnore]
            internal long BaselineJointVisits = -1;
            [JsonIgnore]
            internal long BaselineSatRequests = -1;
            [JsonIgnore]
            internal ulong LastCleanPolishedHash;

            internal long SessionPrimeVisits => BaselinePrimeVisits < 0 ? 0 : Math.Max(0, Visits - BaselinePrimeVisits);
            internal long SessionJointVisits => BaselineJointVisits < 0 ? 0 : Math.Max(0, JointVisits - BaselineJointVisits);
            internal long SessionSatRequests => BaselineSatRequests < 0 ? 0 : Math.Max(0, SatRequests - BaselineSatRequests);

            internal void EnsureSessionBaselines()
            {
                if (BaselinePrimeVisits < 0) BaselinePrimeVisits = Visits;
                if (BaselineJointVisits < 0) BaselineJointVisits = JointVisits;
                if (BaselineSatRequests < 0) BaselineSatRequests = SatRequests;
            }
            public int[] BaselineSupport { get; set; } = [];
            public int BaselineErrors { get; set; }
            public int BaselineTargetHoles { get; set; } = 64;
            public int BaselineMinCrossRank { get; set; }
            public int[] FeasibleBest { get; set; } = [];
            public int[] FeasibleCrossRanks { get; set; } = [];
            public int FeasibleErrors { get; set; } = 4097;
            public int FeasibleCrossFloor { get; set; } = 64;
            public int FeasibleInherited { get; set; } = 4097;
            public int FeasibleTargetHoles { get; set; } = 64;
            public int FeasibleDeficientBlocks { get; set; } = 217;
            public int FeasibleBlockDeficit { get; set; } = 1512;
            public int FeasibleMinBlockActive { get; set; }
            public int FeasibleSpanDeficient { get; set; } = 217;
            public int FeasiblePairedDeficient { get; set; } = 217;
            public int FeasibleLocalRankSumDeficient { get; set; } = 217;
            public int FeasibleExactBlocks { get; set; }
            public int FeasibleInvisibleErrors { get; set; } = 4097;
            public int FeasibleNonlinearCover { get; set; } = 99;
            public long FeasibleGains { get; set; }
            public int[] RepairBest { get; set; } = [];
            public int RepairErrors { get; set; } = 4097;
            public int MinRepairBound { get; set; } = 48;
            public int[] CrossBest { get; set; } = [];
            public int CrossBestMinRank { get; set; }
            public int CrossBestInherited { get; set; } = 4097;
            public int CrossBestTargetHoles { get; set; } = 64;
            public int CrossBestErrors { get; set; } = 4097;
            public long CrossRankGains { get; set; }
            public long TargetRecoveryGains { get; set; }
            public int[] BlockBest { get; set; } = [];
            public int BlockBestDeficient { get; set; } = 217;
            public int BlockBestDeficit { get; set; } = 1512;
            public int BlockBestMinActive { get; set; }
            public int BlockBestSpanDeficient { get; set; } = 217;
            public int BlockBestSpanDeficit { get; set; } = 2592;
            public int BlockBestPairedDeficient { get; set; } = 217;
            public int BlockBestLocalRankSumDeficient { get; set; } = 217;
            public int BlockBestExactBlocks { get; set; }
            public int BlockBestErrors { get; set; } = 4097;
            public long BlockGains { get; set; }
            public int[] ExactBlockBest { get; set; } = [];
            public int ExactBlockBestCount { get; set; }
            public int ExactBlockBestDeficient { get; set; } = 217;
            public int ExactBlockBestSpanDeficient { get; set; } = 217;
            public int ExactBlockBestPairedDeficient { get; set; } = 217;
            public int ExactBlockBestLocalRankSumDeficient { get; set; } = 217;
            public int ExactBlockBestErrors { get; set; } = 4097;
            public long ExactBlockGains { get; set; }
            public int[] CleanBest { get; set; } = [];
            public int CleanBestErrors { get; set; } = 4097;
            public int CleanBestTargetHoles { get; set; } = 64;
            public int CleanBestExactBlocks { get; set; }
            public int CleanBestInvisibleErrors { get; set; } = 4097;
            public int CleanBestNonlinearCover { get; set; } = 99;
            public int CleanBestNormalWeight { get; set; } = 4097;
            public int[] CleanAlt { get; set; } = [];
            public int CleanAltErrors { get; set; } = 4097;
            public int CleanAltExactBlocks { get; set; }
            public int CleanAltNonlinearCover { get; set; } = 99;
            public int CleanExploreBudget { get; set; }
            public long CleanGains { get; set; }
            public long CleanAboveCeilingOffers { get; set; }
            public long CleanBelowCeilingReturns { get; set; }
            public long BlockRecruitVisits { get; set; }
            public long BlockRecruitGains { get; set; }
            public long MultiBlockRecruitVisits { get; set; }
            public long MultiBlockRecruitGains { get; set; }
            public long RecruitParentCursor { get; set; }
            public long RecentJointVisits { get; set; }
            public long RecentJointGains { get; set; }
            public long RecentSatRequests { get; set; }
            public int StagnantJointStreak { get; set; }
            public List<ParetoPoint> ParetoFrontier { get; set; } = [];
            public long JointVisits { get; set; }
            public long Visits { get; set; }
            public long Gains { get; set; }
            public long Restarts { get; set; }
            public long LastGain { get; set; }
            public long Reseeds { get; set; }
            public long LastReseed { get; set; }
            public long SatRequests { get; set; }
            public int OrbitErrors { get; set; }
            public int BasisErrors { get; set; }
            public long Absorptions { get; set; }
            public int PendingBurst { get; set; }
            public double KernelMs { get; set; }
            public int[] WidthTested { get; set => field = value is { Length: 4 } ? value : new int[4]; } = new int[4];
            public int[] WidthExcluded { get; set => field = value is { Length: 4 } ? value : new int[4]; } = new int[4];

            private readonly object windowGate = new();
            private readonly bool[] widthHasViable = new bool[4];
            private readonly ulong[] recentMasks = new ulong[16];
            private int recentCursor;
            private readonly (int[]? Factors, LiveDefect.Entry? Entry)[] cachedEntries = new (int[]?, LiveDefect.Entry?)[16];

            internal bool HasActiveProtectedClean =>
                CleanBest.Length == Rank * Width && CleanBestErrors > 0 &&
                (CleanBestErrors <= BlockErrorCeiling(Rank) || CleanExploreBudget > 0);

            internal bool NeedsBlockOrSpanRecruit =>
                FeasibleDeficientBlocks > 0 || FeasibleSpanDeficient > 0 ||
                FeasiblePairedDeficient > 0 || FeasibleLocalRankSumDeficient > 0 ||
                HasActiveProtectedClean ||
                (BlockBest.Length == Rank * Width && (BlockBestDeficient > 0 || BlockBestSpanDeficient > 0 ||
                    BlockBestPairedDeficient > 0 || BlockBestLocalRankSumDeficient > 0));

            internal bool IsPriorityFrontier =>
                P is 7 or 11 && FeasibleBest.Length == Rank * Width &&
                ((FeasibleErrors is > 0 and <= 28 &&
                  ((P == 7 && Rank == 47 && Origin == "orbit/SkewS3") ||
                   (P == 11 && Rank == 46 && Origin == "allgpu") ||
                   FeasibleNonlinearCover <= 2 ||
                   (BlockBest.Length == Rank * Width && (BlockBestDeficient < FeasibleDeficientBlocks || BlockBestSpanDeficient < FeasibleSpanDeficient)) ||
                   (CrossBest.Length == Rank * Width && BaselineMinCrossRank > 0 &&
                    ((CrossBestMinRank > BaselineMinCrossRank &&
                      (CrossBestTargetHoles < BaselineTargetHoles || CrossBestInherited < BaselineSupport.Length)) ||
                     (BaselineTargetHoles < 64 && CrossBestTargetHoles < BaselineTargetHoles))))) ||
                 HasActiveProtectedClean ||
                 (Rank <= 45 &&
                  ((BlockBest.Length == Rank * Width && BlockBestDeficient == 0 && BlockBestSpanDeficient < 96) ||
                   FeasibleNonlinearCover <= 3 ||
                   (CrossBest.Length == Rank * Width && CrossBestMinRank >= Rank + 4) ||
                   ExactBlockBestCount >= 16)));

            internal int FrontierWeight => IsPriorityFrontier ? 3 : 1;

            internal int EffectiveRecentWeight
            {
                get
                {
                    int w = FrontierWeight;
                    if (RecentJointGains > 0) w += (int)Math.Min(2, RecentJointGains);
                    if (StagnantJointStreak >= 24 && w > 1) w--;
                    return Math.Max(1, w);
                }
            }

            private (int Slot, int[] Factors, int Errors) ResolveFeasibleSlot(long turn)
            {
                int width = Rank * Width;
                long mod = turn % 6;
                if (mod == 1 && BlockBest.Length == width && !BlockBest.AsSpan().SequenceEqual(FeasibleBest))
                    return (4, BlockBest, BlockBestErrors);
                if (mod == 2 && CrossBest.Length == width)
                    return (2, CrossBest, CrossBestErrors);
                if (mod == 3 && RepairBest.Length == width)
                    return (3, RepairBest, RepairErrors);
                if (mod == 4 && ParetoFrontier.Count > 0)
                {
                    int pi = (int)((turn / 6) % ParetoFrontier.Count);
                    var pt = ParetoFrontier[pi];
                    if (pt.Factors.Length == width)
                        return (6 + Math.Min(pi, 7), pt.Factors, pt.Errors);
                }
                if (mod == 5)
                {
                    bool cleanAboveBlockCeil = HasActiveProtectedClean && CleanBestErrors > BlockErrorCeiling(Rank);
                    if (HasActiveProtectedClean && (cleanAboveBlockCeil ? ((turn / 6) & 1) == 1 : (turn / 6) % 3 == 2))
                    {
                        bool useAlt = CleanAlt.Length == width && CleanExploreBudget > 0 && (((turn / 12) & 3) == 3);
                        return useAlt ? (15, CleanAlt, CleanAltErrors) : (14, CleanBest, CleanBestErrors);
                    }
                    bool hasDistinctExact = ExactBlockBest.Length == width && !ExactBlockBest.AsSpan().SequenceEqual(FeasibleBest);
                    bool hasDistinctBlock = BlockBest.Length == width &&
                        (BlockBestDeficient < FeasibleDeficientBlocks || BlockBestSpanDeficient < FeasibleSpanDeficient);
                    if (hasDistinctExact && (!hasDistinctBlock || ((turn / 6) & 1) == 1))
                        return (5, ExactBlockBest, ExactBlockBestErrors);
                    if (hasDistinctBlock)
                        return (4, BlockBest, BlockBestErrors);
                }
                if (FeasibleBest.Length == width)
                    return (1, FeasibleBest, FeasibleErrors);
                return (0, Best, Errors);
            }

            // Independent, deduplicated parent rotation exclusively for BlockRecruit / MultiBlockRecruit,
            // decoupling recruitment from jv % 6 so FeasibleBest, CrossBest, RepairBest, ExactBlockBest,
            // BlockBest, and Pareto points all receive direct recruitment coverage without collision.
            internal (int[] Factors, int Errors, LiveDefect.Entry Entry) SelectRecruitParentEntry(long recruitTurn)
            {
                int width = Rank * Width;
                var options = new List<(int Slot, int[] Factors, int Errors)>(8);
                void TryAddOption(int slot, int[] cand, int err)
                {
                    if (cand.Length != width || err <= 0 || err > 4096) return;
                    for (int i = 0; i < options.Count; i++)
                        if (options[i].Factors.AsSpan().SequenceEqual(cand)) return;
                    options.Add((slot, cand, err));
                }

                TryAddOption(1, FeasibleBest, FeasibleErrors);
                TryAddOption(4, BlockBest, BlockBestErrors);
                if (HasActiveProtectedClean)
                {
                    TryAddOption(14, CleanBest, CleanBestErrors);
                    if (CleanAlt.Length == width && (CleanAltErrors <= BlockErrorCeiling(Rank) || CleanExploreBudget > 0) &&
                        ((recruitTurn & 1) == 1))
                        TryAddOption(15, CleanAlt, CleanAltErrors);
                }
                TryAddOption(5, ExactBlockBest, ExactBlockBestErrors);
                TryAddOption(2, CrossBest, CrossBestErrors);
                TryAddOption(3, RepairBest, RepairErrors);
                if (ParetoFrontier.Count > 0)
                {
                    int pIdx = (int)((recruitTurn / 4) % ParetoFrontier.Count);
                    var pt = ParetoFrontier[pIdx];
                    TryAddOption(6 + Math.Min(pIdx, 7), pt.Factors, pt.Errors);
                }
                if (options.Count == 0)
                    return SelectFeasibleParentEntry(recruitTurn);

                var chosen = options[(int)(recruitTurn % options.Count)];
                lock (windowGate)
                {
                    var cached = cachedEntries[chosen.Slot];
                    if (ReferenceEquals(cached.Factors, chosen.Factors) && cached.Entry != null)
                        return (chosen.Factors, chosen.Errors, cached.Entry);
                    var entry = LiveDefect.Inspect(LiveDefect.Pack(chosen.Factors), chosen.Errors, [], P);
                    cachedEntries[chosen.Slot] = (chosen.Factors, entry);
                    return (chosen.Factors, chosen.Errors, entry);
                }
            }

            internal (int[] Factors, int Errors) SelectFeasibleParent(long turn)
            {
                var (_, factors, errors) = ResolveFeasibleSlot(turn);
                return (factors, errors);
            }

            internal (int[] Factors, int Errors, LiveDefect.Entry Entry) SelectFeasibleParentEntry(long turn)
            {
                var (slot, factors, errors) = ResolveFeasibleSlot(turn);
                lock (windowGate)
                {
                    var cached = cachedEntries[slot];
                    if (ReferenceEquals(cached.Factors, factors) && cached.Entry != null)
                        return (factors, errors, cached.Entry);
                    var entry = LiveDefect.Inspect(LiveDefect.Pack(factors), errors, [], P);
                    cachedEntries[slot] = (factors, entry);
                    return (factors, errors, entry);
                }
            }

            internal int ComputeMaxUsefulRepairBound(int errors, int cfMin, in SubproblemSummary sub, int targetHoles)
            {
                int repCeil = RepairErrorCeiling(Rank);
                int maxUseful = 0;
                if (errors <= repCeil)
                {
                    maxUseful = RepairBest.Length != Rank * Width
                        ? 48
                        : (errors < RepairErrors ? MinRepairBound : MinRepairBound - 1);
                }
                if (!IsParetoEligible(this, in sub, errors)) return maxUseful;
                if (ParetoFrontier.Count < 8) return 48;
                int neededForPareto = 48;
                bool dominatedOnOthers = false;
                for (int i = 0; i < ParetoFrontier.Count; i++)
                {
                    var pt = ParetoFrontier[i];
                    if (pt.Errors <= errors &&
                        pt.MinCrossRank >= cfMin &&
                        pt.DeficientBlocks <= sub.DeficientBlocks &&
                        pt.BlockDeficit <= sub.TotalDeficit &&
                        pt.SpanDeficientBlocks <= sub.SpanDeficientBlocks &&
                        pt.PairedDeficientBlocks <= sub.PairedDeficientBlocks &&
                        pt.LocalRankSumDeficientBlocks <= sub.LocalRankSumDeficientBlocks &&
                        pt.ExactBlocks >= sub.ExactBlocks &&
                        pt.TargetHoles <= targetHoles)
                    {
                        dominatedOnOthers = true;
                        neededForPareto = Math.Min(neededForPareto, pt.RepairBound - 1);
                    }
                }
                return dominatedOnOthers ? Math.Max(maxUseful, neededForPareto) : 48;
            }

            internal bool SeenRecentWindow(ulong mask)
            {
                lock (windowGate)
                {
                    for (int i = 0; i < recentMasks.Length; i++)
                        if (recentMasks[i] == mask) return true;
                    return false;
                }
            }

            internal void RememberWindow(ulong mask)
            {
                if (mask == 0) return;
                lock (windowGate)
                {
                    recentMasks[recentCursor] = mask;
                    recentCursor = (recentCursor + 1) & 15;
                }
            }

            internal void RecordWindowScreen(int widthIdx, bool firstExcluded, bool foundViable)
            {
                if ((uint)widthIdx >= 4) return;
                lock (windowGate)
                {
                    WidthTested[widthIdx]++;
                    if (firstExcluded) WidthExcluded[widthIdx]++;
                    if (foundViable) widthHasViable[widthIdx] = true;
                    if (WidthTested[widthIdx] >= 256)
                    {
                        WidthTested[widthIdx] >>= 1;
                        WidthExcluded[widthIdx] >>= 1;
                    }
                }
            }

            internal bool HasKnownAllExcludedMaxWidth
            {
                get
                {
                    lock (windowGate)
                        return WidthTested[3] >= 4 && !widthHasViable[3] && WidthExcluded[3] == WidthTested[3];
                }
            }

            internal void ResetWindowStats()
            {
                lock (windowGate)
                {
                    Array.Clear(WidthTested);
                    Array.Clear(WidthExcluded);
                    Array.Clear(widthHasViable);
                }
            }

            internal int SelectExactWidthIndex(int baseWidthIdx, long turn, int parentSpecificBound = 0)
            {
                int w = Math.Clamp(baseWidthIdx, 0, 3);
                int effectiveBound = parentSpecificBound > 0
                    ? parentSpecificBound
                    : (MinRepairBound is >= 1 and <= 47 ? MinRepairBound : 0);
                if (effectiveBound is >= 1 and <= 47)
                    w = Math.Max(w, Math.Clamp((effectiveBound - 9) / 4, 0, 3));
                // Prioritize widths 20-24 on Split and Skew where narrower windows are excluded.
                if (Origin is "orbit/Split" or "orbit/Skew" && w < 2)
                    w = 2 + (int)(turn & 1);
                lock (windowGate)
                {
                    while (w < 3 && WidthTested[w] >= 4 && WidthExcluded[w] * 8 >= WidthTested[w] * 7)
                    {
                        if ((turn & 15) == 15) break;
                        w++;
                    }
                }
                return w;
            }
        }

        public List<PrimeLane> PrimeLanes { get; set; } = [];

        internal static int MatrixRank4x4(ReadOnlySpan<int> m16, int p)
        {
            Span<int> m = stackalloc int[16];
            m16.CopyTo(m);
            int rk = 0;
            for (int c = 0; c < 4 && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && m[4 * piv + c] == 0) piv++;
                if (piv == 4) continue;
                if (piv != rk)
                    for (int j = c; j < 4; j++) (m[4 * rk + j], m[4 * piv + j]) = (m[4 * piv + j], m[4 * rk + j]);
                int pivotVal = m[4 * rk + c];
                for (int i = rk + 1; i < 4; i++)
                {
                    int v = m[4 * i + c];
                    if (v == 0) continue;
                    for (int j = c + 1; j < 4; j++)
                        m[4 * i + j] = Mod(m[4 * i + j] * pivotVal - v * m[4 * rk + j], p);
                    m[4 * i + c] = 0;
                }
                rk++;
            }
            return rk;
        }

        internal static int AxisMatrixRankSum(ReadOnlySpan<int> x, int axis, int p)
        {
            int sum = 0;
            for (int off = 16 * axis; off < x.Length; off += Width)
                sum += MatrixRank4x4(x.Slice(off, 16), p);
            return sum;
        }

        internal static int[] MatrixRankSums(int[] x, int p) =>
            [AxisMatrixRankSum(x, 0, p), AxisMatrixRankSum(x, 1, p), AxisMatrixRankSum(x, 2, p)];

        internal static int MinMatrixRankSum(int[] x, int p) =>
            Math.Min(AxisMatrixRankSum(x, 0, p), Math.Min(AxisMatrixRankSum(x, 1, p), AxisMatrixRankSum(x, 2, p)));

        private static readonly ushort[][] CrossMap4096 = BuildCrossMap4096();

        private static ushort[][] BuildCrossMap4096()
        {
            var maps = new ushort[3][];
            Span<int> coords = stackalloc int[3];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                var map = new ushort[4096];
                for (int u = 0; u < 4096; u++)
                {
                    coords[0] = u >> 8;
                    coords[1] = (u >> 4) & 15;
                    coords[2] = u & 15;
                    int ia = coords[a], ib = coords[b], ic = coords[c];
                    int row64 = 16 * (ia >> 2) + ib;
                    int col64 = 16 * (ic & 3) + 4 * (ia & 3) + (ic >> 2);
                    map[u] = (ushort)(row64 * 64 + col64);
                }
                maps[a] = map;
            }
            return maps;
        }

        [ThreadStatic]
        private static byte[]? tlsCrossByteMat;

        // Exact 64x64 Strassen cross-flattenings Psi_a(P): T_4 maps to I_64 and
        // each rank-1 product maps to a 64x64 matrix of rank rk_{4x4}(L_r^{(a)}),
        // yielding ||R||_0 >= 64 - min_a rk_{64x64}(Psi_a(P)) >= 64 - min_a sum_r rk(L_r^{(a)}).
        internal static int[] CrossFlatteningRanks(int[] x, int p, int[]? residual = null)
        {
            int[] res = residual ?? FieldResidual(x, p);
            int[] ranks = new int[3];
            if (p <= 15)
            {
                byte[] bMat = tlsCrossByteMat ??= new byte[64 * 64];
                Span<byte> inv = stackalloc byte[16];
                Span<byte> modP = stackalloc byte[256];
                for (int v = 1; v < p; v++) inv[v] = (byte)Reciprocal(v, p);
                int maxProd = p * p;
                for (int v = 0; v < maxProd; v++) modP[v] = (byte)(v % p);

                for (int a = 0; a < 3; a++)
                {
                    Array.Clear(bMat, 0, 4096);
                    for (int d = 0; d < 64; d++) bMat[d * 65] = 1;
                    var map = CrossMap4096[a];
                    for (int u = 0; u < 4096; u++)
                    {
                        int ru = res[u];
                        if (ru == 0) continue;
                        int pos = map[u];
                        bMat[pos] = (byte)Mod(bMat[pos] - ru, p);
                    }
                    int rk = 0;
                    for (int col = 0; col < 64 && rk < 64; col++)
                    {
                        int piv = rk;
                        while (piv < 64 && bMat[piv * 64 + col] == 0) piv++;
                        if (piv == 64) continue;
                        int rkOff = rk * 64;
                        if (piv != rk)
                        {
                            int pivOff = piv * 64;
                            for (int j = col; j < 64; j++) (bMat[rkOff + j], bMat[pivOff + j]) = (bMat[pivOff + j], bMat[rkOff + j]);
                        }
                        byte scale = inv[bMat[rkOff + col]];
                        bMat[rkOff + col] = 1;
                        for (int j = col + 1; j < 64; j++)
                        {
                            byte v = bMat[rkOff + j];
                            if (v != 0) bMat[rkOff + j] = modP[v * scale];
                        }
                        for (int i = rk + 1; i < 64; i++)
                        {
                            int iOff = i * 64;
                            byte f = bMat[iOff + col];
                            if (f == 0) continue;
                            bMat[iOff + col] = 0;
                            int mult = p - f;
                            for (int j = col + 1; j < 64; j++)
                            {
                                byte pv = bMat[rkOff + j];
                                if (pv != 0) bMat[iOff + j] = modP[bMat[iOff + j] + mult * pv];
                            }
                        }
                        rk++;
                    }
                    ranks[a] = rk;
                }
                return ranks;
            }

            int[] mat = new int[64 * 64];
            for (int a = 0; a < 3; a++)
            {
                Array.Clear(mat);
                for (int d = 0; d < 64; d++) mat[d * 65] = 1;
                var map = CrossMap4096[a];
                for (int u = 0; u < 4096; u++)
                {
                    int ru = res[u];
                    if (ru == 0) continue;
                    int pos = map[u];
                    mat[pos] = Mod(mat[pos] - ru, p);
                }
                int rk = 0;
                for (int col = 0; col < 64 && rk < 64; col++)
                {
                    int piv = rk;
                    while (piv < 64 && mat[piv * 64 + col] == 0) piv++;
                    if (piv == 64) continue;
                    if (piv != rk)
                        for (int j = col; j < 64; j++) (mat[rk * 64 + j], mat[piv * 64 + j]) = (mat[piv * 64 + j], mat[rk * 64 + j]);
                    int inv = Reciprocal(mat[rk * 64 + col], p);
                    for (int j = col; j < 64; j++) mat[rk * 64 + j] = mat[rk * 64 + j] * inv % p;
                    for (int i = rk + 1; i < 64; i++)
                    {
                        int f = mat[i * 64 + col];
                        if (f == 0) continue;
                        for (int j = col; j < 64; j++) mat[i * 64 + j] = Mod(mat[i * 64 + j] - f * mat[rk * 64 + j], p);
                    }
                    rk++;
                }
                ranks[a] = rk;
            }
            return ranks;
        }

        // Check cheap 4x4 matrix-rank sums (~2 us) and 47x16 leg spans (~12 us)
        // before running early-exit upper-triangular 256xR paired-rank elimination.
        internal static bool FullFeasible(int[] x, int p) =>
            x.Length >= 40 * Width && x.Length % Width == 0 && HasProducts(x) &&
            MinMatrixRankSum(x, p) >= 64 &&
            LegRank(x, 0, p) == 16 && LegRank(x, 1, p) == 16 && LegRank(x, 2, p) == 16 &&
            FullPairedRanks(x, p);

        private readonly record struct ModeFlat(int[] Basis, int[] Pivots, int BasisCount, int[] Edited);

        private static bool TryInsertRow16(ReadOnlySpan<int> vec, int[] basis, int[] pivots, ref int count, int p, bool commit)
        {
            if (!vec.ContainsAnyExcept(0)) return false;
            Span<int> w = stackalloc int[16];
            vec.CopyTo(w);
            for (int r = 0; r < count; r++)
            {
                int f = w[pivots[r]];
                if (f == 0) continue;
                int bOff = 16 * r;
                for (int c = 0; c < 16; c++) w[c] = Mod(w[c] - f * basis[bOff + c], p);
            }
            for (int c = 0; c < 16; c++)
            {
                if (w[c] == 0) continue;
                if (!commit) return true;
                int inv = Reciprocal(w[c], p);
                int dst = 16 * count;
                for (int j = 0; j < 16; j++) basis[dst + j] = w[j] * inv % p;
                pivots[count++] = c;
                return true;
            }
            return false;
        }

        private static void ExtendModeFlat(ModeFlat mode, ulong available, int k, int p,
            HashSet<ulong> output, ref int statesUsed, int maxStates, ref bool exact)
        {
            if (!exact || mode.BasisCount > k || BitOperations.PopCount(available) < k) return;
            int[] workBasis = new int[16 * 16];
            int[] workPivots = new int[16];
            Array.Copy(mode.Basis, workBasis, 16 * mode.BasisCount);
            Array.Copy(mode.Pivots, workPivots, mode.BasisCount);
            int curDim = mode.BasisCount, localStates = statesUsed;
            bool localExact = exact;
            var seen = new HashSet<ulong>();

            void Visit()
            {
                if (!localExact) return;
                if (++localStates > maxStates) { localExact = false; return; }
                ulong inside = 0;
                for (ulong it = available; it != 0; it &= it - 1)
                {
                    int idx = BitOperations.TrailingZeroCount(it);
                    if (!TryInsertRow16(mode.Edited.AsSpan(16 * idx, 16), workBasis, workPivots, ref curDim, p, commit: false))
                        inside |= 1UL << idx;
                }
                if (!seen.Add(inside)) return;
                if (inside == available || curDim == k)
                {
                    if (BitOperations.PopCount(inside) >= k) output.Add(inside);
                    return;
                }
                for (ulong it = available & ~inside; it != 0; it &= it - 1)
                {
                    int idx = BitOperations.TrailingZeroCount(it);
                    if (!TryInsertRow16(mode.Edited.AsSpan(16 * idx, 16), workBasis, workPivots, ref curDim, p, commit: true))
                        continue;
                    Visit();
                    curDim--;
                    if (!localExact) return;
                }
            }
            Visit();
            statesUsed = localStates;
            exact = localExact;
        }

        private static void TryThreeModeFlats(ModeFlat[] modes, int n, int k, int p, int maxStates,
            out List<ulong> surviving, out bool exact)
        {
            exact = true;
            int statesUsed = 0;
            var sets = new HashSet<ulong> { n == 64 ? ulong.MaxValue : (1UL << n) - 1 };
            for (int m = 0; m < 3; m++)
            {
                var next = new HashSet<ulong>();
                foreach (ulong avail in sets)
                {
                    ExtendModeFlat(modes[m], avail, k, p, next, ref statesUsed, maxStates, ref exact);
                    if (!exact) { surviving = []; return; }
                }
                sets = next;
                if (sets.Count == 0) { surviving = []; return; }
            }
            surviving = [.. sets];
        }

        private static bool BinomExceeds(int n, int k, int limit)
        {
            if (k < 0 || k > n) return false;
            k = Math.Min(k, n - k);
            long c = 1;
            for (int i = 1; i <= k; i++)
            {
                c = c * (n - k + i) / i;
                if (c > limit) return true;
            }
            return false;
        }

        private static bool TryEnumerateFlatSubsets(List<ulong> flats, int k, int maxSets, out List<ulong> subsets)
        {
            foreach (ulong m in flats)
                if (BinomExceeds(BitOperations.PopCount(m), k, maxSets))
                {
                    subsets = [];
                    return false;
                }
            var seen = new HashSet<ulong>();
            bool overflow = false;
            void Recurse(ulong pool, ulong cur, int need)
            {
                if (overflow) return;
                if (need == 0)
                {
                    if (seen.Add(cur) && seen.Count > maxSets) overflow = true;
                    return;
                }
                while (BitOperations.PopCount(pool) >= need)
                {
                    ulong bit = pool & (~pool + 1);
                    pool ^= bit;
                    Recurse(pool, cur | bit, need - 1);
                    if (overflow) return;
                }
            }
            foreach (ulong m in flats)
            {
                Recurse(m, 0, k);
                if (overflow)
                {
                    subsets = [];
                    return false;
                }
            }
            subsets = [.. seen];
            return true;
        }

        // Universal local lower bound on single-step product replacements over F_p
        // holding untouched products fixed: combines cross-flattening deficit,
        // 216 <2, 2, 2> Winograd subproblem active-product deficits,
        // paired-span quotient co-loop/girth deficit, residual quotient rank,
        // three-orientation matrix-rank flat intersection across all three legs,
        // and exhaustive Koszul/substitution/peeling screening on small surviving families.
        private static int AnalyzeThreeModeReplacement(int[] x, int p, int[] res, int? precomputedCfMin,
            int[][]? quotOut, int[]? needDropOut, int[]? residualRowTouch, out List<ulong>? survivingFlats,
            int[]? basisInv48 = null) =>
            AnalyzeThreeModeReplacementCore(x, p, res, precomputedCfMin, quotOut, null, needDropOut,
                residualRowTouch, out survivingFlats, out _, out _, screenMaxSets: 256, cachedEntry: null,
                basisInv48: basisInv48);

        private static int AnalyzeThreeModeReplacementCore(int[] x, int p, int[] res, int? precomputedCfMin,
            int[][]? quotOut, int[]? rkQOut, int[]? needDropOut, int[]? residualRowTouch,
            out List<ulong>? survivingFlats, out List<ulong>? guideFlats, out SubproblemSummary sub216Out,
            int screenMaxSets, LiveDefect.Entry? cachedEntry, int maxUsefulBound = 64,
            int[]? basisInv48 = null, SubproblemSummary? precomputedSub216 = null)
        {
            survivingFlats = null;
            guideFlats = null;
            int n = x.Length / Width;
            var sub216 = precomputedSub216 ?? Evaluate216(x, p, basisInv48, res);
            sub216Out = sub216;
            if (!res.AsSpan().ContainsAnyExcept(0)) return 0;
            int cfMin = precomputedCfMin ?? CrossFlatteningRanks(x, p, res).Min();
            int bound = Math.Max(1, (64 - cfMin + 3) / 4);
            if (sub216.DeficientBlocks > 0)
                bound = Math.Max(bound, 7 - sub216.MinActive);
            if (sub216.MaxCoLoopNeed > 0)
                bound = Math.Max(bound, sub216.MaxCoLoopNeed);
            var (ancCoreMask, ancMinDrops) = DetectPartialAncestorConstraint(x, p, basisInv48);
            if (ancMinDrops > 0)
                bound = Math.Max(bound, ancMinDrops);
            // The matrices never escape this call. Keep the smaller retained bases
            // separate so parallel and nested searches can safely reuse the scratch storage.
            var modes = new ModeFlat[3];
            bool allFullPaired;
            int[] scratch = ArrayPool<int>.Shared.Rent(256 * (2 * n + 16));
            try
            {
                allFullPaired = AnalyzeReplacementModes(x, p, res, modes, scratch, ref bound,
                    quotOut, rkQOut, needDropOut, residualRowTouch);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(scratch);
            }

            if (bound > maxUsefulBound) return bound;

            if (allFullPaired)
            {
                Array.Sort(modes, (u, v) => v.BasisCount.CompareTo(u.BasisCount));
                LiveDefect.Entry? entry = cachedEntry;
                int? errCount = null;
                bool canScreen = screenMaxSets > 0 && HasProducts(x);
                var defMasks = sub216.DeficientActiveMasks;
                var coLoopCovers = sub216.CoLoopCovers;
                while (bound < n)
                {
                    if (bound > maxUsefulBound) break;
                    TryThreeModeFlats(modes, n, bound, p, maxStates: 4096, out var flats, out bool exact);
                    if (!exact) break;
                    if (flats.Count > 0)
                    {
                        if (coLoopCovers is { Length: > 0 })
                            flats.RemoveAll(f => Violates216CoLoopCover(coLoopCovers, f));
                        else if (defMasks.Length > 0)
                            flats.RemoveAll(f => Violates216BlockCover(defMasks, f));
                        if (ancMinDrops > 0)
                            flats.RemoveAll(f => BitOperations.PopCount(f & ancCoreMask) < ancMinDrops);
                    }
                    if (flats.Count > 0)
                    {
                        guideFlats = flats;
                        if (canScreen && bound < 26 && TryEnumerateFlatSubsets(flats, bound, screenMaxSets, out var subsets))
                        {
                            errCount ??= res.Count(v => v != 0);
                            entry ??= LiveDefect.Inspect(LiveDefect.Pack(x), errCount, [], p);
                            var viable = new List<ulong>(subsets.Count);
                            foreach (ulong sub in subsets)
                            {
                                if (ancMinDrops > 0 && BitOperations.PopCount(sub & ancCoreMask) < ancMinDrops)
                                    continue;
                                if (coLoopCovers is { Length: > 0 } && Violates216CoLoopCover(coLoopCovers, sub))
                                    continue;
                                if (defMasks.Length > 0 && Violates216BlockCover(defMasks, sub))
                                    continue;
                                if (!LiveDefect.Screen(entry, p, sub, out _))
                                    viable.Add(sub);
                            }
                            if (viable.Count == 0)
                            {
                                bound++;
                                continue;
                            }
                            survivingFlats = viable;
                            guideFlats = viable;
                            break;
                        }
                        survivingFlats = flats;
                        break;
                    }
                    bound++;
                }
            }
            return bound;
        }

        private static bool AnalyzeReplacementModes(int[] x, int p, int[] res, ModeFlat[] modes,
            Span<int> scratch, ref int bound, int[][]? quotOut, int[]? rkQOut, int[]? needDropOut, int[]? residualRowTouch)
        {
            int n = x.Length / Width;
            int inv4 = Reciprocal(4 % p, p);
            int stride = n + 16;
            Span<int> aug = scratch[..(256 * stride)];
            Span<int> quot = scratch.Slice(256 * stride, 256 * n);
            Span<int> supp = stackalloc int[4];
            Span<int> qPivCol = stackalloc int[n];
            Span<int> pivToProd = stackalloc int[n];
            bool allFullPaired = n <= 62;

            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                aug.Clear();
                quot.Clear();
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[Width * t + 16 * b + j];
                        if (bj == 0) continue;
                        for (int k = 0; k < 16; k++)
                        {
                            int v = bj * x[Width * t + 16 * c + k] % p;
                            aug[(16 * j + k) * stride + t] = v;
                            quot[(16 * j + k) * n + t] = v;
                        }
                    }
                for (int h = 0; h < 256; h++)
                    for (int i = 0; i < 16; i++)
                        aug[h * stride + n + i] = res[Index47(a, i, h)];

                for (int i = 0; i < 16; i++)
                {
                    int sc = 0;
                    for (int h = 0; h < 256; h++)
                        if (TargetTensor4[Index47(a, i, h)] != 0) supp[sc++] = h;
                    for (int t = 0; t < n; t++)
                    {
                        int dot = (quot[supp[0] * n + t] + quot[supp[1] * n + t] + quot[supp[2] * n + t] + quot[supp[3] * n + t]) * inv4 % p;
                        if (dot == 0) continue;
                        for (int q = 0; q < 4; q++)
                            quot[supp[q] * n + t] = Mod(quot[supp[q] * n + t] - dot, p);
                    }
                }

                int rkM = 0;
                for (int col = 0; col < n && rkM < 256; col++)
                {
                    int piv = rkM;
                    while (piv < 256 && aug[piv * stride + col] == 0) piv++;
                    if (piv == 256) continue;
                    if (piv != rkM)
                        for (int j = col; j < stride; j++) (aug[rkM * stride + j], aug[piv * stride + j]) = (aug[piv * stride + j], aug[rkM * stride + j]);
                    int inv = Reciprocal(aug[rkM * stride + col], p);
                    aug[rkM * stride + col] = 1;
                    for (int j = col + 1; j < stride; j++) aug[rkM * stride + j] = aug[rkM * stride + j] * inv % p;
                    for (int i = 0; i < 256; i++)
                    {
                        if (i == rkM) continue;
                        int f = aug[i * stride + col];
                        if (f == 0) continue;
                        aug[i * stride + col] = 0;
                        for (int j = col + 1; j < stride; j++) aug[i * stride + j] = Mod(aug[i * stride + j] - f * aug[rkM * stride + j], p);
                    }
                    pivToProd[rkM++] = col;
                }

                if (residualRowTouch != null)
                {
                    for (int r = 0; r < rkM; r++)
                    {
                        int nzRhs = 0;
                        for (int i = 0; i < 16; i++) if (aug[r * stride + n + i] != 0) nzRhs++;
                        if (nzRhs > 0) residualRowTouch[pivToProd[r]] += nzRhs;
                    }
                }

                int qa;
                if (rkM == n)
                {
                    int[] hBasis = new int[16 * 16];
                    int[] hPivots = new int[16];
                    int hCount = 0;
                    for (int row = n; row < 256 && hCount < 16; row++)
                        TryInsertRow16(aug.Slice(row * stride + n, 16), hBasis, hPivots, ref hCount, p, commit: true);
                    qa = hCount;
                    if (allFullPaired)
                    {
                        int[] edited = new int[n * 16];
                        for (int row = 0; row < n; row++)
                            for (int j = 0; j < 16; j++)
                                edited[16 * row + j] = (aug[row * stride + n + j] + x[Width * row + 16 * a + j]) % p;
                        modes[a] = new(hBasis, hPivots, hCount, edited);
                    }
                }
                else
                {
                    allFullPaired = false;
                    int rkAug = rkM;
                    for (int col = n; col < stride && rkAug < 256; col++)
                    {
                        int piv = rkAug;
                        while (piv < 256 && aug[piv * stride + col] == 0) piv++;
                        if (piv == 256) continue;
                        if (piv != rkAug)
                            for (int j = col; j < stride; j++) (aug[rkAug * stride + j], aug[piv * stride + j]) = (aug[piv * stride + j], aug[rkAug * stride + j]);
                        int inv = Reciprocal(aug[rkAug * stride + col], p);
                        for (int j = col + 1; j < stride; j++) aug[rkAug * stride + j] = aug[rkAug * stride + j] * inv % p;
                        for (int i = rkAug + 1; i < 256; i++)
                        {
                            int f = aug[i * stride + col];
                            if (f == 0) continue;
                            for (int j = col + 1; j < stride; j++) aug[i * stride + j] = Mod(aug[i * stride + j] - f * aug[rkAug * stride + j], p);
                        }
                        rkAug++;
                    }
                    qa = rkAug - rkM;
                }
                bound = Math.Max(bound, qa);

                int rkQ = 0;
                for (int col = 0; col < n && rkQ < 256; col++)
                {
                    int piv = rkQ;
                    while (piv < 256 && quot[piv * n + col] == 0) piv++;
                    if (piv == 256) continue;
                    if (piv != rkQ)
                        for (int j = col; j < n; j++) (quot[rkQ * n + j], quot[piv * n + j]) = (quot[piv * n + j], quot[rkQ * n + j]);
                    int inv = Reciprocal(quot[rkQ * n + col], p);
                    quot[rkQ * n + col] = 1;
                    for (int j = col + 1; j < n; j++) quot[rkQ * n + j] = quot[rkQ * n + j] * inv % p;
                    for (int i = rkQ + 1; i < 256; i++)
                    {
                        int f = quot[i * n + col];
                        if (f == 0) continue;
                        quot[i * n + col] = 0;
                        for (int j = col + 1; j < n; j++) quot[i * n + j] = Mod(quot[i * n + j] - f * quot[rkQ * n + j], p);
                    }
                    qPivCol[rkQ++] = col;
                }
                if (quotOut != null)
                {
                    if (rkQOut == null) Array.Clear(quotOut[a]);
                    else rkQOut[a] = rkQ;
                    quot[..(rkQ * n)].CopyTo(quotOut[a]);
                }
                if (needDropOut != null) needDropOut[a] = Math.Max(0, rkQ - Math.Max(0, rkM - 16));
                int miss = Math.Max(0, 16 - (rkM - rkQ));
                bound = Math.Max(bound, miss);
                if (rkM == n && miss > 0)
                {
                    for (int r = rkQ - 1; r > 0; r--)
                    {
                        int pc = qPivCol[r];
                        for (int i = 0; i < r; i++)
                        {
                            int f = quot[i * n + pc];
                            if (f == 0) continue;
                            quot[i * n + pc] = 0;
                            for (int j = pc + 1; j < n; j++)
                                quot[i * n + j] = Mod(quot[i * n + j] - f * quot[r * n + j], p);
                        }
                    }
                    int coLoops = 0;
                    for (int r = 0; r < rkQ; r++)
                    {
                        int weight = 0;
                        for (int j = 0; j < n; j++) if (quot[r * n + j] != 0) weight++;
                        if (weight == 1) coLoops++;
                    }
                    if (coLoops < miss) bound = Math.Max(bound, miss + 1);
                }
            }

            return allFullPaired;
        }

        internal static int MinReplacementBound(int[] x, int p, int[]? residual = null, int? precomputedCfMin = null,
            int[]? basisInv48 = null) =>
            AnalyzeThreeModeReplacement(x, p, residual ?? FieldResidual(x, p), precomputedCfMin, null, null, null, out _, basisInv48);

        internal static int MinReplacementBoundBounded(int[] x, int p, int[] residual, int precomputedCfMin, int maxUsefulBound,
            int[]? basisInv48 = null, SubproblemSummary? precomputedSub216 = null) =>
            AnalyzeThreeModeReplacementCore(x, p, residual, precomputedCfMin, null, null, null, null,
                out _, out _, out _, screenMaxSets: 256, cachedEntry: null, maxUsefulBound: maxUsefulBound,
                basisInv48: basisInv48, precomputedSub216: precomputedSub216);

        internal sealed record QuotientProfile(
            ulong ContentHash,
            ulong BasisHash,
            int P,
            int N,
            int[] Factors,
            int[] Residual,
            int[] ErrorCells,
            int[] Touch,
            int[] ResidualRowTouch,
            int[][] QuotRows,
            int[] RkQ,
            int[] NeedDrop,
            int ThreeModeBound,
            List<ulong>? SurvivingFlats,
            List<ulong>? GuideFlats,
            SubproblemSummary Sub216,
            ulong AncestorCoreMask,
            int AncestorMinDrops);

        private static readonly ConditionalWeakTable<int[], QuotientProfile> ArrayQuotientProfiles = new();
        private static readonly ConditionalWeakTable<LiveDefect.Entry, QuotientProfile> EntryQuotientProfiles = new();

        private static ulong HashFactors(ReadOnlySpan<int> x, int p)
        {
            ulong h = 14695981039346656037UL ^ (ulong)p;
            for (int i = 0; i < x.Length; i++)
                h = unchecked((h ^ (ulong)(uint)x[i]) * 1099511628211UL);
            return h;
        }

        private static ulong ComputeBasisHash(int[]? basisInv48, int p) =>
            basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48) ? HashFactors(basisInv48, p) : 0UL;

        internal static QuotientProfile GetQuotientProfile(int[]? x, int[]? residual, int p,
            LiveDefect.Entry? cachedEntry = null, int[]? basisInv48 = null)
        {
            ulong basisHash = ComputeBasisHash(basisInv48, p);
            if (cachedEntry != null)
            {
                if (EntryQuotientProfiles.TryGetValue(cachedEntry, out var cachedProf) &&
                    cachedProf.P == p && cachedProf.BasisHash == basisHash)
                    return cachedProf;
                int[] xf = Array.ConvertAll(cachedEntry.Factors, b => (int)b);
                int[] res = FieldResidual(xf, p);
                var builtEntry = BuildQuotientProfile(xf, res, p, HashFactors(xf, p), basisHash, cachedEntry, basisInv48);
                EntryQuotientProfiles.AddOrUpdate(cachedEntry, builtEntry);
                return builtEntry;
            }
            ArgumentNullException.ThrowIfNull(x);
            ulong hash = HashFactors(x, p);
            if (ArrayQuotientProfiles.TryGetValue(x, out var existing) &&
                existing.ContentHash == hash && existing.BasisHash == basisHash && existing.P == p)
                return existing;
            int[] r = residual ?? FieldResidual(x, p);
            var built = BuildQuotientProfile(x.ToArray(), r, p, hash, basisHash, null, basisInv48);
            ArrayQuotientProfiles.AddOrUpdate(x, built);
            return built;
        }

        private static QuotientProfile BuildQuotientProfile(int[] x, int[] residual, int p, ulong hash, ulong basisHash,
            LiveDefect.Entry? cachedEntry, int[]? basisInv48)
        {
            int n = x.Length / Width;
            int[] touch = new int[n];
            int[] residualRowTouch = new int[n];
            var errCells = new List<int>(64);
            for (int u = 0; u < 4096; u++)
            {
                if (residual[u] == 0) continue;
                errCells.Add(u);
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                for (int t = 0; t < n; t++)
                {
                    int m = (x[Width * t + u0] != 0 ? 1 : 0) +
                        (x[Width * t + 16 + u1] != 0 ? 1 : 0) +
                        (x[Width * t + 32 + u2] != 0 ? 1 : 0);
                    if (m >= 2) touch[t] += m == 3 ? 3 : 1;
                }
            }
            int[][] quotRows = [new int[256 * n], new int[256 * n], new int[256 * n]];
            int[] rkQ = new int[3];
            int[] needDrop = new int[3];
            int threeModeBound = AnalyzeThreeModeReplacementCore(x, p, residual, null, quotRows, rkQ, needDrop,
                residualRowTouch, out var survivingFlats, out var guideFlats, out var sub216,
                screenMaxSets: 256, cachedEntry: cachedEntry, basisInv48: basisInv48);
            for (int a = 0; a < 3; a++)
                if (rkQ[a] * n < quotRows[a].Length)
                    Array.Resize(ref quotRows[a], rkQ[a] * n);
            var (ancMask, ancDrops) = DetectPartialAncestorConstraint(x, p, basisInv48);
            return new(hash, basisHash, p, n, x, residual, [.. errCells], touch, residualRowTouch, quotRows, rkQ, needDrop,
                threeModeBound, survivingFlats, guideFlats, sub216, ancMask, ancDrops);
        }

        // Select a replacement window S combining 3-orientation matrix-rank flats,
        // 3-mode paired-span quotient cocircuits (M_a mod T_a), and residual projections.
        internal static int[] SelectQuotientWindow(int[] x, int[] residual, int p, int desiredWidth, Random rng, out int coverBound) =>
            SelectQuotientWindowCore(GetQuotientProfile(x, residual, p, null), p, desiredWidth, rng, out coverBound, diversify: false);

        internal static int[] SelectQuotientWindowCore(QuotientProfile prof, int p, int desiredWidth, Random rng,
            out int coverBound, bool diversify)
        {
            int n = prof.N;
            int width = Math.Clamp(desiredWidth, 1, n);
            int[] touch = prof.Touch;
            int[] residualRowTouch = prof.ResidualRowTouch;
            int[] x = prof.Factors;
            int[] errCells = prof.ErrorCells;

            Span<int> focusTouch = stackalloc int[n];
            focusTouch.Clear();
            if (errCells.Length > 0)
            {
                int picks = Math.Min(2, errCells.Length);
                for (int q = 0; q < picks; q++)
                {
                    int u = errCells[rng.Next(errCells.Length)];
                    int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                    for (int t = 0; t < n; t++)
                    {
                        int m = (x[Width * t + u0] != 0 ? 1 : 0) +
                            (x[Width * t + 16 + u1] != 0 ? 1 : 0) +
                            (x[Width * t + 32 + u2] != 0 ? 1 : 0);
                        if (m >= 2) focusTouch[t] += m == 3 ? 6 : 2;
                    }
                }
            }

            int maxPermBase = 4;
            for (int t = 0; t < n; t++)
                maxPermBase = Math.Max(maxPermBase, 2 * residualRowTouch[t] + touch[t]);

            ulong bestCover = 0;
            int bestCoverSize = n + 1;
            int minCoverSeen = n + 1;
            int maxRkQ = Math.Max(1, Math.Max(prof.RkQ[0], Math.Max(prof.RkQ[1], prof.RkQ[2])));
            int[] work = new int[maxRkQ * n];
            int[] perm = new int[n];
            Span<int> permKeys = stackalloc int[n];
            ulong[] cocircuits = new ulong[maxRkQ];
            bool[] usedRow = new bool[maxRkQ];
            int[] modeOrder = [0, 1, 2];
            Array.Sort(modeOrder, (u, v) => prof.NeedDrop[v].CompareTo(prof.NeedDrop[u]));
            if (prof.NeedDrop[modeOrder[0]] == prof.NeedDrop[modeOrder[1]] && rng.Next(2) == 0)
                (modeOrder[0], modeOrder[1]) = (modeOrder[1], modeOrder[0]);

            for (int trial = 0; trial < 2; trial++)
            {
                for (int t = 0; t < n; t++) perm[t] = t;
                if (trial == 1 && diversify)
                {
                    rng.Shuffle(perm);
                }
                else
                {
                    int permJitter = trial == 0
                        ? Math.Max(8, maxPermBase / 3 + 1)
                        : Math.Max(18, (maxPermBase * 2) / 3 + 6);
                    for (int t = 0; t < n; t++)
                        permKeys[t] = 2 * residualRowTouch[t] + touch[t] + focusTouch[t] + rng.Next(permJitter);
                    for (int i = 1; i < n; i++)
                    {
                        int pt = perm[i], kt = permKeys[pt], j = i - 1;
                        while (j >= 0 && permKeys[perm[j]] > kt) { perm[j + 1] = perm[j]; j--; }
                        perm[j + 1] = pt;
                    }
                }

                ulong cover = 0;
                foreach (int a in modeOrder)
                {
                    int drop = prof.NeedDrop[a];
                    int rowsA = prof.RkQ[a];
                    if (drop == 0 || rowsA == 0) continue;
                    var qm = prof.QuotRows[a];
                    for (int h = 0; h < rowsA; h++)
                        for (int col = 0; col < n; col++)
                            work[h * n + col] = qm[h * n + perm[col]];

                    int rk = 0;
                    for (int col = 0; col < n && rk < rowsA; col++)
                    {
                        int piv = rk;
                        while (piv < rowsA && work[piv * n + col] == 0) piv++;
                        if (piv == rowsA) continue;
                        if (piv != rk)
                            for (int j = col; j < n; j++) (work[rk * n + j], work[piv * n + j]) = (work[piv * n + j], work[rk * n + j]);
                        int inv = Reciprocal(work[rk * n + col], p);
                        work[rk * n + col] = 1;
                        for (int j = col + 1; j < n; j++) work[rk * n + j] = work[rk * n + j] * inv % p;
                        for (int i = 0; i < rowsA; i++)
                        {
                            if (i == rk || work[i * n + col] == 0) continue;
                            int f = work[i * n + col];
                            work[i * n + col] = 0;
                            for (int j = col + 1; j < n; j++) work[i * n + j] = Mod(work[i * n + j] - f * work[rk * n + j], p);
                        }
                        rk++;
                    }

                    Array.Clear(usedRow, 0, rk);
                    for (int r = 0; r < rk; r++)
                    {
                        ulong mask = 0;
                        for (int col = 0; col < n; col++)
                            if (work[r * n + col] != 0) mask |= 1UL << perm[col];
                        cocircuits[r] = mask;
                    }

                    int rowJitter = Math.Max(16, maxPermBase / 2 + 1);
                    for (int step = 0; step < drop && step < rk; step++)
                    {
                        int bestRow = -1, bestAdd = int.MaxValue, bestWeight = int.MinValue;
                        for (int r = 0; r < rk; r++)
                        {
                            if (usedRow[r]) continue;
                            int add = BitOperations.PopCount(cocircuits[r] & ~cover);
                            int w = rng.Next(rowJitter);
                            for (ulong bits = cocircuits[r]; bits != 0; bits &= bits - 1)
                            {
                                int t = BitOperations.TrailingZeroCount(bits);
                                w += 4 * residualRowTouch[t] + touch[t] + focusTouch[t];
                            }
                            if (add < bestAdd || (add == bestAdd && w > bestWeight))
                            {
                                bestAdd = add;
                                bestWeight = w;
                                bestRow = r;
                            }
                        }
                        if (bestRow < 0) break;
                        usedRow[bestRow] = true;
                        cover |= cocircuits[bestRow];
                    }
                }

                int sz = BitOperations.PopCount(cover);
                if (sz < minCoverSeen) minCoverSeen = sz;
                if (sz < bestCoverSize || (sz <= bestCoverSize + 1 && rng.Next(2) == 0))
                {
                    bestCoverSize = sz;
                    bestCover = cover;
                }
            }

            coverBound = Math.Max(minCoverSeen <= n ? minCoverSeen : 0,
                Math.Max(prof.ThreeModeBound, prof.AncestorMinDrops));
            var flatSource = prof.SurvivingFlats is { Count: > 0 } ? prof.SurvivingFlats : prof.GuideFlats;
            ulong flatMask = flatSource is { Count: > 0 } ? flatSource[rng.Next(flatSource.Count)] : 0UL;
            ulong donorBonusMask = prof.Sub216.DeficientBlocks > 0
                ? (prof.Sub216.WorstTwoLegDonors | prof.Sub216.WorstOneLegDonors)
                : 0UL;
            Span<int> hScores = stackalloc int[n];
            int maxH = 32;
            for (int t = 0; t < n; t++)
            {
                int hs = 48 * residualRowTouch[t] + 4 * touch[t] + 12 * focusTouch[t] +
                    (((donorBonusMask >> t) & 1UL) != 0 ? 96 : 0);
                hScores[t] = hs;
                if (hs > maxH) maxH = hs;
            }
            int jitterSpan = diversify ? Math.Max(220, maxH + 64) : Math.Max(112, (maxH * 3) / 4 + 24);
            int coverBonus = diversify ? maxH / 2 + 128 : 1_000_000;
            int[] candidates = new int[n];
            Span<int> totalKeys = stackalloc int[n];
            for (int t = 0; t < n; t++)
            {
                candidates[t] = t;
                totalKeys[t] = ((flatMask & (1UL << t)) != 0 ? 2_000_000 : 0) +
                    ((bestCover & (1UL << t)) != 0 ? coverBonus : 0) +
                    hScores[t] + rng.Next(jitterSpan);
            }
            for (int i = 1; i < n; i++)
            {
                int ct = candidates[i], kt = totalKeys[ct], j = i - 1;
                while (j >= 0 && totalKeys[candidates[j]] < kt) { candidates[j + 1] = candidates[j]; j--; }
                candidates[j + 1] = ct;
            }

            // Guarantee exact-closure windows cover both the worst <2, 2, 2> outside-donor deficit
            // and Theorem 4's minimum core-drop requirement when width permits.
            if (!diversify)
            {
                ulong winMask = 0;
                for (int i = 0; i < width; i++) winMask |= 1UL << candidates[i];
                if (prof.Sub216.DeficientBlocks > 0)
                {
                    ulong worstA = prof.Sub216.WorstActiveMask;
                    int needOut = Math.Min(width, Math.Max(0, 7 - BitOperations.PopCount(worstA)));
                    int haveOut = BitOperations.PopCount(winMask & ~worstA);
                    for (int outIdx = width; haveOut < needOut && outIdx < n; outIdx++)
                    {
                        int addT = candidates[outIdx];
                        if (((worstA >> addT) & 1UL) != 0) continue;
                        for (int inIdx = width - 1; inIdx >= 0; inIdx--)
                        {
                            int dropT = candidates[inIdx];
                            if (((worstA >> dropT) & 1UL) == 0) continue;
                            (candidates[inIdx], candidates[outIdx]) = (candidates[outIdx], candidates[inIdx]);
                            winMask = (winMask & ~(1UL << dropT)) | (1UL << addT);
                            haveOut++;
                            break;
                        }
                    }
                }
                if (prof.AncestorMinDrops > 0 && width >= prof.AncestorMinDrops)
                {
                    ulong core = prof.AncestorCoreMask;
                    int haveCore = BitOperations.PopCount(winMask & core);
                    for (int outIdx = width; haveCore < prof.AncestorMinDrops && outIdx < n; outIdx++)
                    {
                        int addT = candidates[outIdx];
                        if (((core >> addT) & 1UL) == 0) continue;
                        for (int inIdx = width - 1; inIdx >= 0; inIdx--)
                        {
                            int dropT = candidates[inIdx];
                            if (((core >> dropT) & 1UL) != 0) continue;
                            (candidates[inIdx], candidates[outIdx]) = (candidates[outIdx], candidates[inIdx]);
                            winMask = (winMask & ~(1UL << dropT)) | (1UL << addT);
                            haveCore++;
                            break;
                        }
                    }
                }
            }
            return candidates[..width];
        }

        // Freeze all baseline measurements atomically once initialized consistently.
        internal static void EnsureBaselineSupport(PrimeLane lane)
        {
            if (lane.Best.Length != lane.Rank * Width) return;
            if (lane.BaselineSupport.Length > 0 &&
                lane.BaselineErrors == lane.BaselineSupport.Length &&
                lane.BaselineMinCrossRank > 0 &&
                lane.BaselineTargetHoles <= lane.BaselineErrors &&
                lane.BaselineTargetHoles < 64)
                return;
            int[] res = FieldResidual(lane.Best, lane.P);
            lane.BaselineSupport = Enumerable.Range(0, 4096).Where(u => res[u] != 0).ToArray();
            lane.BaselineErrors = lane.BaselineSupport.Length;
            lane.BaselineTargetHoles = CountTargetHoles(res);
            lane.BaselineMinCrossRank = CrossFlatteningRanks(lane.Best, lane.P, res).Min();
        }

        internal static int CountInheritedErrors(PrimeLane lane, ReadOnlySpan<int> res)
        {
            if (lane.BaselineSupport.Length == 0) return 0;
            int count = 0;
            foreach (int u in lane.BaselineSupport)
                if (res[u] != 0) count++;
            return count;
        }

        internal static bool ParetoWeakDominates(in PrimeLane.ParetoPoint a, in PrimeLane.ParetoPoint b) =>
            a.Errors <= b.Errors &&
            a.MinCrossRank >= b.MinCrossRank &&
            a.RepairBound <= b.RepairBound &&
            a.DeficientBlocks <= b.DeficientBlocks &&
            a.BlockDeficit <= b.BlockDeficit &&
            a.SpanDeficientBlocks <= b.SpanDeficientBlocks &&
            a.PairedDeficientBlocks <= b.PairedDeficientBlocks &&
            a.LocalRankSumDeficientBlocks <= b.LocalRankSumDeficientBlocks &&
            a.ExactBlocks >= b.ExactBlocks &&
            a.TargetHoles <= b.TargetHoles;

        // Single shared antisymmetric, transitive dominance partial order across all 10 Pareto objectives
        // (breaking complete objective-tuple ties deterministically by lexicographic Factors order).
        internal static bool ParetoDominates(in PrimeLane.ParetoPoint a, in PrimeLane.ParetoPoint b)
        {
            if (!ParetoWeakDominates(in a, in b)) return false;
            if (!ParetoWeakDominates(in b, in a)) return true;
            return a.Factors.AsSpan().SequenceCompareTo(b.Factors) <= 0;
        }

        private static bool TryInsertParetoPoint(PrimeLane lane, PrimeLane.ParetoPoint cand)
        {
            var frontier = lane.ParetoFrontier;
            for (int i = 0; i < frontier.Count; i++)
            {
                var pt = frontier[i];
                if (ParetoDominates(in pt, in cand))
                    return false;
            }
            for (int i = frontier.Count - 1; i >= 0; i--)
            {
                var pt = frontier[i];
                if (ParetoDominates(in cand, in pt))
                    frontier.RemoveAt(i);
            }
            frontier.Add(cand);
            if (frontier.Count > 8)
            {
                // Preserve the minimum-deficient-block, maximum-exact-block, maximum-cross-rank, and minimum-error extremes.
                var minDef = frontier.MinBy(p => (p.DeficientBlocks, p.SpanDeficientBlocks, p.PairedDeficientBlocks,
                    p.LocalRankSumDeficientBlocks, p.BlockDeficit, p.Errors))!;
                var maxExact = frontier.MaxBy(p => (p.ExactBlocks, -p.DeficientBlocks, -p.SpanDeficientBlocks,
                    -p.PairedDeficientBlocks, -p.LocalRankSumDeficientBlocks, -p.Errors))!;
                var minErr = frontier.MinBy(p => (p.Errors, p.DeficientBlocks, -p.MinCrossRank))!;
                var maxCf = frontier.MaxBy(p => (p.MinCrossRank, -p.TargetHoles, -p.Errors))!;
                var worst = frontier
                    .Where(p => !ReferenceEquals(p, minDef) && !ReferenceEquals(p, maxExact) &&
                        !ReferenceEquals(p, minErr) && !ReferenceEquals(p, maxCf))
                    .MaxBy(p => p.Errors + 4 * p.DeficientBlocks + 2 * p.SpanDeficientBlocks +
                        p.PairedDeficientBlocks + p.LocalRankSumDeficientBlocks +
                        p.BlockDeficit + 2 * (64 - p.MinCrossRank) + p.TargetHoles - p.ExactBlocks);
                if (worst != null)
                {
                    frontier.Remove(worst);
                    if (ReferenceEquals(worst, cand)) return false;
                }
                else
                {
                    var removed = frontier[^1];
                    frontier.RemoveAt(frontier.Count - 1);
                    if (ReferenceEquals(removed, cand)) return false;
                }
            }
            return true;
        }

        private static int FactorHammingDistance(ReadOnlySpan<int> a, ReadOnlySpan<int> b)
        {
            int len = Math.Min(a.Length, b.Length);
            int diff = Math.Abs(a.Length - b.Length);
            for (int i = 0; i < len; i++)
                if (a[i] != b[i]) diff++;
            return diff;
        }

        // Protected structural archive for four-law complete (0/0/0/0) candidates up to CleanErrorCeiling(rank),
        // keeping the least-error clean record plus a structurally distinct alternative with a bounded exploration budget
        // that renews only on falling errors, improved nonlinear support cover, reduced normal weight, or additional exact blocks.
        internal static double UpdateProtectedCleanArchive(PrimeLane lane, int[] y, int errors, ReadOnlySpan<int> res,
            in SubproblemSummary sub216, bool isRefresh, out bool cleanRecord)
        {
            cleanRecord = false;
            int w = lane.Rank * Width;
            if (y.Length != w || errors <= 0 || errors > CleanErrorCeiling(lane.Rank)) return 0;
            if (sub216.DeficientBlocks != 0 || sub216.SpanDeficientBlocks != 0 ||
                sub216.PairedDeficientBlocks != 0 || sub216.LocalRankSumDeficientBlocks != 0)
                return 0;

            int blockCeil = BlockErrorCeiling(lane.Rank);
            if (!isRefresh && errors > blockCeil)
                lane.CleanAboveCeilingOffers++;

            var cover = ComputeNonlinearSupportCover(y, lane.P, res);
            int nlCover = cover.TwoLegCoverSize + cover.ColdErrors;
            int targetHoles = CountTargetHoles(res);
            int exactBlocks = sub216.ExactBlocks;
            bool hadAboveCeil = lane.CleanBest.Length == w && lane.CleanBestErrors > blockCeil;
            double reward = 0;

            bool betterMain = lane.CleanBest.Length != w ||
                errors < lane.CleanBestErrors ||
                (errors == lane.CleanBestErrors && (nlCover < lane.CleanBestNonlinearCover ||
                    (nlCover == lane.CleanBestNonlinearCover && (cover.InvisibleErrors < lane.CleanBestInvisibleErrors ||
                        (cover.InvisibleErrors == lane.CleanBestInvisibleErrors && (exactBlocks > lane.CleanBestExactBlocks ||
                            (exactBlocks == lane.CleanBestExactBlocks && targetHoles < lane.CleanBestTargetHoles)))))));

            if (betterMain)
            {
                int[] prevClean = lane.CleanBest;
                int[] prevAlt = lane.CleanAlt;
                int prevErr = lane.CleanBestErrors;

                bool renewBudget = lane.CleanBest.Length != w ||
                    errors < lane.CleanBestErrors ||
                    nlCover < lane.CleanBestNonlinearCover ||
                    exactBlocks > lane.CleanBestExactBlocks;

                var wit = GetJacobianObstructionWitness(y, lane.P);
                if (wit.NormalWeight > 0 && wit.NormalWeight < lane.CleanBestNormalWeight)
                    renewBudget = true;

                lane.CleanBest = y;
                lane.CleanBestErrors = errors;
                lane.CleanBestTargetHoles = targetHoles;
                lane.CleanBestExactBlocks = exactBlocks;
                lane.CleanBestInvisibleErrors = cover.InvisibleErrors;
                lane.CleanBestNonlinearCover = nlCover;
                lane.CleanBestNormalWeight = wit.NormalWeight;

                if (!isRefresh)
                {
                    lane.CleanGains++;
                    if (hadAboveCeil && errors <= blockCeil)
                        lane.CleanBelowCeilingReturns++;
                    if (renewBudget)
                        lane.CleanExploreBudget = 16;
                    if (prevErr < 4097 && errors < prevErr)
                        reward = 0.35 * Math.Log((prevErr + 1.0) / (errors + 1));
                    else if (prevErr == 4097)
                        reward = 0.5;
                }

                RevalidateCleanAlt(lane, prevClean, prevAlt);
                if (!isRefresh)
                    lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);

                cleanRecord = true;
                return reward;
            }

            if (FactorHammingDistance(lane.CleanBest, y) >= 24)
            {
                bool betterAlt = lane.CleanAlt.Length != w ||
                    nlCover < lane.CleanAltNonlinearCover ||
                    (nlCover == lane.CleanAltNonlinearCover && (exactBlocks > lane.CleanAltExactBlocks ||
                        (exactBlocks == lane.CleanAltExactBlocks && errors < lane.CleanAltErrors)));
                if (betterAlt)
                {
                    bool renewAlt = lane.CleanAlt.Length != w ||
                        nlCover < lane.CleanAltNonlinearCover ||
                        errors < lane.CleanAltErrors;
                    lane.CleanAlt = y;
                    lane.CleanAltErrors = errors;
                    lane.CleanAltExactBlocks = exactBlocks;
                    lane.CleanAltNonlinearCover = nlCover;
                    if (!isRefresh)
                    {
                        lane.CleanGains++;
                        if (renewAlt)
                            lane.CleanExploreBudget = Math.Max(lane.CleanExploreBudget, 8);
                        lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);
                    }
                    cleanRecord = true;
                }
            }

            return reward;
        }

        // Ensure CleanAlt always satisfies FactorHammingDistance(CleanBest, CleanAlt) >= 24 after CleanBest
        // promotion or checkpoint restore, repopulating from old primary/alternative and retained lane champions.
        internal static void RevalidateCleanAlt(PrimeLane lane, int[]? extra1 = null, int[]? extra2 = null)
        {
            int w = lane.Rank * Width, p = lane.P;
            if (lane.CleanBest.Length != w)
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
                return;
            }

            int cleanCeil = CleanErrorCeiling(lane.Rank);
            int[]? bestAlt = null;
            int bestErr = 4097, bestEx = -1, bestCov = 99;

            void Consider(int[]? cand)
            {
                if (cand == null || cand.Length != w) return;
                if (FactorHammingDistance(lane.CleanBest, cand) < 24) return;
                Evaluate216FastGate(cand, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !FullFeasible(cand, p)) return;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Count(v => v != 0);
                if (cErr <= 0 || cErr > cleanCeil) return;
                var cSub = Evaluate216(cand, p, lane.BasisInv, cRes);
                if (cSub.DeficientBlocks != 0 || cSub.SpanDeficientBlocks != 0 ||
                    cSub.PairedDeficientBlocks != 0 || cSub.LocalRankSumDeficientBlocks != 0)
                    return;
                var cov = ComputeNonlinearSupportCover(cand, p, cRes);
                int nlCov = cov.TwoLegCoverSize + cov.ColdErrors;
                bool better = bestAlt == null ||
                    nlCov < bestCov ||
                    (nlCov == bestCov && (cSub.ExactBlocks > bestEx ||
                        (cSub.ExactBlocks == bestEx && cErr < bestErr)));
                if (better)
                {
                    bestAlt = cand;
                    bestCov = nlCov;
                    bestEx = cSub.ExactBlocks;
                    bestErr = cErr;
                }
            }

            Consider(lane.CleanAlt);
            Consider(extra1);
            Consider(extra2);
            Consider(lane.BlockBest);
            Consider(lane.ExactBlockBest);
            Consider(lane.FeasibleBest);
            Consider(lane.CrossBest);
            Consider(lane.RepairBest);
            for (int i = 0; i < lane.ParetoFrontier.Count; i++)
                Consider(lane.ParetoFrontier[i].Factors);

            if (bestAlt != null)
            {
                lane.CleanAlt = bestAlt;
                lane.CleanAltErrors = bestErr;
                lane.CleanAltExactBlocks = bestEx;
                lane.CleanAltNonlinearCover = bestCov;
            }
            else
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
            }
        }

        // Update all feasible champion slots (FeasibleBest, RepairBest, CrossBest, BlockBest, ExactBlockBest)
        // plus the non-dominated ParetoFrontier and Protected Clean Archive independently, rewarding error reduction,
        // local repair-bound reduction, nonlinear support-cover reduction, aggressive cross-flattening super-rank recovery,
        // elimination of activity/4D-span/paired-rank/local-rank-sum subproblem deficits, and exact 2x2x2 blocks.
        internal static double UpdateFeasibleChampions(PrimeLane lane, int[] y, int errors, out bool anyRecord,
            int[]? residual = null, bool? precheckedFeasible = null, int[]? precomputedCfRanks = null,
            int? precomputedRepBound = null, SubproblemSummary? precomputedSub216 = null, bool isRefresh = false)
        {
            anyRecord = false;
            int blockCeil = BlockErrorCeiling(lane.Rank);
            int crossCeil = CrossErrorCeiling(lane.Rank);
            int repCeil = RepairErrorCeiling(lane.Rank);
            int maxCeil = Math.Max(blockCeil, Math.Max(crossCeil, Math.Max(repCeil, 48)));
            int cleanCeil = CleanErrorCeiling(lane.Rank);
            int p = lane.P;
            if (lane.FeasibleBest.Length == lane.Rank * Width && errors > lane.FeasibleErrors && errors > maxCeil)
            {
                if (errors > cleanCeil) return 0;
                Evaluate216FastGate(y, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !(precheckedFeasible ?? FullFeasible(y, p))) return 0;
                int[] cleanRes = residual ?? FieldResidual(y, p);
                var cleanSub = precomputedSub216 ?? Evaluate216(y, p, lane.BasisInv, cleanRes);
                double cleanRew = UpdateProtectedCleanArchive(lane, y, errors, cleanRes, in cleanSub, isRefresh, out bool cRec);
                if (cRec)
                {
                    anyRecord = true;
                    if (!isRefresh)
                    {
                        lane.LastGain = lane.Visits;
                        lane.StagnantJointStreak = 0;
                    }
                }
                return cleanRew;
            }
            if (!(precheckedFeasible ?? FullFeasible(y, p))) return 0;
            EnsureBaselineSupport(lane);
            int[] res = residual ?? FieldResidual(y, p);
            var sub216 = precomputedSub216 ?? Evaluate216(y, p, lane.BasisInv, res);
            double cleanRewardBelow = 0;
            if (sub216.DeficientBlocks == 0 && sub216.SpanDeficientBlocks == 0 &&
                sub216.PairedDeficientBlocks == 0 && sub216.LocalRankSumDeficientBlocks == 0)
            {
                cleanRewardBelow = UpdateProtectedCleanArchive(lane, y, errors, res, in sub216, isRefresh, out bool cBelow);
                if (cBelow) anyRecord = true;
            }
            if (!MayImproveAnyChampionOrPareto(lane, in sub216, errors))
            {
                if (anyRecord && !isRefresh)
                {
                    lane.LastGain = lane.Visits;
                    lane.StagnantJointStreak = 0;
                }
                return cleanRewardBelow;
            }

            int defBlocks = sub216.DeficientBlocks;
            int blockDeficit = sub216.TotalDeficit;
            int minBlockActive = sub216.MinActive;
            int spanDefBlocks = sub216.SpanDeficientBlocks;
            int spanDeficit = sub216.SpanTotalDeficit;
            int pairedDefBlocks = sub216.PairedDeficientBlocks;
            int rankSumDefBlocks = sub216.LocalRankSumDeficientBlocks;
            int exactBlocks = sub216.ExactBlocks;

            int[] cfRanks = precomputedCfRanks ?? CrossFlatteningRanks(y, p, res);
            int cfMin = cfRanks.Min();
            int cfFloor = Math.Max(0, 64 - cfMin);
            int inherited = lane.BaselineSupport.Length > 0 ? CountInheritedErrors(lane, res) : errors;
            int targetHoles = CountTargetHoles(res);
            double reward = cleanRewardBelow;
            var feasCover = errors <= lane.FeasibleErrors + 4 ? ComputeNonlinearSupportCover(y, p, res) : default;
            int candNlCover = errors <= lane.FeasibleErrors + 4 ? feasCover.TwoLegCoverSize + feasCover.ColdErrors : 99;

            // (1) Independent minimum feasible tensor-error champion (tie-breaking on cross-flattening floor, nonlinear support cover, local 2x2x2 laws, and exact blocks).
            if (lane.FeasibleBest.Length != lane.Rank * Width ||
                errors < lane.FeasibleErrors ||
                (errors == lane.FeasibleErrors && (cfFloor < lane.FeasibleCrossFloor ||
                    (cfFloor == lane.FeasibleCrossFloor && (candNlCover < lane.FeasibleNonlinearCover ||
                        (candNlCover == lane.FeasibleNonlinearCover && (defBlocks < lane.FeasibleDeficientBlocks ||
                            (defBlocks == lane.FeasibleDeficientBlocks && (spanDefBlocks < lane.FeasibleSpanDeficient ||
                                (spanDefBlocks == lane.FeasibleSpanDeficient && (pairedDefBlocks < lane.FeasiblePairedDeficient ||
                                    (pairedDefBlocks == lane.FeasiblePairedDeficient && (rankSumDefBlocks < lane.FeasibleLocalRankSumDeficient ||
                                        (rankSumDefBlocks == lane.FeasibleLocalRankSumDeficient && (exactBlocks > lane.FeasibleExactBlocks ||
                                            (exactBlocks == lane.FeasibleExactBlocks && (targetHoles < lane.FeasibleTargetHoles ||
                                                (targetHoles == lane.FeasibleTargetHoles && inherited < lane.FeasibleInherited))))))))))))))))))
            {
                if (lane.FeasibleErrors < 4097 && errors < lane.FeasibleErrors)
                    reward = Math.Max(reward, Math.Log((lane.FeasibleErrors + 1.0) / (errors + 1)));
                if (lane.FeasibleBest.Length > 0 && cfFloor < lane.FeasibleCrossFloor)
                    reward += 0.8 * (lane.FeasibleCrossFloor - cfFloor);
                if (lane.FeasibleBest.Length > 0 && lane.FeasibleTargetHoles < 64 && targetHoles < lane.FeasibleTargetHoles)
                    reward += 0.5 * (lane.FeasibleTargetHoles - targetHoles);
                if (lane.FeasibleBest.Length > 0 && lane.FeasibleNonlinearCover < 99 && candNlCover < lane.FeasibleNonlinearCover)
                    reward += 0.35 * (lane.FeasibleNonlinearCover - candNlCover);
                if (!isRefresh && !lane.FeasibleBest.AsSpan().SequenceEqual(y))
                    lane.ResetWindowStats();
                if (errors > lane.FeasibleErrors + 4)
                {
                    feasCover = ComputeNonlinearSupportCover(y, p, res);
                    candNlCover = feasCover.TwoLegCoverSize + feasCover.ColdErrors;
                }
                lane.FeasibleBest = y;
                lane.FeasibleCrossRanks = cfRanks;
                lane.FeasibleErrors = errors;
                lane.FeasibleCrossFloor = cfFloor;
                lane.FeasibleInherited = inherited;
                lane.FeasibleTargetHoles = targetHoles;
                lane.FeasibleDeficientBlocks = defBlocks;
                lane.FeasibleBlockDeficit = blockDeficit;
                lane.FeasibleMinBlockActive = minBlockActive;
                lane.FeasibleSpanDeficient = spanDefBlocks;
                lane.FeasiblePairedDeficient = pairedDefBlocks;
                lane.FeasibleLocalRankSumDeficient = rankSumDefBlocks;
                lane.FeasibleExactBlocks = exactBlocks;
                lane.FeasibleInvisibleErrors = feasCover.InvisibleErrors;
                lane.FeasibleNonlinearCover = candNlCover;
                if (!isRefresh) lane.FeasibleGains++;
                anyRecord = true;
            }

            // (2) Independent minimum replacement-bound champion (never gated by FeasibleBest).
            int? computedRep = precomputedRepBound;
            if (errors <= repCeil)
            {
                int maxUseful = lane.ComputeMaxUsefulRepairBound(errors, cfMin, in sub216, targetHoles);
                int repBound = computedRep ?? (maxUseful > 0
                    ? MinReplacementBoundBounded(y, p, res, cfMin, maxUseful, lane.BasisInv, sub216)
                    : lane.MinRepairBound + 1);
                computedRep = repBound;
                if (lane.RepairBest.Length != lane.Rank * Width ||
                    repBound < lane.MinRepairBound ||
                    (repBound == lane.MinRepairBound && errors < lane.RepairErrors))
                {
                    if (lane.MinRepairBound < 48 && repBound < lane.MinRepairBound && errors <= crossCeil)
                        reward += 0.3 * Math.Log((lane.MinRepairBound + 1.0) / (repBound + 1));
                    lane.RepairBest = y;
                    lane.RepairErrors = errors;
                    lane.MinRepairBound = repBound;
                    anyRecord = true;
                }
            }

            // (3) Independent cross-flattening rank & super-rank escape champion (aggressive reward for lifting min_a rk(Psi_a)).
            if (errors <= crossCeil)
            {
                bool hadCross = lane.CrossBest.Length > 0;
                int prevTargetRef = hadCross && lane.CrossBestTargetHoles < 64
                    ? Math.Min(lane.CrossBestTargetHoles, lane.BaselineTargetHoles)
                    : lane.BaselineTargetHoles;
                bool betterCross = !hadCross ||
                    cfMin > lane.CrossBestMinRank ||
                    (cfMin == lane.CrossBestMinRank && (targetHoles < lane.CrossBestTargetHoles ||
                        (targetHoles == lane.CrossBestTargetHoles && (inherited < lane.CrossBestInherited ||
                            (inherited == lane.CrossBestInherited && errors < lane.CrossBestErrors)))));
                if (betterCross)
                {
                    if (hadCross && cfMin > lane.CrossBestMinRank)
                    {
                        int deltaRk = cfMin - lane.CrossBestMinRank;
                        int superSurplus = Math.Max(0, cfMin - lane.Rank);
                        reward += 1.2 * deltaRk + (superSurplus > 0 ? 0.25 * Math.Min(8, superSurplus) : 0);
                    }
                    if ((!hadCross || cfMin >= lane.CrossBestMinRank) && prevTargetRef < 64 && targetHoles < prevTargetRef)
                    {
                        int netRecovered = prevTargetRef - targetHoles;
                        reward += 0.75 * netRecovered;
                        lane.TargetRecoveryGains += netRecovered;
                    }
                    else if (hadCross && cfMin >= lane.CrossBestMinRank && targetHoles < lane.CrossBestTargetHoles && lane.CrossBestTargetHoles < 64)
                    {
                        int netRecovered = lane.CrossBestTargetHoles - targetHoles;
                        reward += 0.5 * netRecovered;
                        lane.TargetRecoveryGains += netRecovered;
                    }
                    else if (hadCross && cfMin >= lane.CrossBestMinRank &&
                        targetHoles <= lane.BaselineTargetHoles && targetHoles == lane.CrossBestTargetHoles &&
                        inherited < lane.CrossBestInherited && lane.CrossBestInherited < 4097)
                    {
                        reward += 0.15 * Math.Log((lane.CrossBestInherited + 1.0) / (inherited + 1));
                    }
                    lane.CrossBest = y;
                    lane.CrossBestMinRank = cfMin;
                    lane.CrossBestTargetHoles = targetHoles;
                    lane.CrossBestInherited = inherited;
                    lane.CrossBestErrors = errors;
                    lane.CrossRankGains++;
                    anyRecord = true;
                }
            }

            // (4) Independent 216-subproblem <2, 2, 2> block activity + 4D local span + 16D paired-rank champion.
            if (IsBetterBlockChampion(lane, in sub216, errors))
            {
                bool hadBlock = lane.BlockBest.Length == lane.Rank * Width;
                if (hadBlock && (defBlocks < lane.BlockBestDeficient || blockDeficit < lane.BlockBestDeficit))
                    reward += 1.2 * Math.Max(1, lane.BlockBestDeficit - blockDeficit);
                else if (hadBlock && defBlocks == lane.BlockBestDeficient && spanDefBlocks < lane.BlockBestSpanDeficient)
                    reward += 0.8 * Math.Min(8, lane.BlockBestSpanDeficient - spanDefBlocks);
                else if (hadBlock && defBlocks == lane.BlockBestDeficient && spanDefBlocks == lane.BlockBestSpanDeficient &&
                    pairedDefBlocks < lane.BlockBestPairedDeficient)
                    reward += 0.4 * Math.Min(8, lane.BlockBestPairedDeficient - pairedDefBlocks);
                else if (hadBlock && defBlocks == 0 && errors < lane.BlockBestErrors)
                    reward += 0.4 * Math.Log((lane.BlockBestErrors + 1.0) / (errors + 1));
                lane.BlockBest = y;
                lane.BlockBestDeficient = defBlocks;
                lane.BlockBestDeficit = blockDeficit;
                lane.BlockBestMinActive = minBlockActive;
                lane.BlockBestSpanDeficient = spanDefBlocks;
                lane.BlockBestSpanDeficit = spanDeficit;
                lane.BlockBestPairedDeficient = pairedDefBlocks;
                lane.BlockBestLocalRankSumDeficient = rankSumDefBlocks;
                lane.BlockBestExactBlocks = exactBlocks;
                lane.BlockBestErrors = errors;
                if (!isRefresh) lane.BlockGains++;
                anyRecord = true;
            }

            // (5) Independent exact <2, 2, 2> restricted-identity preservation champion.
            if (IsBetterExactBlockChampion(lane, in sub216, errors))
            {
                bool hadExact = lane.ExactBlockBest.Length == lane.Rank * Width;
                if (hadExact && exactBlocks > lane.ExactBlockBestCount)
                    reward += 0.35 * Math.Min(10, exactBlocks - lane.ExactBlockBestCount);
                lane.ExactBlockBest = y;
                lane.ExactBlockBestCount = exactBlocks;
                lane.ExactBlockBestDeficient = defBlocks;
                lane.ExactBlockBestSpanDeficient = spanDefBlocks;
                lane.ExactBlockBestPairedDeficient = pairedDefBlocks;
                lane.ExactBlockBestLocalRankSumDeficient = rankSumDefBlocks;
                lane.ExactBlockBestErrors = errors;
                if (!isRefresh) lane.ExactBlockGains++;
                anyRecord = true;
            }

            // (6) Non-dominated Pareto frontier across all 10 structural and error dimensions.
            if (IsParetoEligible(lane, in sub216, errors))
            {
                int maxUseful = lane.ComputeMaxUsefulRepairBound(errors, cfMin, in sub216, targetHoles);
                if (maxUseful > 0)
                {
                    int repForPareto = computedRep ?? MinReplacementBoundBounded(y, p, res, cfMin, maxUseful, lane.BasisInv, sub216);
                    if (TryInsertParetoPoint(lane, new(y, errors, cfMin, repForPareto, defBlocks, blockDeficit, targetHoles, spanDefBlocks, exactBlocks, pairedDefBlocks, rankSumDefBlocks)))
                        anyRecord = true;
                }
            }

            if (anyRecord && !isRefresh)
            {
                lane.LastGain = lane.Visits;
                lane.StagnantJointStreak = 0;
            }
            return reward;
        }

        internal static void AcceptJointFeasible(PrimeLane lane, int[] winner, int errors, out bool anyRecord, bool? precheckedFeasible = null)
        {
            UpdateFeasibleChampions(lane, winner, errors, out anyRecord, precheckedFeasible: precheckedFeasible);
            if (anyRecord) lane.Current = winner;
            if (errors < lane.Errors && FullStructure(winner, lane.P))
            {
                lane.Best = winner;
                lane.Errors = errors;
                EnsureBaselineSupport(lane);
                lane.Gains++;
                lane.LastGain = lane.Visits;
                anyRecord = true;
            }
        }

        internal static void AcceptJointFeasible(PrimeLane lane, int[] winner, int errors) =>
            AcceptJointFeasible(lane, winner, errors, out _);

        internal static int LegColumnPivots(ReadOnlySpan<int> x, int axis, int p, Span<bool> hasCol)
        {
            int n = x.Length / Width;
            Span<int> a = n <= 64 ? stackalloc int[n * 16] : new int[n * 16];
            for (int t = 0; t < n; t++)
                x.Slice(Width * t + 16 * axis, 16).CopyTo(a[(16 * t)..]);
            int rk = 0;
            for (int c = 0; c < 16 && rk < n; c++)
            {
                int piv = rk;
                while (piv < n && a[16 * piv + c] == 0) piv++;
                if (piv == n) continue;
                if (piv != rk)
                    for (int j = c; j < 16; j++) (a[16 * rk + j], a[16 * piv + j]) = (a[16 * piv + j], a[16 * rk + j]);
                int inv = Reciprocal(a[16 * rk + c], p);
                // We only need pivot positions. Earlier pivot rows cannot affect future pivots.
                if (inv != 1)
                    for (int j = c + 1; j < 16; j++) a[16 * rk + j] = a[16 * rk + j] * inv % p;
                for (int i = rk + 1; i < n; i++)
                {
                    int f = a[16 * i + c];
                    if (f == 0) continue;
                    for (int j = c + 1; j < 16; j++) a[16 * i + j] = Mod(a[16 * i + j] - f * a[16 * rk + j], p);
                }
                hasCol[c] = true;
                rk++;
            }
            return rk;
        }

        internal static int LegRank(ReadOnlySpan<int> x, int axis, int p)
        {
            Span<bool> cols = stackalloc bool[16];
            return LegColumnPivots(x, axis, p, cols);
        }

        internal static int[] LegSpans(int[] x, int p) =>
            [LegRank(x, 0, p), LegRank(x, 1, p), LegRank(x, 2, p)];

        internal static int[] PairedRanks(int[] x, int p)
        {
            int n = x.Length / Width;
            int[] ranks = new int[3];
            int[] m = new int[256 * n];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                Array.Clear(m);
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[Width * t + 16 * b + j];
                        if (bj == 0) continue;
                        for (int k = 0; k < 16; k++)
                            m[(16 * j + k) * n + t] = bj * x[Width * t + 16 * c + k] % p;
                    }
                int rk = 0;
                for (int col = 0; col < n && rk < 256; col++)
                {
                    int piv = rk;
                    while (piv < 256 && m[piv * n + col] == 0) piv++;
                    if (piv == 256) continue;
                    if (piv != rk)
                        for (int j = col; j < n; j++) (m[rk * n + j], m[piv * n + j]) = (m[piv * n + j], m[rk * n + j]);
                    int inv = Reciprocal(m[rk * n + col], p);
                    for (int j = col + 1; j < n; j++) m[rk * n + j] = m[rk * n + j] * inv % p;
                    for (int i = rk + 1; i < 256; i++)
                    {
                        int f = m[i * n + col];
                        if (f == 0) continue;
                        for (int j = col + 1; j < n; j++) m[i * n + j] = Mod(m[i * n + j] - f * m[rk * n + j], p);
                    }
                    rk++;
                }
                ranks[a] = rk;
            }
            return ranks;
        }

        [ThreadStatic]
        private static byte[]? tlsPairedBasis;

        internal static bool HasProductsOnAxis(ReadOnlySpan<int> x, int axis, int p)
        {
            for (int off = 16 * axis; off < x.Length; off += Width)
            {
                bool any = false;
                for (int c = 0; c < 16; c++)
                    if (Mod(x[off + c], p) != 0) { any = true; break; }
                if (!any) return false;
            }
            return true;
        }

        internal static bool FullPairedRanks(int[] x, int p) =>
            FullPairedRanksCore(x, p, skipMode: -1);

        internal static bool FullPairedRanksSkippingMode(int[] x, int skipMode, int p) =>
            FullPairedRanksCore(x, p, skipMode);

        private static bool FullPairedRanksCore(int[] x, int p, int skipMode)
        {
            int n = x.Length / Width;
            if (n > 64 || p > 15) return FullPairedRanksGeneral(x, p, skipMode);
            byte[] basis = tlsPairedBasis ??= new byte[64 * 256];
            Span<byte> row = stackalloc byte[256];
            Span<int> pivCol = stackalloc int[64];
            Span<int> maxCol = stackalloc int[64];
            Span<byte> inv = stackalloc byte[16];
            Span<byte> modP = stackalloc byte[256];
            for (int v = 1; v < p; v++) inv[v] = (byte)Reciprocal(v, p);
            int pSq = p * p;
            for (int u = 0; u < pSq; u++) modP[u] = (byte)(u % p);

            for (int a = 0; a < 3; a++)
            {
                if (a == skipMode) continue;
                int b = 16 * ((a + 1) % 3), c = 16 * ((a + 2) % 3);
                for (int t = 0; t < n; t++)
                {
                    row.Clear();
                    int baseT = Width * t;
                    bool any = false;
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[baseT + b + j];
                        if (bj == 0) continue;
                        int rowOff = j << 4;
                        for (int k = 0; k < 16; k++)
                        {
                            int ck = x[baseT + c + k];
                            if (ck == 0) continue;
                            int prod = modP[bj * ck];
                            if (prod != 0) { row[rowOff | k] = (byte)prod; any = true; }
                        }
                    }
                    if (!any) return false;
                    for (int q = 0; q < t; q++)
                    {
                        int pc = pivCol[q];
                        int f = row[pc];
                        if (f == 0) continue;
                        int mult = p - f;
                        int bOff = q << 8;
                        int hi = maxCol[q];
                        for (int col = pc; col <= hi; col++)
                            row[col] = modP[row[col] + mult * basis[bOff + col]];
                    }
                    int np = row.IndexOfAnyExcept((byte)0);
                    if (np < 0) return false;
                    pivCol[t] = np;
                    if (t + 1 < n)
                    {
                        int last = row.LastIndexOfAnyExcept((byte)0);
                        maxCol[t] = last;
                        int scale = inv[row[np]];
                        int dst = t << 8;
                        Array.Clear(basis, dst + np, last - np + 1);
                        basis[dst + np] = 1;
                        for (int col = np + 1; col <= last; col++)
                        {
                            int rv = row[col];
                            if (rv != 0) basis[dst + col] = modP[rv * scale];
                        }
                    }
                }
            }
            return true;
        }

        private static bool FullPairedRanksGeneral(int[] x, int p, int skipMode = -1)
        {
            int n = x.Length / Width;
            int[] m = new int[256 * n];
            for (int a = 0; a < 3; a++)
            {
                if (a == skipMode) continue;
                int b = (a + 1) % 3, c = (a + 2) % 3;
                Array.Clear(m);
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[Width * t + 16 * b + j];
                        if (bj == 0) continue;
                        for (int k = 0; k < 16; k++)
                            m[(16 * j + k) * n + t] = bj * x[Width * t + 16 * c + k] % p;
                    }
                for (int col = 0; col < n; col++)
                {
                    int piv = col;
                    while (piv < 256 && m[piv * n + col] == 0) piv++;
                    if (piv == 256) return false;
                    if (piv != col)
                        for (int j = col; j < n; j++) (m[col * n + j], m[piv * n + j]) = (m[piv * n + j], m[col * n + j]);
                    int inv = Reciprocal(m[col * n + col], p);
                    for (int j = col + 1; j < n; j++) m[col * n + j] = m[col * n + j] * inv % p;
                    for (int i = col + 1; i < 256; i++)
                    {
                        int f = m[i * n + col];
                        if (f == 0) continue;
                        for (int j = col + 1; j < n; j++) m[i * n + j] = Mod(m[i * n + j] - f * m[col * n + j], p);
                    }
                }
            }
            return true;
        }

        internal static bool FullStructure(int[] x, int p)
        {
            if (x.Length < 40 * Width || x.Length % Width != 0 || !HasProducts(x)) return false;
            if (LegRank(x, 0, p) != 16 || LegRank(x, 1, p) != 16 || LegRank(x, 2, p) != 16) return false;
            return FullPairedRanks(x, p);
        }

        internal static (int[] X, int Errors, int Absorbed) AbsorbAndRefill(int[] x, int p)
        {
            var (y, err, abs, _) = AbsorbAndRefillCore(x, p, knownErrors: -1);
            return (y, err, abs);
        }

        // Exact paired-column absorption + residual coordinate-fibre refill.
        // Dependent paired columns L_r^{(b)} \otimes L_r^{(c)} are absorbed into
        // the independent pivot products' third leg with zero tensor change;
        // if the residual already lies in the reduced paired span, solve for an
        // exact lower-rank closure immediately, otherwise refill freed slots
        // with independent residual fibres and restore any missing leg dimension.
        private static (int[] X, int Errors, int Absorbed, bool PrecheckedFeasible) AbsorbAndRefillCore(int[] x, int p, int knownErrors)
        {
            if (FullFeasible(x, p))
            {
                int err = knownErrors >= 0 ? knownErrors : CountFieldErrors(x, p);
                return (x, err, 0, true);
            }
            int n = x.Length / Width;
            int[] y = x.ToArray();
            int totalAbsorbed = 0;
            int stride = n + 16;
            int[] rref = new int[256 * stride];
            int[] pivCols = new int[n], activeSlots = new int[n], bPiv = new int[n];
            bool[] isPiv = new bool[n], rowIsPiv = new bool[n];
            int[] basis = new int[n * 256];
            Span<int> tmpPair = stackalloc int[256];
            Span<int> rowBuf = stackalloc int[256];
            Span<bool> hasA = stackalloc bool[16], hasB = stackalloc bool[16], hasC = stackalloc bool[16];

            bool InsertPair(ReadOnlySpan<int> pairVec, Span<int> buf, ref int bCount, bool commit)
            {
                pairVec.CopyTo(buf);
                for (int q = 0; q < bCount; q++)
                {
                    int pc = bPiv[q], f = buf[pc];
                    if (f == 0) continue;
                    int bOff = q * 256;
                    for (int j = pc; j < 256; j++) buf[j] = Mod(buf[j] - f * basis[bOff + j], p);
                }
                int np = -1;
                for (int j = 0; j < 256; j++) if (buf[j] != 0) { np = j; break; }
                if (np < 0) return false;
                if (commit)
                {
                    int inv = Reciprocal(buf[np], p);
                    int bOff = bCount * 256;
                    Array.Clear(basis, bOff, 256);
                    for (int j = np; j < 256; j++) basis[bOff + j] = buf[j] * inv % p;
                    bPiv[bCount++] = np;
                }
                return true;
            }

            for (int pass = 0; pass < 6; pass++)
            {
                bool anyChanged = false;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    Array.Clear(rref);
                    Array.Clear(isPiv);
                    for (int t = 0; t < n; t++)
                        for (int j = 0; j < 16; j++)
                        {
                            int bj = y[Width * t + 16 * b + j];
                            if (bj == 0) continue;
                            for (int k = 0; k < 16; k++)
                                rref[(16 * j + k) * stride + t] = bj * y[Width * t + 16 * c + k] % p;
                        }

                    int rk = 0;
                    for (int col = 0; col < n && rk < 256; col++)
                    {
                        int piv = rk;
                        while (piv < 256 && rref[piv * stride + col] == 0) piv++;
                        if (piv == 256) continue;
                        if (piv != rk)
                            for (int j = col; j < n; j++) (rref[rk * stride + j], rref[piv * stride + j]) = (rref[piv * stride + j], rref[rk * stride + j]);
                        int inv = Reciprocal(rref[rk * stride + col], p);
                        for (int j = col; j < n; j++) rref[rk * stride + j] = rref[rk * stride + j] * inv % p;
                        for (int i = 0; i < 256; i++)
                        {
                            if (i == rk || rref[i * stride + col] == 0) continue;
                            int f = rref[i * stride + col];
                            for (int j = col; j < n; j++) rref[i * stride + j] = Mod(rref[i * stride + j] - f * rref[rk * stride + j], p);
                        }
                        pivCols[rk] = col;
                        isPiv[col] = true;
                        rk++;
                    }
                    if (rk == n) continue;

                    int[] res = FieldResidual(y, p);
                    int beforeErr = res.Count(v => v != 0);
                    if (beforeErr == 0) return (y, 0, totalAbsorbed, false);

                    for (int r = 0; r < n; r++)
                    {
                        if (isPiv[r]) continue;
                        for (int idx = 0; idx < rk; idx++)
                        {
                            int alpha = rref[idx * stride + r];
                            if (alpha == 0) continue;
                            int s = pivCols[idx];
                            for (int h = 0; h < 16; h++)
                                y[Width * s + 16 * a + h] = (y[Width * s + 16 * a + h] + alpha * y[Width * r + 16 * a + h]) % p;
                        }
                        Array.Clear(y, Width * r, Width);
                        totalAbsorbed++;
                    }
                    for (int idx = 0; idx < rk; idx++)
                    {
                        int s = pivCols[idx];
                        if (!y.AsSpan(Width * s + 16 * a, 16).ContainsAnyExcept(0))
                        {
                            Array.Clear(y, Width * s, Width);
                            isPiv[s] = false;
                            totalAbsorbed++;
                        }
                    }

                    res = FieldResidual(y, p);
                    if (res.Count(v => v != 0) != beforeErr)
                        throw new InvalidDataException("Paired absorption mismatch");

                    int activeCount = 0;
                    for (int s = 0; s < n; s++) if (isPiv[s]) activeSlots[activeCount++] = s;

                    // Check if the reduced activeCount < n paired span already solves T_4 exactly!
                    if (activeCount > 0)
                    {
                        int augCols = activeCount + 16;
                        Array.Clear(rref);
                        for (int idx = 0; idx < activeCount; idx++)
                        {
                            int s = activeSlots[idx];
                            for (int j = 0; j < 16; j++)
                                for (int k = 0; k < 16; k++)
                                    rref[(16 * j + k) * stride + idx] = y[Width * s + 16 * b + j] * y[Width * s + 16 * c + k] % p;
                        }
                        for (int pair = 0; pair < 256; pair++)
                            for (int i = 0; i < 16; i++)
                                rref[pair * stride + activeCount + i] = res[Index47(a, i, pair)];

                        int ark = 0;
                        bool inconsistent = false;
                        for (int col = 0; col < augCols && ark < 256; col++)
                        {
                            int piv = ark;
                            while (piv < 256 && rref[piv * stride + col] == 0) piv++;
                            if (piv == 256) continue;
                            if (col >= activeCount) { inconsistent = true; break; }
                            if (piv != ark)
                                for (int j = col; j < augCols; j++) (rref[ark * stride + j], rref[piv * stride + j]) = (rref[piv * stride + j], rref[ark * stride + j]);
                            int inv = Reciprocal(rref[ark * stride + col], p);
                            for (int j = col; j < augCols; j++) rref[ark * stride + j] = rref[ark * stride + j] * inv % p;
                            for (int i = 0; i < 256; i++)
                            {
                                if (i == ark || rref[i * stride + col] == 0) continue;
                                int f = rref[i * stride + col];
                                for (int j = col; j < augCols; j++) rref[i * stride + j] = Mod(rref[i * stride + j] - f * rref[ark * stride + j], p);
                            }
                            ark++;
                        }
                        if (!inconsistent && ark == activeCount)
                        {
                            for (int idx = 0; idx < activeCount; idx++)
                            {
                                int s = activeSlots[idx];
                                for (int i = 0; i < 16; i++)
                                    y[Width * s + 16 * a + i] = (y[Width * s + 16 * a + i] + rref[idx * stride + activeCount + i]) % p;
                            }
                            if (CountFieldErrors(y, p) == 0) return (y, 0, totalAbsorbed, false);
                        }
                    }

                    int bCount = 0;
                    for (int idx = 0; idx < activeCount; idx++)
                    {
                        int s = activeSlots[idx];
                        for (int j = 0; j < 16; j++)
                            for (int k = 0; k < 16; k++)
                                tmpPair[16 * j + k] = y[Width * s + 16 * b + j] * y[Width * s + 16 * c + k] % p;
                        InsertPair(tmpPair, rowBuf, ref bCount, commit: true);
                    }
                    hasB.Clear();
                    hasC.Clear();
                    LegColumnPivots(y, b, p, hasB);
                    LegColumnPivots(y, c, p, hasC);
                    int curSumB = AxisMatrixRankSum(y, b, p);
                    int curSumC = AxisMatrixRankSum(y, c, p);
                    int curSumA = AxisMatrixRankSum(y, a, p);

                    for (int r = 0; r < n; r++)
                    {
                        if (isPiv[r]) continue;
                        int bestPair = -1, bestScore = int.MinValue, bestGain = 0;
                        for (int pair = 0; pair < 256; pair++)
                        {
                            int gain = 0;
                            for (int i = 0; i < 16; i++)
                                if (res[Index47(a, i, pair)] != 0) gain++;
                            int missBonus = (!hasB[pair / 16] ? 1 : 0) + (!hasC[pair % 16] ? 1 : 0);
                            int score = gain > 0 ? 1024 * missBonus + gain : -100 + missBonus;
                            if (score <= bestScore) continue;
                            tmpPair.Clear();
                            tmpPair[pair] = 1;
                            if (!InsertPair(tmpPair, rowBuf, ref bCount, commit: false)) continue;
                            bestScore = score;
                            bestPair = pair;
                            bestGain = gain;
                        }
                        if (bestPair >= 0)
                        {
                            int j0 = bestPair / 16, k0 = bestPair % 16;
                            int j1 = -1, k1 = -1;
                            bool wantB2 = curSumB < 64, wantC2 = curSumC < 64;
                            if (wantB2 || wantC2)
                            {
                                for (int jj = 0; jj < 16 && (wantB2 ? j1 < 0 : true); jj++)
                                {
                                    int candJ = wantB2 ? jj : j0;
                                    if (wantB2 && (candJ / 4 == j0 / 4 || candJ % 4 == j0 % 4)) continue;
                                    for (int kk = 0; kk < 16; kk++)
                                    {
                                        int candK = wantC2 ? kk : k0;
                                        if (wantC2 && (candK / 4 == k0 / 4 || candK % 4 == k0 % 4)) continue;
                                        tmpPair.Clear();
                                        tmpPair[16 * j0 + k0] = 1;
                                        if (wantB2) tmpPair[16 * candJ + k0] = 1;
                                        if (wantC2) tmpPair[16 * j0 + candK] = 1;
                                        if (wantB2 && wantC2) tmpPair[16 * candJ + candK] = 1;
                                        if (InsertPair(tmpPair, rowBuf, ref bCount, commit: false))
                                        {
                                            if (wantB2) j1 = candJ;
                                            if (wantC2) k1 = candK;
                                            break;
                                        }
                                        if (!wantC2) break;
                                    }
                                    if ((wantB2 ? j1 >= 0 : true) && (wantC2 ? k1 >= 0 : true)) break;
                                    if (!wantB2) break;
                                }
                            }
                            tmpPair.Clear();
                            tmpPair[16 * j0 + k0] = 1;
                            if (j1 >= 0) tmpPair[16 * j1 + k0] = 1;
                            if (k1 >= 0) tmpPair[16 * j0 + k1] = 1;
                            if (j1 >= 0 && k1 >= 0) tmpPair[16 * j1 + k1] = 1;
                            InsertPair(tmpPair, rowBuf, ref bCount, commit: true);
                            hasB[j0] = true;
                            hasC[k0] = true;
                            y[Width * r + 16 * b + j0] = 1;
                            y[Width * r + 16 * c + k0] = 1;
                            if (j1 >= 0) { y[Width * r + 16 * b + j1] = 1; hasB[j1] = true; curSumB += 2; }
                            else curSumB++;
                            if (k1 >= 0) { y[Width * r + 16 * c + k1] = 1; hasC[k1] = true; curSumC += 2; }
                            else curSumC++;
                            if (bestGain > 0 && j1 < 0 && k1 < 0)
                            {
                                for (int i = 0; i < 16; i++)
                                {
                                    int id = Index47(a, i, bestPair);
                                    y[Width * r + 16 * a + i] = res[id];
                                    res[id] = 0;
                                }
                                if (curSumA < 64 && MatrixRank4x4(y.AsSpan(Width * r + 16 * a, 16), p) == 1)
                                {
                                    int nzIdx = Array.FindIndex(y, Width * r + 16 * a, 16, v => v != 0) - (Width * r + 16 * a);
                                    int offIdx = 4 * ((nzIdx / 4 + 1) % 4) + ((nzIdx % 4 + 1) % 4);
                                    y[Width * r + 16 * a + offIdx] = 1;
                                }
                            }
                            else
                            {
                                int i0 = r % 16;
                                y[Width * r + 16 * a + i0] = 1;
                                if (curSumA < 64)
                                {
                                    int i1 = 4 * ((i0 / 4 + 1) % 4) + ((i0 % 4 + 1) % 4);
                                    y[Width * r + 16 * a + i1] = 1;
                                }
                                for (int jj = 0; jj < 16; jj++)
                                {
                                    int bj = y[Width * r + 16 * b + jj];
                                    if (bj == 0) continue;
                                    for (int kk = 0; kk < 16; kk++)
                                    {
                                        int ck = y[Width * r + 16 * c + kk];
                                        if (ck == 0) continue;
                                        for (int ii = 0; ii < 16; ii++)
                                        {
                                            int ai = y[Width * r + 16 * a + ii];
                                            if (ai == 0) continue;
                                            int id = Index47(a, ii, 16 * jj + kk);
                                            res[id] = Mod(res[id] - ai * bj * ck, p);
                                        }
                                    }
                                }
                            }
                            curSumA += MatrixRank4x4(y.AsSpan(Width * r + 16 * a, 16), p);
                            anyChanged = true;
                        }
                    }
                }

                for (int a = 0; a < 3; a++)
                {
                    hasA.Clear();
                    int spanRk = LegColumnPivots(y, a, p, hasA);
                    if (spanRk == 16) continue;
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int[] order = Enumerable.Range(0, n).OrderByDescending(t =>
                        y.AsSpan(Width * t + 16 * b, 16).ToArray().Count(v => v != 0) *
                        y.AsSpan(Width * t + 16 * c, 16).ToArray().Count(v => v != 0)).ToArray();
                    // Find spanRk pivot rows of (L^{(a)})^T in priority order so spare rows take missing coordinates.
                    int[] tr = new int[16 * n];
                    for (int i = 0; i < 16; i++)
                        for (int idx = 0; idx < n; idx++)
                            tr[i * n + idx] = y[Width * order[idx] + 16 * a + i];
                    Array.Clear(rowIsPiv);
                    int rrk = 0;
                    for (int col = 0; col < n && rrk < 16; col++)
                    {
                        int piv = rrk;
                        while (piv < 16 && tr[piv * n + col] == 0) piv++;
                        if (piv == 16) continue;
                        if (piv != rrk)
                            for (int j = col; j < n; j++) (tr[rrk * n + j], tr[piv * n + j]) = (tr[piv * n + j], tr[rrk * n + j]);
                        int inv = Reciprocal(tr[rrk * n + col], p);
                        for (int j = col; j < n; j++) tr[rrk * n + j] = tr[rrk * n + j] * inv % p;
                        for (int i = 0; i < 16; i++)
                        {
                            if (i == rrk || tr[i * n + col] == 0) continue;
                            int f = tr[i * n + col];
                            for (int j = col; j < n; j++) tr[i * n + j] = Mod(tr[i * n + j] - f * tr[rrk * n + j], p);
                        }
                        rowIsPiv[order[col]] = true;
                        rrk++;
                    }
                    int[] res = FieldResidual(y, p);
                    int freeCursor = n - 1;
                    for (int col = 0; col < 16; col++)
                    {
                        if (hasA[col]) continue;
                        while (freeCursor >= 0 && rowIsPiv[order[freeCursor]]) freeCursor--;
                        if (freeCursor < 0) break;
                        int t = order[freeCursor--];
                        int bestVal = 1, bestDelta = int.MaxValue;
                        for (int val = 1; val < p; val++)
                        {
                            int deltaErr = 0;
                            for (int j = 0; j < 16; j++)
                            {
                                int bj = y[Width * t + 16 * b + j];
                                if (bj == 0) continue;
                                for (int k = 0; k < 16; k++)
                                {
                                    int prod = val * bj * y[Width * t + 16 * c + k] % p;
                                    if (prod == 0) continue;
                                    int cur = res[Index47(a, col, 16 * j + k)];
                                    if (cur == 0) deltaErr++;
                                    else if (cur == prod) deltaErr--;
                                }
                            }
                            if (deltaErr < bestDelta) { bestDelta = deltaErr; bestVal = val; }
                        }
                        int h = Width * t + 16 * a + col;
                        y[h] = (y[h] + bestVal) % p;
                        for (int j = 0; j < 16; j++)
                        {
                            int bj = y[Width * t + 16 * b + j];
                            if (bj == 0) continue;
                            for (int k = 0; k < 16; k++)
                            {
                                int prod = bestVal * bj * y[Width * t + 16 * c + k] % p;
                                if (prod == 0) continue;
                                int id = Index47(a, col, 16 * j + k);
                                res[id] = Mod(res[id] - prod, p);
                            }
                        }
                        anyChanged = true;
                    }
                }

                // Step 3: Preserve matrix-rank sums >= 64 on every mode by lifting
                // non-pivot rank-1 4x4 factors to rank 2 (for n >= 40, 2n - 80 >= 0
                // guarantees enough non-pivot rank-1 rows without disturbing the 16-row span basis).
                if (pass < 5)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        int sumA = AxisMatrixRankSum(y, a, p);
                        if (sumA >= 64) continue;
                        int need = 64 - sumA;
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        int[] rkA = new int[n], otherRk = new int[n];
                        for (int t = 0; t < n; t++)
                        {
                            rkA[t] = MatrixRank4x4(y.AsSpan(Width * t + 16 * a, 16), p);
                            otherRk[t] = MatrixRank4x4(y.AsSpan(Width * t + 16 * b, 16), p) +
                                MatrixRank4x4(y.AsSpan(Width * t + 16 * c, 16), p);
                        }
                        // Put rank >= 2 rows first so they preferentially form the 16-row span basis,
                        // leaving high-(rkB + rkC) rank-1 rows free to be lifted to rank 2.
                        int[] order = Enumerable.Range(0, n)
                            .OrderByDescending(t => rkA[t] >= 2 ? 1 : 0)
                            .ThenBy(t => otherRk[t])
                            .ToArray();
                        int[] tr = new int[16 * n];
                        for (int i = 0; i < 16; i++)
                            for (int idx = 0; idx < n; idx++)
                                tr[i * n + idx] = y[Width * order[idx] + 16 * a + i];
                        Array.Clear(rowIsPiv);
                        int rrk = 0;
                        for (int col = 0; col < n && rrk < 16; col++)
                        {
                            int piv = rrk;
                            while (piv < 16 && tr[piv * n + col] == 0) piv++;
                            if (piv == 16) continue;
                            if (piv != rrk)
                                for (int j = col; j < n; j++) (tr[rrk * n + j], tr[piv * n + j]) = (tr[piv * n + j], tr[rrk * n + j]);
                            int inv = Reciprocal(tr[rrk * n + col], p);
                            for (int j = col; j < n; j++) tr[rrk * n + j] = tr[rrk * n + j] * inv % p;
                            for (int i = 0; i < 16; i++)
                            {
                                if (i == rrk || tr[i * n + col] == 0) continue;
                                int f = tr[i * n + col];
                                for (int j = col; j < n; j++) tr[i * n + j] = Mod(tr[i * n + j] - f * tr[rrk * n + j], p);
                            }
                            rowIsPiv[order[col]] = true;
                            rrk++;
                        }

                        var freeRank1 = Enumerable.Range(0, n)
                            .Where(t => !rowIsPiv[t] && rkA[t] <= 1)
                            .OrderByDescending(t => otherRk[t])
                            .ToList();
                        if (freeRank1.Count == 0) continue;

                        int[] res = FieldResidual(y, p);
                        for (int step = 0; step < need && freeRank1.Count > 0; step++)
                        {
                            int bestT = -1, bestCol1 = -1, bestVal = 1, bestScore = int.MaxValue;
                            int scan = Math.Min(freeRank1.Count, 24);
                            for (int idx = 0; idx < scan; idx++)
                            {
                                int t = freeRank1[idx];
                                int baseOff = Width * t + 16 * a;
                                int nz = -1;
                                for (int h = 0; h < 16; h++) if (y[baseOff + h] != 0) { nz = h; break; }
                                if (nz < 0)
                                {
                                    bestT = t;
                                    bestCol1 = 0;
                                    bestVal = 1;
                                    break;
                                }
                                int r0 = nz / 4, c0 = nz % 4;
                                int otherBonus = otherRk[t] >= 3 ? -2 : 0;
                                for (int r1 = 0; r1 < 4; r1++)
                                {
                                    if (r1 == r0) continue;
                                    for (int c1 = 0; c1 < 4; c1++)
                                    {
                                        if (c1 == c0) continue;
                                        int col1 = 4 * r1 + c1;
                                        for (int val = 1; val < p; val++)
                                        {
                                            int deltaErr = 0, targetHits = 0, targetBroken = 0;
                                            for (int j = 0; j < 16; j++)
                                            {
                                                int bj = y[Width * t + 16 * b + j];
                                                if (bj == 0) continue;
                                                for (int k = 0; k < 16; k++)
                                                {
                                                    int prod = val * bj * y[Width * t + 16 * c + k] % p;
                                                    if (prod == 0) continue;
                                                    int id = Index47(a, col1, 16 * j + k);
                                                    int cur = res[id];
                                                    if (cur == 0)
                                                    {
                                                        deltaErr++;
                                                        if (TargetTensor4[id] != 0) targetBroken++;
                                                    }
                                                    else if (cur == prod)
                                                    {
                                                        deltaErr--;
                                                        if (TargetTensor4[id] != 0) targetHits++;
                                                    }
                                                }
                                            }
                                            // Reward net recovery of missing target monomials while penalizing
                                            // replacement holes punched into already-exact target monomials.
                                            int sc = 4 * deltaErr - 12 * (targetHits - targetBroken) + 6 * targetBroken + otherBonus;
                                            if (sc < bestScore)
                                            {
                                                bestScore = sc;
                                                bestT = t;
                                                bestCol1 = col1;
                                                bestVal = val;
                                            }
                                        }
                                    }
                                }
                            }
                            if (bestT < 0) break;
                            int tOff = Width * bestT + 16 * a;
                            if (rkA[bestT] == 0)
                            {
                                y[tOff] = 1;
                                y[tOff + 5] = 1;
                                step++;
                            }
                            else
                            {
                                y[tOff + bestCol1] = (y[tOff + bestCol1] + bestVal) % p;
                                for (int j = 0; j < 16; j++)
                                {
                                    int bj = y[Width * bestT + 16 * b + j];
                                    if (bj == 0) continue;
                                    for (int k = 0; k < 16; k++)
                                    {
                                        int prod = bestVal * bj * y[Width * bestT + 16 * c + k] % p;
                                        if (prod == 0) continue;
                                        int id = Index47(a, bestCol1, 16 * j + k);
                                        res[id] = Mod(res[id] - prod, p);
                                    }
                                }
                            }
                            freeRank1.Remove(bestT);
                            anyChanged = true;
                        }
                    }
                }
                if (!anyChanged) break;
            }
            if (!HasProducts(y))
            {
                for (int t = 0; t < n; t++)
                    for (int a = 0; a < 3; a++)
                        if (!y.AsSpan(Width * t + 16 * a, 16).ContainsAnyExcept(0))
                            y[Width * t + 16 * a + (t % 16)] = 1;
            }
            return (y, CountFieldErrors(y, p), totalAbsorbed, false);
        }

        // Compress an orbit residual using a linked row and inverse
        // column shear. Score the sparse tensor first and replay the full
        // factors after each accepted move. This is a change of basis only;
        // BasisInv records H_a = M_a^{-1} so original <2, 2, 2> projections stay preserved.
        internal static (int[] X, int Errors) SparseOrbit(int[] x, int p, int initial, int maxSteps = 64)
        {
            var (sparse, errors, _) = SparseOrbitWithFrame(x, p, initial, maxSteps);
            return (sparse, errors);
        }

        internal static (int[] X, int Errors, int[] BasisInv48) SparseOrbitWithFrame(int[] x, int p, int initial, int maxSteps = 64)
        {
            if (initial is < 1 or > 4096 || maxSteps < 1 || x.Length % Width != 0 || x.Length / Width is < 40 or > 47 ||
                x.Any(v => v < 0 || v >= p) || !HasProducts(x))
                throw new InvalidDataException("Invalid orbit start");
            int[] residual = FieldResidual(x, p);
            if (residual.Count(v => v != 0) != initial) throw new InvalidDataException("Orbit error mismatch");
            int[] basisInv = IdentityFrame48();
            int errors = initial;
            var delta = new int[4096];
            var changed = new int[3 * initial];
            for (int step = 0; step < maxSteps && errors > 1; step++)
            {
                var ids = Enumerable.Range(0, 4096).Where(i => residual[i] != 0).ToArray();
                int best = errors;
                (int Axis, int I, int J, int Scale) move = default;
                for (int a = 0; a < 3; a++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) if (i != j)
                            for (int v = 1; v < p; v++)
                            {
                                int row = 10 - 4 * a, col = 8 - 4 * ((a + 2) % 3);
                                int count = 0;
                                foreach (int id in ids)
                                {
                                    bool left = ((id >> row) & 3) == j, right = ((id >> col) & 3) == i;
                                    int u = (i - j) << row, w = (j - i) << col;
                                    if (left) { changed[count++] = id + u; delta[id + u] += v * residual[id]; }
                                    if (right) { changed[count++] = id + w; delta[id + w] -= v * residual[id]; }
                                    if (left && right) { changed[count++] = id + u + w; delta[id + u + w] -= v * v * residual[id]; }
                                }
                                int score = errors;
                                for (int k = 0; k < count; k++)
                                {
                                    int h = changed[k];
                                    if (delta[h] == 0) continue;
                                    if (residual[h] == 0) score++;
                                    if ((residual[h] + delta[h]) % p == 0) score--;
                                    delta[h] = 0;
                                }
                                if (score >= best) continue;
                                best = score;
                                move = (a, i, j, v);
                            }
                if (best == errors) break;
                var y = x.ToArray();
                for (int t = 0; t < x.Length; t += Width)
                    for (int k = 0; k < 4; k++)
                    {
                        int row = t + 16 * move.Axis + k, col = t + 16 * ((move.Axis + 2) % 3) + 4 * k;
                        y[row + 4 * move.I] = Mod(x[row + 4 * move.I] + move.Scale * x[row + 4 * move.J], p);
                        y[col + move.J] = Mod(x[col + move.J] - move.Scale * x[col + move.I], p);
                    }
                for (int r = 0; r < 4; r++)
                    basisInv[16 * move.Axis + 4 * r + move.J] =
                        Mod(basisInv[16 * move.Axis + 4 * r + move.J] - move.Scale * basisInv[16 * move.Axis + 4 * r + move.I], p);
                x = y;
                residual = FieldResidual(x, p);
                if (residual.Count(v => v != 0) != best) throw new InvalidDataException("Orbit basis replay");
                errors = best;
            }
            return (x, errors, basisInv);
        }

        private void RefreshLaneDualFrameMetrics(PrimeLane lane)
        {
            int w = lane.Rank * Width, p = lane.P;
            if (lane.FeasibleBest.Length == w)
            {
                var sub = Evaluate216(lane.FeasibleBest, p, lane.BasisInv, FieldResidual(lane.FeasibleBest, p));
                lane.FeasibleDeficientBlocks = sub.DeficientBlocks;
                lane.FeasibleBlockDeficit = sub.TotalDeficit;
                lane.FeasibleMinBlockActive = sub.MinActive;
                lane.FeasibleSpanDeficient = sub.SpanDeficientBlocks;
                lane.FeasiblePairedDeficient = sub.PairedDeficientBlocks;
                lane.FeasibleLocalRankSumDeficient = sub.LocalRankSumDeficientBlocks;
                lane.FeasibleExactBlocks = sub.ExactBlocks;
            }
            var prevBlockBest = lane.BlockBest;
            var prevExactBest = lane.ExactBlockBest;
            var prevCleanBest = lane.CleanBest;
            var prevCleanAlt = lane.CleanAlt;
            lane.BlockBest = [];
            lane.BlockBestDeficient = 217;
            lane.BlockBestDeficit = 1512;
            lane.BlockBestMinActive = 0;
            lane.BlockBestSpanDeficient = 217;
            lane.BlockBestSpanDeficit = 2592;
            lane.BlockBestPairedDeficient = 217;
            lane.BlockBestLocalRankSumDeficient = 217;
            lane.BlockBestExactBlocks = 0;
            lane.BlockBestErrors = 4097;
            lane.ExactBlockBest = [];
            lane.ExactBlockBestCount = 0;
            lane.ExactBlockBestDeficient = 217;
            lane.ExactBlockBestSpanDeficient = 217;
            lane.ExactBlockBestPairedDeficient = 217;
            lane.ExactBlockBestLocalRankSumDeficient = 217;
            lane.ExactBlockBestErrors = 4097;
            lane.CleanBest = [];
            lane.CleanBestErrors = 4097;
            lane.CleanBestTargetHoles = 64;
            lane.CleanBestExactBlocks = 0;
            lane.CleanBestInvisibleErrors = 4097;
            lane.CleanBestNonlinearCover = 99;
            lane.CleanBestNormalWeight = 4097;
            lane.CleanAlt = [];
            lane.CleanAltErrors = 4097;
            lane.CleanAltExactBlocks = 0;
            lane.CleanAltNonlinearCover = 99;
            var prevPareto = lane.ParetoFrontier.ToArray();
            lane.ParetoFrontier.Clear();
            long savedFeasGains = lane.FeasibleGains, savedCrossGains = lane.CrossRankGains;
            long savedTargetGains = lane.TargetRecoveryGains, savedBlockGains = lane.BlockGains;
            long savedExactGains = lane.ExactBlockGains, savedCleanGains = lane.CleanGains;
            long savedCleanOffers = lane.CleanAboveCeilingOffers, savedCleanReturns = lane.CleanBelowCeilingReturns;
            long savedLastGain = lane.LastGain;
            int savedStagnantStreak = lane.StagnantJointStreak;
            int savedCleanBudget = lane.CleanExploreBudget;
            foreach (var cand in new[] { lane.FeasibleBest, prevBlockBest, prevExactBest, lane.CrossBest, lane.RepairBest, prevCleanBest, prevCleanAlt })
            {
                if (cand.Length != w) continue;
                int[] cRes = FieldResidual(cand, p);
                UpdateFeasibleChampions(lane, cand, cRes.Count(v => v != 0), out _, residual: cRes, isRefresh: true);
            }
            foreach (var pt in prevPareto)
            {
                if (pt.Factors.Length != w) continue;
                int[] cRes = FieldResidual(pt.Factors, p);
                int? prevRep = pt.RepairBound is > 0 and < 48 ? pt.RepairBound : null;
                UpdateFeasibleChampions(lane, pt.Factors, cRes.Count(v => v != 0), out _,
                    residual: cRes, precomputedRepBound: prevRep, isRefresh: true);
            }
            lane.FeasibleGains = savedFeasGains;
            lane.CrossRankGains = savedCrossGains;
            lane.TargetRecoveryGains = savedTargetGains;
            lane.BlockGains = savedBlockGains;
            lane.ExactBlockGains = savedExactGains;
            lane.CleanGains = savedCleanGains;
            lane.CleanAboveCeilingOffers = savedCleanOffers;
            lane.CleanBelowCeilingReturns = savedCleanReturns;
            lane.CleanExploreBudget = savedCleanBudget;
            lane.LastGain = savedLastGain;
            lane.StagnantJointStreak = savedStagnantStreak;
            RevalidateCleanAlt(lane, prevCleanBest, prevCleanAlt);
        }

        private void AddPrime(int p, string name, int[] x, int errors, int[]? basisInv = null)
        {
            int rank = x.Length / Width;
            if (rank is < 40 or > 47 || rank * Width != x.Length || !HasProducts(x) ||
                x.Any(v => v < 0 || v >= p) || CountFieldErrors(x, p) != errors)
                throw new InvalidDataException($"Invalid prime start {name} mod {p}");
            var lane = PrimeLanes.Find(l => l.P == p && l.Rank == rank && l.Origin == name);
            if (lane == null)
            {
                lane = new() { P = p, Rank = rank, Origin = name, Errors = 4097 };
                PrimeLanes.Add(lane);
            }
            lane.OwnerState = this;
            lane.EnsureSessionBaselines();
            bool bridged = name.StartsWith("loop/", StringComparison.Ordinal) || name.StartsWith("tied/", StringComparison.Ordinal);
            bool rawImproved = !(lane.Best.Length > 0 && FullStructure(lane.Best, p) && !FullStructure(x, p)) && errors < lane.Errors;
            bool attachedFrame = false;
            if (basisInv is { Length: 48 } && !IsIdentityFrame48(basisInv) && (rawImproved || lane.BasisInv.Length != 48))
            {
                attachedFrame = lane.BasisInv.Length != 48 && !rawImproved;
                lane.BasisInv = basisInv;
            }
            if (rawImproved)
            {
                lane.Current = lane.Best = x;
                lane.Errors = errors;
                EnsureBaselineSupport(lane);
                lane.LastGain = lane.Visits;
                if (bridged) lane.PendingBurst = 6;
            }
            if (attachedFrame) RefreshLaneDualFrameMetrics(lane);
            UpdateFeasibleChampions(lane, x, errors, out bool feasRecord);
            if (feasRecord && bridged)
            {
                lane.Current = x;
                lane.PendingBurst = 6;
            }
        }

        private void ImportCleanLowerSeeds()
        {
            if (!Skip47) return;
            const string seedPath = "fixtures/field/clean_lower40_45.json";
            if (!File.Exists(seedPath)) return;
            using var doc = JsonDocument.Parse(File.ReadAllBytes(seedPath));
            if (!doc.RootElement.TryGetProperty("Live", out var liveEl) ||
                !liveEl.TryGetProperty("PrimeLanes", out var lanesEl))
                return;
            foreach (var row in lanesEl.EnumerateArray())
            {
                int p = row.GetProperty("P").GetInt32();
                int r = row.GetProperty("Rank").GetInt32();
                string origin = row.GetProperty("Origin").GetString() ?? "";
                int[] f = row.GetProperty("FeasibleBest").Deserialize<int[]>() ?? [];
                if (r is < 40 or > 46 || f.Length != r * Width || !FullFeasible(f, p))
                    throw new InvalidDataException($"Invalid clean lower seed {origin} R{r} mod {p}");
                int[] res = FieldResidual(f, p);
                int err = res.Count(v => v != 0);
                var sub = Evaluate216(f, p, null, res);
                if (sub.DeficientBlocks != 0 || sub.SpanDeficientBlocks != 0 ||
                    sub.PairedDeficientBlocks != 0 || sub.LocalRankSumDeficientBlocks != 0)
                    throw new InvalidDataException($"Clean lower seed {origin} R{r} mod {p} fails four-law verification");

                string groupTag = origin.Contains('/', StringComparison.Ordinal)
                    ? origin[(origin.LastIndexOf('/') + 1)..]
                    : origin;
                var lane = PrimeLanes
                    .Where(l => l.P == p && l.Rank == r && l.Origin != "trace" &&
                        (l.BasisInv.Length != 48 || IsIdentityFrame48(l.BasisInv)))
                    .OrderBy(l => l.Origin == origin ? 0 : l.Origin.EndsWith("/" + groupTag, StringComparison.Ordinal) ? 1 : 2)
                    .ThenBy(l => l.FeasibleErrors)
                    .FirstOrDefault();
                if (lane == null)
                {
                    if (!Skip47) continue;
                    string cleanOrigin = $"clean/{groupTag}";
                    AddPrime(p, cleanOrigin, f, err);
                    lane = PrimeLanes.Find(l => l.P == p && l.Rank == r && l.Origin == cleanOrigin)!;
                }
                lane.OwnerState = this;
                lane.EnsureSessionBaselines();
                if (lane.CleanBest.Length != r * Width || err < lane.CleanBestErrors)
                {
                    UpdateProtectedCleanArchive(lane, f, err, res, in sub, isRefresh: true, out bool seeded);
                    if (seeded && lane.CleanExploreBudget == 0)
                        lane.CleanExploreBudget = 16;
                    if (err <= BlockErrorCeiling(r))
                        UpdateFeasibleChampions(lane, f, err, out _, residual: res, precheckedFeasible: true, precomputedSub216: sub, isRefresh: true);
                }
            }
        }

        internal void InitializePrimes()
        {
            InitializeIndependent();
            foreach (var lane in PrimeLanes)
            {
                lane.OwnerState = this;
                lane.EnsureSessionBaselines();
                if (Skip47 && lane.Rank == 47) continue;
                EnsureBaselineSupport(lane);
                if (lane.CrossBest.Length == lane.Rank * Width && lane.CrossBestTargetHoles >= 64)
                    lane.CrossBestTargetHoles = CountTargetHoles(FieldResidual(lane.CrossBest, lane.P));
                if (lane.RepairBest.Length == lane.Rank * Width)
                    lane.MinRepairBound = MinReplacementBound(lane.RepairBest, lane.P, basisInv48: lane.BasisInv);
                RefreshLaneDualFrameMetrics(lane);
                if (lane.Best.Length == lane.Rank * Width && FullFeasible(lane.Best, lane.P))
                    UpdateFeasibleChampions(lane, lane.Best, lane.Errors, out _);
            }
            ImportCleanLowerSeeds();
            if (Skip47)
            {
                foreach (var lane in PrimeLanes)
                {
                    if (lane.Rank is >= 40 and <= 46 && lane.CleanBest.Length == lane.Rank * Width)
                        EnqueueCleanCpuPolish(lane, lane.CleanBest, lane.CleanBestErrors);
                }
            }
            if (PrimeLanes.Any(l => l.Origin == "allgpu" && l.Rank == (Skip47 ? 46 : 47))) return;
            foreach (int p in new[] { 7, 11, 13 })
                foreach (string name in new[] { "allgpu", "sparse", "groups/D4", "groups/S3xC2", "groups/A4" })
                {
                    using var file = File.OpenRead($"fixtures/field/{name}/p{p}.json");
                    using var doc = JsonDocument.Parse(file);
                    var row = doc.RootElement;
                    int[] x = row.GetProperty("factors").Deserialize<int[]>()!;
                    if (row.GetProperty("prime").GetInt32() != p || x.Length != 47 * Width)
                        throw new InvalidDataException("Incompatible prime controls");
                    if (!Skip47) AddPrime(p, name, x, row.GetProperty("errors").GetInt32());
                    var y = x[..(46 * Width)];
                    AddPrime(p, name, y, CountFieldErrors(y, p));
                }
        }

        private const int PrimeTopKeep = 32;

        private sealed class PrimeTopBuffers
        {
            public int[] Primes = new int[16];
            public int[] Rows = new int[16];
            public int[] Cols = new int[16];
            public int[] Sides = new int[16];
            public int[] Trials = new int[16];
            public int[] Passes = new int[16];
            public int[] Keep = new int[16];
            public uint[] Seeds = new uint[16];
            public int[] AllOff = new int[16 * 48];
            public int[] AllTerms = new int[16 * 47 * 64];
            public byte[] AllRhs = new byte[16 * 4096];
            public int[] TopCounts = new int[16 * 16];
            public int[] TopScores = new int[16 * 16 * PrimeTopKeep];
            public byte[] TopDelta = new byte[16 * 16 * PrimeTopKeep * 48];

            public static void Ensure<T>(ref T[] array, int needed)
            {
                if (array.Length >= needed) return;
                int next = Math.Max(needed, array.Length + (array.Length >> 1));
                array = new T[next];
            }
        }

        [ThreadStatic]
        private static PrimeTopBuffers? tlsPrimeBuffers;

        internal sealed record ModePrepared(int P, int Rank, int Axis, int Trials, int Keep, uint Seed,
            int[] X, int[] Offsets, int[] Terms, byte[] Rhs, int[] OrigFibreScore, bool InputKnownFeasible,
            bool CleanGuard = false, int[]? EvalBasis = null);

        internal static ModePrepared PrepareModeSystem(int[] x, int p, int axis, int seed, int trials,
            bool inputKnownFeasible = false, bool cleanGuard = false, int[]? evalBasis = null)
        {
            int rank = x.Length / Width;
            int keep = Math.Min(trials, PrimeTopKeep);
            var offsets = new int[rank + 1];
            Span<int> inv = stackalloc int[Math.Max(16, p)];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
            int totalNz = 0;
            for (int t = 0; t < rank; t++)
            {
                int nzB = 0, nzC = 0;
                for (int u = 0; u < 16; u++)
                {
                    if (x[t * Width + b + u] != 0) nzB++;
                    if (x[t * Width + c + u] != 0) nzC++;
                }
                totalNz += nzB * nzC;
            }
            var terms = new int[totalNz];
            int k = 0;
            for (int t = 0; t < rank; t++)
            {
                int bOff = t * Width + b, cOff = t * Width + c;
                for (int u = 0; u < 16; u++)
                {
                    int xb = x[bOff + u];
                    if (xb == 0) continue;
                    int hBase = u << 4;
                    for (int w = 0; w < 16; w++)
                    {
                        int xc = x[cOff + w];
                        if (xc == 0) continue;
                        int v = xb * xc % p;
                        if (v != 0) terms[k++] = ((hBase | w) << 8) | (v << 4) | inv[v];
                    }
                }
                offsets[t + 1] = k;
            }
            if (k < terms.Length) Array.Resize(ref terms, k);
            var rhs = new byte[4096];
            var origFibreScore = new int[16];
            if (p > 15)
            {
                // Packed entries reserve four bits for each coefficient and inverse.
                // Compute the RHS independently when a larger field is inspected.
                Span<int> residual = stackalloc int[4096];
                FieldResidual(x, p, residual);
                for (int i = 0; i < 16; i++)
                    for (int h = 0; h < 256; h++)
                        rhs[256 * i + h] = (byte)residual[Index47(axis, i, h)];
            }
            else
            {
                // The trace target is invariant under cyclic shifts. Use the already packed
                // pairs to accumulate each sparse product directly in the selected layout.
                foreach (int index in TargetMonomialIds) rhs[index] = 1;
                for (int t = 0; t < rank; t++)
                {
                    int start = t * Width + axis * 16;
                    for (int i = 0; i < 16; i++)
                    {
                        int value = x[start + i];
                        if (value == 0) continue;
                        for (int j = offsets[t]; j < offsets[t + 1]; j++)
                        {
                            int pair = terms[j];
                            int index = (i << 8) | (pair >> 8);
                            rhs[index] = (byte)Mod(rhs[index] - value * ((pair >> 4) & 15), p);
                        }
                    }
                }
            }
            for (int i = 0; i < 16; i++)
                origFibreScore[i] = 256 - rhs.AsSpan(i << 8, 256).Count((byte)0);
            return new(p, rank, axis, trials, keep, (uint)seed, x, offsets, terms, rhs, origFibreScore,
                inputKnownFeasible, cleanGuard, evalBasis);
        }

        internal static (int[] X, int Errors, int Absorbed, bool PrecheckedFeasible) PostProcessModeSystemTop(
            ModePrepared prep, ReadOnlySpan<byte> topDelta, ReadOnlySpan<int> topScores, ReadOnlySpan<int> topCounts, bool absorb)
        {
            int p = prep.P, rank = prep.Rank, axis = prep.Axis, keep = prep.Keep;
            int[] x = prep.X, origFibreScore = prep.OrigFibreScore;

            // Unconstrained check: allow exact zero-error collapses through untouched.
            int unconstrainedTotal = 0;
            for (int i = 0; i < 16; i++) unconstrainedTotal += topScores[i * keep];
            if (unconstrainedTotal == 0)
            {
                int[] yExact = x.ToArray();
                for (int i = 0; i < 16; i++)
                {
                    int off = i * keep * rank;
                    for (int t = 0; t < rank; t++)
                    {
                        int j = Width * t + 16 * axis + i;
                        yExact[j] = (x[j] + topDelta[off + t]) % p;
                    }
                }
                if (CountFieldErrors(yExact, p) != 0)
                    throw new InvalidDataException("Field mode exact replay");
                return (yExact, 0, 0, false);
            }

            // Four-law (0/0/0/0) manifold-preserving fibre descent when optimizing Protected Clean Archive records:
            // checks cheap global axis invariants first, evaluates only the 54 incident working-frame blocks via IsBlockClean4Law,
            // maintains restored-frame origClean incrementally on sheared (!idBasis) lanes without UnapplyBasisFrame/FieldResidual
            // allocations, and skips the unchanged axis mode in paired-column RREF.
            if (prep.CleanGuard && absorb && (prep.InputKnownFeasible || FullFeasible(x, p)))
            {
                bool idBasis = prep.EvalBasis is not { Length: 48 } || IsIdentityFrame48(prep.EvalBasis);
                Span<int> inv = stackalloc int[p];
                for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
                bool initClean4 = true;
                for (int b = 0; b < 216; b++)
                    if (!IsBlockClean4Law(x, p, b, inv)) { initClean4 = false; break; }
                int[]? origClean = null;
                if (initClean4 && !idBasis)
                {
                    origClean = UnapplyBasisFrame(x, prep.EvalBasis!, p);
                    for (int b = 0; b < 216; b++)
                        if (!IsBlockClean4Law(origClean, p, b, inv)) { initClean4 = false; break; }
                }
                if (initClean4)
                {
                    int[] yClean = x.ToArray();
                    int curTotalErr = 0;
                    for (int i = 0; i < 16; i++) curTotalErr += origFibreScore[i];
                    int[] fOrder = Enumerable.Range(0, 16).OrderByDescending(i => origFibreScore[i]).ToArray();
                    Span<int> savedCol = stackalloc int[rank];
                    Span<int> hRightAxis = stackalloc int[16];
                    if (!idBasis)
                        Invert4x4Mod(prep.EvalBasis!.AsSpan(16 * ((axis + 1) % 3), 16), hRightAxis, p);
                    Span<int> origTouchCoord = stackalloc int[16];
                    Span<int> origTouchWeight = stackalloc int[16];
                    Span<int> origAffBlocks = stackalloc int[216];
                    Span<ulong> origBlockSeen = stackalloc ulong[4];
                    int[]? savedOrigCols = idBasis ? null : new int[16 * rank];
                    int strictAccepted = 0, plateauAccepted = 0, plateauTries = 0;

                    foreach (int i in fOrder)
                    {
                        int kept = topCounts[i];
                        if (kept <= 0) continue;
                        int origSc = origFibreScore[i];
                        int sBase = i * keep;
                        if (topScores[sBase] > origSc) continue;
                        if (topScores[sBase] == origSc && (strictAccepted > 0 || plateauAccepted >= 1 || plateauTries >= 3))
                            continue;

                        int dBase = sBase * rank;
                        for (int t = 0; t < rank; t++) savedCol[t] = yClean[Width * t + 16 * axis + i];
                        var affBlocks = CoordToBlocks216[16 * axis + i];
                        int origTouchCount = 0, origAffCount = 0;
                        if (!idBasis)
                        {
                            origBlockSeen.Clear();
                            var hLeftAxis = prep.EvalBasis!.AsSpan(16 * axis, 16);
                            int r0 = i >> 2, c0 = i & 3;
                            for (int r = 0; r < 4; r++)
                            {
                                int hl = Mod(hLeftAxis[4 * r + r0], p);
                                if (hl == 0) continue;
                                for (int c = 0; c < 4; c++)
                                {
                                    int w = hl * hRightAxis[4 * c0 + c] % p;
                                    if (w == 0) continue;
                                    int oc = 4 * r + c;
                                    int ti = origTouchCount++;
                                    origTouchCoord[ti] = oc;
                                    origTouchWeight[ti] = w;
                                    int baseSave = ti * rank, baseAxis = 16 * axis + oc;
                                    for (int t = 0; t < rank; t++)
                                        savedOrigCols![baseSave + t] = origClean![Width * t + baseAxis];
                                    var ob = CoordToBlocks216[baseAxis];
                                    for (int bi = 0; bi < ob.Length; bi++)
                                    {
                                        int blk = ob[bi];
                                        ulong bit = 1UL << (blk & 63);
                                        int word = blk >> 6;
                                        if ((origBlockSeen[word] & bit) == 0)
                                        {
                                            origBlockSeen[word] |= bit;
                                            origAffBlocks[origAffCount++] = blk;
                                        }
                                    }
                                }
                            }
                        }

                        int strictTriedOnFibre = 0;
                        for (int q = 0; q < kept; q++)
                        {
                            int sc = topScores[sBase + q];
                            bool isPlateau = sc == origSc;
                            if (sc > origSc) break;
                            if (isPlateau)
                            {
                                if (strictAccepted > 0 || plateauAccepted >= 1 || plateauTries >= 3) break;
                            }
                            else if (strictTriedOnFibre >= 6)
                            {
                                break;
                            }

                            int off = dBase + q * rank;
                            bool anyDiff = false;
                            for (int t = 0; t < rank; t++)
                            {
                                byte dv = topDelta[off + t];
                                if (dv != 0) anyDiff = true;
                                yClean[Width * t + 16 * axis + i] = (savedCol[t] + dv) % p;
                            }
                            if (!anyDiff) continue;
                            if (isPlateau) plateauTries++;
                            else strictTriedOnFibre++;

                            bool localOk = HasProductsOnAxis(yClean, axis, p) &&
                                AxisMatrixRankSum(yClean, axis, p) >= 64 &&
                                LegRank(yClean, axis, p) == 16;
                            for (int bi = 0; localOk && bi < affBlocks.Length; bi++)
                                if (!IsBlockClean4Law(yClean, p, affBlocks[bi], inv))
                                    localOk = false;

                            bool origDirty = false;
                            if (localOk && !idBasis && origTouchCount > 0)
                            {
                                origDirty = true;
                                for (int ti = 0; ti < origTouchCount; ti++)
                                {
                                    int oc = origTouchCoord[ti];
                                    int w = origTouchWeight[ti];
                                    int baseSave = ti * rank, baseAxis = 16 * axis + oc;
                                    for (int t = 0; t < rank; t++)
                                    {
                                        int dMod = topDelta[off + t] % p;
                                        origClean![Width * t + baseAxis] = dMod == 0
                                            ? savedOrigCols![baseSave + t]
                                            : (savedOrigCols![baseSave + t] + w * dMod) % p;
                                    }
                                }
                                for (int bi = 0; bi < origAffCount; bi++)
                                    if (!IsBlockClean4Law(origClean!, p, origAffBlocks[bi], inv))
                                    { localOk = false; break; }
                            }

                            if (localOk && FullPairedRanksSkippingMode(yClean, axis, p))
                            {
                                curTotalErr += sc - origSc;
                                if (isPlateau) plateauAccepted++;
                                else strictAccepted++;
                                for (int t = 0; t < rank; t++) savedCol[t] = yClean[Width * t + 16 * axis + i];
                                break;
                            }

                            for (int t = 0; t < rank; t++) yClean[Width * t + 16 * axis + i] = savedCol[t];
                            if (origDirty)
                            {
                                for (int ti = 0; ti < origTouchCount; ti++)
                                {
                                    int baseSave = ti * rank, baseAxis = 16 * axis + origTouchCoord[ti];
                                    for (int t = 0; t < rank; t++)
                                        origClean![Width * t + baseAxis] = savedOrigCols![baseSave + t];
                                }
                            }
                        }
                    }
                    return (yClean, curTotalErr, 0, true);
                }
            }

            static bool NonZeroOrig(int[] src, int r, int ax, int fibre)
            {
                for (int t = 0; t < r; t++)
                    if (src[Width * t + 16 * ax + fibre] != 0) return true;
                return false;
            }

            static bool NonZeroTop(int[] src, ReadOnlySpan<byte> dBuf, int off, int r, int ax, int mod, int fibre)
            {
                for (int t = 0; t < r; t++)
                    if ((src[Width * t + 16 * ax + fibre] + dBuf[off + t]) % mod != 0) return true;
                return false;
            }

            static void WriteColumnTop(int[] src, ReadOnlySpan<byte> dBuf, int keepSlots, int r, int ax, int mod, int fibre, int q, Span<int> dest)
            {
                if (q < 0)
                {
                    for (int t = 0; t < r; t++) dest[t] = src[Width * t + 16 * ax + fibre];
                    return;
                }
                int off = (fibre * keepSlots + q) * r;
                for (int t = 0; t < r; t++)
                    dest[t] = (src[Width * t + 16 * ax + fibre] + dBuf[off + t]) % mod;
            }

            static bool TryInsert(ReadOnlySpan<int> vec, Span<int> row, int[] basis, int[] pivCol, ref int basisCount, int r, int mod)
            {
                vec.CopyTo(row);
                for (int q = 0; q < basisCount; q++)
                {
                    int pc = pivCol[q], f = row[pc];
                    if (f == 0) continue;
                    int bOff = q * r;
                    for (int j = pc; j < r; j++) row[j] = Mod(row[j] - f * basis[bOff + j], mod);
                }
                int np = -1;
                for (int j = 0; j < r; j++) if (row[j] != 0) { np = j; break; }
                if (np < 0) return false;
                int inv = Reciprocal(row[np], mod);
                int dst = basisCount * r;
                Array.Clear(basis, dst, r);
                for (int j = np; j < r; j++) basis[dst + j] = row[j] * inv % mod;
                pivCol[basisCount++] = np;
                return true;
            }

            // Fast path: topScores[i * keep .. + kept] are pre-sorted ascending on GPU.
            int[] y = x.ToArray();
            int chosenScoreSum = 0;
            bool anyChangedCol = false;
            for (int i = 0; i < 16; i++)
            {
                int kept = topCounts[i];
                bool origNz = NonZeroOrig(x, rank, axis, i);
                int bestQ = origNz ? -1 : -2;
                int bestSc = origNz ? origFibreScore[i] : int.MaxValue;
                int sBase = i * keep;
                int dBase = sBase * rank;
                for (int q = 0; q < kept; q++)
                {
                    int sc = topScores[sBase + q];
                    if (sc >= bestSc) break;
                    if (NonZeroTop(x, topDelta, dBase + q * rank, rank, axis, p, i))
                    {
                        bestSc = sc;
                        bestQ = q;
                        break;
                    }
                }
                if (bestQ >= 0)
                {
                    int off = dBase + bestQ * rank;
                    for (int t = 0; t < rank; t++)
                    {
                        int pos = Width * t + 16 * axis + i;
                        int oldV = x[pos];
                        int newV = (oldV + topDelta[off + t]) % p;
                        y[pos] = newV;
                        if (newV != oldV) anyChangedCol = true;
                    }
                }
                chosenScoreSum += bestSc < int.MaxValue ? bestSc : origFibreScore[i];
            }

            // If any fibre dependencies occurred, select a 16-dimensional column transversal.
            if (LegRank(y, axis, p) < 16)
            {
                chosenScoreSum = -1;
                var lists = new (int Score, int Q)[16][];
                for (int i = 0; i < 16; i++)
                {
                    int kept = topCounts[i];
                    var items = new List<(int Score, int Q)>(kept + 1);
                    bool origNz = NonZeroOrig(x, rank, axis, i);
                    int origSc = origFibreScore[i];
                    bool origInserted = !origNz;
                    int sBase = i * keep;
                    int dBase = sBase * rank;
                    for (int q = 0; q < kept; q++)
                    {
                        int sc = topScores[sBase + q];
                        if (!origInserted && origSc <= sc)
                        {
                            items.Add((origSc, -1));
                            origInserted = true;
                        }
                        if (NonZeroTop(x, topDelta, dBase + q * rank, rank, axis, p, i))
                            items.Add((sc, q));
                    }
                    if (!origInserted) items.Add((origSc, -1));
                    lists[i] = [.. items];
                }
                int[] fibreOrder = Enumerable.Range(0, 16)
                    .OrderBy(i => lists[i].Length > 0 ? lists[i][0].Score : 9999).ToArray();
                int[] basis = new int[16 * rank];
                int[] pivCol = new int[16];
                int basisCount = 0;
                Span<int> colVec = stackalloc int[rank];
                Span<int> work = stackalloc int[rank];

                foreach (int i in fibreOrder)
                {
                    bool placed = false;
                    foreach (var cand in lists[i])
                    {
                        WriteColumnTop(x, topDelta, keep, rank, axis, p, i, cand.Q, colVec);
                        if (TryInsert(colVec, work, basis, pivCol, ref basisCount, rank, p))
                        {
                            for (int t = 0; t < rank; t++) y[Width * t + 16 * axis + i] = colVec[t];
                            placed = true;
                            break;
                        }
                    }
                    if (!placed)
                    {
                        if (lists[i].Length > 0)
                            WriteColumnTop(x, topDelta, keep, rank, axis, p, i, lists[i][0].Q, colVec);
                        else colVec.Clear();
                        for (int t = 0; t < rank; t++)
                        {
                            int old = colVec[t];
                            colVec[t] = (old + 1) % p;
                            if (TryInsert(colVec, work, basis, pivCol, ref basisCount, rank, p))
                            {
                                for (int r = 0; r < rank; r++) y[Width * r + 16 * axis + i] = colVec[r];
                                break;
                            }
                            colVec[t] = old;
                        }
                    }
                }
                anyChangedCol = true;
            }

            // Changing an all-zero row of a rank-16 R x 16 matrix preserves rank 16.
            if (!HasProducts(y))
            {
                chosenScoreSum = -1;
                anyChangedCol = true;
                for (int t = 0; t < rank; t++)
                {
                    int off = Width * t + 16 * axis;
                    if (!y.AsSpan(off, 16).ContainsAnyExcept(0))
                    {
                        if (x.AsSpan(off, 16).ContainsAnyExcept(0)) x.AsSpan(off, 16).CopyTo(y.AsSpan(off, 16));
                        else y[off + (t % 16)] = 1;
                    }
                }
            }

            if (!absorb)
            {
                int err = chosenScoreSum >= 0 ? chosenScoreSum : CountFieldErrors(y, p);
                return (y, err, 0, false);
            }
            if (!anyChangedCol && prep.InputKnownFeasible)
                return (x, chosenScoreSum >= 0 ? chosenScoreSum : CountFieldErrors(x, p), 0, true);
            return AbsorbAndRefillCore(y, p, chosenScoreSum);
        }

        internal static (int[] X, int Errors, float Ms) ModeStep(int[] x, int p, int axis, int seed, int trials)
        {
            var (y, errors, ms, _) = ModeStep(x, p, axis, seed, trials, absorb: true);
            return (y, errors, ms);
        }

        // Solve one mode against all sixteen fibres. Allow unconstrained
        // zero-error hits to collapse rank directly; otherwise select a
        // 16-dimensional column transversal on axis, absorb paired column
        // dependencies, and maintain matrix-rank sums >= 64.
        internal static (int[] X, int Errors, float Ms, int Absorbed) ModeStep(int[] x, int p, int axis, int seed, int trials, bool absorb)
        {
            var prep = PrepareModeSystem(x, p, axis, seed, trials);
            int keep = prep.Keep;
            var buf = tlsPrimeBuffers ??= new PrimeTopBuffers();
            PrimeTopBuffers.Ensure(ref buf.TopCounts, 16);
            PrimeTopBuffers.Ensure(ref buf.TopScores, 16 * keep);
            PrimeTopBuffers.Ensure(ref buf.TopDelta, 16 * keep * prep.Rank);
            int pVal = p, rowsVal = 256, colsVal = prep.Rank, sidesVal = 16, trialsVal = trials, passesVal = 2;
            uint seedVal = prep.Seed;
            float ms;
            fixed (int* start = prep.Offsets, nz = prep.Terms, costs = buf.TopScores, counts = buf.TopCounts)
            fixed (byte* target = prep.Rhs, d = buf.TopDelta)
            {
                int rc = MatrixMath.FieldKernels.FieldModesTop(1, &pVal, &rowsVal, &colsVal, &sidesVal, &trialsVal, &passesVal,
                    &keep, &seedVal, start, nz, target, d, costs, counts, out ms);
                if (rc != 0) throw new InvalidOperationException($"CUDA field mode failed ({rc})");
            }
            var (clean, actual, absorbed, _) = PostProcessModeSystemTop(prep,
                buf.TopDelta.AsSpan(0, 16 * keep * prep.Rank),
                buf.TopScores.AsSpan(0, 16 * keep),
                buf.TopCounts.AsSpan(0, 16),
                absorb);
            return (clean, actual, ms, absorbed);
        }

        public long CleanCpuPolishQueued { get; set; }
        public long CleanCpuPolishRuns { get; set; }
        public long CleanCpuPolishGains { get; set; }
        public long PrimeStalePrefetchRebuilt { get; set; }
        public long PrimeStaleContinuations { get; set; }

        internal readonly Queue<(PrimeLane Lane, int[] SnapshotX, int[] BasisSnap, int Seed)> cleanPolishPending = new();
        private readonly ConcurrentQueue<(PrimeLane Lane, int[] ImprovedX, int ImprovedErr)> cleanPolishDone = new();
        private readonly object cleanPolishGate = new();
        internal Task? cleanPolishWorker;
        private int cleanPolishSeedCounter = 413;

        private static ulong HashFactors64(ReadOnlySpan<int> f)
        {
            ulong h = 14695981039346656037UL;
            for (int i = 0; i < f.Length; i++)
                h = unchecked((h ^ (uint)f[i]) * 1099511628211UL);
            return h == 0 ? 1UL : h;
        }

        internal void EnqueueCleanCpuPolish(PrimeLane lane, int[] snapshot, int errors)
        {
            if (directory.Length == 0 || snapshot.Length != lane.Rank * Width || errors <= 0) return;
            if (Skip47 && lane.Rank >= 47) return;
            ulong h = HashFactors64(snapshot);
            lock (cleanPolishGate)
            {
                if (lane.LastCleanPolishedHash == h || cleanPolishPending.Count >= 64) return;
                lane.LastCleanPolishedHash = h;
                cleanPolishSeedCounter = unchecked(cleanPolishSeedCounter + 157);
                cleanPolishPending.Enqueue((lane, snapshot.ToArray(), lane.BasisInv.ToArray(), cleanPolishSeedCounter));
                CleanCpuPolishQueued++;
                cleanPolishWorker ??= Task.Run(RunCleanCpuPolishLoop);
            }
        }

        private void RunCleanCpuPolishLoop()
        {
            while (true)
            {
                (PrimeLane Lane, int[] SnapshotX, int[] BasisSnap, int Seed) item;
                lock (cleanPolishGate)
                {
                    // Retire under the producer lock so a concurrent enqueue always has a consumer.
                    if (!cleanPolishPending.TryDequeue(out item))
                    {
                        cleanPolishWorker = null;
                        return;
                    }
                }
                bool improved = PolishCleanRecordCpu(item.SnapshotX, item.Lane.P, item.BasisSnap, item.Seed,
                    out int[] impX, out int impErr, maxDescentSteps: 48, maxPlateauSteps: 36);
                cleanPolishDone.Enqueue((item.Lane, improved ? impX : [], improved ? impErr : -1));
            }
        }

        internal void CollectCleanCpuPolish(bool finish)
        {
            if (finish)
            {
                Task? worker;
                lock (cleanPolishGate) worker = cleanPolishWorker;
                worker?.GetAwaiter().GetResult();
            }
            while (cleanPolishDone.TryDequeue(out var done))
            {
                CleanCpuPolishRuns++;
                if (done.ImprovedErr == 0)
                {
                    QueueWorkerHit(done.ImprovedX, done.Lane.P);
                    CleanCpuPolishGains++;
                }
                else if (done.ImprovedErr > 0 && done.ImprovedX.Length == done.Lane.Rank * Width)
                {
                    done.Lane.LastCleanPolishedHash = HashFactors64(done.ImprovedX);
                    AcceptJointFeasible(done.Lane, done.ImprovedX, done.ImprovedErr, out bool rec, precheckedFeasible: true);
                    if (rec) CleanCpuPolishGains++;
                }
            }
        }

        internal Task<(PrimeLane Lane, int[] LoopY, int LoopErr, bool LoopImp)>? tightLoopWork;

        private void CollectTightLoopStep(bool finish)
        {
            if (tightLoopWork is not { } task || (!finish && !task.IsCompleted))
                return;
            tightLoopWork = null;
            var (tightLane, loopY, loopErr, loopImp) = task.GetAwaiter().GetResult();
            if (!loopImp) return;
            if (loopErr == 0) QueueWorkerHit(loopY, tightLane.P);
            else AcceptJointFeasible(tightLane, loopY, loopErr, out _, precheckedFeasible: true);
        }

        private sealed record PrimeSlotPlan(
            PrimeLane Lane,
            int[] BaseFactors,
            int[] AnchorFactors,
            int[] BaselineSupport,
            int Axis,
            int StepSeed,
            long Visit,
            bool Burst,
            bool FinishBurst,
            bool FreshReseed,
            long NextReseeds,
            bool UseAnchor,
            bool PerturbAnchor,
            bool AnchorKnownFeasible,
            bool CleanGuard,
            bool IsContinuation,
            long ExpectedGeneration);

        private sealed record PrimeBatchPlan(
            int Rank,
            int Seed,
            int Trials,
            long ExpectedPrimeDispatches,
            long NextPrimeDispatches,
            PrimeSlotPlan[] Slots);

        private sealed record PreparedPrimeBatch(
            PrimeBatchPlan Plan,
            int[][] Inputs,
            ModePrepared[] Preps,
            int TotalOff,
            int TotalTerms);

        private readonly Task<PreparedPrimeBatch>?[] stagedPrime = new Task<PreparedPrimeBatch>?[2];
        private readonly HashSet<PrimeLane> lastPlannedPrimeLanes = [];
        private readonly HashSet<PrimeLane> cleanAnchoredInSession = [];

        private PrimeBatchPlan PlanPrimeJobsReadOnly(int rank, int seed, int batchCount, int trials)
        {
            int available = Skip47 ? PrimeLanes.Count(l => l.Rank >= 40 && l.Rank <= Math.Min(rank, 46)) : PrimeLanes.Count;
            int count = Math.Clamp(batchCount, 1, Math.Max(1, available));
            HashSet<PrimeLane>? picked = count > 1 ? new(count) : null;
            var slots = new PrimeSlotPlan[count];
            long startDispatches = PrimeDispatches;
            long simDispatches = startDispatches;
            Span<int> simRankOffsets = stackalloc int[8];
            simRankOffsets.Clear();

            for (int s = 0; s < count; s++)
            {
                int stepSeed = s == 0 ? seed : unchecked(seed + s * 1000000007) & int.MaxValue;
                var lane = ChoosePrimeAt(rank, picked, ref simDispatches, lastPlannedPrimeLanes, simRankOffsets);
                picked?.Add(lane);
                int r = lane.Rank;
                long visit = lane.Visits;
                bool burst = lane.PendingBurst > 0;
                bool finishBurst = burst && lane.PendingBurst == 1;
                int axis = (int)((visit + visit / 6) % 3);
                int[] anchor = lane.Current;
                bool anchorKnownFeasible = false;
                bool fresh = false, useAnchor = false, perturb = false, cleanGuard = false;
                long nextReseeds = lane.Reseeds;

                if (!burst)
                {
                    long cycle = visit / 6;
                    bool cleanAboveCeil = lane.HasActiveProtectedClean && lane.CleanBestErrors > BlockErrorCeiling(r);
                    switch (cycle % 8)
                    {
                        case 2 or 3 when lane.CrossBest.Length == r * Width:
                            anchor = lane.CrossBest;
                            anchorKnownFeasible = true;
                            break;
                        case 4 when r <= 41 && cleanAboveCeil:
                        case 5 when cleanAboveCeil:
                        case 6 when lane.HasActiveProtectedClean:
                            if (visit % 3 == 0 || cleanAnchoredInSession.Contains(lane))
                            {
                                bool useCleanAlt = lane.CleanAlt.Length == r * Width && lane.CleanExploreBudget > 0 && (((cycle / 8) & 3) == 3);
                                anchor = useCleanAlt ? lane.CleanAlt : lane.CleanBest;
                                anchorKnownFeasible = true;
                                cleanGuard = true;
                            }
                            else if (lane.FeasibleBest.Length == r * Width)
                            {
                                anchor = lane.FeasibleBest;
                                anchorKnownFeasible = true;
                            }
                            else
                            {
                                anchor = lane.Best;
                            }
                            break;
                        case 4 when lane.RepairBest.Length == r * Width:
                            anchor = lane.RepairBest;
                            anchorKnownFeasible = true;
                            break;
                        case 5 or 6 when lane.BlockBest.Length == r * Width && !lane.BlockBest.AsSpan().SequenceEqual(lane.FeasibleBest):
                            anchor = lane.BlockBest;
                            anchorKnownFeasible = true;
                            break;
                        case 7 when lane.ParetoFrontier.Count > 0:
                            anchor = lane.ParetoFrontier[(int)((cycle / 8) % lane.ParetoFrontier.Count)].Factors;
                            anchorKnownFeasible = true;
                            break;
                        default:
                            if (lane.FeasibleBest.Length == r * Width)
                            {
                                anchor = lane.FeasibleBest;
                                anchorKnownFeasible = true;
                            }
                            else
                            {
                                anchor = lane.Best;
                            }
                            break;
                    }
                    fresh = !cleanGuard && visit - Math.Max(lane.LastGain, lane.LastReseed) >= 48;
                    if (fresh)
                    {
                        nextReseeds = lane.Reseeds + 1;
                    }
                    else if (visit % 6 == 0 && (cleanGuard || visit - lane.LastReseed >= 12))
                    {
                        useAnchor = true;
                    }
                    if (!fresh && visit % 6 == 3 && (cleanGuard || visit - lane.LastReseed >= 12))
                    {
                        perturb = true;
                    }
                    if (cleanGuard && (useAnchor || perturb))
                        cleanAnchoredInSession.Add(lane);
                }

                bool isContinuation = !burst && !fresh && !useAnchor && !perturb;
                slots[s] = new PrimeSlotPlan(
                    lane,
                    lane.Current,
                    anchor,
                    lane.BaselineSupport,
                    axis,
                    stepSeed,
                    visit,
                    burst,
                    finishBurst,
                    fresh,
                    nextReseeds,
                    useAnchor,
                    perturb,
                    anchorKnownFeasible && useAnchor && !perturb,
                    cleanGuard,
                    isContinuation,
                    lane.CurrentGeneration);
            }

            lastPlannedPrimeLanes.Clear();
            for (int s = 0; s < count; s++)
                lastPlannedPrimeLanes.Add(slots[s].Lane);

            return new PrimeBatchPlan(rank, seed, trials, startDispatches, simDispatches, slots);
        }

        private static PreparedPrimeBatch BuildPreparedPrimeBatch(PrimeBatchPlan plan)
        {
            var slots = plan.Slots;
            int count = slots.Length, trials = plan.Trials;
            var inputs = new int[count][];
            var preps = new ModePrepared[count];

            void BuildSlot(int s)
            {
                var sl = slots[s];
                int r = sl.Lane.Rank, p = sl.Lane.P;
                int[] x = sl.BaseFactors;
                bool knownFeasible = false;
                if (!sl.Burst)
                {
                    if (sl.FreshReseed)
                    {
                        x = TraceStart(r, p, new Random(sl.StepSeed), sl.NextReseeds % 4 != 0);
                    }
                    else if (sl.UseAnchor)
                    {
                        x = sl.AnchorFactors;
                        knownFeasible = sl.AnchorKnownFeasible;
                    }
                    if (sl.PerturbAnchor)
                    {
                        if (sl.CleanGuard)
                        {
                            // Keep 6 ms PrimeBatchStep staging non-blocking; PostProcessModeSystemTop applies bounded
                            // zero-delta 0/0/0/0-preserving GPU fibre plateau steps directly from CUDA top-k columns.
                            x = sl.AnchorFactors;
                            knownFeasible = true;
                        }
                        else
                        {
                            var rng = new Random(sl.StepSeed);
                            long cycle = sl.Visit / 6;
                            x = sl.AnchorFactors.ToArray();
                            if ((cycle & 1) == 0 && sl.BaselineSupport.Length > 0)
                            {
                                int[] resA = FieldResidual(x, p);
                                var activeInh = sl.BaselineSupport.Where(u => resA[u] != 0).ToArray();
                                if (activeInh.Length > 0)
                                {
                                    int cell = activeInh[rng.Next(activeInh.Length)];
                                    int bLeg = (sl.Axis + 1) % 3, cLeg = (sl.Axis + 2) % 3;
                                    int ib = (cell >> (8 - 4 * bLeg)) & 15, ic = (cell >> (8 - 4 * cLeg)) & 15;
                                    int injectCount = 1 + (int)(cycle / 2 % 2);
                                    for (int q = 0; q < injectCount; q++)
                                    {
                                        int t = rng.Next(r);
                                        int pb = Width * t + 16 * bLeg + ib, pc = Width * t + 16 * cLeg + ic;
                                        if (x[pb] == 0) x[pb] = rng.Next(1, p);
                                        if (x[pc] == 0) x[pc] = rng.Next(1, p);
                                    }
                                }
                            }
                            for (int j = 0; j < 1 + cycle % 3; j++)
                            {
                                int i = rng.Next(x.Length);
                                x[i] = (x[i] + rng.Next(1, p)) % p;
                            }
                            if (!HasProducts(x)) x = sl.AnchorFactors;
                        }
                    }
                }
                inputs[s] = x;
                preps[s] = PrepareModeSystem(x, p, sl.Axis, sl.StepSeed, trials, knownFeasible, sl.CleanGuard, sl.Lane.BasisInv);
            }

            if (count == 1) BuildSlot(0);
            else Parallel.For(0, count, BuildSlot);

            int totalOff = 0, totalTerms = 0;
            for (int s = 0; s < count; s++)
            {
                totalOff += preps[s].Rank + 1;
                totalTerms += preps[s].Terms.Length;
            }
            return new PreparedPrimeBatch(plan, inputs, preps, totalOff, totalTerms);
        }

        internal void StagePrimeBatch(int slot, int rank, int seed, int batchCount = 16, int trials = 2048)
        {
            if ((uint)slot >= 2 || stagedPrime[slot] != null || PrimeLanes.Count == 0) return;
            var plan = PlanPrimeJobsReadOnly(rank, seed, batchCount, trials);
            stagedPrime[slot] = Task.Run(() => BuildPreparedPrimeBatch(plan));
        }

        internal (int[]? Hit, double Ms, double Reward) ConsumeOrRunPrimeBatch(int slot, int rank, int seed,
            int batchCount = 16, int trials = 2048, Action? beforeLaunch = null)
        {
            CollectPrimeWorkers(finish: false);
            if (TakeWorkerProof() is { } workerHit)
                return (workerHit, 0, 0);
            if ((uint)slot < 2 && stagedPrime[slot] is { } task)
            {
                stagedPrime[slot] = null;
                var prepared = task.GetAwaiter().GetResult();
                if (prepared.Plan.Rank == rank && prepared.Plan.Trials == trials)
                {
                    prepared = ValidateOrRefreshPrefetchedContinuations(prepared);
                    return CommitAndExecutePrimeBatch(prepared, beforeLaunch);
                }
            }
            return PrimeBatchStep(rank, seed, batchCount, trials, beforeLaunch);
        }

        private PreparedPrimeBatch ValidateOrRefreshPrefetchedContinuations(PreparedPrimeBatch prepared)
        {
            var slots = prepared.Plan.Slots;
            bool anyStale = false;
            for (int s = 0; s < slots.Length; s++)
            {
                var sl = slots[s];
                if (sl.IsContinuation && sl.Lane.CurrentGeneration != sl.ExpectedGeneration)
                {
                    int[] freshX = sl.Lane.Current;
                    prepared.Inputs[s] = freshX;
                    prepared.Preps[s] = PrepareModeSystem(freshX, sl.Lane.P, sl.Axis, sl.StepSeed,
                        prepared.Plan.Trials, inputKnownFeasible: false, sl.CleanGuard, sl.Lane.BasisInv);
                    PrimeStalePrefetchRebuilt++;
                    anyStale = true;
                }
            }
            if (!anyStale) return prepared;
            int totalOff = 0, totalTerms = 0;
            for (int s = 0; s < slots.Length; s++)
            {
                totalOff += prepared.Preps[s].Rank + 1;
                totalTerms += prepared.Preps[s].Terms.Length;
            }
            return prepared with { TotalOff = totalOff, TotalTerms = totalTerms };
        }

        internal (int[]? Hit, double Ms, double Reward) PrimeStep(int rank, int seed, int trials = 512) =>
            PrimeBatchStep(rank, seed, 1, trials);

        internal (int[]? Hit, double Ms, double Reward) PrimeBatchStep(int rank, int seed, int batchCount = 8, int trials = 512, Action? beforeLaunch = null)
        {
            var plan = PlanPrimeJobsReadOnly(rank, seed, batchCount, trials);
            var prepared = BuildPreparedPrimeBatch(plan);
            return CommitAndExecutePrimeBatch(prepared, beforeLaunch);
        }

        private (int[]? Hit, double Ms, double Reward) CommitAndExecutePrimeBatch(PreparedPrimeBatch batch, Action? beforeLaunch)
        {
            var plan = batch.Plan;
            var slots = plan.Slots;
            var inputs = batch.Inputs;
            var preps = batch.Preps;
            int count = slots.Length, rank = plan.Rank, seed = plan.Seed;
            long dispatchDelta = plan.NextPrimeDispatches - plan.ExpectedPrimeDispatches;
            PrimeDispatches += dispatchDelta;

            for (int s = 0; s < count; s++)
            {
                var sl = slots[s];
                var lane = sl.Lane;
                if (sl.IsContinuation && !ReferenceEquals(inputs[s], lane.Current))
                    PrimeStaleContinuations++;
                lane.Visits++;
                if (sl.Burst)
                {
                    if (lane.PendingBurst > 0) lane.PendingBurst--;
                }
                else
                {
                    if (sl.FreshReseed)
                    {
                        lane.Reseeds++;
                        lane.LastReseed = sl.Visit;
                    }
                    if (sl.PerturbAnchor)
                    {
                        lane.Restarts++;
                    }
                }
            }

            int keep = preps[0].Keep;
            int totalSides = count * 16;
            int topScoresLen = totalSides * keep;
            int topDeltaLen = 0;
            for (int s = 0; s < count; s++) topDeltaLen += 16 * keep * preps[s].Rank;

            var buf = tlsPrimeBuffers ??= new PrimeTopBuffers();
            PrimeTopBuffers.Ensure(ref buf.Primes, count);
            PrimeTopBuffers.Ensure(ref buf.Rows, count);
            PrimeTopBuffers.Ensure(ref buf.Cols, count);
            PrimeTopBuffers.Ensure(ref buf.Sides, count);
            PrimeTopBuffers.Ensure(ref buf.Trials, count);
            PrimeTopBuffers.Ensure(ref buf.Passes, count);
            PrimeTopBuffers.Ensure(ref buf.Keep, count);
            PrimeTopBuffers.Ensure(ref buf.Seeds, count);
            PrimeTopBuffers.Ensure(ref buf.AllOff, batch.TotalOff);
            PrimeTopBuffers.Ensure(ref buf.AllTerms, Math.Max(1, batch.TotalTerms));
            PrimeTopBuffers.Ensure(ref buf.AllRhs, count * 4096);
            PrimeTopBuffers.Ensure(ref buf.TopCounts, totalSides);
            PrimeTopBuffers.Ensure(ref buf.TopScores, topScoresLen);
            PrimeTopBuffers.Ensure(ref buf.TopDelta, topDeltaLen);

            Span<int> deltaStarts = count <= 64 ? stackalloc int[count] : new int[count];
            int offCur = 0, termCur = 0, deltaCur = 0;
            for (int s = 0; s < count; s++)
            {
                var pr = preps[s];
                buf.Primes[s] = pr.P;
                buf.Rows[s] = 256;
                buf.Cols[s] = pr.Rank;
                buf.Sides[s] = 16;
                buf.Trials[s] = pr.Trials;
                buf.Passes[s] = 2;
                buf.Keep[s] = pr.Keep;
                buf.Seeds[s] = pr.Seed;
                pr.Offsets.CopyTo(buf.AllOff, offCur);
                pr.Terms.CopyTo(buf.AllTerms, termCur);
                pr.Rhs.CopyTo(buf.AllRhs, s * 4096);
                deltaStarts[s] = deltaCur;
                offCur += pr.Rank + 1;
                termCur += pr.Terms.Length;
                deltaCur += 16 * pr.Keep * pr.Rank;
            }

            // Cue background preparation of the next field batch while CUDA executes this one.
            beforeLaunch?.Invoke();

            float batchMs;
            fixed (int* pPrimes = buf.Primes, pRows = buf.Rows, pCols = buf.Cols, pSides = buf.Sides,
                   pTrials = buf.Trials, pPasses = buf.Passes, pKeep = buf.Keep)
            fixed (uint* pSeeds = buf.Seeds)
            fixed (int* pOff = buf.AllOff, pTerms = buf.AllTerms, pScores = buf.TopScores, pCounts = buf.TopCounts)
            fixed (byte* pRhs = buf.AllRhs, pDelta = buf.TopDelta)
            {
                int rc = MatrixMath.FieldKernels.FieldModesTop(count, pPrimes, pRows, pCols, pSides, pTrials, pPasses,
                    pKeep, pSeeds, pOff, pTerms, pRhs, pDelta, pScores, pCounts, out batchMs);
                if (rc != 0) throw new InvalidOperationException($"CUDA prime batch mode failed ({rc})");
            }

            int[] deltaStartsArr = deltaStarts.ToArray();
            byte[] topDelta = buf.TopDelta;
            int[] topScores = buf.TopScores;
            int[] topCounts = buf.TopCounts;
            var outputs = new (int[] Y, int[]? Res, int Errors, int Absorbed, bool Feas, int[]? CfRanks, int? RepBound, SubproblemSummary? Sub216)[count];
            void ProcessSlot(int s)
            {
                var sl = slots[s];
                var lane = sl.Lane;
                int p = lane.P, kp = preps[s].Keep, r = preps[s].Rank;
                var (y, err, abs, preFeas) = PostProcessModeSystemTop(
                    preps[s],
                    topDelta.AsSpan(deltaStartsArr[s], 16 * kp * r),
                    topScores.AsSpan(s * 16 * kp, 16 * kp),
                    topCounts.AsSpan(s * 16, 16),
                    absorb: true);
                if (err > 0 && sl.FinishBurst && err <= 192)
                {
                    (y, err) = SparseOrbit(y, p, err, maxSteps: 16);
                    preFeas = false;
                }
                if (err == 0)
                {
                    outputs[s] = (y, null, 0, abs, false, null, 0, null);
                    return;
                }
                bool changedCleanAnchor = sl.PerturbAnchor && sl.CleanGuard && !y.AsSpan().SequenceEqual(sl.AnchorFactors);
                if (abs == 0 && !changedCleanAnchor && (ReferenceEquals(y, inputs[s]) || y.AsSpan().SequenceEqual(inputs[s])))
                {
                    outputs[s] = (y, null, err, abs, false, null, null, null);
                    return;
                }
                int maxCeil = Math.Max(BlockErrorCeiling(r), Math.Max(CrossErrorCeiling(r), Math.Max(RepairErrorCeiling(r), 48)));
                int cleanCeil = CleanErrorCeiling(r);
                bool mayUpdateFeas = lane.FeasibleBest.Length != r * Width || err <= lane.FeasibleErrors || err <= maxCeil;
                if (!mayUpdateFeas)
                {
                    if (err <= cleanCeil)
                    {
                        Evaluate216FastGate(y, p, lane.BasisInv, out int dFast, out int sFast);
                        if (dFast == 0 && sFast == 0 && (preFeas || FullFeasible(y, p)))
                        {
                            int[] cRes = FieldResidual(y, p);
                            var cSub = Evaluate216(y, p, lane.BasisInv, cRes);
                            if (cSub.PairedDeficientBlocks == 0 && cSub.LocalRankSumDeficientBlocks == 0)
                            {
                                outputs[s] = (y, cRes, err, abs, true, null, null, cSub);
                                return;
                            }
                        }
                    }
                    outputs[s] = (y, null, err, abs, false, null, null, null);
                    return;
                }
                if (!preFeas && !FullFeasible(y, p))
                {
                    outputs[s] = (y, null, err, abs, false, null, null, null);
                    return;
                }
                int[] res = FieldResidual(y, p);
                var sub216 = Evaluate216(y, p, lane.BasisInv, res);
                bool isFourLawClean = sub216.DeficientBlocks == 0 && sub216.SpanDeficientBlocks == 0 &&
                    sub216.PairedDeficientBlocks == 0 && sub216.LocalRankSumDeficientBlocks == 0;
                if (!isFourLawClean && !MayImproveAnyChampionOrPareto(lane, in sub216, err))
                {
                    outputs[s] = (y, null, err, abs, false, null, null, null);
                    return;
                }
                int[] cfRanks = CrossFlatteningRanks(y, p, res);
                int cfMin = cfRanks.Min();
                int targetHoles = CountTargetHoles(res);
                int maxUseful = lane.ComputeMaxUsefulRepairBound(err, cfMin, in sub216, targetHoles);
                int? rep = maxUseful > 0 ? MinReplacementBoundBounded(y, p, res, cfMin, maxUseful, lane.BasisInv, sub216) : null;
                outputs[s] = (y, res, err, abs, true, cfRanks, rep, sub216);
            }
            if (count == 1) ProcessSlot(0);
            else Parallel.For(0, count, ProcessSlot);

            double perMs = batchMs / count, totalReward = 0;
            int[]? hit = null;
            for (int s = 0; s < count; s++)
            {
                var lane = slots[s].Lane;
                int p = lane.P, r = lane.Rank;
                var (y, res, errors, absorbed, feas, cfRanks, repBound, sub216) = outputs[s];
                lane.Absorptions += absorbed;
                lane.Current = y;
                lane.KernelMs += perMs;
                if (Skip47)
                {
                    LowerGpu.PrimeMs[r - 40] += perMs;
                    LowerGpu.PrimeSlots++;
                }
                if (errors == 0)
                {
                    lane.Current = lane.Best;
                    hit ??= Lift(CompactHit(y), p, 48);
                    totalReward += 4;
                    continue;
                }

                bool feasRecord = false;
                double stepReward = feas
                    ? UpdateFeasibleChampions(lane, y, errors, out feasRecord, res, true, cfRanks, repBound, sub216)
                    : 0;
                if (feasRecord && p == 7 && r >= 46 && errors <= 64)
                {
                    Defect.Protect(lane.Origin, y, errors);
                    Defect.Seed(y, p);
                }

                bool healCollapsed = lane.Best.Length > 0 && !FullStructure(lane.Best, p);
                if (healCollapsed || errors < lane.Errors)
                {
                    if (!healCollapsed && errors < lane.Errors)
                        stepReward = Math.Max(stepReward, Math.Log((lane.Errors + 1.0) / (errors + 1)));
                    lane.Best = y;
                    lane.Errors = errors;
                    EnsureBaselineSupport(lane);
                    lane.Gains++;
                    lane.LastGain = lane.Visits;
                    if (p == 7 && r >= 46 && errors <= 64)
                    {
                        Defect.Protect(lane.Origin, y, errors);
                        Defect.Seed(y, p);
                    }
                }
                totalReward += stepReward;
            }

            // Periodically sweep unsymmetrized 64x64 direct-sum BA = I_64 affine kernels
            // on tight-leg (sum rk = 64) CrossBest / FeasibleBest candidates off the GPU dispatch thread.
            CollectTightLoopStep(finish: false);
            hit ??= TakeWorkerProof();
            if (hit == null && count >= 16 && (PrimeDispatches & 127) < 16 && tightLoopWork == null)
            {
                var tightLane = PrimeLanes
                    .Where(l => l.Rank <= rank && (Skip47 || (rank - l.Rank) % 2 == 0) && l.P is 7 or 11 &&
                        (l.CrossBest.Length == l.Rank * Width || l.FeasibleBest.Length == l.Rank * Width))
                    .OrderByDescending(l => l.CrossBestMinRank)
                    .ThenBy(l => l.CrossBestErrors)
                    .FirstOrDefault(l =>
                    {
                        int[] cand = l.CrossBest.Length == l.Rank * Width ? l.CrossBest : l.FeasibleBest;
                        return AxisMatrixRankSum(cand, 0, l.P) == 64 ||
                            AxisMatrixRankSum(cand, 1, l.P) == 64 ||
                            AxisMatrixRankSum(cand, 2, l.P) == 64;
                    });
                if (tightLane != null)
                {
                    int[] tightSrc = tightLane.CrossBest.Length == tightLane.Rank * Width ? tightLane.CrossBest : tightLane.FeasibleBest;
                    int tightSeed = unchecked(seed ^ 0x27d4eb2f);
                    if (directory.Length > 0)
                    {
                        int[] srcSnap = tightSrc.ToArray();
                        int[] basisSnap = tightLane.BasisInv.ToArray();
                        int tightP = tightLane.P;
                        tightLoopWork = Task.Run(() =>
                        {
                            var (ly, le, li) = AsymmetricDirectSumLoopStep(srcSnap, tightP, basisSnap, tightSeed);
                            return (tightLane, ly, le, li);
                        });
                    }
                    else
                    {
                        var (loopY, loopErr, loopImp) = AsymmetricDirectSumLoopStep(
                            tightSrc, tightLane.P, tightLane.BasisInv, tightSeed);
                        if (loopImp)
                        {
                            if (loopErr == 0) hit ??= Lift(CompactHit(loopY), tightLane.P, 48);
                            else AcceptJointFeasible(tightLane, loopY, loopErr, out _, precheckedFeasible: true);
                        }
                    }
                }
            }
            return (hit, batchMs, totalReward);
        }
    }
}
