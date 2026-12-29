using System.Diagnostics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_discovery", EntryPoint = "polish_matched")]
    internal static unsafe partial int PolishMatched(double* data, double* stats, int rank, int count, int steps,
        int history, out float ms, double fraction);

    [LibraryImport("matrix_discovery", EntryPoint = "polish_constrained")]
    internal static unsafe partial int PolishConstrained(double* data, double* stats, int rank, int count, int steps,
        int history, out float ms, double* limits);

    internal static readonly string[] OrbitLayouts = ["SkewS3","Split","Cycle","Skew","SplitS3",
        "C5","C15","D5","A4","S4","Q8","D4","Z2^3"];

    internal static string OrbitLabel(long visit, int rank)
    {
        int group = (int)(visit % OrbitLayouts.Length);
        string suffix = visit / OrbitLayouts.Length % 2 == 0 ? "" : "Alt";
        return $"{OrbitLayouts[group]}{suffix}-{rank}";
    }

    internal sealed partial class LiveState
    {
        private static readonly string[] Engines = ["walk", "defect", "polish", "orbit", "als", "complex", "scaled", "prime", "signed"];
        public LiveScaled Scaled { get; set; } = new();
        // Keep a second donor at each cap outside the known Lab trace
        // profile. This is a scheduling heuristic, never a rejection test.
        public Candidate?[] Alternate { get; set; } = new Candidate?[Caps.Length];
        public bool ClusterBaseline { get; set; }
        public bool PencilBaseline { get; set; }
        public bool CoupledBaseline { get; set; }
        public long LabRecords { get; set; }
        public long AlternateRecords { get; set; }
        public LiveAllocation Allocation { get; set; } = new();
        internal bool Skip47 => Allocation.Skip47;
        internal static readonly int[] Caps = [.. NormLimits, 4096];
        public int? ScheduleRound { get; set; }
        public double[] Device { get; set; } = new double[18];
        public double[] Wall { get; set; } = new double[9];
        public long[] Batches { get; set; } = new long[18];
        public long[] Repairs { get; set => field = UpgradeRepairs(value); } = new long[4];
        public int[] RepairBest { get; set => field = value.Length == 3 ? [.. value, 4097] : value; } = [4097, 4097, 4097, 4097];
        public long RepairRequests { get; set; }
        public long Mod4Obstructed { get; set; }
        public int[] LaneAges { get; set; } = new int[10];
        public long[] Restarts { get; set; } = new long[2];
        public long[] ComplexGauges { get; set; } = new long[2];
        public long NormRejects { get; set; }
        public long[] ModularVisits { get; set; } = new long[2];
        public LiveModularOrbit Modular { get; set; } = new();
        public Candidate?[] Leaders { get; set; } = new Candidate?[2 * Caps.Length];
        public Candidate[][] Recent { get; set; } = [[], []];
        public long[] BoundedWins { get; set; } = new long[2];

        private double Spent(int i) => Device[2 * i] + Device[2 * i + 1];
        private object ScheduleSummary() => new
        {
            ScheduleRound,
            Skip47,
            LabRecords,
            AlternateRecords,
            lowerGpu = Skip47 ? LowerGpu.Summary() : null,
            Defect.JointMultiFullTested,
            Defect.JointMultiFullQuiet,
            Defect.JointMultiNewSpill,
            Defect.JointMultiRatioMismatch,
            Defect.JointMultiAdaptiveTried,
            Defect.JointMultiAdaptiveKept,
            Sat46,
            SatLower,
            SatRoutes,
            LoopSatAttempts,
            ExtraRequests,
            PartialRequests,
            PrimeDispatches,
            SignedDispatches,
            CleanCpuPolishQueued,
            CleanCpuPolishRuns,
            CleanCpuPolishGains,
            PrimeStalePrefetchRebuilt,
            PrimeStaleContinuations,
            partialTargets = Defect.Targets.Select(t => new { t.Id, t.P, t.Visits, t.Solves, t.Leader.Errors }),
            Defect.JointTried,
            Defect.Joint47,
            Defect.JointPrimeSelected,
            Defect.JointPoolSelected,
            Defect.JointEscapes,
            Defect.JointScreened,
            Defect.JointExactWindows,
            Defect.JointExactViable,
            Defect.JointExactFirstPassViable,
            Defect.JointExactRawFirstPassViable,
            Defect.JointExactSeededFirstPassViable,
            Defect.JointExactDispatchedFirstPassViable,
            Defect.JointExactRotatedPassViable,
            Defect.JointExactLuTried,
            Defect.JointExactLuConsistent,
            Defect.JointExactLuClosures,
            Defect.JointExactLuDrops,
            Defect.JointExactExchanged,
            Defect.JointExactFallback,
            Defect.JointOnePassBlocked,
            Defect.JointWitnessEscapes,
            Defect.JointMultiNonlinearTried,
            Defect.JointMultiNonlinearApplied,
            Defect.JointMultiNonlinearStrictCovered,
            Defect.JointMultiNonlinearPartialExploratory,
            Defect.JointMultiNonlinearStillObstructed,
            Defect.JointMultiActualInvisibleCovered,
            Defect.JointMultiExactInvisibleCleared,
            Defect.JointMultiHomogeneousQuiet,
            Defect.JointMultiWitnessesBeforeHelper,
            Defect.JointMultiWitnessesCleared,
            Defect.JointMultiWitnessesAfterGpu,
            Defect.JointMultiPostGpuObstructionTested,
            Defect.JointMultiPostGpuUnobstructed,
            Defect.JointAboveCeilingBeforeCuda,
            Defect.JointAboveCeilingAfterCuda,
            Defect.JointReturnedBelowCeiling,
            Defect.JointPrepRecoveries,
            Defect.JointParentErrorDrops,
            Defect.JointRetainedArchiveGains,
            Defect.RankJointJobs,
            Defect.RankJointParentDrops,
            Defect.RankJointRetainedGains,
            Defect.JointExploratoryWindows,
            Defect.JointBlockRecruitTried,
            Defect.JointBlockRecruitAccepted,
            Defect.JointBlockRecruitGains,
            Defect.JointBlockRecruitPassGains,
            Defect.JointBlockRecruitErrorGains,
            Defect.JointBlockRecruitParentErrorDrops,
            Defect.JointMultiBlockRecruitTried,
            Defect.JointMultiBlockRecruitGains,
            Defect.JointMultiBlockConfirmedGains,
            Defect.JointMultiBlockPairedClearedGains,
            Defect.JointAll216ClearedGains,
            Defect.JointSolves,
            Defect.JointGains,
            Defect.JointStructGains,
            Defect.JointMs,
            TiedVisits,
            tied = TiedLanes.Select(l => new { l.P, l.Rank, l.Origin, l.Errors, l.Visits, l.Gains, l.Reseeds, l.KernelMs }),
            LoopVisits,
            LoopBatches,
            LoopBusy,
            loops = Loops.Select(l => new
            {
                l.P,
                l.Rank,
                l.Name,
                l.Sectors,
                l.BestSectors,
                l.TensorBestSectors,
                l.FeasibleTensorBestSectors,
                l.Errors,
                l.TensorErrors,
                l.MinTensor,
                spanMinTensor = l.SpanMinTensor > 4096 ? (int?)null : l.SpanMinTensor,
                feasibleMinTensor = l.FeasibleMinTensor > 4096 ? (int?)null : l.FeasibleMinTensor,
                l.TensorBestLoop,
                l.Visits,
                l.Gains,
                l.LoopSatGains,
                l.TensorSatGains,
                l.Restarts,
                l.Revisits,
                l.Escapes,
                l.Warm,
                cpuWallMs = l.Ms
            }),
            signedLanes = SignedLanes.Select(l => new
            {
                l.P,
                l.Rank,
                l.Origin,
                l.Visits,
                l.Gains,
                l.FeasibleGains,
                l.Reseeds,
                l.Errors,
                feasibleErrors = l.FeasibleErrors > 4096 ? (int?)null : l.FeasibleErrors,
                l.KernelMs
            }),
            primeLanes = PrimeLanes.Select(l => new
            {
                l.P,
                l.Rank,
                l.Origin,
                priorityFrontier = l.IsPriorityFrontier,
                l.Visits,
                l.SatRequests,
                l.JointVisits,
                l.RecentJointVisits,
                l.RecentJointGains,
                l.StagnantJointStreak,
                l.RecruitParentCursor,
                l.Gains,
                l.FeasibleGains,
                l.CrossRankGains,
                l.TargetRecoveryGains,
                l.BlockGains,
                l.ExactBlockGains,
                l.CleanGains,
                l.CleanExploreBudget,
                l.CleanAboveCeilingOffers,
                l.CleanBelowCeilingReturns,
                l.BlockRecruitVisits,
                l.BlockRecruitGains,
                l.MultiBlockRecruitVisits,
                l.MultiBlockRecruitGains,
                l.Restarts,
                l.Reseeds,
                l.OrbitErrors,
                l.BasisErrors,
                l.Errors,
                baselineErrors = l.BaselineErrors > 0 ? (int?)l.BaselineErrors : null,
                baselineMinCrossRank = l.BaselineMinCrossRank > 0 ? (int?)l.BaselineMinCrossRank : null,
                baselineTargetHoles = l.BaselineTargetHoles >= 64 ? (int?)null : l.BaselineTargetHoles,
                feasibleErrors = l.FeasibleErrors > 4096 ? (int?)null : l.FeasibleErrors,
                feasibleCrossFloor = l.FeasibleBest.Length > 0 ? (int?)l.FeasibleCrossFloor : null,
                feasibleInherited = l.FeasibleInherited > 4096 ? (int?)null : l.FeasibleInherited,
                feasibleTargetHoles = l.FeasibleTargetHoles >= 64 ? (int?)null : l.BaselineTargetHoles < 0 ? null : l.FeasibleTargetHoles,
                feasibleInvisibleErrors = l.FeasibleInvisibleErrors > 4096 ? (int?)null : l.FeasibleInvisibleErrors,
                feasibleNonlinearCover = l.FeasibleNonlinearCover >= 99 ? (int?)null : l.FeasibleNonlinearCover,
                feasibleDeficientBlocks = l.FeasibleDeficientBlocks > 216 ? (int?)null : l.FeasibleDeficientBlocks,
                feasibleBlockDeficit = l.FeasibleBlockDeficit > 1500 ? (int?)null : l.FeasibleBlockDeficit,
                feasibleMinBlockActive = l.FeasibleBest.Length > 0 ? (int?)l.FeasibleMinBlockActive : null,
                feasibleSpanDeficient = l.FeasibleSpanDeficient > 216 ? (int?)null : l.FeasibleSpanDeficient,
                feasiblePairedDeficient = l.FeasiblePairedDeficient > 216 ? (int?)null : l.FeasiblePairedDeficient,
                feasibleLocalRankSumDeficient = l.FeasibleLocalRankSumDeficient > 216 ? (int?)null : l.FeasibleLocalRankSumDeficient,
                feasibleExactBlocks = l.FeasibleBest.Length > 0 ? (int?)l.FeasibleExactBlocks : null,
                minRepairBound = l.MinRepairBound >= 48 ? (int?)null : l.MinRepairBound,
                repairErrors = l.RepairErrors > 4096 ? (int?)null : l.RepairErrors,
                crossBestMinRank = l.CrossBest.Length > 0 ? (int?)l.CrossBestMinRank : null,
                crossBestInherited = l.CrossBestInherited > 4096 ? (int?)null : l.CrossBestInherited,
                crossBestTargetHoles = l.CrossBestTargetHoles >= 64 ? (int?)null : l.CrossBestTargetHoles,
                crossBestErrors = l.CrossBestErrors > 4096 ? (int?)null : l.CrossBestErrors,
                blockBestDeficient = l.BlockBest.Length > 0 ? (int?)l.BlockBestDeficient : null,
                blockBestDeficit = l.BlockBest.Length > 0 ? (int?)l.BlockBestDeficit : null,
                blockBestMinActive = l.BlockBest.Length > 0 ? (int?)l.BlockBestMinActive : null,
                blockBestSpanDeficient = l.BlockBest.Length > 0 ? (int?)l.BlockBestSpanDeficient : null,
                blockBestPairedDeficient = l.BlockBest.Length > 0 ? (int?)l.BlockBestPairedDeficient : null,
                blockBestLocalRankSumDeficient = l.BlockBest.Length > 0 ? (int?)l.BlockBestLocalRankSumDeficient : null,
                blockBestExactBlocks = l.BlockBest.Length > 0 ? (int?)l.BlockBestExactBlocks : null,
                blockBestErrors = l.BlockBestErrors > 4096 ? (int?)null : l.BlockBestErrors,
                exactBlockBestCount = l.ExactBlockBest.Length > 0 ? (int?)l.ExactBlockBestCount : null,
                exactBlockBestDeficient = l.ExactBlockBest.Length > 0 ? (int?)l.ExactBlockBestDeficient : null,
                exactBlockBestSpanDeficient = l.ExactBlockBest.Length > 0 ? (int?)l.ExactBlockBestSpanDeficient : null,
                exactBlockBestPairedDeficient = l.ExactBlockBest.Length > 0 ? (int?)l.ExactBlockBestPairedDeficient : null,
                exactBlockBestLocalRankSumDeficient = l.ExactBlockBest.Length > 0 ? (int?)l.ExactBlockBestLocalRankSumDeficient : null,
                exactBlockBestErrors = l.ExactBlockBestErrors > 4096 ? (int?)null : l.ExactBlockBestErrors,
                cleanBestErrors = l.CleanBest.Length > 0 ? (int?)l.CleanBestErrors : null,
                cleanBestExactBlocks = l.CleanBest.Length > 0 ? (int?)l.CleanBestExactBlocks : null,
                cleanBestNonlinearCover = l.CleanBest.Length > 0 ? (int?)l.CleanBestNonlinearCover : null,
                cleanBestInvisibleErrors = l.CleanBest.Length > 0 ? (int?)l.CleanBestInvisibleErrors : null,
                cleanBestNormalWeight = l.CleanBest.Length > 0 && l.CleanBestNormalWeight < 4097 ? (int?)l.CleanBestNormalWeight : null,
                cleanAltErrors = l.CleanAlt.Length > 0 ? (int?)l.CleanAltErrors : null,
                paretoCount = l.ParetoFrontier.Count,
                pareto = l.ParetoFrontier.Select(pt => new
                {
                    pt.Errors,
                    pt.MinCrossRank,
                    pt.RepairBound,
                    pt.DeficientBlocks,
                    pt.BlockDeficit,
                    pt.SpanDeficientBlocks,
                    pt.PairedDeficientBlocks,
                    pt.LocalRankSumDeficientBlocks,
                    pt.ExactBlocks,
                    pt.TargetHoles
                }),
                widthTested = l.WidthTested,
                widthExcluded = l.WidthExcluded,
                l.Absorptions,
                l.PendingBurst,
                spans = l.Best.Length > 0 ? LegSpans(l.Best, l.P) : [],
                paired = l.Best.Length > 0 ? PairedRanks(l.Best, l.P) : [],
                rankSums = l.Best.Length > 0 ? MatrixRankSums(l.Best, l.P) : [],
                feasibleRankSums = l.FeasibleBest.Length > 0 ? MatrixRankSums(l.FeasibleBest, l.P) : [],
                feasibleCrossRanks = l.FeasibleBest.Length > 0 ? (l.FeasibleCrossRanks.Length == 3 ? l.FeasibleCrossRanks : CrossFlatteningRanks(l.FeasibleBest, l.P)) : [],
                l.KernelMs
            }),
            alternateErrors = Alternate.Select(c => c == null ? (double?)null : Math.Sqrt(c.Loss) / 8),
            scaled = Scaled.Summary(),
            release = ReleaseSummary(),
            adaptive = Allocation.Summary(Engines),
            pipeline = Defect.PipelineSummary(),
            Restarts,
            ComplexGauges,
            NormRejects,
            BoundedWins,
            Mod4Obstructed,
            engines = Engines.Select((name, i) => new
            {
                name,
                targetPercent = Allocation.Targets[i],
                kernelMs = Spent(i),
                wallMs = Wall[i],
                actualPercent = 100 * Spent(i) / Math.Max(1e-9, Device.Sum()),
                batches = new[] { Batches[i * 2], Batches[i * 2 + 1] }
            }),
            sat = Primes.Select((p, i) => new
            {
                p,
                completed = Repairs[i],
                trapRequests = TrapRepairs[i],
                ties = RepairTies[i],
                bestErrors = RepairBest[i] > 4096 ? (int?)null : RepairBest[i]
            }),
            leaders = Leaders.Select((c, i) => new
            {
                rank = 47 - i / Caps.Length,
                cap = Caps[i % Caps.Length],
                relative = c == null ? (double?)null : Math.Sqrt(c.Loss) / 8,
                norm = c == null ? (double?)null : NormRatio(c.Factors)
            })
        };

        internal void UpgradeScheduler()
        {
            int n = Wall.Length;
            if (n is < 5 or > 9 || Device.Length != 2 * n || Batches.Length != 2 * n || Allocation.Targets.Length != (n >= 7 ? 9 : n))
                throw new InvalidDataException("Inconsistent live allocation dimensions");
            if (n < 9)
            {
                Device = [.. Device, .. new double[18 - 2 * n]];
                Batches = [.. Batches, .. new long[18 - 2 * n]];
                Wall = [.. Wall, .. new double[9 - n]];
                if (n < 7)
                {
                    bool skip = Skip47;
                    Allocation = new();
                    if (skip)
                        Allocation.Exclude47();
                }
            }
            Defect.LowerRankRotation = Skip47;
            Defect.LowerGpu = Skip47 ? LowerGpu : null;
            InitializePrimes();
            InitializeLoops();
            if (Skip47)
                return;
            Defect.ImportPartial();
            for (int i = 0; i < Alternate.Length; i++)
                if (Alternate[i] is { } c && LabProfile(c, NormRatio(c.Factors)))
                    Alternate[i] = null;
        }

        private void InitializeSchedule(Candidate[][] population, int round)
        {
            if (Border.Length == 2 && BorderTrials.Length == 2)
            {
                Border = [.. Border, null, null, null, null];
                BorderTrials = [.. BorderTrials, 0, 0, 0, 0];
            }
            if (!Skip47)
            {
                Walk.InitializeGraph();
                Walk.Graph.Open(directory);
                Walk.Graph.Import(directory);
            }
            UpgradeScheduler();
            if (!CoupledBaseline || !ClusterBaseline || !PencilBaseline)
            {
                PencilBaseline = true;
                Allocation.FieldNeighborhoods.Clear();
                ClusterBaseline = true;
                // Older minima could include reversible one-product edits.
                Array.Fill(Allocation.Nontrivial, 4097);
                foreach (var pool in Defect.Pools)
                    Allocation.Measure(pool);
                CoupledBaseline = true;
            }
            if (Allocation.FirstRound == null)
            {
                Allocation.FirstRound = round;
                if (RepairBest[2] != 0)
                    RepairBest[2] = 4097;
            }
            if (ScheduleRound == null)
            {
                ScheduleRound = round;
                Streams.Clear();
                RankBest = [double.MaxValue, double.MaxValue];
                Records = [0, 0];
            }
            if (Leaders.Length != Caps.Length * 2)
            {
                var saved = Leaders.OfType<Candidate>().ToArray();
                Leaders = new Candidate?[2 * Caps.Length];
                for (int i = Skip47 ? 1 : 0; i < 2; i++)
                    Remember(i, saved.Where(c => c.Rank == 47 - i));
            }
            for (int slot = Skip47 ? 1 : 0; slot < 2; slot++)
                Remember(slot, population[slot]);
        }

        // Each tr(A B C) is unchanged by the three linked changes of
        // matrix bases and factor rescalings. Sort away product order.
        internal static double[] TraceProfile(double[] f)
        {
            var traces = new double[f.Length / Width];
            for (int t = 0; t < f.Length; t += Width)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 4; k++)
                            traces[t / Width] += f[t + 4 * i + j] * f[t + 16 + 4 * j + k] * f[t + 32 + 4 * k + i];
            Array.Sort(traces);
            return traces;
        }

        private static readonly Lazy<double[]> LabTraces = new(() =>
        {
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes("tools/Rank47/Lab/curve/trial-4096.json"));
            return TraceProfile(doc.RootElement.GetProperty("corrected").EnumerateArray().Select(v => v.GetDouble()).ToArray());
        });

        internal static bool LabProfile(Candidate c, double norm)
        {
            // Allow finite-norm improvements below the observed curve.
            // Norm times error alone would also demote unrelated families.
            if (c.Rank != 47 || norm < 50 || norm * Math.Sqrt(c.Loss) / 8 < 3)
                return false;
            var reference = LabTraces.Value;
            var profile = TraceProfile(c.Factors);
            double distance = 0;
            for (int i = 0; i < 47; i++)
                distance += Math.Pow(profile[i] - reference[i], 2);
            return distance <= 47 * .11 * .11;
        }

        internal double Remember(int slot, IEnumerable<Candidate> fresh, int engine = -1)
        {
            double improvement = 0;
            Candidate? winner = null;
            foreach (var c in fresh)
            {
                double ratio = NormRatio(c.Factors);
                if (!double.IsFinite(c.Loss) || !(ratio <= 4096))
                    continue;
                Portfolios[slot].RememberPoint(c);
                bool lab = slot == 0 && LabProfile(c, ratio);
                for (int i = 0; i < Caps.Length; i++)
                {
                    int k = Caps.Length * slot + i;
                    if (slot == 0 && !lab && ratio <= Caps[i] && c.Loss < (Alternate[i]?.Loss ?? double.MaxValue))
                    {
                        Alternate[i] = c;
                        AlternateRecords++;
                    }
                    if (ratio <= Caps[i] && c.Loss < (Leaders[k]?.Loss ?? double.MaxValue))
                    {
                        if (Leaders[k] is { } old && old.Loss > 0)
                        {
                            double gain = 1 - c.Loss / old.Loss;
                            if (engine >= 0 && gain >= 1e-6)
                                Allocation.TierRecords[engine]++;
                            if (lab)
                            {
                                LabRecords++;
                                gain *= .1;
                            }
                            if (gain > improvement)
                            {
                                improvement = gain;
                                winner = c;
                            }
                        }
                        Leaders[k] = c;
                        BoundedWins[slot]++;
                    }
                }
                if (c.Loss < RankBest[slot])
                {
                    RankBest[slot] = c.Loss;
                    Records[slot]++;
                }
            }
            if (winner != null)
                Allocation.Attribute(winner, engine, improvement);
            return improvement;
        }

        private int Engine(int? solved) => Allocation.Next(solved == 47);

        private long primeStageSeq;
        private long signedStageSeq;

        private static int Prime(long step) => (step % 5) switch { 0 => 3, 1 => 5, 3 => 101, _ => 7 };
        private static int ProposalSeed(int campaignSeed, int slot, long projection) =>
            unchecked(campaignSeed + slot * 1000000007 + (int)projection * 1640531527) & int.MaxValue;
        private static int JointBatchSeed(int campaignSeed, int slot, long batchCount) =>
            unchecked(campaignSeed + slot * 1000000007 + (int)(batchCount >> 3) * 1640531527 + 0x3c6ef372) & int.MaxValue;
        private int NextPrimeStageSeed(int campaignSeed, int slot) =>
            unchecked(campaignSeed + slot * 1000000007 + (int)(primeStageSeq++) * 1640531527 + 0x27d4eb2f) & int.MaxValue;
        private int NextSignedStageSeed(int campaignSeed) =>
            unchecked(campaignSeed + (int)(signedStageSeq++) * 1640531527 + 0x517cc1b7) & int.MaxValue;

        private void PrefetchFieldEngines(int campaignSeed, int? verified)
        {
            for (int s = Skip47 || verified == 47 ? 1 : 0; s < 2; s++)
                if (stagedPrime[s] == null)
                    StagePrimeBatch(s, 47 - s, NextPrimeStageSeed(campaignSeed, s), 16, 2048);
            if (stagedSigned == null)
                StageSignedBatch(NextSignedStageSeed(campaignSeed), 6, 4096, 4096);
        }

        private void PrefetchDefect(int campaignSeed, int? verified)
        {
            for (int offset = 0; offset < 2; offset++)
                for (int i = Skip47 || verified == 47 ? 1 : 0; i < 2; i++)
                {
                    long next = Projections[i] + offset;
                    Defect.StageBatch(2 * i + (int)(next & 1), Prime(next), 47 - i, ProposalSeed(campaignSeed, i, next), 8192);
                }
            for (int s = Skip47 || verified == 47 ? 1 : 0; s < 2; s++)
            {
                long b = Batches[2 + s];
                if ((b & 7) is 0 or >= 2)
                {
                    long target = (b & 7) == 0 ? b : ((b >> 3) + 1) << 3;
                    Defect.StageJointBatch(s, 47 - s, JointBatchSeed(campaignSeed, s, target), 6, 4096, PrimeLanes);
                }
            }
            PrefetchFieldEngines(campaignSeed, verified);
        }

        public int NextSlot(int? solved)
        {
            if (Skip47 || solved == 47)
                return 1;
            int i = 2 * Engine(solved);
            return Device[i] * 2 <= Device[i + 1] * 3 ? 0 : 1;
        }

        internal Candidate[] Parents(int slot, Candidate[] population) =>
            (slot == 0 ? Alternate.OfType<Candidate>() : Enumerable.Empty<Candidate>())
                .Concat(Leaders.Skip(slot * Caps.Length).Take(Caps.Length).OfType<Candidate>())
                .Concat(Portfolios[slot].Champions.OfType<Candidate>()).Concat(Recent[slot]).Concat(new[] { ExploreParents[slot], Released[slot] }.OfType<Candidate>())
                .Concat(population.Where(c => NormRatio(c.Factors) <= 4096).Take(4))
                .DistinctBy(c => Fingerprint(c.Factors)).ToArray();

        public (int[]? Proof, double DeviceMs) Round(int slot, int round, Options settings, Progress h,
            Candidate[] population, List<Candidate> fresh, int? verified)
        {
            if (Skip47 && slot != 1)
                throw new InvalidOperationException("Rank 47 is disabled");
            int rank = 47 - slot;
            int seed = unchecked(settings.Seed + round * 1640531527) & int.MaxValue;
            int engine = Engine(verified);
            // No proposal counter advances on a deferral. Bill the actual
            // engine once and keep the population slot chosen by NextSlot.
            if (engine == 1)
            {
                PrefetchDefect(settings.Seed, verified);
                if (Batches[2 + slot] % 8 == 0)
                {
                    if (Defect.JointPreparing(slot))
                        engine = Allocation.ReadyAlternative();
                }
                else
                {
                    long nextStep = Projections[slot];
                    int nextPrime = Prime(nextStep);
                    if (Defect.Preparing(nextPrime, rank, 8192, 2 * slot + (int)(nextStep & 1), ProposalSeed(settings.Seed, slot, nextStep)))
                        engine = Allocation.ReadyAlternative();
                }
            }
            int index = 2 * engine + slot;
            Visits[slot]++;
            double circuitMs = 0;
            if (!Skip47 && verified == null && (engine == 0 || (round & 63) == 0))
            {
                var wide = Walk.Graph.WideTick(round, false, Walk.Pending);
                var beam = Walk.Graph.BeamTick(round, false, Walk.Pending);
                wide.Wall += beam.Wall;
                wide.Reward += beam.Reward;
                if (wide.Wall > 0 || wide.Ms > 0)
                {
                    circuitMs = wide.Ms;
                    Device[0] += wide.Ms;
                    Wall[0] += wide.Wall;
                    WalkMs += wide.Wall;
                    Allocation.ChargeGraph(wide.Ms, wide.Wall, wide.Reward);
                }
                long bridges = Walk.Graph.Connections;
                Walk.Graph.Survey(round, false, Walk.Pending);
                if (Walk.Graph.Connections > bridges)
                {
                    Allocation.Signal[0] += 1;
                    Allocation.LifetimeReward[0] += 1;
                }
            }
            var hit = Collect(slot, round, fresh, false);
            if (hit != null)
                return (hit, circuitMs);
            // Credit only results produced by this engine. Concurrent QR, gauge
            // and schedule completions use the same leaders but a separate ledger.
            double previousBest = RankBest[slot];
            Remember(slot, fresh);
            int first = fresh.Count;
            double reward = 0;
            long lifts = Lifts;
            Candidate[] parents = engine is 2 or 4 or 5 || refine[slot] == null || recovery[slot] == null || explore[slot] == null ?
                Parents(slot, population) : [];
            Launch(slot, seed, parents, Skip47 || verified == 47 || slot == 0, Skip47 || verified == 47);
            var watch = Stopwatch.StartNew();
            double ms;
            bool jointBatch = false;
            switch (engine)
            {
                case 0:
                    {
                        double before = Walk.KernelMs;
                        var graph = Walk.Graph;
                        long classes = graph.NewEndpoints;
                        if (Walk.Batches % 4 == 0)
                            FeedWalk(seed);
                        var x = Walk.Step(seed, 16384, out int p, affine: Walk.Batches % 4 != 0);
                        while (Walk.ShadowProofs.TryDequeue(out var proof))
                            Publish(proof);
                        ms = Walk.KernelMs - before;
                        WalkMs += watch.Elapsed.TotalMilliseconds;
                        hit = Lift(x, p, 48);
                        reward = 2 * (graph.NewEndpoints - classes);
                        if (x != null && p != 2 && x.Length <= 47 * Width)
                            reward += 3;
                        while (Walk.ToDefect.TryDequeue(out var offer))
                            Defect.FromWalk(offer.P, offer.Factors);
                        break;
                    }
                case 1:
                    {
                        if (Batches[index] % 8 == 0)
                        {
                            long gains = Defect.JointGains;
                            var joint = Defect.ConsumeOrRunJointBatch(slot, rank, JointBatchSeed(settings.Seed, slot, Batches[index]), batchSize: 6, trials: 4096, feasibleLanes: PrimeLanes);
                            if (joint.Ms > 0 || joint.Hit != null)
                            {
                                jointBatch = true;
                                ms = joint.Ms;
                                reward = Defect.JointGains - gains;
                                hit = Lift(joint.Hit, joint.P, verified ?? 48);
                                DefectMs += watch.Elapsed.TotalMilliseconds;
                                break;
                            }
                        }
                        long step = Projections[slot]++;
                        int p = Prime(step);
                        if (Batches[index] % 6 == 0)
                            StartModular(slot, seed);
                        double before = Defect.KernelMs;
                        int[]? x;
                        // The consumed buffer stays immutable while the producer
                        // prepares a different pool during GPU scoring and selection.
                        Defect.BeforeScore = () => PrefetchDefect(settings.Seed, verified);
                        try
                        { x = Defect.Step(p, rank, ProposalSeed(settings.Seed, slot, step), 8192); }
                        finally { Defect.BeforeScore = null; }
                        reward = Defect.MeasureCompleted(Allocation.Measure);
                        ms = Defect.KernelMs - before;
                        DefectMs += watch.Elapsed.TotalMilliseconds;
                        hit ??= Lift(x, p, verified ?? 48);
                        break;
                    }
                case 2:
                    ms = TrajectoryBatch(slot, round, seed, parents, fresh);
                    ms += Polish(slot, round, seed, PolishParents(slot, parents), fresh);
                    break;
                case 3:
                    ms = OrbitStep(slot, round, seed, fresh, out reward);
                    break;
                case 8:
                    {
                        StartLoops(Enumerable.Range(4, 12).Select(i => unchecked(seed + i * 1000000007) & int.MaxValue).ToArray());
                        var batch8 = ConsumeOrRunSignedBatch(seed, pairs: 6, signedTrials: 4096, tiedTrials: 4096,
                            beforeLaunch: () => PrefetchFieldEngines(settings.Seed, verified));
                        ms = batch8.Ms;
                        reward += batch8.Reward;
                        hit = batch8.Hit;
                        break;
                    }
                case 7:
                    {
                        StartModular(slot, seed);
                        // Dispatch one batched 16-lane GPU field wave (2048 restarts per fibre)
                        // with async background preparation, on-device top-K compaction, and rank-preserving post-processing.
                        var next7 = ConsumeOrRunPrimeBatch(slot, rank, seed, 16, trials: 2048,
                            beforeLaunch: () => PrefetchFieldEngines(settings.Seed, verified));
                        ms = next7.Ms;
                        reward += next7.Reward;
                        hit = next7.Hit;
                        break;
                    }
                case 6:
                    (ms, hit, reward) = Scaled.Step(slot, Batches[index], seed);
                    break;
                case 5:
                    ms = GpuExplore(slot, round, seed, parents, fresh, out hit);
                    break;
                default:
                    ms = Generate(slot, round, seed, h, parents, fresh);
                    break;
            }
            if (!double.IsFinite(ms) || ms < 0)
                throw new InvalidDataException("Invalid CUDA timing");
            if (Skip47 && engine < 7 && !jointBatch)
                LowerGpu.FixedMs += ms;
            Device[index] += ms;
            Batches[index]++;
            double elapsed = watch.Elapsed.TotalMilliseconds;
            Wall[engine] += elapsed;
            // Correct a timing misprediction before the next dispatch.
            if (engine == 1 && hit == null)
                PrefetchDefect(settings.Seed, verified);
            if (fresh.Count != 0)
            {
                var best = fresh.MinBy(c => c.Loss)!;
                if (hit == null && best.Loss <= Near && best.Loss < previousBest && NormRatio(best.Factors) <= 4096)
                {
                    hit = Reconstruct(best.Factors) ?? Complete(best.Factors) ?? Escalate(best.Factors, h);
                }
                double gain = Remember(slot, fresh.Skip(first), engine);
                reward += Math.Min(2, Math.Log(1 + 100 * gain));
            }
            if (Lifts > lifts)
                reward += 4;
            if (hit != null)
                reward += 10;
            Allocation.Charge(engine, ms, elapsed, reward);
            return (hit, ms + circuitMs);
        }

        public ulong[] WalkOffers { get; set; } = [];
        private void FeedWalk(int seed)
        {
            foreach (var pool in Defect.Pools)
            {
                if (pool.P is not (3 or 5 or 7) || Walk.Offers.Any(o => o.P == pool.P))
                    continue;
                var entries = pool.Archive.Where(e => e.Trap).ToArray();
                for (int i = 0; i < entries.Length; i++)
                {
                    var entry = entries[(int)(((long)seed + i) % entries.Length)];
                    ulong key = (ulong)pool.P;
                    foreach (byte v in entry.Factors)
                        key = unchecked((key ^ v) * 1099511628211UL);
                    if (WalkOffers.Contains(key))
                        continue;
                    WalkOffers = [.. WalkOffers.TakeLast(255), key];
                    if (Walk.Offer(pool.P, Array.ConvertAll(entry.Factors, b => (int)b)))
                        break;
                }
            }
        }

        private static void Scatter(Span<double> f, Candidate? basis, Random random, double noise)
        {
            if (basis != null)
                basis.Factors.CopyTo(f);
            for (int j = 0; j < f.Length; j++)
                f[j] += noise * (random.NextDouble() - .5);
        }

        private double Generate(int slot, int round, int seed, Progress h, Candidate[] parents, List<Candidate> fresh)
        {
            const int count = 512;
            int rank = 47 - slot, n = rank * Width;
            var random = new Random(seed);
            Batch batch = Batch.Create(count, rank);
            var portfolio = Portfolios[slot];
            var diverse = portfolio.DiverseParent();
            for (int i = 0; i < count; i++)
            {
                var f = batch.Factors.AsSpan(i * n, n);
                Candidate? parent = i % 3 == 0 || parents.Length == 0 ? null : parents[random.Next(parents.Length)];
                // Reserve eight seeded starts without consuming random restarts.
                bool reserved = diverse != null && i % 60 == 59;
                if (reserved)
                    parent = diverse;
                while (true)
                {
                    f.Clear();
                    Scatter(f, parent, random, parent == null ? .6 : i % 2 == 0 ? .025 : .002);
                    ulong key = Fingerprint(f);
                    if (h.Index?.Insert(rank, key) ?? h.Tested.Add(key))
                    {
                        if (h.Index != null)
                            h.Archived++;
                        break;
                    }
                    h.ArchiveHits++;
                    parent = null;
                }
                batch.Parents[i] = parent;
                if (reserved && parent != null)
                    portfolio.Diversity.ParentUses++;
                batch.Families[i] = parent == null ? 1 : 4;
                batch.Operations[i] = "live ALS seed";
            }
            double ms = Solve(batch, rank, 96, 1e-7);
            h.LastBatch = count;
            h.Starts += count;
            h.Visits++;
            var endpoints = Enumerable.Range(0, count).Where(i => double.IsFinite(batch.Losses[i]) &&
                NormRatio(batch.Factors.AsSpan(i * n, n)) <= 4096).OrderBy(i => batch.Losses[i]).ToArray();
            Recent[slot] = endpoints.Take(4).Concat(endpoints.Where(i => i % 3 == 0).Take(4)).Distinct()
                .Select(i => Inspect(batch, i, rank, round)).ToArray();
            fresh.AddRange(Recent[slot]);
            return ms;
        }

        internal unsafe double Polish(int slot, int round, int seed, Candidate[] parents, List<Candidate> fresh)
        {
            const int count = 256;
            int rank = 47 - slot, n = rank * Width;
            var rng = new Random(seed);
            var data = new double[count * n];
            var stats = new double[count * 5];
            var initial = new double[count];
            var perturb = new[] { 0.0, .0001, .001, .01, .05 };
            for (int i = 0; i < count; i++)
            {
                var f = data.AsSpan(i * n, n);
                Candidate? basis = parents.Length == 0 ? null : parents[i % parents.Length];
                double noise = basis == null ? .6 : i < parents.Length ? 0 : perturb[rng.Next(1, perturb.Length)];
                Scatter(f, basis, rng, noise);
                if (NormRatio(f) > 4096 && basis != null)
                    basis.Factors.CopyTo(f);
                initial[i] = Loss(f);
            }
            double ms = 0;
            bool plain = Batches[4 + slot] % 6 == 5;
            fixed (double* a = data, b = stats)
            {
                foreach (double fraction in new[] { .01, .001 })
                {
                    int rc = PolishMatched(a, b, rank, count, 128, 1, out float elapsed, plain ? 0 : fraction);
                    if (rc != 0)
                        throw new InvalidOperationException($"CUDA L-BFGS error {rc}");
                    ms += elapsed;
                    for (int i = 0; i < count; i++)
                    {
                        double start = stats[5 * i], end = stats[5 * i + 1];
                        if (!double.IsFinite(start + end) || Math.Abs(start - initial[i]) > 1e-8 * (1 + initial[i]))
                            throw new InvalidDataException("L-BFGS initial loss mismatch");
                        initial[i] = end;
                    }
                    Retain();
                }
            }
            MeasureBranchPolish(slot, parents, initial, data, n);
            Polished[slot] += count;
            if (Batches[4 + slot] % 6 == 0)
                ms += PolishLowNorm(slot, round, seed, parents, fresh);
            PolishMs += ms;
            return ms;

            void Retain()
            {
                HashSet<int> winners = [];
                foreach (int cap in Caps)
                {
                    int best = -1;
                    for (int i = 0; i < count; i++)
                    {
                        if (best >= 0 && initial[i] >= initial[best])
                            continue;
                        if (NormRatio(data.AsSpan(i * n, n)) <= cap)
                            best = i;
                    }
                    if (best >= 0)
                        winners.Add(best);
                }
                foreach (int i in winners)
                {
                    Candidate? parent = parents.Length == 0 ? null : parents[i % parents.Length];
                    var result = Make(data.AsSpan(i * n, n).ToArray(), round, parent, "regularized GPU L-BFGS");
                    if (!double.IsFinite(result.Loss) || Math.Abs(result.Loss - initial[i]) > 1e-9 * (1 + initial[i]))
                        throw new InvalidDataException("L-BFGS replay mismatch");
                    if (result.Loss < (parent?.Loss ?? double.MaxValue))
                        Improvements[slot]++;
                    fresh.Add(result);
                }
            }
        }
    }
}
