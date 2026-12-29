using System.Text.Json;

internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        public long JointTried { get; set; }
        public long JointEscapes { get; set; }
        public long JointScreened { get; set; }
        public long JointExactWindows { get; set; }
        public long JointExactViable { get; set; }
        public long JointExactFirstPassViable { get; set; }
        public long JointExactRawFirstPassViable { get; set; }
        public long JointExactSeededFirstPassViable { get; set; }
        public long JointExactDispatchedFirstPassViable { get; set; }
        public long JointExactRotatedPassViable { get; set; }
        public long JointExactLuTried { get; set; }
        public long JointExactLuConsistent { get; set; }
        public long JointExactLuClosures { get; set; }
        public long JointExactLuDrops { get; set; }
        public long JointExactExchanged { get; set; }
        public long JointExactFallback { get; set; }
        public long JointExploratoryWindows { get; set; }
        public long JointBlockRecruitTried { get; set; }
        public long JointBlockRecruitAccepted { get; set; }
        public long JointBlockRecruitGains { get; set; }
        public long JointBlockRecruitPassGains { get; set; }
        public long JointBlockRecruitErrorGains { get; set; }
        public long JointBlockRecruitParentErrorDrops { get; set; }
        public long JointMultiBlockRecruitTried { get; set; }
        public long JointMultiBlockRecruitGains { get; set; }
        public long JointMultiBlockConfirmedGains { get; set; }
        public long JointMultiBlockPairedClearedGains { get; set; }
        public long JointAll216ClearedGains { get; set; }
        public long JointWitnessEscapes { get; set; }
        public long JointMultiNonlinearTried { get; set; }
        public long JointMultiNonlinearApplied { get; set; }
        public long JointMultiNonlinearStrictCovered { get; set; }
        public long JointMultiNonlinearPartialExploratory { get; set; }
        public long JointMultiNonlinearStillObstructed { get; set; }
        public long JointMultiActualInvisibleCovered { get; set; }
        public long JointMultiExactInvisibleCleared { get; set; }
        public long JointMultiHomogeneousQuiet { get; set; }
        public long JointMultiFullTested { get; set; }
        public long JointMultiFullQuiet { get; set; }
        public long JointMultiNewSpill { get; set; }
        public long JointMultiRatioMismatch { get; set; }
        public long JointMultiAdaptiveTried { get; set; }
        public long JointMultiAdaptiveKept { get; set; }
        public long JointMultiProjTested { get; set; }
        public long JointMultiProjInitialPass { get; set; }
        public long JointMultiProjFinalPass { get; set; }
        public long JointMultiProjReselections { get; set; }
        public long JointMultiWitnessesBeforeHelper { get; set; }
        public long JointMultiWitnessesCleared { get; set; }
        public long JointMultiWitnessesAfterGpu { get; set; }
        public long JointMultiPostGpuObstructionTested { get; set; }
        public long JointMultiPostGpuUnobstructed { get; set; }
        public long JointAboveCeilingBeforeCuda { get; set; }
        public long JointAboveCeilingAfterCuda { get; set; }
        public long JointReturnedBelowCeiling { get; set; }
        public long JointPrepRecoveries { get; set; }
        public long JointParentErrorDrops { get; set; }
        public long JointRetainedArchiveGains { get; set; }
        public long[] RankJointJobs { get; set; } = new long[8];
        public long[] RankJointParentDrops { get; set; } = new long[8];
        public long[] RankJointRetainedGains { get; set; } = new long[8];
        public long JointOnePassBlocked { get; set; }
        public long JointSolves { get; set; }
        public long JointGains { get; set; }
        public long JointStructGains { get; set; }
        public double JointMs { get; set; }
        // Passes, kernel time, retained gains and exact closures on windows the exact flat solver proved dead.
        public long JointDeadFlatSolves { get; set; }
        public double JointDeadFlatMs { get; set; }
        public long JointDeadFlatGains { get; set; }
        public long JointDeadFlatClosed { get; set; }

        public sealed record PartialTarget(int Id, int P, Entry Leader, long Visits = 0, long Solves = 0);
        public PartialTarget[] Targets { get; set; } = [];
        public long Joint47 { get; set; }
        public long JointPoolTurn { get; set; }
        public long JointPrimeSelected { get; set; }
        public long JointPoolSelected { get; set; }

        internal void ImportPartial()
        {
            if (Targets.Length != 0)
                return;
            using var file = File.OpenRead("fixtures/partial.json");
            using var doc = JsonDocument.Parse(file);
            var targets = new List<PartialTarget>();
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                int id = row.GetProperty("index").GetInt32();
                var raw = row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray();
                if (raw.Length != 47 * Width)
                    throw new InvalidDataException("Partial target length");
                foreach (int p in new[] { 7, 11, 13 })
                {
                    byte[] f = Array.ConvertAll(raw, v => (byte)Mod(v, p));
                    targets.Add(new(id, p, Inspect(f, 3, [], p)));
                }
            }
            Targets = [.. targets];
        }

        internal void ReturnPartial(int index, int[] x, int errors)
        {
            var t = Targets[index];
            if (errors < t.Leader.Errors)
                Targets[index] = t with { Leader = Inspect(Pack(x), errors, [], t.P) };
        }

        internal (int[]? Hit, double Ms, int P) JointRepair(int rank, int seed, int trials = 2048,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null) =>
            JointRepairBatch(rank, seed, 1, trials, feasibleLanes);

        private readonly Task<PreparedJointBatch>?[] stagedJoint = new Task<PreparedJointBatch>?[2];
        internal bool LowerRankRotation { get; set; }

        internal bool JointPreparing(int slot) =>
            (uint)slot < 2 && stagedJoint[slot] is { IsCompleted: false };

        internal void DrainStagedJoint()
        {
            for (int s = 0; s < 2; s++)
            {
                if (stagedJoint[s] is { } task)
                {
                    stagedJoint[s] = null;
                    task.GetAwaiter().GetResult();
                }
            }
        }

        internal void StageJointBatch(int slot, int rank, int seed, int batchSize, int trials,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes)
        {
            if ((uint)slot >= 2 || stagedJoint[slot] != null)
                return;
            var (requestedCount, jobs) = PlanJointJobsReadOnly(rank, seed, batchSize, feasibleLanes, slotBias: slot);
            stagedJoint[slot] = Task.Run(() => BuildPreparedJointBatch(rank, requestedCount, jobs, trials));
        }

        internal (int[]? Hit, double Ms, int P) ConsumeOrRunJointBatch(int slot, int rank, int seed, int batchSize = 4,
            int trials = 2048, IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null)
        {
            if ((uint)slot < 2 && stagedJoint[slot] is { } task)
            {
                stagedJoint[slot] = null;
                long waitStart = Phases.Mark();
                var prepBatch = task.GetAwaiter().GetResult();
                Phases.Add(Phases.Stage, waitStart);
                if (prepBatch.Rank == rank)
                    return CommitAndExecuteJointBatch(prepBatch, trials, feasibleLanes);
            }
            return JointRepairBatch(rank, seed, batchSize, trials, feasibleLanes);
        }

        internal (int[]? Hit, double Ms, int P) JointRepairBatch(int rank, int seed, int batchSize = 4, int trials = 2048,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null)
        {
            long syncStart = Phases.Mark();
            var (requestedCount, jobs) = PlanJointJobsReadOnly(rank, seed, batchSize, feasibleLanes, slotBias: 0);
            var prepBatch = BuildPreparedJointBatch(rank, requestedCount, jobs, trials);
            Phases.Add(Phases.Rebuild, syncStart);
            return CommitAndExecuteJointBatch(prepBatch, trials, feasibleLanes);
        }
    }
}
