internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void LowerControls()
        {
            using var state = new LiveState();
            state.Allocation.Exclude47();
            state.UpgradeScheduler();
            var lanes = state.PrimeLanes;
            Require(!state.Allocation.Promoted && state.NextSlot(null) == 1 &&
                state.Allocation.Targets[0] == 0 && state.Allocation.ReadyAlternative() != 0, "skip is not promotion");
            Require(lanes.All(l => l.Rank <= 46) && state.Defect.Targets.Length == 0, "fresh lower imports");
            foreach (int rank in Enumerable.Range(40, 7))
                Require(lanes.Any(l => l.Rank == rank && l.Origin.StartsWith("orbit/", StringComparison.Ordinal)),
                    $"missing orbit seeds at {rank}");

            // A resumed campaign can have an urgent 47-product lane. It must
            // never enter any GPU batch or SAT request, even as a fallback.
            var excluded = new LiveState.PrimeLane { Rank = 47, P = 7, Origin = "excluded",
                PendingBurst = 6, FeasibleErrors = 1, FeasibleBest = new int[47 * Width] };
            lanes.Add(excluded);
            for (int i = 0; i < 11; i++)
                state.PrimeBatchStep(46, 73 + i, 16, 64);
            for (int i = 0; i < 22; i++)
            {
                var pick = state.NextExtra(true);
                Require(pick.HasValue && pick.Value.X.Length == LiveState.LowerRank(i) * Width, "lower SAT rotation");
                state.Defect.JointRepairBatch(46, 100 + i, 6, 64, lanes);
            }
            foreach (int rank in Enumerable.Range(40, 7))
            {
                var atRank = lanes.Where(l => l.Rank == rank).ToArray();
                int weight = rank is 41 or 43 ? 1 : 4;
                Require(atRank.Sum(l => l.Visits) == 8 * weight && atRank.Sum(l => l.SatRequests) == weight &&
                    atRank.Sum(l => l.JointVisits) > 0, $"lower dispatch at {rank}");
            }
            Require(excluded.Visits + excluded.JointVisits + excluded.SatRequests == 0 &&
                state.Defect.Joint47 == 0 && state.Defect.JointSolves > 0, "inactive rank 47");
            using var saved = state.Freeze();
            saved.UpgradeScheduler();
            Require(saved.Skip47 && !saved.Allocation.Promoted && saved.NextSlot(null) == 1 &&
                saved.Defect.LowerRankRotation, "lower checkpoint restore");
            Console.WriteLine("Lower controls passed for ranks 40 through 46");
        }
    }
}
