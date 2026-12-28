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
            Require(state.TiedLanes.Count == 15 &&
                state.TiedLanes.Any(l => l.Rank == 44 && l.Origin == "H8") &&
                state.TiedLanes.Any(l => l.Rank == 40 && l.Origin == "H8") &&
                state.TiedLanes.Any(l => l.Rank == 40 && l.Origin == "H4"), "lower GPU tied symmetry lanes");
            foreach (int rank in Enumerable.Range(40, 7))
                Require(lanes.Any(l => l.Rank == rank && l.Origin.StartsWith("orbit/", StringComparison.Ordinal)),
                    $"missing orbit seeds at {rank}");

            // Exercise lower-rank GPU tied symmetry plans across all 15 lanes (including H8@44, H8@40, H4@40).
            for (int i = 0; i < state.TiedLanes.Count; i++)
            {
                var step = state.TiedStep(901 + i, 64);
                Require(step.Ms > 0, "lower GPU tied CUDA timing");
            }
            foreach (var tl in state.TiedLanes)
            {
                var tPlan = new LiveModularOrbit.TiedPlan(tl.Origin, tl.P, tl.Rank);
                Require(tl.Visits == 1 && tl.Best.Length == tl.Rank * Width && tPlan.Eligible(tl.Best),
                    $"lower tied replay {tl.Origin}@{tl.Rank}");
            }

            // Verify independent RecruitParentCursor rotation hits all distinct champion slots without jv % 6 collision,
            // parent-specific adaptive exact width skips width 12 on >=13-bound parents, and 4D-span-only recruitment works
            // even when all 216 blocks have >= 7 active products.
            var r44Seed = lanes.First(l => l.Rank == 44 && l.P == 7 && l.FeasibleBest.Length == 44 * Width);
            {
                int[] f0 = r44Seed.FeasibleBest.ToArray();
                int[] f1 = f0.ToArray(); f1[0] = (f1[0] + 1) % 7;
                int[] f2 = f0.ToArray(); f2[1] = (f2[1] + 1) % 7;
                int[] f3 = f0.ToArray(); f3[2] = (f3[2] + 1) % 7;
                int[] f4 = f0.ToArray(); f4[3] = (f4[3] + 1) % 7;
                var rotLane = new LiveState.PrimeLane
                {
                    P = 7,
                    Rank = 44,
                    Origin = "recruit-rot-control",
                    FeasibleBest = f0,
                    FeasibleErrors = FieldResidual(f0, 7).Count(v => v != 0),
                    BlockBest = f1,
                    BlockBestErrors = FieldResidual(f1, 7).Count(v => v != 0),
                    ExactBlockBest = f2,
                    ExactBlockBestErrors = FieldResidual(f2, 7).Count(v => v != 0),
                    CrossBest = f3,
                    CrossBestErrors = FieldResidual(f3, 7).Count(v => v != 0),
                    RepairBest = f4,
                    RepairErrors = FieldResidual(f4, 7).Count(v => v != 0),
                };
                var seenParents = new HashSet<int>();
                for (int c = 0; c < 5; c++)
                {
                    var (pf, _, _) = rotLane.SelectRecruitParentEntry(c);
                    for (int idx = 0; idx < 4; idx++)
                        if (pf[idx] != f0[idx]) { seenParents.Add(idx + 1); break; }
                        else if (idx == 3) seenParents.Add(0);
                }
                Require(seenParents.Count == 5, "independent RecruitParentCursor missed a distinct champion");
                Require(rotLane.SelectExactWidthIndex(0, 0, parentSpecificBound: 15) >= 1 &&
                    rotLane.SelectExactWidthIndex(0, 0, parentSpecificBound: 17) >= 2,
                    "parent-specific exact width failed to skip insufficient width buckets");
            }
            {
                // Construct a 44-product tensor with >=7 active products on all 216 blocks (8 rank-4 dense-diagonal terms + 36 sparse terms)
                // that intentionally omits one 2x2 coordinate on block 0 leg 0 (so DeficientBlocks == 0 yet SpanDeficientBlocks > 0).
                int[] spanTrap = new int[44 * Width];
                var b0Coords = LiveState.BlockCoords216[0][0];
                for (int t = 0; t < 44; t++)
                {
                    for (int a = 0; a < 3; a++)
                        for (int c = 0; c < 16; c++)
                            spanTrap[Width * t + 16 * a + c] = (t + a + c) % 5 + 1;
                    // Force leg 0 on block 0 to live in a 3D subspace (vanishing at b0Coords[3]).
                    spanTrap[Width * t + b0Coords[3]] = 0;
                }
                var trapSub = LiveState.Evaluate216(spanTrap, 7);
                Require(trapSub.DeficientBlocks == 0 && trapSub.SpanDeficientBlocks > 0 && trapSub.CoLoopCovers is { Length: > 0 },
                    "4D local span detector missed 0-activity-deficit trap");
                Require(LiveState.TryCreateBlockRecruitProposal(spanTrap, 7, null, 4401, false,
                    out int[] spanFixed, out int fixedBlk, out _, out _, out _) &&
                    fixedBlk >= 0 && LiveState.ActiveProductsOnBlock(spanFixed, fixedBlk) >= 7,
                    "4D span-only recruitment failed on 0-activity-deficit parent");
                Require(LiveState.TryCreateMultiBlockRecruitProposal(r44Seed.FeasibleBest, 7, r44Seed.BasisInv, 4402,
                    out int[] multiFixed, out int[] multiTargets, out _, out _, out _, out int[] multiWin) &&
                    multiTargets.Length >= 1 && multiWin.Length == 24 &&
                    LiveState.ActiveProductsOnBlock(multiFixed, multiTargets[0]) >= 7,
                    "simultaneous multi-block recruitment proposal failed");
            }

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
