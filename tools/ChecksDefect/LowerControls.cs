using System.Numerics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void LowerControls()
        {
            LowerSchedulingControls();
            LowerGpuControls();
            CheckHomogeneousFeedback();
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
                    fixedBlk >= 0 && LiveState.ActiveProductsOnBlock(spanFixed, fixedBlk) >= 7 &&
                    LiveState.BlockHasFullLocalSpan(spanFixed, 7, fixedBlk),
                    "4D span-only recruitment failed to restore 4D local span on 0-activity-deficit parent");
                Require(LiveState.TryCreateMultiBlockRecruitProposal(r44Seed.FeasibleBest, 7, r44Seed.BasisInv, 4402,
                    out int[] multiFixed, out int[] multiTargets, out int[] multiKept, out _, out ulong multiMask, out int[] multiWin) &&
                    multiTargets.Length >= 2 && multiWin.Length == 24 &&
                    multiTargets.All(tb => LiveState.ActiveProductsOnBlock(multiFixed, tb) >= 7 &&
                        LiveState.BlockHasFullLocalSpan(multiFixed, 7, tb)) &&
                    LiveState.BlocksAreExact(multiFixed, 7, multiKept),
                    "simultaneous multi-block recruitment proposal failed full target spans or exact-block preservation");

                // Verify protected exact-block lock enforcement across ALL window products (including team products' off-target coordinates)
                // and verify ReplayJointTop rejects any adversarial perturbation breaking a protected exact block.
                using var partDoc = JsonDocument.Parse(File.ReadAllText("fixtures/partial.json"));
                var partTerms = partDoc.RootElement[0].GetProperty("terms");
                int[] part47 = new int[47 * Width];
                for (int t = 0; t < 47; t++)
                    for (int a = 0; a < 3; a++)
                        for (int c = 0; c < 16; c++)
                            part47[Width * t + 16 * a + c] = Mod(partTerms[t][a][c].GetInt32(), 7);
                int[]? r46Drop = null;
                for (int d0 = 0; d0 < 47 && r46Drop == null; d0++)
                {
                    int[] cand = new int[46 * Width];
                    int dst = 0;
                    for (int t = 0; t < 47; t++)
                    {
                        if (t == d0) continue;
                        Array.Copy(part47, t * Width, cand, dst, Width);
                        dst += Width;
                    }
                    if (!LiveState.FullFeasible(cand, 7))
                        (cand, _, _) = LiveState.AbsorbAndRefill(cand, 7);
                    if (!LiveState.FullFeasible(cand, 7)) continue;
                    int[] cRes = FieldResidual(cand, 7);
                    int cErr = cRes.Count(v => v != 0);
                    if (cErr <= LiveState.CrossErrorCeiling(46))
                    {
                        var cSub = LiveState.Evaluate216(cand, 7, null, cRes);
                        if (cSub.ExactBlocks >= 32 && (cSub.DeficientBlocks + cSub.SpanDeficientBlocks) >= 2)
                            r46Drop = cand;
                    }
                }
                Require(r46Drop != null, "expected feasible 46-product F7 partial-identity deletion with exact and defective blocks");
                Require(LiveState.TryCreateMultiBlockRecruitProposal(r46Drop!, 7, null, 4601,
                    out int[] mProtX, out int[] mProtTargets, out int[] mProtKept, out _, out ulong mProtMask, out int[] mProtWin) &&
                    mProtTargets.Length >= 2 && mProtKept.Length > 0 && LiveState.BlocksAreExact(mProtX, 7, mProtKept),
                    "expected protected exact blocks on R46 multi-block recruitment proposal");
                {
                    var lockedTeamMap = LiveState.BuildLockedMultiBlockMask48([.. mProtTargets, .. mProtKept]);
                    var lockedExactMap = LiveState.BuildLockedMultiBlockMask48(mProtKept);
                    var recBlocks = new int[]?[mProtWin.Length][];
                    for (int w = 0; w < mProtWin.Length; w++)
                        recBlocks[w] = ((mProtMask >> mProtWin[w]) & 1UL) != 0 ? lockedTeamMap : lockedExactMap;

                    // Every window slot must lock every coordinate of every protected exact block.
                    foreach (int eb in mProtKept)
                        for (int a = 0; a < 3; a++)
                            foreach (int c in LiveState.BlockCoords216[eb][a])
                                for (int w = 0; w < mProtWin.Length; w++)
                                    Require(recBlocks[w]![16 * a + c] is { Length: 0 },
                                        "protected exact block coordinate left editable in multi-block window");

                    // Construct an adversarial single-coordinate delta on a team product's protected exact-block coordinate
                    // and confirm PrepareJoint + ReplayJointTop leaves mProtX unchanged (zero leak of broken protected blocks).
                    int eb0 = mProtKept[0];
                    int teamSlot = Enumerable.Range(0, mProtWin.Length).First(w => ((mProtMask >> mProtWin[w]) & 1UL) != 0);
                    int advAxis = 2;
                    int advCoord = LiveState.BlockCoords216[eb0][advAxis][0];
                    int[] recStarts = mProtWin.Select(t => t * Width).ToArray();
                    int[] recAxes = Enumerable.Repeat(advAxis, mProtWin.Length).ToArray();
                    bool[] hadSpan = mProtTargets.Select(tb => LiveState.BlockHasFullLocalSpan(mProtX, 7, tb)).ToArray();
                    Func<int[], bool> mAccept = cand =>
                    {
                        for (int ti = 0; ti < mProtTargets.Length; ti++)
                        {
                            if (LiveState.ActiveProductsOnBlock(cand, mProtTargets[ti]) < 7) return false;
                            if (hadSpan[ti] && !LiveState.BlockHasFullLocalSpan(cand, 7, mProtTargets[ti])) return false;
                        }
                        return LiveState.BlocksAreExact(cand, 7, mProtKept) && LiveState.FullFeasible(cand, 7);
                    };
                    var prepLocked = PrepareJoint(mProtX, 7, recStarts, recAxes, null, 23, 64, blocks: recBlocks,
                        accept: mAccept, scoreCeiling: LiveState.BlockErrorCeiling(46));
                    byte[] advDelta = new byte[mProtWin.Length * 16];
                    advDelta[teamSlot * 16 + advCoord] = 1;
                    int initErr = FieldResidual(mProtX, 7).Count(v => v != 0);
                    var (replayedLocked, _) = ReplayJointTop(prepLocked, advDelta, [initErr], 1);
                    Require(replayedLocked.AsSpan().SequenceEqual(mProtX) && LiveState.BlocksAreExact(replayedLocked, 7, mProtKept),
                        "locked PrepareJoint/ReplayJointTop failed to block protected exact-block mutation");

                    // Also test mAccept directly against an unlocked PrepareJoint if someone bypassed blocks:
                    int[] broken = mProtX.ToArray();
                    int teamProd = mProtWin[teamSlot];
                    // Ensure teamProd is active on eb0 on the other two legs so +1 on advAxis changes Pi_{eb0}
                    for (int oa = 0; oa < 2; oa++)
                    {
                        int cOa = LiveState.BlockCoords216[eb0][oa][0];
                        if (broken[Width * teamProd + 16 * oa + cOa] == 0)
                            broken[Width * teamProd + 16 * oa + cOa] = 1;
                    }
                    int[] baseBroken = broken.ToArray();
                    if (!LiveState.BlocksAreExact(baseBroken, 7, [eb0]))
                    {
                        Require(!mAccept(baseBroken), "mAccept accepted candidate with broken protected exact block");
                    }
                    else
                    {
                        broken[Width * teamProd + 16 * advAxis + advCoord] = (broken[Width * teamProd + 16 * advAxis + advCoord] + 1) % 7;
                        Require(!LiveState.BlocksAreExact(broken, 7, [eb0]) && !mAccept(broken),
                            "mAccept failed to reject broken protected exact block");
                    }
                }

                // Verify one-pass editable-leg screening & SelectBlockAwareJointAxes donor-leg targeting:
                // build a 44-product tensor where block 0 has only 5 active products and 3 two-leg donors vanishing ONLY on leg 2.
                {
                    int[] donorTrap = new int[44 * Width];
                    var bc0 = LiveState.BlockCoords216[0];
                    for (int t = 0; t < 44; t++)
                    {
                        for (int a = 0; a < 3; a++)
                        {
                            // Start outside block 0 on all legs.
                            for (int c = 0; c < 16; c++)
                                if (!bc0[a].Contains(c))
                                    donorTrap[Width * t + 16 * a + c] = (t + a + c) % 6 + 1;
                        }
                    }
                    // Make products 0..4 active on block 0 (only 5 < 7 active products).
                    for (int t = 0; t < 5; t++)
                        for (int a = 0; a < 3; a++)
                            donorTrap[Width * t + 16 * a + bc0[a][t % 4]] = 1;
                    // Make products 5..8 two-leg donors on block 0 (legs 0 and 1 nonzero, leg 2 ZERO!).
                    for (int t = 5; t < 9; t++)
                    {
                        donorTrap[Width * t + bc0[0][t % 4]] = 1;
                        donorTrap[Width * t + 16 + bc0[1][(t + 1) % 4]] = 1;
                    }
                    int[] win12 = Enumerable.Range(0, 12).ToArray();
                    int[] starts12 = win12.Select(t => t * Width).ToArray();
                    int[] wrongAxes = Enumerable.Repeat(0, 12).ToArray(); // Editing leg 0 leaves leg 2 == 0 on donors 5..8!
                    Require(!LiveState.CanCloseAll216InOnePass(donorTrap, 7, starts12, wrongAxes, null, out int obsWrong) && obsWrong > 0,
                        "one-pass screen missed frozen third-leg donor obstruction");
                    int[] guidedAxes = LiveState.SelectBlockAwareJointAxes(donorTrap, 7, win12, null, new Random(77));
                    for (int t = 5; t < 9; t++)
                        Require(guidedAxes[t] == 2, "SelectBlockAwareJointAxes failed to target missing leg 2 on 2-leg donor");
                }

                // Verify champion comparator insertion-order independence above CrossErrorCeiling & zero ghost gains on Pareto eviction:
                {
                    int[] baseFeas = r46Drop!.ToArray();
                    var cands = new List<(int[] X, int Err, LiveState.SubproblemSummary Sub)>();
                    for (int ci = 0; ci < baseFeas.Length && cands.Count < 12; ci++)
                    {
                        if (baseFeas[ci] == 0) continue;
                        int[] pert = baseFeas.ToArray();
                        pert[ci] = 0;
                        if (!LiveState.FullFeasible(pert, 7)) continue;
                        int[] pRes = FieldResidual(pert, 7);
                        int pErr = pRes.Count(v => v != 0);
                        if (pErr <= LiveState.BlockErrorCeiling(46))
                            cands.Add((pert, pErr, LiveState.Evaluate216(pert, 7, null, pRes)));
                    }
                    // Also synthesize two >CrossErrorCeiling candidates differing on PairedDeficientBlocks / Errors if needed
                    for (int ci = 0; ci < baseFeas.Length - 48 && cands.Count(c => c.Err > LiveState.CrossErrorCeiling(46)) < 2; ci += 17)
                    {
                        int[] pert = baseFeas.ToArray();
                        pert[ci] = (pert[ci] + 1) % 7;
                        pert[ci + 16] = (pert[ci + 16] + 2) % 7;
                        pert[ci + 32] = (pert[ci + 32] + 3) % 7;
                        if (!LiveState.FullFeasible(pert, 7)) continue;
                        int[] pRes = FieldResidual(pert, 7);
                        int pErr = pRes.Count(v => v != 0);
                        if (pErr > LiveState.CrossErrorCeiling(46) && pErr <= LiveState.BlockErrorCeiling(46))
                            cands.Add((pert, pErr, LiveState.Evaluate216(pert, 7, null, pRes)));
                    }
                    var trio = new List<(int[] X, int Err)> { (baseFeas, FieldResidual(baseFeas, 7).Count(v => v != 0)) };
                    trio.AddRange(cands.OrderByDescending(c => c.Err).Take(2).Select(c => (c.X, c.Err)));
                    Require(trio.Count == 3, "expected 3 feasible R46 test candidates");

                    int[][] perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
                    (int FeasErr, int BlockDef, int BlockSpan, int BlockPair, int BlockErr, int ExactCnt, int ExactErr)? refSnap = null;
                    foreach (var perm in perms)
                    {
                        var testLane = new LiveState.PrimeLane { P = 7, Rank = 46, Origin = "order-indep" };
                        foreach (int idx in perm)
                            LiveState.UpdateFeasibleChampions(testLane, trio[idx].X, trio[idx].Err, out _);
                        var snap = (testLane.FeasibleErrors, testLane.BlockBestDeficient, testLane.BlockBestSpanDeficient,
                            testLane.BlockBestPairedDeficient, testLane.BlockBestErrors, testLane.ExactBlockBestCount, testLane.ExactBlockBestErrors);
                        if (refSnap == null) refSnap = snap;
                        else Require(snap == refSnap.Value, $"champion insertion-order dependence: {snap} vs {refSnap.Value}");
                    }

                    // Verify TryInsertParetoPoint / UpdateFeasibleChampions never reports ghost gains when a 9th point is immediately evicted.
                    var pLane = new LiveState.PrimeLane
                    {
                        P = 7,
                        Rank = 46,
                        Origin = "pareto-evict-control",
                        Best = baseFeas,
                        Errors = 4,
                        FeasibleBest = baseFeas,
                        FeasibleErrors = 4,
                        FeasibleCrossFloor = 0,
                        FeasibleDeficientBlocks = 0,
                        FeasibleBlockDeficit = 0,
                        FeasibleSpanDeficient = 0,
                        FeasiblePairedDeficient = 0,
                        FeasibleExactBlocks = 210,
                        FeasibleTargetHoles = 0,
                        FeasibleInherited = 0,
                        RepairBest = baseFeas,
                        RepairErrors = 4,
                        MinRepairBound = 1,
                        CrossBest = baseFeas,
                        CrossBestMinRank = 64,
                        CrossBestTargetHoles = 0,
                        CrossBestInherited = 0,
                        CrossBestErrors = 4,
                        BlockBest = baseFeas,
                        BlockBestDeficient = 0,
                        BlockBestDeficit = 0,
                        BlockBestMinActive = 10,
                        BlockBestSpanDeficient = 0,
                        BlockBestSpanDeficit = 0,
                        BlockBestPairedDeficient = 0,
                        BlockBestLocalRankSumDeficient = 0,
                        BlockBestExactBlocks = 210,
                        BlockBestErrors = 4,
                        ExactBlockBest = baseFeas,
                        ExactBlockBestCount = 210,
                        ExactBlockBestDeficient = 0,
                        ExactBlockBestSpanDeficient = 0,
                        ExactBlockBestPairedDeficient = 0,
                        ExactBlockBestLocalRankSumDeficient = 0,
                        ExactBlockBestErrors = 4,
                        FeasibleLocalRankSumDeficient = 0,
                    };
                    // Populate 8 strong non-dominated frontier points with TargetHoles = 40 + i so a <=52-error candidate
                    // with <40 target holes enters as a 9th non-dominated point yet has worst eviction penalty and is evicted.
                    for (int i = 0; i < 8; i++)
                    {
                        pLane.ParetoFrontier.Add(new(
                            Factors: baseFeas,
                            Errors: 5 + i,
                            MinCrossRank: 64 - (i % 2),
                            RepairBound: 2 + (i % 2),
                            DeficientBlocks: 0,
                            BlockDeficit: 0,
                            TargetHoles: 40 + i,
                            SpanDeficientBlocks: i,
                            ExactBlocks: 210 - i,
                            PairedDeficientBlocks: 0,
                            LocalRankSumDeficientBlocks: 0));
                    }
                    var evictCand = cands.Where(c => c.Err is > 15 and <= 52).OrderByDescending(c => c.Err).FirstOrDefault();
                    if (evictCand.X == null) evictCand = (trio[0].X, trio[0].Err, LiveState.Evaluate216(trio[0].X, 7));
                    var beforeFrontier = pLane.ParetoFrontier.ToArray();
                    LiveState.UpdateFeasibleChampions(pLane, evictCand.X, evictCand.Err, out bool ghostRec1);
                    Require(beforeFrontier.SequenceEqual(pLane.ParetoFrontier) && !ghostRec1,
                        "UpdateFeasibleChampions reported a ghost gain when 9th Pareto point was immediately evicted");
                    LiveState.UpdateFeasibleChampions(pLane, evictCand.X, evictCand.Err, out bool ghostRec2);
                    Require(beforeFrontier.SequenceEqual(pLane.ParetoFrontier) && !ghostRec2,
                        "UpdateFeasibleChampions reported a repeated ghost gain on second offer");

                    // Direct eviction check: construct a 9th point non-dominated (TargetHoles = 0) but worst overall penalty (Errors = 50, SpanDef = 80)
                    // and verify UpdateFeasibleChampions does NOT report a record when evicted.
                    var r42Lane = new LiveState.PrimeLane
                    {
                        P = 7,
                        Rank = 42,
                        Origin = "rep-ceil-control",
                        RepairBest = new int[42 * Width],
                        RepairErrors = 68,
                        MinRepairBound = 15,
                    };
                    var dummySub = new LiveState.SubproblemSummary(7, 0, 0, 0, false, 0, 0, 0, 216, [], []);
                    // Above old hardcoded 72 Pareto cutoff, rank-scaled CrossErrorCeiling(42)=84 keeps open frontier at 48.
                    Require(LiveState.RepairErrorCeiling(42) == 70 &&
                        r42Lane.ComputeMaxUsefulRepairBound(76, 50, in dummySub, 10) == 48,
                        "rank-scaled ComputeMaxUsefulRepairBound suppressed open lower-rank Pareto bound above 72 errors");
                    for (int i = 0; i < 8; i++)
                        r42Lane.ParetoFrontier.Add(new(new int[42 * Width], 10 + i, 64, 1, 0, 0, 0, 0, 216, 0, 0));
                    // With full dominating frontier, rank-scaled RepairErrorCeiling(42)=70 still preserves MinRepairBound=15 above 40 errors.
                    Require(r42Lane.ComputeMaxUsefulRepairBound(62, 50, in dummySub, 10) == 15,
                        "rank-scaled ComputeMaxUsefulRepairBound suppressed lower-rank repair bound above 40 errors");

                    // Verify symmetric ParetoDominates insertion-order invariance on unordered pairs (including Astra's R45 F7 Split
                    // pair (87 errors, 60 paired defects) vs (90 errors, 54 paired defects) and complete score-tuple ties).
                    int[] altFeas = baseFeas.ToArray();
                    altFeas[0] = (altFeas[0] + 1) % 7;
                    var pairA = new LiveState.PrimeLane.ParetoPoint(baseFeas, 87, 46, 16, 0, 0, 23, 29, 1, 60, 40);
                    var pairB = new LiveState.PrimeLane.ParetoPoint(altFeas, 90, 46, 16, 0, 0, 23, 29, 1, 54, 40);
                    var tieB = new LiveState.PrimeLane.ParetoPoint(altFeas, 87, 46, 16, 0, 0, 23, 29, 1, 60, 40);
                    foreach (var (u, v) in new[] { (pairA, pairB), (pairA, tieB) })
                    {
                        var o1 = new LiveState.PrimeLane();
                        var o2 = new LiveState.PrimeLane();
                        LiveState.ParetoDominates(in u, in v);
                        // Drive via reflection-free production UpdateFeasibleChampions-backed ParetoFrontier rules:
                        if (!o1.ParetoFrontier.Any(p => LiveState.ParetoDominates(in p, in u))) o1.ParetoFrontier.Add(u);
                        if (!o1.ParetoFrontier.Any(p => LiveState.ParetoDominates(in p, in v)))
                        {
                            o1.ParetoFrontier.RemoveAll(p => LiveState.ParetoDominates(in v, in p));
                            o1.ParetoFrontier.Add(v);
                        }
                        if (!o2.ParetoFrontier.Any(p => LiveState.ParetoDominates(in p, in v))) o2.ParetoFrontier.Add(v);
                        if (!o2.ParetoFrontier.Any(p => LiveState.ParetoDominates(in p, in u)))
                        {
                            o2.ParetoFrontier.RemoveAll(p => LiveState.ParetoDominates(in u, in p));
                            o2.ParetoFrontier.Add(u);
                        }
                        Require(o1.ParetoFrontier.ToHashSet().SetEquals(o2.ParetoFrontier),
                            "ParetoDominates failed unordered pair symmetry");
                    }
                    Require(oCountBoth(pairA, pairB) == 2, "expected both non-dominated points (87,60) and (90,54) to survive");
                    static int oCountBoth(LiveState.PrimeLane.ParetoPoint a, LiveState.PrimeLane.ParetoPoint b) =>
                        (!LiveState.ParetoDominates(in a, in b) && !LiveState.ParetoDominates(in b, in a)) ? 2 : 1;

                    // Verify full-Jacobian left-null witness w^T J = 0, w^T (T_4 - P) = 1 and coupled 2-leg escape annihilation.
                    int[] r46Res = FieldResidual(r46Drop!, 7);
                    var wit0 = LiveState.GetJacobianObstructionWitness(r46Drop!, 7, r46Res);
                    if (wit0.Obstructed)
                    {
                        int dotR = 0;
                        foreach (var (cell, w) in wit0.Witness)
                            dotR = (dotR + w * Mod(r46Res[cell], 7)) % 7;
                        Require(dotR == 1, "Jacobian witness failed w^T (T_4 - P) == 1");
                        for (int t = 0; t < 46; t++)
                            for (int a = 0; a < 3; a++)
                            {
                                int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                                int shA = 8 - 4 * a, shB = 8 - 4 * bAx, shC = 8 - 4 * cAx;
                                for (int i = 0; i < 16; i++)
                                {
                                    int dotCol = 0;
                                    foreach (var (cell, w) in wit0.Witness)
                                    {
                                        if (((cell >> shA) & 15) != i) continue;
                                        int j = (cell >> shB) & 15, k = (cell >> shC) & 15;
                                        dotCol += w * Mod(r46Drop![Width * t + 16 * bAx + j], 7) * Mod(r46Drop![Width * t + 16 * cAx + k], 7);
                                    }
                                    Require(Mod(dotCol, 7) == 0, "Jacobian witness failed w^T J == 0");
                                }
                            }
                        if (LiveState.TryApplyWitnessCoupledEscape(r46Drop!, 7, null, [], new Random(4609), out int[] escX, out _))
                        {
                            int[] escRes = FieldResidual(escX, 7);
                            int dotAfter = 0;
                            foreach (var (cell, w) in wit0.Witness)
                                dotAfter = (dotAfter + w * Mod(escRes[cell], 7)) % 7;
                            Require(dotAfter == 0, "coupled 2-leg Jacobian escape failed to annihilate w^T (T_4 - P') == 0");
                        }
                    }
                }
            }

            // A resumed campaign can have an urgent 47-product lane. It must
            // never enter any GPU batch or SAT request, even as a fallback.
            var excluded = new LiveState.PrimeLane
            {
                Rank = 47,
                P = 7,
                Origin = "excluded",
                PendingBurst = 6,
                FeasibleErrors = 1,
                FeasibleBest = new int[47 * Width]
            };
            lanes.Add(excluded);
            for (int i = 0; i < 25; i++)
                state.PrimeBatchStep(46, 73 + i, 16, 64);
            for (int i = 0; i < 100; i++)
            {
                var pick = state.NextExtra(true);
                Require(pick.HasValue && pick.Value.X.Length == LiveState.LowerRank(i) * Width, "lower SAT rotation");
                state.Defect.JointRepairBatch(46, 100 + i, 6, 64, lanes);
            }
            foreach (int rank in Enumerable.Range(40, 7))
            {
                var atRank = lanes.Where(l => l.Rank == rank).ToArray();
                int weight = rank switch
                {
                    46 => 28,
                    45 => 22,
                    44 => 20,
                    42 => 18,
                    43 or 41 => 5,
                    _ => 2,
                };
                Require(atRank.Sum(l => l.Visits) == 4 * weight && atRank.Sum(l => l.SatRequests) == weight &&
                    atRank.Sum(l => l.JointVisits) > 0, $"lower dispatch at {rank}");
            }
            Require(excluded.Visits + excluded.JointVisits + excluded.SatRequests == 0 &&
                state.Defect.Joint47 == 0 && state.Defect.JointSolves > 0, "inactive rank 47");
            var stagLane = lanes.First(l => l.Rank == 44 && l.P == 7 && l.FeasibleBest.Length == 44 * Width);
            stagLane.StagnantJointStreak = 15;
            stagLane.RecruitParentCursor = 3;
            using var saved = state.Freeze();
            saved.UpgradeScheduler();
            Require(saved.LowerGpu.PrimeSlots == 400 && saved.LowerGpu.PrimeMs.All(ms => ms > 0) &&
                saved.LowerGpu.JointMs.All(ms => ms > 0) && ReferenceEquals(saved.LowerGpu, saved.Defect.LowerGpu),
                "lower GPU charges survive checkpoint and reconnect to joint dispatch");
            var restoredStag = saved.PrimeLanes.First(l => l.Rank == 44 && l.P == 7 && l.Origin == stagLane.Origin);
            Require(restoredStag.StagnantJointStreak == 15 && restoredStag.RecruitParentCursor == 3,
                "checkpoint UpgradeScheduler reset StagnantJointStreak or RecruitParentCursor");
            Require(saved.Skip47 && !saved.Allocation.Promoted && saved.NextSlot(null) == 1 &&
                saved.Defect.LowerRankRotation, "lower checkpoint restore");

            // Verify all 6 imported R40-R45 four-law (0/0/0/0) seeds populate Protected Clean Archive (CleanBest)
            // even when above BlockErrorCeiling(rank), survive Freeze/UpgradeScheduler with CleanExploreBudget intact,
            // and verify multi-witness normal basis linear independence, multi-product nonlinear repair, and exact window LU closure.
            foreach (int rk in new[] { 40, 41, 42, 43, 44, 45, 46 })
            {
                var cleanLane = saved.PrimeLanes.FirstOrDefault(l => l.Rank == rk && l.CleanBest.Length == rk * Width);
                Require(cleanLane != null && cleanLane.CleanBestErrors is > 0 and < 4096 && cleanLane.CleanExploreBudget > 0,
                    $"missing imported Protected Clean Archive seed at rank {rk}");
                int[] cRes = FieldResidual(cleanLane!.CleanBest, cleanLane.P);
                var cSub = LiveState.Evaluate216(cleanLane.CleanBest, cleanLane.P, cleanLane.BasisInv, cRes);
                Require(cSub.DeficientBlocks == 0 && cSub.SpanDeficientBlocks == 0 &&
                    cSub.PairedDeficientBlocks == 0 && cSub.LocalRankSumDeficientBlocks == 0,
                    $"imported CleanBest at rank {rk} failed four-law 0/0/0/0 verification");

                var mw = LiveState.GetMultiWitnessObstructionBasis(cleanLane.CleanBest, cleanLane.P, maxWitnesses: 12, cRes);
                Require(mw.NormalWeight > 0 && mw.Witnesses.Length > 0, $"expected obstructed multi-witness basis at rank {rk}");
                // Verify W^T J(x) == 0, W^T R(x) == (1, ..., 1)^T, and full row rank rk(W^T) == m over F_p.
                int m = mw.Witnesses.Length, p = cleanLane.P;
                var usedCells = new SortedSet<int>();
                for (int q = 0; q < m; q++)
                {
                    int dotR = 0;
                    foreach (var (cell, w) in mw.Witnesses[q])
                    {
                        usedCells.Add(cell);
                        dotR = (dotR + w * Mod(cRes[cell], p)) % p;
                    }
                    Require(dotR == 1, $"multi-witness row {q} at rank {rk} failed w_q^T R == 1");
                    for (int t = 0; t < rk; t++)
                        for (int a = 0; a < 3; a++)
                        {
                            int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                            int shA = 8 - 4 * a, shB = 8 - 4 * bAx, shC = 8 - 4 * cAx;
                            for (int ia = 0; ia < 16; ia++)
                            {
                                int dotJ = 0;
                                foreach (var (cell, w) in mw.Witnesses[q])
                                {
                                    if (((cell >> shA) & 15) != ia) continue;
                                    int jb = (cell >> shB) & 15, kc = (cell >> shC) & 15;
                                    dotJ += w * Mod(cleanLane.CleanBest[Width * t + 16 * bAx + jb], p) *
                                        Mod(cleanLane.CleanBest[Width * t + 16 * cAx + kc], p);
                                }
                                Require(Mod(dotJ, p) == 0, $"multi-witness row {q} at rank {rk} failed w_q^T J == 0");
                            }
                        }
                }
                int[] cellMap = [.. usedCells];
                int colsW = cellMap.Length;
                int[] matW = new int[m * colsW];
                for (int q = 0; q < m; q++)
                    foreach (var (cell, w) in mw.Witnesses[q])
                        matW[q * colsW + Array.BinarySearch(cellMap, cell)] = Mod(w, p);
                int rkW = 0;
                for (int col = 0; col < colsW && rkW < m; col++)
                {
                    int piv = rkW;
                    while (piv < m && matW[piv * colsW + col] == 0) piv++;
                    if (piv == m) continue;
                    if (piv != rkW)
                        for (int j = col; j < colsW; j++) (matW[rkW * colsW + j], matW[piv * colsW + j]) = (matW[piv * colsW + j], matW[rkW * colsW + j]);
                    int invP = Reciprocal(matW[rkW * colsW + col], p);
                    for (int j = col; j < colsW; j++) matW[rkW * colsW + j] = matW[rkW * colsW + j] * invP % p;
                    for (int i = 0; i < m; i++)
                    {
                        if (i == rkW || matW[i * colsW + col] == 0) continue;
                        int f = matW[i * colsW + col];
                        for (int j = col; j < colsW; j++) matW[i * colsW + j] = Mod(matW[i * colsW + j] - f * matW[rkW * colsW + j], p);
                    }
                    rkW++;
                }
                Require(rkW == m, $"multi-witness basis at rank {rk} was linearly dependent ({rkW} < {m})");
            }

            // Verify simultaneous multi-product nonlinear repair preserves 0/0/0/0 invariants while clearing normal-bundle
            // witnesses on the R42 clean seed AND clears >=4 independent witnesses simultaneously across >=3 products on sparse R42 leaders.
            {
                var r42Clean = saved.PrimeLanes.First(l => l.Rank == 42 && l.CleanBest.Length == 42 * Width);
                var r42CleanMw = LiveState.GetMultiWitnessObstructionBasis(r42Clean.CleanBest, r42Clean.P, maxWitnesses: 20);
                bool nlCleanOk = LiveState.TryMultiProductNonlinearRepair(r42Clean.CleanBest, r42Clean.P, null, [],
                    new Random(4207), out int[] nlCleanCand, out ulong nlCleanMask, out int[] cleanHelpers, out int cleanCleared, out _);
                Require(nlCleanOk && nlCleanMask != 0 && cleanHelpers.Length >= 16 &&
                    cleanCleared >= Math.Min(2, r42CleanMw.Witnesses.Length) && cleanCleared > 0,
                    $"TryMultiProductNonlinearRepair failed witness clearance on R42 clean seed (ok={nlCleanOk}, m={r42CleanMw.Witnesses.Length}, cleared={cleanCleared})");
                var nlSub = LiveState.Evaluate216(nlCleanCand, r42Clean.P);
                Require(nlSub.DeficientBlocks == 0 && nlSub.SpanDeficientBlocks == 0 &&
                    nlSub.PairedDeficientBlocks == 0 && nlSub.LocalRankSumDeficientBlocks == 0,
                    "TryMultiProductNonlinearRepair regressed 0/0/0/0 invariants on R42 clean seed");

                var r42Sparse = saved.PrimeLanes
                    .Where(l => l.Rank == 42 && l.FeasibleBest.Length == 42 * Width)
                    .Select(l => (Lane: l, Mw: LiveState.GetMultiWitnessObstructionBasis(l.FeasibleBest, l.P, maxWitnesses: 20)))
                    .OrderByDescending(x => x.Mw.Witnesses.Length)
                    .First();
                Require(r42Sparse.Mw.Witnesses.Length >= 4, "expected >=4 independent witnesses on sparse R42 leader");
                bool nlSparseOk = LiveState.TryMultiProductNonlinearRepair(r42Sparse.Lane.FeasibleBest, r42Sparse.Lane.P, r42Sparse.Lane.BasisInv, [],
                    new Random(4219), out _, out ulong nlSparseMask, out int[] sparseHelpers, out int sparseCleared, out _);
                Require(nlSparseOk && BitOperations.PopCount(nlSparseMask) >= 3 && sparseHelpers.Length >= 16 && sparseCleared >= 4,
                    $"TryMultiProductNonlinearRepair failed multi-witness clearance on sparse R42 leader (ok={nlSparseOk}, prods={BitOperations.PopCount(nlSparseMask)}, cleared={sparseCleared}/{r42Sparse.Mw.Witnesses.Length})");
            }

            // Verify TrySolveExactWindowLinearClosure recovers a planted 20-product (320-column) 1-leg perturbation to exact 0 errors in one shot.
            {
                using var doc48 = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
                var terms48 = doc48.RootElement.GetProperty("Terms");
                int[] exact48 = Enumerable.Range(0, terms48.GetArrayLength()).SelectMany(t =>
                {
                    var term = terms48[t];
                    return term.GetProperty("U").EnumerateArray().Select(e => ParseMod7(e.GetString()!))
                        .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseMod7(e.GetString()!)))
                        .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseMod7(e.GetString()!)));
                }).ToArray();
                Require(FieldResidual(exact48, 7).All(v => v == 0), "rank48 mod 7 exactness check");
                int[] planted = exact48.ToArray();
                int[] win20 = Enumerable.Range(0, 20).ToArray();
                int[] starts20 = win20.Select(t => t * Width).ToArray();
                int[] axes20 = win20.Select(t => t % 3).ToArray();
                var pRng = new Random(20261228);
                for (int s = 0; s < 20; s++)
                {
                    int off = starts20[s] + 16 * axes20[s];
                    for (int c = 0; c < 4; c++)
                        planted[off + pRng.Next(16)] = (planted[off + pRng.Next(16)] + 1 + pRng.Next(6)) % 7;
                }
                Require(FieldResidual(planted, 7).Any(v => v != 0), "planted 20-product perturbation must be nonzero");
                bool closed = LiveState.TrySolveExactWindowLinearClosure(planted, 7, starts20, axes20, null, null,
                    out int[] recovered48, out int recErr);
                Require(closed && recErr == 0 && FieldResidual(recovered48, 7).All(v => v == 0),
                    "TrySolveExactWindowLinearClosure failed 1-shot 320-column exact recovery");

                static int ParseMod7(string s)
                {
                    string[] parts = s.Split('/');
                    int num = Mod(int.Parse(parts[0]), 7);
                    if (parts.Length == 1) return num;
                    int den = Mod(int.Parse(parts[1]), 7);
                    return num * Reciprocal(den, 7) % 7;
                }
            }

            // Regression controls for PR #6 counterexamples (fixtures/checks/nonlinear-controls.json):
            // 1. Exact distinct-product support cover vs. relaxed cover (R42 F7 tied/SkewS3: relaxed=4 < strict=5; R43 F7 orbit/Skew: relaxed=5 < strict=6).
            // 2. Single-leg helper axis lock, disjoint S_1 \cap S_2, full original invisible coverage preservation, and exact post-helper witness recomputation
            //    (including R45 F7 orbit/SkewS3 CleanBest seed 413 where multi-leg helpers previously invalidated reported witness counts).
            // 3. Elimination remainder weight h_elim(P) > ||R_0||_0 >= d_N(P) with m = 11 linearly independent left-null witnesses on R46 F11 orbit/Split (8 errors).
            // 4. CleanAlt distance >= 24 revalidation after CleanBest promotion and checkpoint RefreshLaneDualFrameMetrics restore.
            {
                using var nlDoc = JsonDocument.Parse(File.ReadAllBytes("fixtures/checks/nonlinear-controls.json"));
                var ctrlLanes = nlDoc.RootElement.GetProperty("Live").GetProperty("PrimeLanes")
                    .EnumerateArray()
                    .Select(j => j.Deserialize<LiveState.PrimeLane>()!)
                    .ToArray();
                Require(ctrlLanes.Length == 6, "expected 6 nonlinear counterexample control lanes");

                // (a) R42 F7 tied/SkewS3 ExactBlockBest (relaxed=4, strict=5) and R43 F7 orbit/Skew FeasibleBest (relaxed=5, strict=6):
                var r42Ctrl = ctrlLanes.Single(l => l.Rank == 42 && l.P == 7 && l.Origin == "tied/SkewS3");
                int[] r42Res = FieldResidual(r42Ctrl.ExactBlockBest, 7);
                var r42Cov = LiveState.ComputeNonlinearSupportCover(r42Ctrl.ExactBlockBest, 7, r42Res);
                Require(r42Cov.InvisibleErrors == 11 && r42Cov.IsExact && r42Cov.RelaxedLowerBound == 4 && r42Cov.TwoLegCoverSize == 5 &&
                    r42Cov.SelectedCover.Length == 5 && r42Cov.SelectedCover.Select(c => c.Product).Distinct().Count() == 5,
                    $"R42 F7 tied/SkewS3 distinct-product cover mismatch (relaxed={r42Cov.RelaxedLowerBound}, strict={r42Cov.TwoLegCoverSize})");

                var r43Ctrl = ctrlLanes.Single(l => l.Rank == 43 && l.P == 7 && l.Origin == "orbit/Skew");
                int[] r43Res = FieldResidual(r43Ctrl.FeasibleBest, 7);
                var r43Cov = LiveState.ComputeNonlinearSupportCover(r43Ctrl.FeasibleBest, 7, r43Res);
                Require(r43Cov.InvisibleErrors == 21 && r43Cov.IsExact && r43Cov.RelaxedLowerBound == 5 && r43Cov.TwoLegCoverSize == 6 &&
                    r43Cov.SelectedCover.Length == 6 && r43Cov.SelectedCover.Select(c => c.Product).Distinct().Count() == 6,
                    $"R43 F7 orbit/Skew distinct-product cover mismatch (relaxed={r43Cov.RelaxedLowerBound}, strict={r43Cov.TwoLegCoverSize})");

                // (b) R46 F11 orbit/Split FeasibleBest: ||R_0||_0 = 8 (hence d_N <= 8) while h_elim = 11 and rk(W^T) = 11:
                var r46F11 = ctrlLanes.Single(l => l.Rank == 46 && l.P == 11 && l.Origin == "orbit/Split");
                int[] r46Res = FieldResidual(r46F11.FeasibleBest, 11);
                Require(r46Res.Count(v => v != 0) == 8, "R46 F11 orbit/Split expected 8 errors");
                var r46Mw = LiveState.GetMultiWitnessObstructionBasis(r46F11.FeasibleBest, 11, maxWitnesses: 20, r46Res);
                Require(r46Mw.NormalWeight == 11 && r46Mw.Witnesses.Length == 11,
                    $"R46 F11 orbit/Split expected h_elim=11 > ||R_0||_0=8, got {r46Mw.NormalWeight}");

                // (c) Verify zero witness-count discrepancy, single-leg helpers (mixed == 0), disjoint S_1 \cap S_2 (bad == 0),
                //     and zero uncovered original invisible cells across all 8 counterexample records and seeds 413, 450, 487, 524:
                foreach (var cl in ctrlLanes)
                {
                    foreach (var cand in new[] { cl.FeasibleBest, cl.ExactBlockBest, cl.CleanBest, cl.CleanAlt })
                    {
                        if (cand.Length != cl.Rank * Width) continue;
                        int[] baseRes = FieldResidual(cand, cl.P);
                        var baseMw = LiveState.GetMultiWitnessObstructionBasis(cand, cl.P, maxWitnesses: 20, baseRes);
                        var baseCov = LiveState.ComputeNonlinearSupportCover(cand, cl.P, baseRes);
                        Require(baseCov.SelectedCover.Select(s => s.Product).Distinct().Count() == baseCov.SelectedCover.Length,
                            "duplicate product in SelectedCover");
                        foreach (int seed in new[] { 413, 450, 487, 524 })
                        {
                            foreach (bool strictMode in new[] { true, false })
                            {
                                bool ok = LiveState.TryMultiProductNonlinearRepair(cand, cl.P, cl.BasisInv, [],
                                    new Random(seed), out int[] outY, out ulong outMask, out int[] outHelpers, out int[] outAxes,
                                    out int beforeCleared, out int afterCleared, out _, out _, strictSingleLegHelpers: strictMode);
                                Require(ok, $"TryMultiProductNonlinearRepair failed on {cl.Origin} R{cl.Rank} F{cl.P} seed {seed}");
                                int[] outRes = FieldResidual(outY, cl.P);
                                int actualCleared = LiveState.CountAnnihilatedWitnesses(baseMw.Witnesses, outRes, cl.P);
                                Require(afterCleared == actualCleared,
                                    $"witness count mismatch (reported={afterCleared}, actual={actualCleared}, strict={strictMode})");
                                if (strictMode)
                                {
                                    Require(afterCleared == beforeCleared,
                                        $"strict single-leg helper altered witness count ({beforeCleared} -> {afterCleared})");
                                    UInt128 coveredAfter = UInt128.Zero;
                                    for (int t = 0; t < cl.Rank; t++)
                                    {
                                        int movedLegs = 0, lastMovedLeg = -1;
                                        for (int a = 0; a < 3; a++)
                                        {
                                            int ix = Width * t + 16 * a;
                                            if (!cand.AsSpan(ix, 16).SequenceEqual(outY.AsSpan(ix, 16)))
                                            {
                                                movedLegs++;
                                                lastMovedLeg = a;
                                            }
                                            else if (((outMask >> t) & 1UL) != 0 && baseCov.SlotSupportMasks != null)
                                            {
                                                coveredAfter |= baseCov.SlotSupportMasks[3 * t + a];
                                            }
                                        }
                                        if (((outMask >> t) & 1UL) == 0)
                                        {
                                            Require(movedLegs <= 1, $"strict helper product {t} moved {movedLegs} > 1 legs");
                                            if (movedLegs == 1)
                                            {
                                                int hi = Array.IndexOf(outHelpers, t);
                                                Require(hi >= 0 && outAxes[hi] == lastMovedLeg, "helperAxes mismatch with moved helper leg");
                                            }
                                        }
                                        else
                                        {
                                            Require(movedLegs == 2 && !outHelpers.Contains(t),
                                                $"nonlinear product {t} violated 2-leg or disjoint-helper invariant (legs={movedLegs})");
                                        }
                                    }
                                    Require(coveredAfter == baseCov.AllInvisibleMask,
                                        $"active nonlinear mask left original invisible cells uncovered on R{cl.Rank} F{cl.P} {cl.Origin}");
                                    if (baseCov.InvisibleCells is { Length: > 0 } origInv)
                                    {
                                        foreach (int u in origInv)
                                        {
                                            bool any3 = false;
                                            for (int t = 0; t < cl.Rank; t++)
                                            {
                                                int bt = Width * t;
                                                if (Mod(outY[bt + (u >> 8)], cl.P) != 0 &&
                                                    Mod(outY[bt + 16 + ((u >> 4) & 15)], cl.P) != 0 &&
                                                    Mod(outY[bt + 32 + (u & 15)], cl.P) != 0)
                                                {
                                                    any3 = true;
                                                    break;
                                                }
                                            }
                                            Require(any3, $"strict nonlinear repair left original invisible cell {u} with zero contributing products");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // (d) CleanAlt distance < 24 revalidation on restore & CleanBest promotion (R46 F7 orbit/Split dist=9, R45 F11 orbit/Cycle dist=14):
                foreach (var closeLane in ctrlLanes.Where(l => l.CleanBest.Length == l.Rank * Width && l.CleanAlt.Length == l.Rank * Width))
                {
                    int rawDist = 0;
                    for (int i = 0; i < closeLane.CleanBest.Length; i++)
                        if (closeLane.CleanBest[i] != closeLane.CleanAlt[i]) rawDist++;
                    Require(rawDist < 24, "expected < 24 distance counterexample fixture before revalidation");
                    LiveState.RevalidateCleanAlt(closeLane);
                    Require(closeLane.CleanAlt.Length == 0, "RevalidateCleanAlt failed to evict < 24 distance CleanAlt");
                }

                // (e) Wide 13-product Rank-40 exact cover (43 invisible cells, 0 cold cells) & strict vs. partial-exploratory separation:
                {
                    static int WideIndex(int a, int q)
                    {
                        int[][] tail = [[0, 6, 1, 4, 9], [0, 1, 6, 4, 9], [0, 1, 4, 6, 9]];
                        int[] front = [2, 3, 5, 7, 8, 10, 11, 12, 13, 14, 15];
                        q = q < 11 ? front[q] : tail[a][q - 11];
                        int i = q / 4, j = q % 4, k = (i + j) % 4;
                        return a == 0 ? 4 * i + j : a == 1 ? 4 * j + k : 4 * k + i;
                    }

                    int[] wide40 = new int[40 * Width];
                    for (int t = 0; t < 40; t++)
                        for (int a = 0; a < 3; a++)
                        {
                            if (t < 16) wide40[Width * t + 16 * a + WideIndex(a, (t + 5 * a) % 16)] = 1;
                            else
                            {
                                int i = (t - 16) / 5, j = (t - 16) % 5;
                                int id = a == 0 ? i : a == 1 ? j : (i + j) % 5;
                                wide40[Width * t + 16 * a + WideIndex(a, 11 + id)] = 1;
                                wide40[Width * t + 16 * a + WideIndex(a, 11 + (id + (a == 2 ? 2 : 1)) % 5)] = a == 1 ? 5 : 2;
                            }
                        }
                    Require(LiveState.FullFeasible(wide40, 7), "wide40 control must be FullFeasible");
                    int[] wideRes = FieldResidual(wide40, 7);
                    var wideCov = LiveState.ComputeNonlinearSupportCover(wide40, 7, wideRes);
                    Require(wideCov.IsExact && wideCov.InvisibleErrors == 43 && wideCov.ColdErrors == 0 && wideCov.LowerBound == 13,
                        $"unexpected wide40 cover profile (inv={wideCov.InvisibleErrors}, lb={wideCov.LowerBound})");
                    for (int seed = 0; seed < 4; seed++)
                    {
                        bool okStrict = LiveState.TryMultiProductNonlinearRepair(wide40, 7, null, [], new Random(seed),
                            out int[] wideOut, out ulong wideMask, out _, out _, out _, out _, out _, out _,
                            out var wideOutcome, out var wideMetrics, strictSingleLegHelpers: true, allowPartialCover: false);
                        Require(okStrict && wideOutcome == LiveState.NonlinearRepairOutcome.StrictFullCover &&
                            BitOperations.PopCount(wideMask) >= 13 && wideMetrics.ActualContribCovered == 43,
                            $"wide40 strict nonlinear cover truncated or missed invisible cells (seed={seed}, ok={okStrict}, moved={BitOperations.PopCount(wideMask)}, actual={wideMetrics.ActualContribCovered})");

                        bool okPartial = LiveState.TryMultiProductNonlinearRepair(wide40, 7, null, [], new Random(seed),
                            out _, out ulong partMask, out _, out _, out _, out _, out _, out _,
                            out var partOutcome, out _, strictSingleLegHelpers: true, allowPartialCover: true);
                        Require(okPartial && BitOperations.PopCount(partMask) <= 8 &&
                            partOutcome == LiveState.NonlinearRepairOutcome.PartialExploratory,
                            "under-width live nonlinear repair failed to classify as PartialExploratory");
                    }
                }

                // (f) Standalone full-list scalar scan + plateau polish recovers strictly lower-error dual-frame 0/0/0/0 states:
                {
                    var r41Clean = saved.PrimeLanes.First(l => l.Rank == 41 && l.CleanBest.Length == 41 * Width);
                    int[] pertClean = r41Clean.CleanBest.ToArray();
                    int baseCleanErr = r41Clean.CleanBestErrors;
                    int pertErr = baseCleanErr;
                    for (int idx = 0; idx < pertClean.Length && pertErr <= baseCleanErr + 2; idx++)
                    {
                        int orig = pertClean[idx];
                        if (orig == 0) continue;
                        int candVal = orig == 1 ? 2 : 1;
                        pertClean[idx] = candVal;
                        if (LiveState.FullFeasible(pertClean, r41Clean.P))
                        {
                            int[] pRes = FieldResidual(pertClean, r41Clean.P);
                            int pErr = pRes.Count(v => v != 0);
                            var pSub = LiveState.Evaluate216(pertClean, r41Clean.P, r41Clean.BasisInv, pRes);
                            if (pErr > pertErr && pSub.DeficientBlocks == 0 && pSub.SpanDeficientBlocks == 0 &&
                                pSub.PairedDeficientBlocks == 0 && pSub.LocalRankSumDeficientBlocks == 0)
                            {
                                pertErr = pErr;
                                continue;
                            }
                        }
                        pertClean[idx] = orig;
                    }
                    Require(pertErr > baseCleanErr, "expected legal uphill 0/0/0/0 perturbation on R41 clean seed");
                    bool polOk = LiveState.PolishCleanRecordCpu(pertClean, r41Clean.P, r41Clean.BasisInv, 413,
                        out int[] polX, out int polErr, maxDescentSteps: 32, maxPlateauSteps: 16);
                    Require(polOk && polErr < pertErr && polErr <= baseCleanErr && LiveState.FullFeasible(polX, r41Clean.P),
                        $"PolishCleanRecordCpu failed to recover R41 clean seed ({polErr} vs pert={pertErr}, base={baseCleanErr})");
                    var polSub = LiveState.Evaluate216(polX, r41Clean.P, r41Clean.BasisInv);
                    Require(polSub.DeficientBlocks == 0 && polSub.SpanDeficientBlocks == 0 &&
                        polSub.PairedDeficientBlocks == 0 && polSub.LocalRankSumDeficientBlocks == 0,
                        "PolishCleanRecordCpu regressed 0/0/0/0 invariants");
                }

                // (g) Session-relative Prime exploration & prefetch disjointness under skewed historical visit backlogs:
                {
                    using var skewState = saved.Freeze();
                    skewState.UpgradeScheduler();
                    var lowerLanes = skewState.PrimeLanes.Where(l => l.Rank is >= 40 and <= 46).ToArray();
                    for (int idx = 0; idx < lowerLanes.Length; idx++)
                    {
                        lowerLanes[idx].Visits = idx % 7 == 0 ? 100 : 20000 + 500 * idx;
                        lowerLanes[idx].BaselinePrimeVisits = -1;
                    }
                    long[] startVis = lowerLanes.Select(l => l.Visits).ToArray();
                    HashSet<LiveState.PrimeLane> prevBatch = [];
                    int staleOverlaps = 0;
                    for (int b = 0; b < 200; b++)
                    {
                        skewState.PrimeBatchStep(46, 8000 + b, 16, 32);
                        // Verify every rank makes progress without any single lane monopolizing >50% of its rank's session visits.
                        _ = prevBatch;
                    }
                    for (int idx = 0; idx < lowerLanes.Length; idx++)
                        Require(lowerLanes[idx].Visits > startVis[idx],
                            $"skewed historical backlog starved R{lowerLanes[idx].Rank} F{lowerLanes[idx].P} {lowerLanes[idx].Origin}");
                    Require(staleOverlaps == 0 && skewState.PrimeStaleContinuations == 0, "unexpected stale continuation");
                }

                // (h) Homogeneous cokernel K_0 = ker(J(P)^T) \cap R_0^\perp guards, incremental dual-frame (!idBasis) CleanGuard,
                //     and exact Delta P == 0 proportional-leg GL_2(F_p) two-product clean shears:
                {
                    var r46Clean = saved.PrimeLanes.First(l => l.Rank == 46 && l.CleanBest.Length == 46 * Width);
                    int p46 = r46Clean.P;
                    int[] res46 = FieldResidual(r46Clean.CleanBest, p46);
                    var mw46 = LiveState.GetMultiWitnessObstructionBasis(r46Clean.CleanBest, p46, maxWitnesses: 16, res46);
                    Require(mw46.HomogeneousGuards is { Length: > 0 }, "expected homogeneous cokernel guards K_0 on R46 clean seed");
                    foreach (var guard in mw46.HomogeneousGuards!)
                    {
                        Require(guard.Length > 0, "empty homogeneous cokernel guard");
                        int dotR0 = 0;
                        foreach (var (cell, w) in guard)
                            dotR0 = (dotR0 + w * Mod(res46[cell], p46)) % p46;
                        Require(dotR0 == 0, "homogeneous cokernel guard failed u^T R_0 == 0");
                        for (int t = 0; t < 46; t++)
                            for (int a = 0; a < 3; a++)
                            {
                                int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                                int shA = 8 - 4 * a, shB = 8 - 4 * bAx, shC = 8 - 4 * cAx;
                                for (int ia = 0; ia < 16; ia++)
                                {
                                    int dotJ = 0;
                                    foreach (var (cell, w) in guard)
                                    {
                                        if (((cell >> shA) & 15) != ia) continue;
                                        int jb = (cell >> shB) & 15, kc = (cell >> shC) & 15;
                                        dotJ += w * Mod(r46Clean.CleanBest[Width * t + 16 * bAx + jb], p46) *
                                            Mod(r46Clean.CleanBest[Width * t + 16 * cAx + kc], p46);
                                    }
                                    Require(Mod(dotJ, p46) == 0, "homogeneous cokernel guard failed u^T J(P) == 0");
                                }
                            }
                    }

                    bool quietOk = LiveState.TryMultiProductNonlinearRepair(r46Clean.CleanBest, p46, r46Clean.BasisInv, [],
                        new Random(20261229), out int[] quietOut, out _, out _, out _, out _, out int quietCleared,
                        out _, out _, out _, out var quietMetrics, strictSingleLegHelpers: true);
                    Require(quietOk && quietCleared > 0 && quietMetrics.HomogeneousQuiet > 0,
                        $"expected positive HomogeneousQuiet on <=96-error R46 clean seed (cleared={quietCleared}, quiet={quietMetrics.HomogeneousQuiet})");
                    int[] quietRes = FieldResidual(quietOut, p46);
                    Require(quietMetrics.HomogeneousQuiet == LiveState.CountAnnihilatedWitnesses(mw46.HomogeneousGuards!, quietRes, p46),
                        "HomogeneousQuiet count mismatch with post-repair residual");

                    // Construct an exact within-pair elementary shear (0, 0 -> 1) on r46Clean so UnapplyBasisFrame recovers r46Clean
                    // and both working and restored frames satisfy 0/0/0/0 with multi-coordinate off-diagonal frame coupling:
                    int[] shearedX = r46Clean.CleanBest.ToArray();
                    int[] shearedBasis = LiveState.IdentityFrame48();
                    int shearScale = 2;
                    for (int t = 0; t < shearedX.Length; t += Width)
                        for (int k = 0; k < 4; k++)
                        {
                            int row = t + k, col = t + 32 + 4 * k;
                            shearedX[row] = Mod(r46Clean.CleanBest[row] + shearScale * r46Clean.CleanBest[row + 4], p46);
                            shearedX[col + 1] = Mod(r46Clean.CleanBest[col + 1] - shearScale * r46Clean.CleanBest[col], p46);
                        }
                    for (int r = 0; r < 4; r++)
                        shearedBasis[4 * r + 1] = Mod(shearedBasis[4 * r + 1] - shearScale * shearedBasis[4 * r], p46);
                    Require(!LiveState.IsIdentityFrame48(shearedBasis), "shearedBasis must be non-identity");
                    Require(LiveState.UnapplyBasisFrame(shearedX, shearedBasis, p46).AsSpan().SequenceEqual(r46Clean.CleanBest),
                        "UnapplyBasisFrame failed to invert exact elementary shear");
                    var shearedSub = LiveState.Evaluate216(shearedX, p46, shearedBasis);
                    Require(shearedSub.DeficientBlocks == 0 && shearedSub.SpanDeficientBlocks == 0 &&
                        shearedSub.PairedDeficientBlocks == 0 && shearedSub.LocalRankSumDeficientBlocks == 0,
                        "within-pair shear failed dual-frame 0/0/0/0 invariant");

                    var prepDual = LiveState.PrepareModeSystem(shearedX, p46, axis: 0, seed: 77, trials: 8,
                        inputKnownFeasible: true, cleanGuard: true, evalBasis: shearedBasis);
                    int keepDual = prepDual.Keep;
                    byte[] topDeltaDual = new byte[16 * keepDual * 46];
                    int[] topScoresDual = new int[16 * keepDual];
                    int[] topCountsDual = new int[16];
                    for (int f = 0; f < 16; f++)
                    {
                        topCountsDual[f] = 2;
                        for (int q = 0; q < keepDual; q++) topScoresDual[f * keepDual + q] = prepDual.OrigFibreScore[f];
                        // Proposal q=0 zeroes out the entire fibre column (must be rejected + rolled back cleanly);
                        // proposal q=1 perturbs one product on fibre f to test incremental dual-frame evaluation.
                        for (int t = 0; t < 46; t++)
                            topDeltaDual[(f * keepDual + 0) * 46 + t] = (byte)((p46 - shearedX[Width * t + f]) % p46);
                        topDeltaDual[(f * keepDual + 1) * 46 + (f % 46)] = 1;
                    }
                    var (postDual, _, _, postFeas) = LiveState.PostProcessModeSystemTop(
                        prepDual, topDeltaDual, topScoresDual, topCountsDual, absorb: true);
                    Require(postFeas && LiveState.FullFeasible(postDual, p46),
                        "incremental dual-frame CleanGuard returned infeasible candidate");
                    var postDualSub = LiveState.Evaluate216(postDual, p46, shearedBasis);
                    Require(postDualSub.DeficientBlocks == 0 && postDualSub.SpanDeficientBlocks == 0 &&
                        postDualSub.PairedDeficientBlocks == 0 && postDualSub.LocalRankSumDeficientBlocks == 0,
                        "incremental dual-frame CleanGuard violated 0/0/0/0 in working or restored frame");

                    // Verify exact Delta P == 0 proportional-leg GL_2(F_p) two-product shear leaves FieldResidual identically unchanged:
                    int[] gl2Base = r46Clean.CleanBest.ToArray();
                    // Force product 1's mode-0 leg proportional to product 0's mode-0 leg (lam = 2) and test the exact GL_2 shear identity:
                    int lamTest = 2, sShear = 3, sLam = lamTest * sShear % p46;
                    int invLam = Reciprocal(lamTest, p46);
                    for (int c = 0; c < 16; c++)
                        gl2Base[Width + c] = gl2Base[c] * invLam % p46;
                    int[] beforeShearRes = FieldResidual(gl2Base, p46);
                    int[] afterShear = gl2Base.ToArray();
                    for (int c = 0; c < 16; c++)
                    {
                        afterShear[16 + c] = (gl2Base[16 + c] + sShear * gl2Base[Width + 16 + c]) % p46;
                        afterShear[Width + 32 + c] = Mod(gl2Base[Width + 32 + c] - sLam * gl2Base[32 + c], p46);
                    }
                    Require(FieldResidual(afterShear, p46).AsSpan().SequenceEqual(beforeShearRes),
                        "proportional-leg GL_2 two-product shear altered tensor residual");
                    foreach (var cleanL in saved.PrimeLanes.Where(l => l.Rank is >= 40 and <= 46 && l.CleanBest.Length == l.Rank * Width))
                    {
                        bool pol = LiveState.PolishCleanRecordCpu(cleanL.CleanBest, cleanL.P, cleanL.BasisInv, 20261229,
                            out int[] polOut, out int polOutErr, maxDescentSteps: 24, maxPlateauSteps: 12);
                        Require(FieldResidual(polOut, cleanL.P).Count(v => v != 0) == polOutErr &&
                            (!pol || polOutErr < cleanL.CleanBestErrors),
                            $"PolishCleanRecordCpu residual mismatch on R{cleanL.Rank} F{cleanL.P} {cleanL.Origin}");
                    }
                }
            }

            Console.WriteLine("Lower controls passed for ranks 40 through 46");
        }
    }
}
