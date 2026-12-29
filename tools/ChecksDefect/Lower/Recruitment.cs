using System.Text.Json;
using static RankGpu;
using PrimeLane = RankGpu.LiveState.PrimeLane;

internal static partial class DefectChecks
{
    private static void CheckRecruitParentRotation(PrimeLane seed)
    {
        int[] baseline = seed.FeasibleBest;
        int[] Changed(int coordinate)
        {
            var factors = baseline.ToArray();
            factors[coordinate] = (factors[coordinate] + 1) % 7;
            return factors;
        }

        var parents = new[] { baseline, Changed(0), Changed(1), Changed(2), Changed(3) };
        int Errors(int index) => FieldResidual(parents[index], 7).Count(v => v != 0);
        var lane = new PrimeLane
        {
            P = 7,
            Rank = 44,
            Origin = "recruit-rot-control",
            FeasibleBest = parents[0],
            FeasibleErrors = Errors(0),
            BlockBest = parents[1],
            BlockBestErrors = Errors(1),
            ExactBlockBest = parents[2],
            ExactBlockBestErrors = Errors(2),
            CrossBest = parents[3],
            CrossBestErrors = Errors(3),
            RepairBest = parents[4],
            RepairErrors = Errors(4)
        };
        var seen = new HashSet<int>();
        for (int turn = 0; turn < parents.Length; turn++)
        {
            var (factors, _, _) = lane.SelectRecruitParentEntry(turn);
            int index = Array.FindIndex(parents, p => p.AsSpan().SequenceEqual(factors));
            Require(index >= 0 && seen.Add(index), $"invalid or repeated recruitment parent at turn {turn}");
        }
        Require(lane.SelectExactWidthIndex(0, 0, parentSpecificBound: 15) >= 1 &&
            lane.SelectExactWidthIndex(0, 0, parentSpecificBound: 17) >= 2,
            "parent-specific exact width failed to skip insufficient width buckets");
    }

    private static void CheckSpanRecruitment(PrimeLane seed)
    {
        // Every product is active in every block. A missing coordinate
        // forces a local span deficiency without an activity deficiency.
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
        Require(LiveState.TryCreateMultiBlockRecruitProposal(seed.FeasibleBest, 7, seed.BasisInv, 4402,
            out int[] multiFixed, out int[] multiTargets, out int[] multiKept, out _, out _, out int[] multiWin) &&
            multiTargets.Length >= 2 && multiWin.Length == 24 &&
            multiTargets.All(tb => LiveState.ActiveProductsOnBlock(multiFixed, tb) >= 7 &&
                LiveState.BlockHasFullLocalSpan(multiFixed, 7, tb)) &&
            LiveState.BlocksAreExact(multiFixed, 7, multiKept),
            "simultaneous multi-block recruitment proposal failed full target spans or exact-block preservation");
    }

    private static int[] LowerPartialDeletion()
    {
        using var partDoc = JsonDocument.Parse(File.ReadAllText("fixtures/partial.json"));
        var partTerms = partDoc.RootElement[0].GetProperty("terms");
        int[] part47 = new int[47 * Width];
        for (int t = 0; t < 47; t++)
            for (int a = 0; a < 3; a++)
                for (int c = 0; c < 16; c++)
                    part47[Width * t + 16 * a + c] = Mod(partTerms[t][a][c].GetInt32(), 7);
        // Keep a deletion with both protected exact blocks and repair targets.
        for (int term = 0; term < 47; term++)
        {
            int[] candidate = [.. part47.AsSpan(0, term * Width), .. part47.AsSpan((term + 1) * Width)];
            if (!LiveState.FullFeasible(candidate, 7))
                (candidate, _, _) = LiveState.AbsorbAndRefill(candidate, 7);
            if (!LiveState.FullFeasible(candidate, 7))
                continue;
            int[] residual = FieldResidual(candidate, 7);
            if (residual.Count(v => v != 0) > LiveState.CrossErrorCeiling(46))
                continue;
            var summary = LiveState.Evaluate216(candidate, 7, null, residual);
            if (summary.ExactBlocks >= 32 && summary.DeficientBlocks + summary.SpanDeficientBlocks >= 2)
                return candidate;
        }
        throw new InvalidDataException("Expected a feasible rank-46 deletion with exact and defective blocks.");
    }

    private static void CheckProtectedBlockLocks(int[] deletion)
    {
        Require(LiveState.TryCreateMultiBlockRecruitProposal(deletion, 7, null, 4601,
            out int[] proposal, out int[] targets, out int[] kept, out _, out ulong team, out int[] window) &&
            targets.Length >= 2 && kept.Length > 0 && LiveState.BlocksAreExact(proposal, 7, kept),
            "expected protected exact blocks on R46 multi-block recruitment proposal");
        var lockedTeamMap = LiveState.BuildLockedMultiBlockMask48([.. targets, .. kept]);
        var lockedExactMap = LiveState.BuildLockedMultiBlockMask48(kept);
        var locks = new int[]?[window.Length][];
        for (int w = 0; w < window.Length; w++)
            locks[w] = ((team >> window[w]) & 1UL) != 0 ? lockedTeamMap : lockedExactMap;

        // Every window slot must lock every coordinate of every protected exact block.
        foreach (int eb in kept)
            for (int a = 0; a < 3; a++)
                foreach (int c in LiveState.BlockCoords216[eb][a])
                    for (int w = 0; w < window.Length; w++)
                        Require(locks[w]![16 * a + c] is { Length: 0 },
                            "protected exact block coordinate left editable in multi-block window");

        // Replay must reject a single-coordinate change to a protected block on a team product.
        int protectedBlock = kept[0];
        int teamSlot = Enumerable.Range(0, window.Length).First(w => ((team >> window[w]) & 1UL) != 0);
        int advAxis = 2;
        int advCoord = LiveState.BlockCoords216[protectedBlock][advAxis][0];
        int[] recStarts = window.Select(t => t * Width).ToArray();
        int[] recAxes = Enumerable.Repeat(advAxis, window.Length).ToArray();
        bool[] hadSpan = targets.Select(tb => LiveState.BlockHasFullLocalSpan(proposal, 7, tb)).ToArray();
        Func<int[], bool> accept = cand =>
        {
            for (int ti = 0; ti < targets.Length; ti++)
            {
                if (LiveState.ActiveProductsOnBlock(cand, targets[ti]) < 7)
                    return false;
                if (hadSpan[ti] && !LiveState.BlockHasFullLocalSpan(cand, 7, targets[ti]))
                    return false;
            }
            return LiveState.BlocksAreExact(cand, 7, kept) && LiveState.FullFeasible(cand, 7);
        };
        var prepLocked = PrepareJoint(proposal, 7, recStarts, recAxes, null, 23, 64, blocks: locks,
            accept: accept, scoreCeiling: LiveState.BlockErrorCeiling(46));
        byte[] advDelta = new byte[window.Length * 16];
        advDelta[teamSlot * 16 + advCoord] = 1;
        int initErr = FieldResidual(proposal, 7).Count(v => v != 0);
        var (replayedLocked, _) = ReplayJointTop(prepLocked, advDelta, [initErr], 1);
        Require(replayedLocked.AsSpan().SequenceEqual(proposal) && LiveState.BlocksAreExact(replayedLocked, 7, kept),
            "locked PrepareJoint/ReplayJointTop failed to block protected exact-block mutation");

        // Verify the acceptance predicate independently of the coordinate locks.
        int[] broken = proposal.ToArray();
        int teamProd = window[teamSlot];
        // Activate the other legs so a change on the third leg affects the protected block.
        for (int oa = 0; oa < 2; oa++)
        {
            int cOa = LiveState.BlockCoords216[protectedBlock][oa][0];
            if (broken[Width * teamProd + 16 * oa + cOa] == 0)
                broken[Width * teamProd + 16 * oa + cOa] = 1;
        }
        if (!LiveState.BlocksAreExact(broken, 7, [protectedBlock]))
        {
            Require(!accept(broken), "broken protected block passed the acceptance check");
        }
        else
        {
            broken[Width * teamProd + 16 * advAxis + advCoord] = (broken[Width * teamProd + 16 * advAxis + advCoord] + 1) % 7;
            Require(!LiveState.BlocksAreExact(broken, 7, [protectedBlock]) && !accept(broken),
                "accept failed to reject broken protected exact block");
        }
    }

    private static void CheckOnePassDonors()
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
        // Make products 5..8 two-leg donors on block 0 (legs 0 and 1 nonzero, leg 2 zero).
        for (int t = 5; t < 9; t++)
        {
            donorTrap[Width * t + bc0[0][t % 4]] = 1;
            donorTrap[Width * t + 16 + bc0[1][(t + 1) % 4]] = 1;
        }
        int[] win12 = Enumerable.Range(0, 12).ToArray();
        int[] starts12 = win12.Select(t => t * Width).ToArray();
        int[] wrongAxes = Enumerable.Repeat(0, 12).ToArray(); // Editing leg 0 leaves leg 2 zero on donors 5..8.
        Require(!LiveState.CanCloseAll216InOnePass(donorTrap, 7, starts12, wrongAxes, null, out int obsWrong) && obsWrong > 0,
            "one-pass screen missed frozen third-leg donor obstruction");
        int[] guidedAxes = LiveState.SelectBlockAwareJointAxes(donorTrap, 7, win12, null, new Random(77));
        for (int t = 5; t < 9; t++)
            Require(guidedAxes[t] == 2, "SelectBlockAwareJointAxes failed to target missing leg 2 on 2-leg donor");
    }
}
