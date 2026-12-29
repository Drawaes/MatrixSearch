internal static partial class RankGpu
{
    private static void TestGridRepair(double[] classic, double[] source)
    {
        // Worst ambiguity lives on a harmless coordinate. Recover 30 genuine errors
        // without enumerating the billion subsets or accepting a rounded near miss.
        double[] damaged = (double[])classic.Clone();
        for (int t = 0; t < 30; t++)
        {
            damaged[t * Width + 15] = .61;
            damaged[t * Width + 14] = .499;
        }
        Progress h = new();
        int[]? repaired = DiscreteSolve(damaged, h);
        if (repaired == null || !Exact(repaired) || h.JointWidth != 1024 || h.JointExact != 1)
            throw new InvalidOperationException($"Joint recovery failed ({h.JointWidth}, {h.JointExact})");
        var grid = Array.ConvertAll(classic, v => (int)v);
        var bad = (int[])grid.Clone();
        int active = Array.FindIndex(bad, 32, 16, x => x != 0);
        bad[active] *= 2;
        Progress nonlinear = new();
        if (NonlinearBlock(bad, 1, 0, nonlinear, new Random(29)) is not { } recovered || !Exact(recovered) || nonlinear.ModularLifts == 0)
            throw new InvalidOperationException("Nonlinear control failed");
        foreach (int k in new[] { 3, 4 })
        {
            Progress block = new();
            var answer = BlockSearch(bad, 1, 0, block, new Random(29), k, true);
            if (answer == null || !Exact(answer) || block.ModularLifts == 0)
                throw new InvalidOperationException($"CUDA nonlinear control failed k={k} scored={block.ModularLifts}");
        }
        double[] tiny = new double[Width];
        tiny[3] = .1;
        tiny[18] = -.2;
        tiny[41] = .4;
        var rounded = RoundGrid(tiny, 1);
        if (!HasProducts(rounded) || rounded[3] != 1 || rounded[18] != -1 || rounded[41] != 1)
            throw new InvalidOperationException("Rounded away an entire factor");
        bool[] frozen = new bool[Width];
        Array.Clear(tiny, 0, 16);
        frozen[0] = true;
        int[] preserved = RoundGrid(tiny, 1, frozen);
        if (preserved[0] != 0 || !HasProducts(preserved))
            throw new InvalidOperationException("Nonzero rounding overwrote a frozen zero");
        Candidate perfect = new(64, 0, 0, 0, 0, "sparse", 0, classic);
        Progress screen = new();
        if (DiscreteSolve(damaged, screen, 0, [perfect]) == null || screen.JointSystems != 0)
            throw new InvalidOperationException("Equation screening discarded the best grid candidate");
        foreach (int leg in new[] { 0, 1, 2 })
        {
            int[] broken = (int[])grid.Clone();
            broken[leg * 16 + 15] = 1;
            int[] r = GridResidual(broken, 1);
            RepairGridLeg(broken, 1, r, leg);
            if (!broken.SequenceEqual(grid) || r.Any(v => v != 0))
                throw new InvalidOperationException("Incorrect grid slice correction");
        }
        int[] missing = grid[..^Width];
        int[] residual = GridResidual(missing, 1);
        Progress state = new();
        if (JointGrid(missing, 1, residual, new int[63], state) != null || state.JointConflicts != 1 || state.JointAssignments != 0)
            throw new InvalidOperationException("Unreachable equation was not pruned");

        bool[] locks = new bool[classic.Length];
        locks[15] = true;
        double[] copy = (double[])damaged.Clone();
        double loss = Loss(copy);
        RefitFree(copy, locks, 0);
        if (copy[15] != damaged[15] || !(Loss(copy) < loss))
            throw new InvalidOperationException("Failed locked numerical fit");
        Progress unsolved = new();
        if (DiscreteSolve(classic[..^Width], unsolved) != null || unsolved.ExactLegTests != 3 ||
            unsolved.FreezeStages != 3)
            throw new InvalidOperationException("Invalid partial identity");

        var integers = Array.ConvertAll(source, x => (int)Math.Round(x * Scale));
        for (int leg = 0; leg < 3; leg++)
        {
            int[] lost = (int[])integers.Clone();
            for (int i = leg * 16; i < lost.Length; i += Width)
                Array.Clear(lost, i, 16);
            if (!CompleteLeg(lost, leg) || !Exact(lost))
                throw new InvalidOperationException("Exact leg control failed");
        }
        var saved = h.Snapshot();
        KeepGrid(h, 0, grid, GridResidual(grid, 1), 2);
        ValidateGrids(h, 64);
        if (h.EquationWins == 0 || h.GridLeaders[0]?.Errors != 0 || saved.GridLeaders[0]?.Errors != 30)
            throw new InvalidOperationException("Equation reward or snapshot mismatch");
        h.GridLeaders[0] = h.GridLeaders[0]! with { Errors = 9 };
        try
        {
            ValidateGrids(h, 64);
            throw new InvalidOperationException("Invalid cached score accepted");
        }
        catch (InvalidDataException) { }

        Arm[] arms = [new() { DryStarts = 65536 }, new(), new()];
        int[] assigned = [0, 0, 0];
        for (int i = 0; i < 96; i++)
            assigned[ChooseArm(arms, assigned, true)]++;
        if (assigned.Min() == 0 || assigned[0] >= assigned[1] || assigned[2] < 70)
            throw new InvalidOperationException("Stale strategy still dominates");
        Console.WriteLine("Equation pruning, 30 simultaneous corrections, frozen refits, grid snapshots and adaptive trials passed.");
    }
}
