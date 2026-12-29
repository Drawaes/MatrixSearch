internal static partial class RankGpu
{
    private static void TestCompletionBounds(int[] control, int d)
    {
        Random rng = new(428);
        int[] zero = new int[4096];
        if (CompletionBound(zero, 0) != 0)
            throw new InvalidOperationException("Nonzero empty bound");
        // Alternating 3x3x3 tensor has unfolding rank three and an invertible
        // degree-one wedge matrix of size nine. Each term contributes at most two.
        int[] alternating = new int[4096];
        for (int a = 0; a < 3; a++)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            alternating[256 * a + 16 * b + c] = 1;
            alternating[256 * a + 16 * c + b] = -1;
        }
        if (CompletionBound(alternating, 8) != 5)
            throw new InvalidOperationException("Weak wedge witness");
        foreach (int count in new[] { 1, 2, 3, 5, 7, 8, 9, 11, 14 })
        {
            int[] slots = Enumerable.Range(0, count).ToArray();
            var diagonal = new int[4096];
            foreach (int t in slots)
                diagonal[273 * t] = 1;
            if (CompletionBound(diagonal, count) != count)
                throw new InvalidOperationException("Diagonal rank mismatch");
            int[] f = new int[count * Width];
            for (int j = 0; j < f.Length; j++)
                f[j] = rng.Next(-3, 4);
            int[] tensor = LocalTensor(f, zero, slots);
            if (CompletionBound(tensor, count, 7) > count)
                throw new InvalidOperationException("Excluded a planted decomposition");
        }

        var base47 = control[..^Width];
        var h = new Progress();
        var p = RememberRepair(h, base47, d, GridResidual(base47, d), 1);
        var q = Profile(p, true);
        if (q.Bound != 1 || q.Minimum != 1)
            throw new InvalidOperationException("Incorrect one-product bound");
        var cache = new Certificate();
        RememberExclusion(cache, 0b1011, 1);
        if (!Excluded(cache, 0b1001, 1) || Excluded(cache, 0b1111, 0) || Excluded(cache, 1, 2) ||
            Excluded(Profile(p), 1, 1))
            throw new InvalidOperationException("Exclusion escaped its scope");
        var fit = FitFrozen(p, [], 1, rng, 128);
        if (fit.Exact == null || !Exact(fit.Exact) || !HasProducts(fit.Exact) ||
            !fit.Exact.AsSpan(0, base47.Length).SequenceEqual(Array.ConvertAll(base47, v => v * (Scale / d))))
            throw new InvalidOperationException("Frozen GPU residual recovery failed");

        // A restored candidate can pass all three mode ranks without having
        // been tested on the larger projections in this process.
        var partial = control[..(31 * Width)];
        var errors = GridResidual(partial, d);
        var saved = new RepairPoint(d, partial, SplitCost(errors), ResidualPattern(errors), 1);
        var restored = new Progress { Frontier = [saved] };
        RestoreFrontier(restored);
        if (restored.Frontier.Length != 1 || !Profile(saved).Strong)
            throw new InvalidOperationException("Restored frontier skipped its projection tests");

        // Regression for the six-arm checkpoint and intermediate ranks.
        var old = new Progress { Transfers = h.Transfers[..6] };
        ValidateRepair(old, 41);
        if (old.Transfers.Length != 9)
            throw new InvalidOperationException("Transfer migration failed");
        var ranks = Enumerable.Range(41, 7).ToArray();
        Progress[] states = ranks.Select(_ => new Progress()).ToArray();
        states[^1] = h;
        states[0].TransferAttempts = 3;
        var narrow = TryTransfer(states[0], 41, states, ranks, rng, out int den, out int arm, out _, 48);
        if (narrow?.Length != 41 * Width || den != d || arm != 8 || states[0].DeepOrders != 3 ||
            states[0].IntermediateSaves == 0)
            throw new InvalidOperationException("Deep compression failed");
        for (int i = 0; i < states.Length; i++)
            ValidateGrids(states[i], ranks[i]);
        Console.WriteLine("Koszul witnesses, planted bounds, cache scope, frozen CUDA recovery, migration and six-rank compression passed.");
    }
}
