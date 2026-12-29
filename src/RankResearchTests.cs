internal static partial class RankGpu
{
    private static void TestResearch(double[] source)
    {
        // Use all 64 monomials as a known identity and corrupt six distinct products
        // across the rounding threshold. Rounding alone must fail.
        double[] classic = new double[64 * Width];
        for (int t = 0; t < 64; t++)
        {
            int i = t / 16, j = t / 4 % 4, k = t % 4;
            classic[t * Width + 4 * i + j] = classic[t * Width + 16 + 4 * j + k] = classic[t * Width + 32 + 4 * k + i] = 1;
        }
        if (Loss(classic) != 0)
            throw new InvalidOperationException("Invalid classical control");
        if (Loss(RecursiveSeed) != 0 || Loss(MixedSeed) != 0)
            throw new InvalidOperationException("Invalid 49- or 56-product tensor seed");
        TestGridRepair(classic, source);
        double[] ambiguous = (double[])classic.Clone();
        for (int t = 0; t < 6; t++)
            ambiguous[t * Width + 15] = .51;
        Progress h = new();
        var solution = DiscreteSolve(ambiguous, h);
        if (solution == null || !Exact(solution) || h.DiscreteMatches != 1 ||
            Exact(Array.ConvertAll(ambiguous, x => (int)Math.Round(x) * Scale)))
            throw new InvalidOperationException("Joint rational reconstruction failed");
        if (DiscreteSolve(ambiguous[..^Width], h) != null)
            throw new InvalidOperationException("Missing product passed reconstruction");

        foreach (int p in FieldPrimes)
        {
            FieldState f = new() { Modulus = p };
            int[] v = Array.ConvertAll(classic, x => (int)x);
            v[15] = v[Width + 31] = v[2 * Width + 47] = 1;
            JointFieldMove(v, f, new Random(77));
            if (!HasProducts(v) || f.JointTrials != 1 || f.JointWins != 1 || FieldResidual(v, p).Any(x => x != 0))
                throw new InvalidOperationException($"Coordinated repair failed modulo {p}");
        }

        // Two nearly opposite products realize a single missing monomial in the limit.
        double[] pair = [.. classic[..^Width], .. classic[^Width..], .. classic[^Width..]];
        pair[^1] = -4096;
        pair[^(Width + 1)] = 4097;
        Candidate seed = new(65, 0, 0, 0, 0, "random", Loss(pair), pair);
        ProbeBorder(seed, h, 0, []);
        if (h.Border is not { } family || !ValidBorder(family, 65) || family.LimitLoss > 1e-16 ||
            Loss(BorderAt(family, .01)) >= Loss(BorderAt(family, .1)))
            throw new InvalidOperationException("Incorrect finite or limiting border evaluation");
        if (ValidBorder(family with { LimitLoss = 1 }, 65))
            throw new InvalidOperationException("Invalid limit accepted");
        ValidateSymbolic(h, 65);
        if (h.Symbolic == null)
            throw new InvalidOperationException("Symbolic limit skipped");
        var large = (double[])family.Rest.Clone();
        large[Array.FindIndex(large, 32, 16, x => x != 0)] *= 100000;
        Progress wideLimit = new();
        ProbeLimit(wideLimit, family with { Rest = large });
        ValidateSymbolic(wideLimit, 65);
        if (wideLimit.Symbolic == null || wideLimit.SymbolicWins == 0 || wideLimit.Symbolic.Cost.Squared != 0)
            throw new InvalidOperationException("Large symbolic term was not corrected");
        var damagedRest = (int[])wideLimit.Symbolic.Rest.Clone();
        damagedRest[Array.FindIndex(damagedRest, 32, 16, v => v != 0)] *= 100000;
        if (ScoreLimit(wideLimit.Symbolic with { Rest = damagedRest }).Squared == 0)
            throw new InvalidOperationException("Wrong large symbolic coefficient passed");

        for (int j = 0; j < 4; j++)
        {
            pair[^1] -= 100;
            pair[^(Width + 1)] += 100;
            for (int k = 0; k < 16; k++)
                ObserveDrift(h, seed with { Loss = 1.0 / (j + 1) });
        }
        if (!h.Throttled)
            throw new InvalidOperationException("Persistent drift missed");
        Candidate high = new(47, 0, 0, 0, 0, "random", .01, pair[^(47 * Width)..]);
        Candidate low = new(47, 0, 1, 0, 0, "random", .02, classic[..(47 * Width)]);
        h.Visits = 1;
        Batch filtered = Initialize(new(42, 256, 8, [47], null, Explore: true), 0, 47, null, [high, low], h, [], 256);
        if (filtered.Parents.Contains(high) || !filtered.Parents.Contains(low))
            throw new InvalidOperationException("Drifting seed was not redirected");
        for (int k = 0; k < 16; k++)
            ObserveDrift(h, new(48, 0, 0, 0, 0, "random", 0, source));
        if (h.Throttled)
            throw new InvalidOperationException("Recovered rank remained throttled");

        Progress[] groups = PortfolioRanks.Select(_ => new Progress()).ToArray();
        if (Budget.Merit(new Progress { StructuralCredit = .5 }) <= Budget.Merit(new Progress()) ||
            Budget.Merit(new Progress { Drift = 3 }) >= Budget.Merit(new Progress()))
            throw new InvalidOperationException("Structural or cancellation weights reversed");
        Budget schedule = new();
        int[] visits = new int[14];
        for (int i = 0; i < 150; i++)
            visits[schedule.AdaptiveSlot(2, groups, -1)]++;
        if (visits[2] != 70 || visits[3] != 40 || visits[4] != 40)
            throw new InvalidOperationException("Rank 45 exploration weights are wrong");
        Progress isolated = new();
        Options settings = new(291, 256, 16, [45], null, Explore: true);
        Batch batch = Initialize(settings, 0, 45, null, [], isolated, [], 256);
        Batch end = Batch.Create(256, 45);
        Solve(batch, 45, 16, endpoint: end);
        RetainIslands(batch, InspectBatch(batch, end, 45, 0, isolated), isolated);
        ValidateResearch(isolated, 45);
        if (isolated.AlternativeStarts != 38 || isolated.EligibleStarts != 256 ||
            AlternativeLanes(1024, 768).Count(i => i > 0) != 154)
            throw new InvalidOperationException("Alternative budget mismatch");
        var sandbox = new Progress();
        var safe = Link(new Candidate(45, 0, 1, 0, 0, "random", 1, classic[..(45 * Width)]), null, "bound-pool");
        var child = Link(safe with { Loss = .8 }, safe, "jacobian");
        sandbox.BoundPools[0] = new(2, [safe], ProtectedRoot: RootOf(safe), Remaining: 5);
        var snapshot = sandbox.Snapshot();
        ReturnRefinement(sandbox, safe, child);
        if (sandbox.BoundPools[0].Members.Single() != child || sandbox.BoundPools[0].Returns != 1 ||
            snapshot.BoundPools[0].Members.Single() != safe || sandbox.BoundPools[0].Remaining != 5)
            throw new InvalidOperationException("Lost refinement or mutated pending checkpoint");
        for (int k = 11; k <= 22; k++)
        {
            int chosen = ChooseWindow(sandbox, 11);
            if (chosen != k)
                throw new InvalidOperationException("Skipped a window");
            sandbox.Windows[k - 11] = new(k, 1, 1, 0);
        }
        sandbox.Windows[10] = new(21, 1, 1, 1, 1, 1, 0, 2);
        sandbox.WindowVisits = 13;
        if (ChooseWindow(sandbox, 11) != 21)
            throw new InvalidOperationException("Window feedback ignored");
        sandbox.Windows[11] = new(22, 155, 19000, 17000, 155, 0, 0, 18600);
        sandbox.Windows[10] = new(21, 13, 1664, 1153, 13, 0, 0, 1566);
        if (ChooseWindow(sandbox, 11) == 22 || ChooseWindow(sandbox, 17) < 17)
            throw new InvalidOperationException("Unproductive large windows monopolised fitting");
        if (isolated.BoundPools.Any(p => p.Starts == 0))
            throw new InvalidOperationException("Coefficient pools starved");
        if (isolated.Blocks.Leaders.Length == 0 || isolated.Merged.Leaders.Length == 0 ||
            isolated.Blocks.Starts != 6 || isolated.Merged.Starts != 6)
            throw new InvalidOperationException("Independent structure seeds missing");
        Batch next = Initialize(settings, 1, 45, null, isolated.Blocks.Leaders, isolated, [], 256);
        for (int lane = 8; lane < next.MainCount; lane += 16)
        {
            var pool = lane % 32 == 8 ? isolated.Blocks : isolated.Merged;
            if (next.Parents[lane] is Candidate donor && !pool.Leaders.Contains(donor))
                throw new InvalidOperationException("Cross-contaminated independent pools");
        }
        Console.WriteLine("Drift, independent pools, rank 45 weighting, joint modular moves, discrete solving and border controls passed.");
    }
}
