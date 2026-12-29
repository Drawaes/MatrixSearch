internal static partial class RankGpu
{
    private static void TestStrategies(double[] source)
    {
        Budget schedule = new();
        HashSet<int> visited = [];
        for (int step = 0; step < 200; step++)
        {
            int track = schedule.Next(Shares);
            visited.Add(PortfolioRanks[schedule.Slot(track)]);
            schedule.Record(track, Shares, 1);
        }
        if (!visited.SetEquals(PortfolioRanks.Take(OrdinarySlots)) ||
            !schedule.Batches.SequenceEqual(Shares.Select(share => 2L * share)))
            throw new InvalidOperationException("Incorrect GPU time shares");

        double[] equivalent = (double[])source.Clone();
        for (int index = 0; index < 16; index++)
        {
            equivalent[index] *= -2;
            equivalent[16 + index] *= .25;
            equivalent[32 + index] *= -2;
        }
        for (int index = 0; index < Width; index++)
            (equivalent[index], equivalent[Width + index]) = (equivalent[Width + index], equivalent[index]);
        if (Fingerprint(source) != Fingerprint(equivalent))
            throw new InvalidOperationException("Equivalent terms have different keys");
        Batch duplicates = Batch.Create(2, 48);
        source.CopyTo(duplicates.Factors, 0);
        equivalent.CopyTo(duplicates.Factors, source.Length);
        Progress state = new();
        Options options = new(17, 32, 32, [48], null);
        Diversify(duplicates, 48, 0, options, state);
        int changed = Enumerable.Range(0, 48).Count(term => !duplicates.Factors.AsSpan(source.Length + term * Width, Width)
            .SequenceEqual(equivalent.AsSpan(term * Width, Width)));
        if (state.Duplicates != 1 || changed is < 13 or > 32)
            throw new InvalidOperationException("Duplicate was not rebuilt");

        double[] residual = new double[4096];
        residual[0] = 1;
        residual[4095] = -1;
        if (ExtractProducts((double[])residual.Clone(), 2, 1) != null ||
            ExtractProducts(residual, 2, 2)?.Length != 2 * Width || residual.Any(value => value != 0))
            throw new InvalidOperationException("Incorrect two-product detection");
        {
            const int rank = 47;
            double[] factors = new double[rank * Width];
            DeleteTerms(source, factors, 0);
            Candidate candidate = new(rank, 0, 0, 0, 0, "deletion", Loss(factors), factors);
            double[] repair = MissingProducts(candidate) ?? throw new InvalidOperationException("Failed to detect missing products");
            if (repair.Length != (48 - rank) * Width || Loss([.. factors, .. repair]) > 1e-16)
                throw new InvalidOperationException("Residual repair failed");
            double[] augmented = Augment(candidate) ?? throw new InvalidOperationException("No residual product");
            if (Loss(augmented) > 1e-16 || !augmented.AsSpan(0, factors.Length).SequenceEqual(factors))
                throw new InvalidOperationException("Augmentation failed to recover an exact control");
            TestAugmentation(options, candidate);
            Progress progress = new();
            double[] another = new double[rank * Width];
            DeleteTerms(source, another, 1);
            Candidate other = candidate with { Factors = another, Loss = Loss(another), Mode = "expand" };
            if (SelectPopulation([candidate, other], progress).Length != 1 || progress.TrappedAlternatives != 1)
                throw new InvalidOperationException("Redundant missing-product candidates survived");
            Batch escape = Initialize(options, 0, rank, null, [candidate], progress, [], 32, false, true);
            Expand(escape, options, rank, 0, progress, repair);
            if (progress.RepairStarts == 0 || progress.Rebuilds == 0 || !escape.Factors.All(double.IsFinite))
                throw new InvalidOperationException("Missing-product escape failed");
        }
        foreach (int rank in new[] { 49, 50 })
        {
            Batch temporary = Initialize(options, 0, rank, null, [], new(), [], 8);
            double before = Loss(temporary.Factors.AsSpan(0, rank * Width));
            Solve(temporary, rank, 8);
            if (!(Inspect(temporary, 0, rank, 0).Loss < before))
                throw new InvalidOperationException("Temporary rank failed");
        }
        TestGradient(options);
        TestPenalties(options);
        TestCompression(source);
        TestBoundedContinuation();
        TestNormLimits(source);
        TestAdaptiveLimits(source);
    }

    private static void TestAugmentation(Options options, Candidate bounded)
    {
        // A better numerical leader must not hide the bounded candidate's missing product.
        double[] large = (double[])bounded.Factors.Clone();
        for (int index = 0; index < Width; index++)
            large[index] *= 100;
        Candidate leader = bounded with { Factors = large, Loss = bounded.Loss / 2 };
        double[] smaller = bounded.Factors[..^Width];
        Candidate lower = bounded with { Factors = smaller, Rank = 46, Loss = Loss(smaller) };
        Progress counters = new();
        Batch batch = Initialize(options, 0, 47, null, [leader, bounded], counters, [], 64, lower: [lower]);
        if (counters.BoundedTraps != 1 || counters.BoundedRepairs == 0 || counters.AugmentedStarts is < 4 or > 8 ||
            counters.BoundedStarts != 19 || counters.NormStarts != 8 || batch.Families[0] != AugmentMode || batch.Policies[16] != 16 ||
            !batch.Factors.AsSpan(0, smaller.Length).SequenceEqual(smaller) ||
            !(Loss(batch.Factors.AsSpan(0, 47 * Width)) < lower.Loss))
            throw new InvalidOperationException("Did not separate bounded repair and rank augmentation");
        Progress control = new();
        Initialize(options, 0, 48, null, [], control, [], 64, lower: [bounded]);
        if (control.AugmentedStarts != 0)
            throw new InvalidOperationException("Rank 48 control was seeded");
        Batch endpoint = Batch.Create(64, 47);
        Solve(batch, 47, 32, endpoint: endpoint);
        if (!FitsScale(Inspect(endpoint, 16, 47, 0).Factors) || !FitsScale(Inspect(endpoint, 5, 47, 0).Factors))
            throw new InvalidOperationException("CUDA failed to bound augmented or repaired products");
    }

    private static void TestAdaptiveLimits(double[] source)
    {
        Progress history = new();
        history.Tiers[1].Gain = .01;
        history.Tiers[2].Stale = 40;
        int[] schedule = TierPlan(history, new double[]?[NormLimits.Length], 64);
        if (schedule.Distinct().Count() != NormLimits.Length || schedule.Count(x => x == 1) <= schedule.Count(x => x == 2))
            throw new InvalidOperationException("Per-limit allocation did not reward progress");

        const int rank = 47;
        double[] values = source[..(rank * Width)];
        Candidate trapped = new(rank, 0, 0, 0, 0, "deletion", Loss(values), values);
        Options options = new(617, 256, 32, [rank], null);
        Progress state = new();
        Batch starts = Initialize(options, 0, rank, null, [trapped], state, [], options.Walks);
        if (state.Tiers.Any(t => t.Traps != 1 || t.Repairs == 0 || t.Tightened == 0) ||
            state.Tiers.Sum(t => t.Starts) != state.NormStarts)
            throw new InvalidOperationException("Per-limit repair was not scheduled");

        Random random = new(924);
        double[] sample = Enumerable.Range(0, rank * Width).Select(_ => random.NextDouble() - .5).ToArray();
        double[] original = new double[4096], changed = new double[4096];
        Loss(sample, original);
        for (int i = 0; i < 6; i++)
        {
            int a = i % 3, b = (a + 1 + i / 3) % 3;
            double[] transformed = new double[sample.Length + Width];
            sample.CopyTo(transformed, 0);
            ApplyShear(transformed, new(0, 2, a, b, 3 - a - b, -.74, .52));
            Loss(transformed, changed);
            if (original.Zip(changed).Any(pair => Math.Abs(pair.First - pair.Second) > 1e-12))
                throw new InvalidOperationException("Three-product shear changed the tensor");
        }
        double[] cancelling = new double[3 * Width];
        cancelling[0] = cancelling[16] = cancelling[32] = cancelling[48] = cancelling[64] = 1;
        cancelling[80] = -.99;
        double before = NormRatio(cancelling);
        ApplyShear(cancelling, ChooseShear(cancelling.AsSpan(0, 2 * Width), random));
        if (NormRatio(cancelling) >= before)
            throw new InvalidOperationException("Shear failed to reduce cancellation");
        FitShears(starts, options, rank, 0, state);
        if (state.ShearStarts == 0 || !starts.Factors.All(double.IsFinite))
            throw new InvalidOperationException("Invalid shear fit");
        Batch end = Batch.Create(options.Walks, rank);
        Solve(starts, rank, options.Sweeps, endpoint: end);
        foreach (int lane in Enumerable.Range(0, options.Walks).Where(i => (starts.Policies[i] & 256) != 0))
            if (!FitsScale(Inspect(end, lane, rank, 0).Factors))
                throw new InvalidOperationException("Invalid tightening endpoint");
    }

    private static void TestBoundedContinuation()
    {
        foreach (int rank in Enumerable.Range(42, 6))
        {
            Options options = new(317, 32, 32, [rank], null);
            Random random = new(193);
            double[] factors = Enumerable.Range(0, rank * Width).Select(_ => random.NextDouble() * 16 - 8).ToArray();
            Candidate leader = new(rank, -1, 0, 0, 0, "random", Loss(factors), factors);
            Progress progress = new() { WarmCount = 1, WarmLoss = leader.Loss };
            Batch starts = Initialize(options, 0, rank, null, [leader], progress, [], options.Walks);
            if (!progress.WarmContinued || progress.BoundedStarts != 8 || progress.NormStarts != 4 || starts.Policies[3] != 0 ||
                !starts.Factors.AsSpan(3 * rank * Width, rank * Width).SequenceEqual(factors))
                throw new InvalidOperationException("Warm start was altered");
            Batch end = Batch.Create(options.Walks, rank);
            Solve(starts, rank, options.Sweeps, endpoint: end);
            for (int lane = 0; lane < options.Walks; lane++)
            {
                if ((starts.Policies[lane] & 16) == 0)
                    continue;
                Candidate result = Inspect(end, lane, rank, 0);
                if ((result.Policy & 16) == 0 || !FitsScale(result.Factors) || result.Factors.Any(value => Math.Abs(value) > 4))
                    throw new InvalidOperationException("Bounded update exceeded the normalized coefficient limit");
            }
        }
    }

    private static void TestNormLimits(double[] source)
    {
        const int rank = 47;
        List<Candidate> pool = [];
        // Spread the norm uniformly to keep even the highest tier inside the peak bound.
        double[] seed = Enumerable.Repeat(1.0, rank * Width).ToArray();
        double original = NormRatio(seed);
        foreach (int limit in NormLimits)
        {
            double[] factors = (double[])seed.Clone();
            for (int offset = 0; offset < factors.Length; offset += Width)
                for (int index = 0; index < 16; index++)
                    factors[offset + index] *= .8 * limit / original;
            pool.Add(new(rank, 0, 0, 0, 0, "expand", 1.0 / limit, factors));
        }
        Candidate?[] winners = NormLeaders(SelectPopulation(pool));
        for (int i = 0; i < winners.Length; i++)
            if (winners[i] != pool[i] || Math.Abs(NormRatio(pool[i].Factors) - .8 * NormLimits[i]) > 1e-9)
                throw new InvalidOperationException("Failed to preserve distinct norm limits");

        // Add a cancelling pair to a known exact formula, then compare identical CUDA starts.
        Batch input = Batch.Create(2, 50);
        double[] originalPair = [.. source, .. source[..Width], .. source[..Width]];
        for (int i = 0; i < 16; i++)
        {
            originalPair[48 * Width + i] = 50;
            originalPair[49 * Width + i] = -50;
        }
        originalPair.CopyTo(input.Factors, 0);
        originalPair.CopyTo(input.Factors, originalPair.Length);
        input.Policies[1] = 32;
        Batch end = Batch.Create(2, 50);
        Solve(input, 50, 16, endpoint: end);
        Candidate plain = Inspect(end, 0, 50, 0), controlled = Inspect(end, 1, 50, 0);
        if (!(NormRatio(plain.Factors) > 64 && NormRatio(controlled.Factors) < NormRatio(plain.Factors)))
            throw new InvalidOperationException("CUDA did not reduce cancelling products");
    }

    private static void TestCompression(double[] source)
    {
        Batch original = Batch.Create(1, 48);
        source.CopyTo(original.Factors, 0);
        original.Policies[0] = 8;
        Batch endpoint = Batch.Create(1, 48);
        Solve(original, 48, 16, .001, endpoint, 2);
        Candidate winner = Inspect(original, 0, 48, 0);
        Candidate shrunk = Inspect(endpoint, 0, 48, 0);
        if (winner.Loss != 0 || winner.Sweep != 0 || shrunk.Sweep != 32 || shrunk.Loss <= 0 ||
            CompactScore(shrunk.Factors, 0) >= CompactScore(winner.Factors, 0))
            throw new InvalidOperationException("Lost the penalized endpoint or unpenalized winner");
        Progress state = new();
        if (InspectBatch(original, endpoint, 48, 0, state).Count != 2 || state.Endpoints != 1)
            throw new InvalidOperationException("Missing endpoint in candidate pool");

        double[] high = (double[])source.Clone();
        for (int index = 0; index < high.Length; index++)
            high[index] *= 10;
        Candidate large = winner with { Factors = high, Loss = 1 };
        Candidate small = winner with { Loss = 2 };
        Candidate[] survivors = SelectPopulation([large, small]);
        if (survivors.Length != 2 || survivors[0] != large || FitsScale(high) || !FitsScale(source))
            throw new InvalidOperationException("Failed to retain a smaller candidate");

        Progress[] history = PortfolioRanks.Select(_ => new Progress()).ToArray();
        Candidate seed = new(47, 0, 0, 0, 0, "random", 1, source[..(47 * Width)]);
        for (int round = 0; round <= ParentLimit; round++)
        {
            double[] varied = (double[])seed.Factors.Clone();
            for (int index = 0; index < Width; index++)
                varied[index] *= round + 1;
            Remember(history[1], seed with { Round = round, Factors = varied });
            if (round < ParentLimit)
                history[1].Parents[^1].ChildLoss = round + 1;
        }
        if (history[1].Parents.Count != ParentLimit || history[1].Parents[0].Seed.Round != 0 ||
            history[1].Parents[1].Seed.Round != 1 || new Budget().Pending(history) != 1)
            throw new InvalidOperationException("Lost a proven parent");
        history[1].ConsecutiveTraps = 4;
        if (!Budget.Weights(history, true).SequenceEqual(new[] { 35, 10, 15, 10, 10, 20 }) ||
            !Budget.Weights(history, false).SequenceEqual(new[] { 40, 10, 15, 10, 25, 0 }))
            throw new InvalidOperationException("Stalled rank did not release time");
        history[1].ConsecutiveTraps = 0;
        history[0].Stale = 12;
        if (!Budget.Weights(history, false).SequenceEqual(new[] { 25, 25, 15, 10, 25, 0 }))
            throw new InvalidOperationException("Stagnation was ignored");
    }

    private static void TestGradient(Options options)
    {
        const int rank = 47;
        Batch batch = Initialize(options, 0, rank, null, [], new(), [], 1);
        batch.Policies[0] = 1;
        double[] original = (double[])batch.Factors.Clone();
        double[] residual = new double[4096];
        double before = Loss(original, residual);
        Solve(batch, rank, 0);
        if (!(Inspect(batch, 0, rank, 0).Loss < before))
            throw new InvalidOperationException("Gradient did not descend");
        for (int offset = 0; offset < original.Length; offset += Width)
            for (int leg = 0; leg < 3; leg++)
            {
                int next = offset + (leg + 1) % 3 * 16;
                int last = offset + (leg + 2) % 3 * 16;
                double diagonal = 0;
                for (int index = 0; index < 256; index++)
                {
                    double value = original[next + index / 16] * original[last + index % 16];
                    diagonal += value * value;
                }
                for (int coordinate = 0; coordinate < 16; coordinate++)
                {
                    double decrease = 0;
                    for (int index = 0; index < 256; index++)
                    {
                        int entry = leg switch
                        {
                            0 => coordinate * 256 + index,
                            1 => index % 16 * 256 + coordinate * 16 + index / 16,
                            _ => index * 16 + coordinate
                        };
                        decrease += residual[entry] * original[next + index / 16] * original[last + index % 16];
                    }
                    int position = offset + leg * 16 + coordinate;
                    double expected = original[position] + .25 * decrease / (rank * diagonal + 1e-10);
                    if (Math.Abs(expected - batch.Factors[position]) > 1e-12)
                        throw new InvalidOperationException("Incorrect CUDA gradient");
                }
            }
    }

    private static void TestPenalties(Options options)
    {
        const int rank = 47;
        Batch batch = Initialize(options, 0, rank, null, [], new(), [], 3);
        for (int index = 0; index < Width; index++)
            batch.Factors[index] *= 10;
        for (int lane = 1; lane < 3; lane++)
        {
            batch.Masks[lane] = 0;
            batch.Policies[lane] = 1 << lane;
            batch.Factors.AsSpan(0, rank * Width).CopyTo(batch.Factors.AsSpan(lane * rank * Width));
        }
        Solve(batch, rank, 8);
        for (int lane = 1; lane < 3; lane++)
            if (!double.IsFinite(batch.Losses[lane]) || Math.Abs(batch.Losses[lane] - batch.Losses[0]) < 1e-12)
                throw new InvalidOperationException("Inactive solver penalty");
    }
}
