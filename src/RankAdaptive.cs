internal static partial class RankGpu
{
    private const int ExchangeMode = 13, SavedLimit = 2048;

    private static void CreditProgress(Progress state, Candidate[] before, Candidate[] after, double cost)
    {
        if (before.Length == 0)
            return;
        double gain = 0;
        void Compare(Candidate? old, Candidate? next, bool fixedLimit)
        {
            if (old == null || next == null || old.Loss <= 0)
                return;
            if (!fixedLimit && NormRatio(next.Factors) > NormRatio(old.Factors) * (1 + 1e-12))
                return;
            gain = Math.Max(gain, 1 - next.Loss / old.Loss);
        }
        Compare(before.FirstOrDefault(c => FitsScale(c.Factors)), after.FirstOrDefault(c => FitsScale(c.Factors)), false);
        foreach (var (old, current) in NormLeaders(before).Zip(NormLeaders(after)))
            Compare(old, current, true);
        double quality = QualityGain(state, before, after);
        // Discount improvements that buy accuracy with larger coefficients.
        var oldBound = before.FirstOrDefault(c => FitsScale(c.Factors));
        var newBound = after.FirstOrDefault(c => FitsScale(c.Factors));
        if (oldBound != null && newBound != null)
        {
            double oldNorm = NormRatio(oldBound.Factors), newNorm = NormRatio(newBound.Factors);
            if (newNorm > oldNorm)
                gain *= .5;
            else if (oldNorm > 0 && newBound.Loss <= oldBound.Loss)
                quality = Math.Max(quality, .75 * (1 - newNorm / oldNorm));
        }
        if (state.Throttled)
            gain *= .15;
        gain = Math.Max(gain, quality);
        gain = Math.Max(gain, Math.Max(2 * state.TighteningCredit, 2 * state.EquationGain));
        state.TighteningCredit = 0;
        state.EquationGain = 0;
        double sample = Math.Min(.02, gain) / Math.Max(cost, 1);
        state.YieldRate = .85 * state.YieldRate + .15 * sample;
        state.LongYield += (sample - state.LongYield) / 4096;
        state.DryBatches = gain > 1e-5 ? 0 : state.DryBatches + 1;
    }

    internal sealed record Arm
    {
        public long Starts { get; set; }
        public long Wins { get; set; }
        public long DescendantWins { get; set; }
        public long DryStarts { get; set; }
        public double Reward { get; set; }
        public double LongReward { get; set; }
    }

    // Merge factors only. Keep counters, independent pools, budget and random streams.
    private static void Inject(Candidate[][] population, Progress[] history, int slot, Candidate[] incoming)
    {
        Candidate[] before = population[slot];
        Candidate[] after = SelectPopulation(before.Concat(incoming));
        Progress h = history[slot];
        h.Injected += after.Count(incoming.Contains);
        population[slot] = after;
        if (before.Length == 0 || after[0] != before[0])
        {
            (h.LearnedMask, h.SymmetryScore, h.PairOrder) = InferSymmetry(after[0].Factors);
            h.Stale = h.ConsecutiveTraps = 0;
        }
    }

    // Replace 2–9 complete products. Recompute the residual of the untouched terms,
    // then refit each vacant slot against what the preceding replacements left over.
    private static void Correlate(double[] factors, int[] slots, int count)
    {
        double[] unit = new double[factors.Length];
        if (!NormalizeLegs(factors, unit, new double[factors.Length / 16]))
            return;
        // Keep the shuffled anchor. Prefer terms cancelling the chosen terms,
        // then terms sharing two nearly parallel factor vectors.
        for (int next = 1; next < count; next++)
        {
            double best = -1;
            int pick = next;
            for (int i = next; i < slots.Length; i++)
            {
                double score = 0;
                for (int j = 0; j < next; j++)
                {
                    int a = slots[i] * Width, b = slots[j] * Width;
                    double x = Inner(unit.AsSpan(a, 16), unit.AsSpan(b, 16));
                    double y = Inner(unit.AsSpan(a + 16, 16), unit.AsSpan(b + 16, 16));
                    double z = Inner(unit.AsSpan(a + 32, 16), unit.AsSpan(b + 32, 16));
                    score += Math.Max(0, -x * y * z) + .25 * Math.Max(Math.Abs(x * y),
                        Math.Max(Math.Abs(x * z), Math.Abs(y * z)));
                }
                if (score > best)
                {
                    best = score;
                    pick = i;
                }
            }
            (slots[next], slots[pick]) = (slots[pick], slots[next]);
        }
    }

    private static double[]? Exchange(Candidate seed, Random random, int count, bool correlated)
    {
        double[] factors = (double[])seed.Factors.Clone(), residual = new double[4096];
        int[] slots = Enumerable.Range(0, seed.Rank).ToArray();
        random.Shuffle(slots);
        if (correlated)
            Correlate(factors, slots, count);
        else if (random.Next(2) == 0)
            Array.Sort(slots, 0, Math.Min(2 * count, slots.Length), Comparer<int>.Create((a, b) =>
                TermNorm(factors, a * Width).CompareTo(TermNorm(factors, b * Width))));
        for (int i = 0; i < count; i++)
            Array.Clear(factors, slots[i] * Width, Width);
        Loss(factors, residual);
        for (int i = 0; i < count; i++)
        {
            Span<double> product = factors.AsSpan(slots[i] * Width, Width);
            if (!FitProduct(residual, product))
                return null;
            for (int j = 0; j < residual.Length; j++)
                residual[j] -= product[j / 256] * product[16 + j / 16 % 16] * product[32 + j % 16];
        }
        return factors;
    }

    private static int RatioPolicy(double ratio)
    {
        int units = (int)Math.Clamp(Math.Floor(ratio * 16), 1, int.MaxValue >> 12);
        return (units << 12) | SavedLimit | BoundaryPolicy | 32 | 16;
    }

    // Reserve trials for every available strategy before allocating by discounted gains.
    private static int ChooseArm(Arm[] arms, int[] assigned, bool adjacent)
    {
        int best = 0;
        double priority = -1;
        for (int i = 0; i < arms.Length; i++)
        {
            if (i == 1 && !adjacent)
                continue;
            double activity = .08 + .92 / (1 + arms[i].DryStarts / 512.0);
            double score = assigned[i] == 0 ? double.MaxValue : activity *
                ((i == 2 ? 4 : i == 1 ? .35 : 2.5) + 5 * Math.Sqrt(arms[i].Reward) +
                 4 * Math.Sqrt(arms[i].LongReward)) / (1 + assigned[i]);
            if (score > priority)
            {
                best = i;
                priority = score;
            }
        }
        return best;
    }

    private static void RewardArms(Batch batch, Candidate[] before, List<Candidate> candidates, Progress h)
    {
        if (!batch.Arms.Any(x => x > 0))
            return;
        Candidate? bounded = before.FirstOrDefault(c => FitsScale(c.Factors));
        double quality = bounded == null ? 0 : QualityCost(QualityLeader(before, bounded)!);
        Candidate?[] tiers = NormLeaders(before);
        double[] gains = new double[3];
        bool[] wins = new bool[3];
        foreach (Candidate c in candidates)
        {
            int arm = batch.Arms[c.Lane] - 1;
            if (arm < 0 || !FitsScale(c.Factors))
                continue;
            double ratio = NormRatio(c.Factors);
            void Compare(Candidate? leader, double limit)
            {
                if (leader == null || ratio > limit || leader.Loss <= 0)
                    return;
                double gain = 1 - c.Loss / leader.Loss;
                // At a plateau distinguish competitive fits from failed starts.
                // Reserve most of the reward for an actual reduction in error.
                if (gain > 0)
                    wins[arm] = true;
                gains[arm] = Math.Max(gains[arm], Math.Clamp(.05 + (gain > 0 ? 1000 : 1) * gain, 0, 1));
            }
            if (bounded != null)
                Compare(bounded, NormRatio(bounded.Factors));
            if (bounded != null && c.Loss <= 1.10 * bounded.Loss && quality > 0 && double.IsFinite(quality))
            {
                double progress = 1 - QualityCost(c) / quality;
                if (progress > 0)
                    gains[arm] = Math.Max(gains[arm], Math.Min(.5, 50 * progress));
            }
            for (int i = 0; i < tiers.Length; i++)
                Compare(tiers[i], NormLimits[i]);
        }
        for (int i = 0; i < h.Arms.Length; i++)
        {
            int starts = batch.Arms.Count(a => a == i + 1);
            if (starts == 0)
                continue;
            Arm arm = h.Arms[i];
            arm.Starts += starts;
            arm.DryStarts = wins[i] ? 0 : arm.DryStarts + starts;
            if (wins[i])
                arm.Wins++;
            arm.Reward = .90 * arm.Reward + .10 * gains[i];
            arm.LongReward += ((wins[i] ? 1 : 0) - arm.LongReward) / 4096;
        }
    }

    // Move improved seeds across adjacent ranks without waiting for a successful CUDA endpoint.
    private static double[][] DownSeeds(Candidate[] parents, int rank)
    {
        Candidate? best = parents.FirstOrDefault(c => c.Rank == rank + 1);
        if (best == null)
            return [];
        Candidate? bound = parents.FirstOrDefault(c => c.Rank == rank + 1 && FitsScale(c.Factors));
        List<double[]> result = [];
        foreach (Candidate parent in bound != null && bound != best ? new[] { best, bound } : new[] { best })
        {
            int index = Enumerable.Range(0, parent.Rank).MinBy(i => TermNorm(parent.Factors, i * Width));
            double[] smaller = new double[rank * Width];
            parent.Factors.AsSpan(0, index * Width).CopyTo(smaller);
            parent.Factors.AsSpan((index + 1) * Width).CopyTo(smaller.AsSpan(index * Width));
            Absorb(parent.Factors.AsSpan(index * Width, Width), smaller);
            result.Add(smaller);
        }
        return result.ToArray();
    }

    private static Candidate? Bridge(Candidate seed, int target, int round)
    {
        Candidate current = seed;
        int delta = Math.Sign(target - seed.Rank);
        while (current.Rank != target)
        {
            int next = current.Rank + delta;
            double[]? factors = delta > 0 ? Augment(current) : DownSeeds([current], next).FirstOrDefault();
            if (factors == null || !Enumerable.Range(0, next).All(i => TermNorm(factors, i * Width) > 0))
                return null;
            double loss = Loss(factors);
            if (!double.IsFinite(loss))
                return null;
            current = Link(new(next, round, -1, 0, 0, Modes[delta > 0 ? AugmentMode : 3], loss, factors), current, "bridge");
        }
        return current;
    }

    private static Candidate[] BridgeSeeds(int rank, Candidate[][] population, long visit, int round)
    {
        var eligible = population.Where(group => group.Length > 0 && group[0].Rank < 48 &&
            Math.Abs(group[0].Rank - rank) is >= 2 and <= 4).ToArray();
        if (eligible.Length == 0)
            return [];
        var group = eligible[visit % eligible.Length];
        Candidate[] seeds = [group[0], .. group.Where(c => FitsScale(c.Factors)).Take(1)];
        return seeds.Distinct().Select(c => Bridge(c, rank, round)).OfType<Candidate>().ToArray();
    }

    private static Candidate[] TransferParents(Candidate[] group, int rank)
    {
        Candidate? main = group.FirstOrDefault(c => c.Rank == rank);
        Candidate? bound = group.FirstOrDefault(c => c.Rank == rank && FitsScale(c.Factors));
        return main == null ? [] : bound != null && bound != main ? [main, bound] : [main];
    }

    private static Candidate[] Transfers(Candidate[] sources, int rank, int round) =>
        sources.Select(c => Bridge(c, rank, round)).OfType<Candidate>().ToArray();
}
