internal static partial class RankGpu
{
    private static readonly int[] NormLimits = [64, 128, 256, 512, 768, 1024, 1536, 2048, 3072];

    private static int TierPolicy(int tier) => tier < 4 ? 16 | 32 | (tier << 6) :
        16 | 32 | SavedLimit | (NormLimits[tier] << 16);

    private static void UpgradeTiers(Progress h)
    {
        if (h.Tiers.Length == 4)
            h.Tiers = [.. h.Tiers, .. NormLimits.Skip(4).Select(_ => new TierState())];
        if (h.WarmNormLoss.Length == 4)
            h.WarmNormLoss = [.. h.WarmNormLoss, .. new double?[NormLimits.Length - 4]];
    }

    internal sealed record TierState
    {
        public double RefinementRate { get; set; }
        public Refinement Jacobian { get; set; } = new();
        public long Starts { get; set; }
        public long Tightened { get; set; }
        public long Traps { get; set; }
        public long Repairs { get; set; }
        public int Stale { get; set; }
        public double Gain { get; set; }
    }

    private static void UpdateTiers(Progress state, Candidate[] before, Candidate[] after)
    {
        Candidate?[] old = NormLeaders(before), current = NormLeaders(after);
        for (int i = 0; i < NormLimits.Length; i++)
        {
            TierState tier = state.Tiers[i];
            double gain = current[i] == null ? 0 : old[i] == null ? 1 :
                Math.Clamp((old[i]!.Loss - current[i]!.Loss) / Math.Max(old[i]!.Loss, 1e-15), 0, 1);
            tier.Gain = .80 * tier.Gain + .20 * gain;
            tier.Stale = gain > 1e-5 ? 0 : tier.Stale + 1;
        }
    }

    // Each pair shares a target limit. Small batches rotate through the limits across visits.
    private static int[] TierPlan(Progress state, double[]?[] repairs, int pairs)
    {
        int[] plan = new int[pairs];
        double[] weights = new double[NormLimits.Length];
        int[] assigned = new int[weights.Length];
        for (int i = 0; i < weights.Length; i++)
        {
            TierState tier = state.Tiers[i];
            if (repairs[i] != null)
                tier.Traps++;
            double reward = Math.Min(3, Math.Sqrt(10000 * tier.Gain));
            weights[i] = .5 + (repairs[i] != null ? .1 : (1 + reward) / (1 + .1 * Math.Min(40, tier.Stale)));
        }
        for (int pair = 0; pair < pairs; pair++)
        {
            int choice = pairs < weights.Length
                ? (int)((state.NormStarts / 2 + pair) % weights.Length) : pair % weights.Length;
            if (pair >= weights.Length)
                for (int i = 0; i < weights.Length; i++)
                    if (weights[i] / (assigned[i] + 1) > weights[choice] / (assigned[choice] + 1))
                        choice = i;
            assigned[choice]++;
            plan[pair] = choice;
        }
        return plan;
    }

    private readonly record struct ProductGeometry(double PairCosine, double OpposingCosine, int Left, int Right);

    // The flattened pair cosine is invariant under rescaling individual
    // legs. The signed triple cosine detects opposing rank-one terms.
    private static ProductGeometry Geometry(ReadOnlySpan<double> factors)
    {
        Span<double> unit = stackalloc double[factors.Length];
        for (int i = 0; i < factors.Length; i += 16)
        {
            var leg = factors.Slice(i, 16);
            double length = Math.Sqrt(Dot16(leg, leg));
            for (int k = 0; k < 16; k++)
                unit[i + k] = length > 0 ? leg[k] / length : 0;
        }
        double pair = 0, opposite = 0;
        int left = -1, right = -1;
        for (int i = 0; i < factors.Length; i += Width)
            for (int j = i + Width; j < factors.Length; j += Width)
            {
                double a = Dot16(unit[i..], unit[j..]);
                double b = Dot16(unit[(i + 16)..], unit[(j + 16)..]);
                double c = Dot16(unit[(i + 32)..], unit[(j + 32)..]);
                pair = Math.Max(pair, Math.Max(Math.Abs(a * b), Math.Max(Math.Abs(b * c), Math.Abs(c * a))));
                if (-a * b * c <= opposite)
                    continue;
                opposite = -a * b * c;
                left = i / Width;
                right = j / Width;
            }
        return new(Math.Min(1, pair), Math.Min(1, opposite), left, right);

        static double Dot16(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
        {
            double dot = 0;
            for (int k = 0; k < 16; k++)
                dot += x[k] * y[k];
            return dot;
        }
    }

    // The CUDA pressure is a soft penalty. Only measured, feasible results qualify here.
    private static Candidate?[] NormLeaders(IEnumerable<Candidate> candidates)
    {
        Candidate?[] leaders = new Candidate?[NormLimits.Length];
        foreach (Candidate item in candidates)
        {
            if (item.Rank is < 42 or > 47 || !FitsScale(item.Factors))
                continue;
            double ratio = NormRatio(item.Factors);
            for (int i = 0; i < leaders.Length; i++)
                if (ratio <= NormLimits[i] && (leaders[i] == null || item.Loss < leaders[i]!.Loss))
                    leaders[i] = item;
        }
        return leaders;
    }

    private static IEnumerable<object> NormSummary(Candidate[] population)
    {
        Candidate?[] leaders = NormLeaders(population);
        for (int i = 0; i < leaders.Length; i++)
            if (leaders[i] is Candidate item)
                yield return new
                {
                    item.Rank,
                    limit = NormLimits[i],
                    ratio = NormRatio(item.Factors),
                    item.Mode,
                    item.Round,
                    item.Loss,
                    item.Policy,
                    item.Trace,
                    relativeError = Math.Sqrt(item.Loss) / 8
                };
    }

    private static double[]?[] AugmentNormLeaders(Candidate?[] leaders)
    {
        double[]?[] products = new double[]?[leaders.Length];
        for (int i = 0; i < leaders.Length; i++)
            if (leaders[i] is Candidate seed)
                products[i] = i > 0 && leaders[i - 1] == seed ? products[i - 1] : Augment(seed);
        return products;
    }
}
