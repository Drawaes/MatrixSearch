internal static partial class RankGpu
{
    internal sealed record FreezeStats(long Tested = 0, long Pruned = 0, long Repeats = 0, long Admitted = 0, long Covered = 0,
        int MinVolume = 4097, ulong Mask = 0, string? Digest = null, int[]? Source = null, int Divisor = 0, long SupportTrials = 0, long SupportAdmitted = 0, long SupportRepeats = 0, long SupportPairs = 0,
        int SupportMinimum = 4097, double? SupportBest = null, double? ControlBest = null);

    // Grow three orthonormal bases. Prefer products whose legs add few
    // independent directions, with random tie breaking for diversity.
    private static ulong CompactMask(int[] f, Random rng)
    {
        double[] norm = new double[48 * 3];
        var legs = Array.ConvertAll(f, x => (double)x);
        for (int j = 0; j < norm.Length; j++)
            for (int i = 0; i < 16; i++)
                norm[j] += legs[j * 16 + i] * legs[j * 16 + i];
        ulong mask = 0;
        for (int step = 0; step < 16; step++)
        {
            int next = -1;
            double best = double.MaxValue;
            for (int t = 0; t < 48; t++)
            {
                if ((mask & (1UL << t)) != 0)
                    continue;
                double cost = rng.NextDouble() * .4;
                for (int a = 0; a < 3; a++)
                {
                    int j = t * 3 + a;
                    double len = 0;
                    for (int i = 0; i < 16; i++)
                        len += legs[16 * j + i] * legs[16 * j + i];
                    if (len > 1e-14 * norm[j])
                        cost += 1 + .25 * len / norm[j];
                }
                if (cost < best)
                {
                    best = cost;
                    next = t;
                }
            }
            mask |= 1UL << next;
            for (int a = 0; a < 3; a++)
            {
                int j = next * 3 + a;
                double len = 0;
                for (int i = 0; i < 16; i++)
                    len += legs[16 * j + i] * legs[16 * j + i];
                if (len <= 1e-14 * norm[j])
                    continue;
                for (int t = 0; t < 48; t++)
                {
                    if ((mask & (1UL << t)) != 0)
                        continue;
                    int b = t * 3 + a;
                    double dot = 0;
                    for (int i = 0; i < 16; i++)
                        dot += legs[16 * j + i] * legs[16 * b + i];
                    for (int i = 0; i < 16; i++)
                        legs[16 * b + i] -= dot / len * legs[16 * j + i];
                }
            }
        }
        return mask;
    }

    // A common denominator can be dropped. Reduce between multiplications
    // because rational archive numerators can overflow even a 64-bit product.
    private static int[] ResidueTensor(int[] f, ulong mask)
    {
        var tensor = new int[4096];
        foreach (int t in CoreSlots(mask))
        {
            int j = t * Width;
            for (int a = 0; a < 16; a++)
                if (f[j + a] != 0)
                    for (int b = 0; b < 16; b++)
                        if (f[j + 16 + b] != 0)
                        {
                            long pair = (long)f[j + a] * f[j + 16 + b] % Prime;
                            for (int c = 0; c < 16; c++)
                            {
                                int i = 256 * a + 16 * b + c;
                                tensor[i] = (int)((tensor[i] + pair * f[j + 32 + c]) % Prime);
                            }
                        }
        }
        return tensor;
    }

    private static int[]? FreezeRound(ref CorePlan plan, Progress[] history, int index, Random rng, int count, ref CoreArm arm,
        ref double ms)
    {
        var (f, divisor) = EndpointSource(ref plan, history, rng);
        int slot = index - 16;
        var data = plan.FreezeRoutes.ToArray();
        var s = data[slot];
        var db = history[0].Index;
        ulong mask = slot == 0 ? CompactMask(f, rng) : IndependentMask(rng);
        bool guided = slot == 0 && s.Tested % 2 == 0;
        if (guided)
        {
            mask = SupportMask(f, mask, rng, out int pairs);
            s = s with { SupportTrials = s.SupportTrials + 1, SupportPairs = s.SupportPairs + pairs };
        }
        var tensor = ResidueTensor(f, mask);
        s = s with { Tested = s.Tested + 1 };
        CoreChart? chart = null;
        if (CompletionBound(tensor, 15, 3) > 15)
            s = s with { Pruned = s.Pruned + 1 };
        else
        {
            string key = ResidualKey(f, mask);
            if (key == "0" || plan.ResidualKeys.Contains(key) || db != null && !db.Admit(Convert.FromHexString(key)))
            {
                s = s with { Repeats = s.Repeats + 1, SupportRepeats = s.SupportRepeats + (guided ? 1 : 0) };
                plan = plan with { ResidualRepeats = plan.ResidualRepeats + 1 };
            }
            else
            {
                RememberResidual(ref plan, key);
                chart = EndpointResidual(f, divisor, mask, rng);
                int volume = chart.Target.Length;
                if (guided)
                    s = s with { SupportAdmitted = s.SupportAdmitted + 1, SupportMinimum = Math.Min(volume, s.SupportMinimum) };
                if (volume < s.MinVolume)
                    s = s with { MinVolume = volume, Mask = mask, Digest = key, Source = f.ToArray(), Divisor = divisor };
                s = s with { Admitted = s.Admitted + 1, Covered = s.Covered + (db == null ? 0 : 1) };
            }
        }
        data[slot] = s;
        plan = plan with { FreezeRoutes = data };
        if (chart == null)
            return null;
        double? old = arm.Best;
        var proof = NumericalCore(ref plan, index, rng, Math.Min(count, 1024), ref arm, ref ms, chart, null, out _);
        if (arm.Best != old && arm.Best is { } best)
        {
            data[slot] = guided ? s with { SupportBest = best } : s with { ControlBest = best };
            plan = plan with { FreezeRoutes = data };
        }
        return proof;
    }

    private static void CheckFreeze(CorePlan p)
    {
        if (p.FreezeRoutes.Length != 2)
            throw new InvalidDataException("Missing freeze comparison");
        for (int i = 0; i < 2; i++)
        {
            var s = p.FreezeRoutes[i];
            if (s.Tested != p.Arms[16 + i].Visits || s.Pruned + s.Repeats + s.Admitted != s.Tested ||
               s.SupportTrials > s.Tested || s.SupportAdmitted + s.SupportRepeats > s.SupportTrials || s.SupportAdmitted > s.Admitted ||
               s.Covered < 0 || s.Covered > s.Admitted || s.Admitted < 0 || s.Pruned < 0 || s.Repeats < 0 ||
               (s.Admitted > 0) != (s.Source != null) || s.Source is { } f && (f.Length != 48 * Width || CoreSlots(s.Mask).Length != 16 ||
                ResidualKey(f, s.Mask) != s.Digest || s.Divisor <= 0))
                throw new InvalidDataException("Bad residual comparison");
        }
    }
}
