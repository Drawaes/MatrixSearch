using System.Numerics;

internal static partial class RankGpu
{
    internal sealed record EndpointStats(long Rational = 0, long Grid = 0, long Flips = 0, long Profiles = 0, long Repeated = 0,
        ulong[]? Seen = null, ulong[]? Sources = null, long UniqueSources = 0, long Laurent = 0, long Charts = 0);

    private static ulong IndependentMask(Random rng)
    {
        ulong mask = 0;
        // Sample both compact and unrestricted groups without reading elites.
        int local = rng.Next(3) == 0 ? 0 : rng.Next(8, 16);
        while (BitOperations.PopCount(mask) < local)
            mask |= 1UL << rng.Next(32, 48);
        while (BitOperations.PopCount(mask) < 16)
            mask |= 1UL << rng.Next(48);
        return mask;
    }

    private static ulong MutateCore(CorePlan plan, Random rng, int kind)
    {
        if (kind == 0 || plan.Families.Length == 0)
            return IndependentMask(rng);
        ulong parent = plan.Families[rng.Next(plan.Families.Length)].Mask;
        if (kind == 2 && plan.Families.Length > 1)
        {
            ulong other = plan.Families.MaxBy(t => BitOperations.PopCount(t.Mask ^ parent))!.Mask;
            ulong mask = parent & other;
            int[] choices = CoreSlots(parent ^ other);
            rng.Shuffle(choices);
            foreach (int i in choices.Take(16 - BitOperations.PopCount(mask)))
                mask |= 1UL << i;
            return mask;
        }
        if (kind == 1 && rng.Next(2) == 0)
        {
            ulong distant = IndependentMask(rng);
            if (BitOperations.PopCount(parent ^ distant) >= 16)
                return distant;
        }
        int swaps = kind == 1 ? rng.Next(8, 17) : rng.Next(1, 5);
        int[] remove = CoreSlots(parent), add = CoreSlots(~parent);
        rng.Shuffle(remove);
        rng.Shuffle(add);
        for (int i = 0; i < swaps; i++)
            parent ^= (1UL << remove[i]) | (1UL << add[i]);
        return parent;
    }

    private static CoreFamily[] DiverseFamilies(IEnumerable<CoreFamily> source)
    {
        var candidates = source.OrderBy(t => t.Loss).DistinctBy(t => t.Mask).ToArray();
        List<CoreFamily> keep = [];
        // Reserve slots for distinct dimension profiles before filling by loss.
        foreach (var f in candidates.GroupBy(x => x.Shape).Select(g => g.First()).Take(8).Concat(candidates))
        {
            if (keep.All(x => BitOperations.PopCount(f.Mask ^ x.Mask) >= 8))
                keep.Add(f);
            if (keep.Count >= 14)
                break;
        }
        return keep.ToArray();
    }

    private static ulong EndpointProfile(int[] f)
    {
        ulong[] codes = new ulong[48];
        for (int i = 0; i < 48; i++)
        {
            int[] profile = new int[3];
            for (int a = 0; a < 3; a++)
            {
                int k = i * Width + a * 16;
                int same = 0;
                for (int j = 0; j < 48; j++)
                    if (ParallelLeg(f, k, j * Width + 16 * a, out _, out _))
                        same++;
                profile[a] = same * 8 + FieldMatrixRank(f[k..(k + 16)], 4, 4);
            }
            Array.Sort(profile);
            codes[i] = (ulong)(profile[0] + 512 * (profile[1] + 512 * profile[2]));
        }
        Array.Sort(codes);
        return codes.Aggregate(1UL, (h, v) => MixGroup(h ^ v));
    }

    // Work in the actual leg spans. Rational archive entries use Scale, so
    // taking their triple products in an int grid would overflow.
    private static (int[] Factors, int Divisor) EndpointSource(ref CorePlan plan, Progress[] history, Random rng)
    {
        var stats = plan.Endpoints ?? new();
        int[] f;
        int divisor;
        var recent = plan.Plateau.Sources ?? [];
        int rerolls = 0;
        var archives = history.Where(h => h.CurveArchive.Count != 0).ToArray();
        if ((stats.Grid + stats.Rational) % 16 == 7)
        {
            var (num, den) = LaurentParameters[(int)(stats.Laurent % LaurentParameters.Length)];
            f = LaurentPoint(num, den);
            divisor = Scale;
            stats = stats with { Rational = stats.Rational + 1, Laurent = stats.Laurent + 1 };
        }
        else if ((stats.Grid + stats.Rational) % 16 == 11)
        {
            var bank = ChartBank.Value;
            // A coprime stride interleaves the curves in the archive.
            f = bank[(int)(stats.Charts * 197 % bank.Length)].ToArray();
            divisor = Scale;
            stats = stats with { Rational = stats.Rational + 1, Charts = stats.Charts + 1 };
        }
        else if (archives.Length != 0 && stats.Grid >= stats.Rational)
        {
            var h = archives[rng.Next(archives.Length)];
            var entry = h.CurveArchive[(int)(stats.Rational % h.CurveArchive.Count)];
            f = UnpackCurve(entry);
            while (recent.Contains(StateHash(f)) && rerolls < 4)
            {
                var alternate = archives[rng.Next(archives.Length)];
                f = UnpackCurve(alternate.CurveArchive[rng.Next(alternate.CurveArchive.Count)]);
                rerolls++;
            }
            if (!ValidArchivedCurve(f))
                throw new InvalidDataException("Invalid curve source");
            divisor = Scale;
            stats = stats with { Rational = stats.Rational + 1 };
        }
        else
        {
            var nodes = history.SelectMany(h => h.CurveSeeds.Concat(h.ExactPool.Select(x => x.Values)))
                .Where(node => node.Length == 48 * Width).ToArray();
            f = nodes.Length > 0 ? nodes[rng.Next(nodes.Length)] : Array.ConvertAll(CoreFixture.Value.Full, x => x * 4);
            while (nodes.Length > 1 && recent.Contains(StateHash(f)) && rerolls < 4)
            {
                f = nodes[rng.Next(nodes.Length)];
                rerolls++;
            }
            if (nodes.Length == 0)
                for (int i = 0; i < f.Length; i += Width)
                    if (!BalanceTerm(f, i))
                        throw new InvalidDataException("Cannot normalize fallback grid");
            divisor = WalkGrid;
            var visited = new HashSet<ulong> { StateHash(f) };
            var temporary = new Progress();
            int steps = rng.Next(1, 8);
            for (int i = 0; i < steps; i++)
            {
                var next = WalkFlip(f, rng, temporary, visited);
                if (next == null)
                    break;
                f = next;
                stats = stats with { Flips = stats.Flips + 1 };
            }
            if (!ValidNode(f))
                throw new InvalidDataException("Invalid grid source");
            stats = stats with { Grid = stats.Grid + 1 };
        }
        ulong profile = EndpointProfile(f), key = StateHash(f);
        var seen = stats.Seen ?? [];
        var sources = stats.Sources ?? [];
        bool known = seen.Contains(profile), repeat = sources.Contains(key);
        plan = plan with
        {
            Plateau = plan.Plateau with { Rerolls = plan.Plateau.Rerolls + rerolls, Sources = [.. recent.TakeLast(31), key] },
            Endpoints = stats with
            {
                Seen = known ? seen : [.. seen.TakeLast(1023), profile],
                Sources = repeat ? sources : [.. sources.TakeLast(4095), key],
                Profiles = stats.Profiles + (known ? 0 : 1),
                UniqueSources = stats.UniqueSources + (repeat ? 0 : 1),
                Repeated = stats.Repeated + (repeat ? 1 : 0)
            }
        };
        return (f, divisor);
    }

    private static CoreChart EndpointChart(ref CorePlan plan, Progress[] history, Random rng)
    {
        var (f, divisor) = EndpointSource(ref plan, history, rng);
        ulong mask = IndependentMask(rng);
        // Prefer groups of related factors on half the visits.
        if (rng.Next(2) == 0)
        {
            int anchor = rng.Next(48), axis = rng.Next(3);
            double Similarity(int term)
            {
                double score = 0;
                for (int h = 0; h < 3; h++)
                {
                    int j = 16 * ((axis + h) % 3);
                    double dot = 0, x = 0, y = 0;
                    for (int i = 0; i < 16; i++)
                    {
                        double u = f[anchor * Width + j + i], v = f[term * Width + j + i];
                        dot += u * v;
                        x += u * u;
                        y += v * v;
                    }
                    score += dot * dot / (x * y) * (h == 0 ? 2 : 1);
                }
                return score;
            }
            mask = 0;
            foreach (int t in Enumerable.Range(0, 48).OrderByDescending(t => Similarity(t) + .05 * rng.NextDouble()).Take(16))
                mask |= 1UL << t;
        }
        var digest = ResidualKey(f, mask);
        for (int retry = 0; retry < 4 && plan.ResidualKeys.Contains(digest); retry++)
        {
            plan = plan with { ResidualRepeats = plan.ResidualRepeats + 1 };
            var inside = CoreSlots(mask);
            var outside = CoreSlots(~mask);
            mask ^= (1UL << inside[rng.Next(16)]) | (1UL << outside[rng.Next(32)]);
            digest = ResidualKey(f, mask);
        }
        if (!plan.ResidualKeys.Contains(digest))
            RememberResidual(ref plan, digest);
        return EndpointResidual(f, divisor, mask, rng);
    }

    private static CoreChart EndpointResidual(int[] f, int divisor, ulong mask, Random rng)
    {
        int[] slots = CoreSlots(mask);
        var q = new double[3][][];
        for (int a = 0; a < 3; a++)
        {
            int[] legs = new int[4096];
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    legs[j * 256 + i] = f[slots[i] * Width + 16 * a + j];
            q[a] = FiberBasis(legs, 0);
        }
        float[] factors = LocalStarts(f, divisor, slots, q, 1, rng);
        int y = q[1].Length, z = q[2].Length;
        float[] target = new float[q[0].Length * y * z];
        for (int i = 0; i < q[0].Length; i++)
            for (int j = 0; j < y; j++)
                for (int k = 0; k < z; k++)
                {
                    double value = 0;
                    for (int t = 0; t < factors.Length; t += Width)
                        value += (double)factors[t + i] * factors[t + 16 + j] * factors[t + 32 + k];
                    target[(i * y + j) * z + k] = (float)value;
                }
        var frozen = CoreSlots(~mask).SelectMany(t => f[(t * Width)..((t + 1) * Width)]).ToArray();
        return new(frozen, q, target, factors, mask, divisor);
    }
}
