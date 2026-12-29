using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    private static readonly ConditionalWeakTable<RepairPoint, int[]> Pursuits = new();

    // Orthogonally project onto the tangent of one rank-one product at a
    // time. Its three vector derivatives share the central direction, which
    // must be counted only once. Then rescore against the remaining error.
    private static int[] Pursue(double[] f, int k)
    {
        double[] unit = new double[f.Length], g = new double[f.Length], r = new double[4096], v = new double[4096];
        if (!NormalizeLegs(f, unit, new double[f.Length / 16]))
            return Enumerable.Range(0, k).ToArray();
        Loss(f, r);
        int rank = f.Length / Width;
        bool[] used = new bool[rank];
        int[] result = new int[k];
        double[] term = new double[Width], step = new double[Width];
        for (int n = 0; n < k; n++)
        {
            Adjoint(unit, r, g);
            int best = -1;
            double high = -1;
            for (int t = 0; t < rank; t++)
            {
                if (used[t])
                    continue;
                int start = t * Width;
                for (int j = start + 16; j < start + Width; j += 16)
                {
                    double dot = Inner(unit.AsSpan(j, 16), g.AsSpan(j, 16));
                    for (int i = 0; i < 16; i++)
                        g[j + i] -= dot * unit[j + i];
                }
                double merit = Inner(g.AsSpan(start, Width), g.AsSpan(start, Width));
                if (merit > high)
                {
                    high = merit;
                    best = t;
                }
            }
            result[n] = best;
            used[best] = true;
            Array.Copy(unit, best * Width, term, 0, Width);
            Array.Copy(g, best * Width, step, 0, Width);
            Differential(term, step, v);
            for (int i = 0; i < 4096; i++)
                r[i] -= v[i];
        }
        return result;
    }
    private static int[] PursuitGroups(RepairPoint p, int k, int count, Random rng)
    {
        int[] top = Pursuits.GetValue(p, b => Pursue(Array.ConvertAll(b.Values, v => (double)v / b.D), 32));
        int rank = p.Values.Length / Width;
        List<int> result = [];
        HashSet<ulong> seen = [];
        for (int j = 0; j < count; j++)
        {
            ulong bits = 0;
            int keep = j == 0 ? k : rng.Next(3, k);
            for (int i = 0; i < keep; i++)
                bits |= 1UL << top[i];
            while (System.Numerics.BitOperations.PopCount(bits) < k)
                bits |= 1UL << (rng.Next(2) == 0 ? top[rng.Next(top.Length)] : rng.Next(rank));
            if (!seen.Add(bits))
                continue;
            while (bits != 0)
            {
                result.Add(System.Numerics.BitOperations.TrailingZeroCount(bits));
                bits &= bits - 1;
            }
        }
        return result.ToArray();
    }
}
