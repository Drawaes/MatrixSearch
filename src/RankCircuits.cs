using System.Numerics;
using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    private sealed record CircuitPool(ulong[][] Axes, int Cover);
    private static readonly ConditionalWeakTable<RepairPoint, CircuitPool> Circuits = new();
    internal sealed record Route(long Visits = 0, long Proposed = 0, long Screened = 0, long Fits = 0, long Gains = 0,
        double Ms = 0, double? Best = null, long Competitive = 0, double Reward = 0, double RewardMs = 0, long Descendants = 0,
        long LocalGains = 0, long LocalRecords = 0, long Escapes = 0, long EscapeTrials = 0, double FollowupMs = 0,
        long Promising = 0);
    internal sealed partial class Progress
    {
        public Route[] Routes { get; set; } = [new(), new(), new(), new()];
        public long CompatibilityWins { get; set; }
    }

    // Pools belong to immutable points. A deterministic cache miss does not
    // consume the search RNG or change the sequence after a resume.
    private static CircuitPool PoolFor(RepairPoint p) => Circuits.GetValue(p, point =>
    {
        int[] r = GridResidual(point.Values, point.D);
        Random random = new(709321);
        ulong[][] axes = new ulong[3][];
        for (int l = 0; l < 3; l++)
        {
            var supports = new HashSet<ulong>();
            for (int j = 0; j < 80; j++)
            {
                ulong mask = 0;
                foreach (int t in Circuit(point.Values, r, l, random, true))
                    mask |= 1UL << t;
                if (mask != 0)
                    supports.Add(mask);
            }
            axes[l] = supports.OrderBy(BitOperations.PopCount).Take(48).ToArray();
        }
        int cover = 64;
        foreach (ulong a in axes[0].Take(8))
            foreach (ulong b in axes[1].Take(8))
                foreach (ulong c in axes[2].Take(8))
                    cover = Math.Min(cover, BitOperations.PopCount(a | b | c));
        return new(axes, cover);
    });

    private static int[] ThreeWay(RepairPoint p, int k, int count, Random rng)
    {
        var axes = PoolFor(p).Axes;
        if (axes.Any(x => x.Length == 0))
            return [];
        int rank = p.Values.Length / Width;
        HashSet<ulong> seen = [];
        List<int> result = new(count * k);
        for (int j = 0; j < 3 * count && seen.Count < count; j++)
        {
            ulong bits = 0;
            int start = rng.Next(3);
            for (int i = 0; i < 3; i++)
            {
                var list = axes[(start + i) % 3];
                ulong best = list[rng.Next(list.Length)];
                if (j % 4 != 0)
                    for (int u = 1; u < 8; u++)
                    {
                        ulong next = list[rng.Next(list.Length)];
                        if (BitOperations.PopCount(next | bits) < BitOperations.PopCount(best | bits))
                            best = next;
                    }
                bits |= best;
            }
            if (BitOperations.PopCount(bits) > k)
                continue;
            while (BitOperations.PopCount(bits) < k)
                bits |= 1UL << rng.Next(rank);
            if (!seen.Add(bits))
                continue;
            while (bits != 0)
            {
                result.Add(BitOperations.TrailingZeroCount(bits));
                bits &= bits - 1;
            }
        }
        return result.ToArray();
    }

    // Preserve complete overlapping dependencies, including groups excluded by
    // a stronger test. Supersets need a fresh certificate of their own.
    private static int[] GrowSupports(ulong[] supports, int rank, int size, int count, Random rng)
    {
        List<int> groups = [];
        HashSet<ulong> seen = [];
        for (int trial = 0; trial < 3 * count && seen.Count < count; trial++)
        {
            ulong mask = supports[rng.Next(supports.Length)];
            if (BitOperations.PopCount(mask) > size)
                continue;
            for (int j = 0; j < 6; j++)
            {
                ulong candidate = mask | supports[rng.Next(supports.Length)];
                if (BitOperations.PopCount(candidate) <= size)
                    mask = candidate;
            }
            while (BitOperations.PopCount(mask) < size)
                mask |= 1UL << rng.Next(rank);
            if (!seen.Add(mask))
                continue;
            while (mask != 0)
            {
                groups.Add(BitOperations.TrailingZeroCount(mask));
                mask &= mask - 1;
            }
        }
        return groups.ToArray();
    }

    private static int PickRoute(Progress h)
    {
        int cycle = (int)(h.GroupVisits % 10);
        if (cycle is 0 or 5)
            return 0;
        if (cycle == 1 && h.GroupVisits % 20 == 1)
            return 1;
        if (cycle is 2 or 6 or 8)
            return 2;
        if (cycle is 3 or 7 or 9)
            return 3;
        // Keep the comparison lanes even if one method dominates.
        return Enumerable.Range(0, 4).MaxBy(i =>
        {
            Route r = h.Routes[i];
            return (r.Reward + .01) / (100 + r.RewardMs);
        });
    }
    private static void CountRoute(Progress h, int route, int proposed, int screened, int fits, int gains,
        double? loss, double initial, long started, double merit = 0)
    {
        var r = h.Routes[route];
        long competitive = loss < .5 * initial ? 1 : 0;
        var updated = r with
        {
            Reward = r.Reward * .995 + merit,
            RewardMs = r.RewardMs * .995 + System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds,
            Visits = r.Visits + 1,
            Proposed = r.Proposed + proposed,
            Screened = r.Screened + screened,
            Fits = r.Fits + fits,
            Gains = r.Gains + gains,
            Competitive = r.Competitive + competitive,
            Promising = r.Promising + (loss < .01 ? 1 : 0),
            Best = loss is double v && (r.Best == null || v < r.Best) ? v : r.Best,
            Ms = r.Ms + System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds
        };
        var routes = (Route[])h.Routes.Clone();
        routes[route] = updated;
        h.Routes = routes;
    }
}
