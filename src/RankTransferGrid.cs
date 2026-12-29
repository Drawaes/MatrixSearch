internal static partial class RankGpu
{
    internal sealed record TransferArm(long Visits = 0, long Records = 0, long Structural = 0,
        long Followups = 0, long LaterStructural = 0, RepairPoint? Winner = null, int Remaining = 0);
    internal sealed partial class Progress
    {
        public RepairPoint[] Fewest { get; set; } = [];
        public RepairPoint[] LeastLoss { get; set; } = [];
        public RepairPoint[] Simplest { get; set; } = [];
        public TransferArm[] Transfers { get; set; } = Enumerable.Range(0, 9).Select(_ => new TransferArm()).ToArray();
        public long TransferAttempts { get; set; }
        public long DryGroups { get; set; }
        public long RedirectedGroups { get; set; }
        public long ObjectiveVisits { get; set; }
    }

    private static void OfferObjectives(Progress h, RepairPoint point)
    {
        static RepairPoint[] Top(IEnumerable<RepairPoint> all, Func<RepairPoint, double> key) =>
            all.OrderBy(key).ThenBy(p => p.Energy).DistinctBy(p => p.Pattern).Take(4).ToArray();
        h.Fewest = Top(h.Fewest.Append(point), p => Wrong(p));
        h.LeastLoss = Top(h.LeastLoss.Append(point), SquaredLoss);
        // Exclude arbitrarily sparse but useless decompositions.
        double cap = 2 * Math.Min(h.RepairPool.FirstOrDefault()?.Energy ?? point.Energy, point.Energy);
        h.Simplest = Top(h.Simplest.Append(point).Where(p => p.Energy <= cap), p => Sparsity(p) + Simplicity(p) / 100000);
    }

    private static void RestoreObjectives(Progress h)
    {
        if (h.DryGroups == 0 && h.GroupLanes.All(l => l.Wins + l.Promising + l.StructuralWins == 0))
            h.DryGroups = h.GroupLanes.Sum(l => l.Fitted);
        if (h.Fewest.Length != 0)
            return;
        foreach (var p in h.RepairPool.Concat(h.Coordinates.Concat(h.Bases).Select(b => b.Point)))
            OfferObjectives(h, p);
        foreach (var g in h.GridLeaders.OfType<GridLeader>())
        {
            if (!HasProducts(g.Values))
                continue;
            var r = GridResidual(g.Values, g.Denominator);
            OfferObjectives(h, new(g.Denominator, g.Values, SplitCost(r), ResidualPattern(r), g.Round));
        }
    }

    private static RepairPoint? ObjectiveParent(Progress h, Random rng)
    {
        int choice = (int)(h.ObjectiveVisits++ % 6);
        var pool = choice switch
        {
            0 => h.Fewest,
            1 => h.LeastLoss,
            2 => h.Simplest,
            3 => h.Bases.Select(b => b.Point).ToArray(),
            4 => h.Frontier,
            _ => h.RepairPool
        };
        if (pool.Length == 0)
            return null;
        return pool[rng.Next(3) == 0 ? rng.Next(pool.Length) : 0];
    }

    private static object ObjectiveSummary(Progress h) => new
    {
        fewest = h.Fewest.Select(p => new { p.Round, wrong = Wrong(p), p.Cost.RequiredMisses, loss = SquaredLoss(p) }),
        leastLoss = h.LeastLoss.Select(p => new { p.Round, wrong = Wrong(p), loss = SquaredLoss(p) }),
        simplest = h.Simplest.Select(p => new { p.Round, wrong = Wrong(p), nnz = Sparsity(p), size = Simplicity(p) }),
        transfers = h.Transfers.Select((a, i) => new
        {
            distance = i < 3 ? i + 1 : 2 - i,
            a.Visits,
            a.Records,
            a.Structural,
            a.Followups,
            a.LaterStructural,
            a.Remaining
        })
    };

    private static IEnumerable<RepairPoint> TransferParents(Progress source) =>
        source.Transfers.Select(a => a.Winner).OfType<RepairPoint>()
            .Concat(source.Frontier).Concat(source.Bases.Take(2).Select(b => b.Point)).Concat(source.RepairPool.Take(3))
            .Concat(source.Fewest).Concat(source.LeastLoss).Concat(source.Simplest).DistinctBy(CoordinateId);

    // Each step removes an original product. Preserve recently appended terms
    // on the first compression to avoid simply reversing a successful lift.
    private static int[] CompressGrid(RepairPoint p, int steps, Random rng, bool preserve, List<int[]>? path = null)
    {
        var f = p.Values;
        for (int i = 0; i < steps; i++)
        {
            int count = f.Length / Width;
            int[] residual = GridResidual(f, p.D);
            if (!residual.AsSpan().ContainsAnyExcept(0))
                break;
            var candidates = new List<(int Term, double Energy)>();
            for (int t = 0; t < count - (preserve ? 3 : 0); t++)
            {
                int[] r = (int[])residual.Clone();
                int offset = t * Width;
                for (int a = 0; a < 16; a++)
                    for (int b = 0; b < 16; b++)
                    {
                        int w = f[offset + a] * f[offset + 16 + b];
                        if (w == 0)
                            continue;
                        for (int c = 0; c < 16; c++)
                            r[a * 256 + b * 16 + c] += w * f[offset + 32 + c];
                    }
                candidates.Add((t, SplitCost(r).Energy(p.D)));
            }
            var sorted = candidates.OrderBy(c => c.Energy).Take(4).ToArray();
            var chosen = sorted[sorted[0].Energy == 0 || rng.Next(2) == 0 ? 0 : rng.Next(sorted.Length)];
            int start = chosen.Term * Width;
            f = [.. f.AsSpan(0, start), .. f.AsSpan(start + Width)];
            if (chosen.Energy == 0)
                break;
            if (i + 1 < steps)
                path?.Add(f);
        }
        return f;
    }

    private static int[]? TryTransfer(Progress h, int rank, Progress[] history, int[] ranks, Random rng,
        out int d, out int arm, out bool follow, int ceiling)
    {
        d = 0;
        arm = -1;
        follow = false;
        long attempt = h.TransferAttempts++;
        if (attempt % 4 == 3)
        {
            int again = Enumerable.Range(0, 9).Select(i => (i + (int)(attempt / 4 % 9)) % 9)
                .FirstOrDefault(i => h.Transfers[i].Remaining > 0, -1);
            if (again >= 0)
            {
                var winner = h.Transfers[again].Winner!;
                arm = again;
                follow = true;
                d = winner.D;
                return winner.Values;
            }
        }
        int[] rotation = [5, 6, 7, 8, 0, 5, 3, 1, 4, 2, 6, 7, 8];
        int preferred = attempt % 3 == 2 ? Enumerable.Range(0, 9).MaxBy(i =>
        {
            var a = h.Transfers[i];
            return (1 + a.Records + 5 * a.Structural + 8 * a.LaterStructural) / (double)(2 + a.Visits + a.Followups);
        }) : rotation[(int)(attempt % rotation.Length)];
        for (int turn = 0; turn < 9; turn++)
        {
            int index = (preferred + turn) % 9;
            int distance = index < 3 ? index + 1 : 2 - index;
            int slot = Array.IndexOf(ranks, rank - distance);
            if (slot < 0 || ranks[slot] >= ceiling || Enumerable.Range(1, Math.Abs(distance) - 1)
                    .Any(i => !ranks.Contains(rank - Math.Sign(distance) * i)))
                continue;
            var other = history[slot];
            if (distance > 0)
            {
                if (LiftGrid(other, h, out d, distance) is not { } lifted)
                    continue;
                arm = index;
                return lifted;
            }
            foreach (var p in TransferParents(other))
            {
                // Allow four independently randomized compressions per source.
                ulong key = CoordinateId(p) ^ unchecked((ulong)(attempt / 7 % 4) * 0x9E3779B97F4A7C15UL);
                if (h.LiftSources.Contains(key) || p.Cost.Squared == 0)
                    continue;
                h.LiftSources = [.. h.LiftSources.TakeLast(127), key];
                arm = index;
                d = p.D;
                bool preserve = other.Transfers.Take(3).Any(a => a.Winner == p);
                if (distance > -3)
                    return CompressGrid(p, -distance, rng, preserve);
                int[]? best = null;
                double merit = double.PositiveInfinity;
                for (int trial = 0; trial < 3; trial++)
                {
                    h.DeepOrders++;
                    List<int[]> path = [];
                    var f = CompressGrid(p, -distance, rng, preserve && trial != 2, path);
                    if (f.Length != rank * Width)
                        return f;
                    foreach (var mid in path)
                    {
                        var state = history[Array.IndexOf(ranks, mid.Length / Width)];
                        var r = GridResidual(mid, d);
                        var candidate = new RepairPoint(d, mid, SplitCost(r), ResidualPattern(r), p.Round);
                        OfferFrontier(state, candidate);
                        if (state.Frontier.Contains(candidate))
                            h.IntermediateSaves++;
                    }
                    int[] residual = GridResidual(f, d);
                    double energy = SplitCost(residual).Energy(d);
                    if (energy == 0)
                        return f;
                    int bound = CompletionBound(residual, ceiling - rank - 1, 5);
                    double quality = energy + 12 * Math.Max(0, bound + rank - ceiling + 1) + 2 * bound;
                    if (quality < merit)
                    {
                        best = f;
                        merit = quality;
                    }
                }
                return best;
            }
        }
        return null;
    }

    private static void RewardTransfer(Progress h, int arm, bool follow, long prior, double energy)
    {
        long structural = h.InvariantWins - prior;
        bool record = h.RepairPool[0].Energy < energy;
        var next = (TransferArm[])h.Transfers.Clone();
        var a = next[arm];
        var winner = structural > 0 ? h.Bases[0].Point : record ? h.RepairPool[0] : a.Winner;
        next[arm] = a with
        {
            Visits = a.Visits + (follow ? 0 : 1),
            Records = a.Records + (record && !follow ? 1 : 0),
            Structural = a.Structural + (follow ? 0 : structural),
            Followups = a.Followups + (follow ? 1 : 0),
            LaterStructural = a.LaterStructural + (follow ? structural : 0),
            Winner = winner,
            Remaining = structural > 0 || record ? 3 : a.Remaining - (follow ? 1 : 0)
        };
        h.Transfers = next;
        if (!follow && arm < 3)
        {
            h.LiftVisits++;
            if (record)
                h.LiftRecords++;
            h.LiftStructural += structural;
        }
    }
}
