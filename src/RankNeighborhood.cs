internal static partial class RankGpu
{
    internal sealed record RepairPoint(int D, int[] Values, GridCost Cost, ulong Pattern, int Round)
    {
        internal double Energy => Cost.Energy(D);
    }

    internal sealed partial class Progress
    {
        public RepairPoint[] RepairPool { get; set; } = [];
        public RepairPoint? Walker { get; set; }
        public long TensorDeletions { get; set; }
        public long RepairVisits { get; set; }
        public long RepairBatches { get; set; }
        public long RepairTrials { get; set; }
        public long RepairPairs { get; set; }
        public long CoordinatedTrials { get; set; }
        public long CoordinatedWins { get; set; }
        public long CoordinatedStructural { get; set; }
        public long LiftVisits { get; set; }
        public long LiftRecords { get; set; }
        public long LiftStructural { get; set; }
        public ulong[] LiftSources { get; set; } = [];
        public long RepairDouble { get; set; }
        public long RepairTriple { get; set; }
        public long RepairUphill { get; set; }
        public long RepairWins { get; set; }
        public long RepairDeletions { get; set; }
        public long RepairTransforms { get; set; }
        public double RepairGpuMs { get; set; }
    }

    private static object RepairSummary(Progress h) => new
    {
        h.RepairVisits,
        h.RepairBatches,
        h.RepairTrials,
        h.RepairPairs,
        h.RepairDouble,
        h.RepairTriple,
        h.RepairUphill,
        h.RepairWins,
        h.RepairDeletions,
        h.RepairTransforms,
        h.RepairGpuMs,
        patterns = h.RepairPool.Length,
        best = h.RepairPool.FirstOrDefault() is { } p ? new
        {
            p.D,
            p.Round,
            p.Cost.RequiredMisses,
            p.Cost.Extra,
            p.Cost.Squared,
            correctTargets = 64 - p.Cost.RequiredMisses,
            p.Energy
        } : null
    };

    private static ulong ResidualPattern(int[] residual)
    {
        ulong h = 14695981039346656037UL;
        for (int n = 0; n < residual.Length; n++)
            if (residual[n] != 0)
                h = unchecked((h ^ (uint)(n + 1)) * 1099511628211UL);
        return h;
    }

    private static void ValidateRepair(Progress h, int rank)
    {
        ValidateExactWalk(h);
        if (h.Transfers.Length == 6)
            h.Transfers = [.. h.Transfers, new(), new(), new()];
        if (h.Frontier.Length > 6 || h.BoundChecks < h.BoundRejected || h.BoundRejected < h.SubsetHits ||
            h.SubsetHits < 0 || h.GuidedExpansions < 0 || h.ResidualVisits < 0 || h.ResidualFits < 0 ||
            h.ReplacementFits < 0 || h.ResidualFits + h.ReplacementFits > h.ResidualVisits ||
            h.ResidualStarts < 0 || h.ResidualPromising < 0 || h.ResidualRefits < 0 || h.GuidedSkipped < 0 ||
            h.ProtectedQuality < 0 || h.ProtectedSurvived < 0 || h.IntermediateSaves < 0 || h.DeepOrders < 0 ||
            h.BestResidualLoss is double loss && (!double.IsFinite(loss) || loss < 0 || h.ResidualTarget is < 34 or > 47))
            throw new InvalidDataException("Invalid completion statistics");
        if (h.CoordinatedTrials < h.CoordinatedWins || h.CoordinatedWins < 0 || h.CoordinatedStructural < 0 ||
            h.LiftVisits < h.LiftRecords || h.LiftRecords < 0 || h.LiftStructural < 0 || h.LiftSources.Length > 128 ||
            h.Fewest.Length > 4 || h.Simplest.Length > 4 || h.LeastLoss.Length > 4 || h.Transfers.Length != 9 ||
            h.DryGroups < 0 || h.RedirectedGroups < 0 || h.ObjectiveVisits < 0 || h.TransferAttempts < 0 ||
            h.GuidedReconstructions < h.SharedPatterns || h.SharedPatterns < h.CancellingPatterns ||
            h.CancellingPatterns < 0 || h.SharedPatterns < h.RepeatedPatterns || h.RepeatedPatterns < 0 ||
            h.GuidedLegChecks < 0 || h.GuidedRecords < 0 || h.GuidedStructural < 0 ||
            h.Transfers.Any(a => a.Visits < a.Records || a.Records < 0 || a.Structural < 0 || a.Followups < 0 ||
                a.LaterStructural < 0 || a.Remaining is < 0 or > 3 || a.Remaining > 0 && a.Winner == null) ||
            h.RepairVisits < 0 || h.RepairBatches < 0 || h.RepairTrials < 0 ||
            h.RepairPairs < 0 || h.RepairPairs > h.RepairTrials || h.RepairDouble < 0 || h.RepairTriple < 0 ||
            h.RepairDouble + h.RepairTriple > h.RepairTrials || h.RepairUphill < 0 || h.RepairWins < 0 ||
            h.RepairDeletions < 0 || h.RepairTransforms < 0 || h.RepairTransforms > h.RepairDeletions ||
            !double.IsFinite(h.RepairGpuMs) || h.RepairGpuMs < 0 || h.RepairPool.Length > 12 ||
            h.RepairPool.DistinctBy(p => p.Pattern).Count() != h.RepairPool.Length)
            throw new InvalidDataException("Invalid neighborhood checkpoint");
        foreach (var point in h.RepairPool.Concat(h.Representatives).Concat(h.Frontier).Concat(h.Fewest).Concat(h.LeastLoss).Concat(h.Simplest).Concat(h.Transfers.Select(a => a.Winner)).Append(h.Walker).Append(h.BlockParent).Append(h.PriorityPoint).OfType<RepairPoint>())
        {
            if (!Grids.Contains(point.D) || point.Values.Length != rank * Width || !HasProducts(point.Values) ||
                point.Values.Where((v, i) => Math.Abs((long)v) > GridLimit(i, point.D)).Any())
                throw new InvalidDataException("Invalid neighborhood coefficients");
            int[] r = GridResidual(point.Values, point.D);
            if (point.Cost != SplitCost(r) || point.Pattern != ResidualPattern(r))
                throw new InvalidDataException("Stale neighborhood score");
        }
    }

    private static RepairPoint RememberRepair(Progress h, int[] values, int d, int[] r, int round)
    {
        RepairPoint point = new(d, values, SplitCost(r), ResidualPattern(r), round);
        bool record = h.RepairPool.Length == 0 || point.Energy < h.RepairPool[0].Energy;
        if (record && (h.PriorityPoint == null || point.Energy < h.PriorityPoint.Energy))
            h.PriorityPoint = point;
        OfferBase(h, point, r, record);
        OfferFrontier(h, point);
        OfferObjectives(h, point);
        h.RepairPool = h.RepairPool.Append(point).OrderBy(p => p.Energy)
            .DistinctBy(p => p.Pattern).Take(12).ToArray();
        KeepGrid(h, Array.IndexOf(Grids, d), values, r, round);
        return point;
    }

    private static int[]? WalkRepairs(Progress h, int[] f, int d, int round, Random random, int steps,
        bool checkAll = false, int objective = 0)
    {
        double Score(GridCost c) => objective switch
        {
            1 => c.RequiredMisses + c.Extra + .001 * Math.Min(999, c.Energy(d)),
            2 => c.Squared / Math.Pow(d, 6) + .001 * (c.RequiredMisses + c.Extra),
            _ => c.Energy(d)
        };
        int[] r = GridResidual(f, d);
        RepairPoint point = RememberRepair(h, f, d, r, round);
        h.Walker = point;
        if (point.Cost.Squared == 0)
            return VerifiedGrid(f, d);
        for (int step = 0; step < steps; step++)
        {
            RepairMoves moves = new(f, d, r);
            moves.Generate(random, checkAll || h.RepairBatches % 8 != 7);
            if (moves.Count == 0)
                break;
            h.RepairGpuMs += moves.Evaluate();
            h.RepairBatches++;
            h.RepairTrials += moves.Count;
            h.RepairPairs += moves.Paired;
            h.CoordinatedTrials += moves.Coordinated;
            h.RepairDouble += moves.TwoLeg;
            h.RepairTriple += moves.ThreeLeg;
            // Sample an escape when descent stalls. Cool over several visits,
            // with periodic reheating and a separate persistent best pool.
            double temperature = 4 * Math.Exp(-3 * (h.RepairBatches % 32) / 32.0);
            int best = 0, tie = -1, escape = 0;
            double low = double.PositiveInfinity, noisy = double.PositiveInfinity;
            for (int i = 0; i < moves.Count; i++)
            {
                GridCost cost = moves.Cost(i);
                if (checkAll)
                {
                    int[] test = moves.Apply(i);
                    if (!HasProducts(test) || test.Where((v, j) => Math.Abs(v) > GridLimit(j, d)).Any() ||
                        SplitCost(GridResidual(test, d)) != cost)
                        throw new InvalidOperationException($"Repair CPU/GPU disagreement at proposal {i}");
                }
                double energy = Score(cost);
                if (energy < low)
                {
                    best = i;
                    low = energy;
                    tie = -1;
                }
                else if (energy == low)
                    tie = i;
                double sample = energy + temperature * Math.Log(-Math.Log(1 - random.NextDouble()));
                if (sample < noisy)
                {
                    escape = i;
                    noisy = sample;
                }
            }
            int choice = low < Score(point.Cost) ? best : escape;
            double previousBest = h.RepairPool[0].Energy;
            if (objective == 0 && tie >= 0 && low > 0 && (h.RepairPool.Length < 12 || low < h.RepairPool[^1].Energy))
            {
                int alternative = tie == choice ? best : tie;
                int[] sibling = moves.Apply(alternative);
                int[] residual = GridResidual(sibling, d);
                if (SplitCost(residual) != moves.Cost(alternative) || !HasProducts(sibling))
                    throw new InvalidOperationException("Invalid tied GPU result");
                long beforeSibling = h.InvariantWins;
                RememberRepair(h, sibling, d, residual, round);
                if (alternative < moves.Coordinated)
                    h.CoordinatedStructural += h.InvariantWins - beforeSibling;
            }
            double change = Score(moves.Cost(choice)) - Score(point.Cost);
            if (change > 0 && random.NextDouble() >= Math.Exp(-change / temperature))
                continue;
            f = moves.Apply(choice);
            r = GridResidual(f, d);
            if (moves.Cost(choice) != SplitCost(r) || !HasProducts(f))
                throw new InvalidOperationException("Invalid GPU repair result");
            if (change > 0)
                h.RepairUphill++;
            if (previousBest > moves.Cost(choice).Energy(d))
                h.RepairWins++;
            long beforeMove = h.InvariantWins;
            point = RememberRepair(h, f, d, r, round);
            if (choice < moves.Coordinated)
            {
                if (change < 0)
                    h.CoordinatedWins++;
                h.CoordinatedStructural += h.InvariantWins - beforeMove;
            }
            h.Walker = point;
            if (point.Cost.Squared == 0)
                return VerifiedGrid(f, d);
        }
        return null;
    }

    private static int[]? RepairNeighborhood(double[]? source, int rank, Progress h, int seed, int round, out double ms,
        Progress[] history, int[] ranks, Candidate[] leaders, int ceiling, bool structural = false)
    {
        ms = 0;
        long visit = h.RepairVisits++;
        h.StructuralCredit *= .99;
        long cycle = visit / 2;
        Random random = new(unchecked(seed ^ rank * 73856093 ^ (int)visit * 19349663));
        bool productive = h.DryRepairs < 12 && h.InvariantWins > h.GroupLanes.Sum(l => l.StructuralWins);
        bool group = h.RepairPool.Length > 0 && visit % 2 != 0 && !(productive && cycle % 4 == 1);
        bool redirect = group && h.DryGroups >= 24 && cycle % (h.DryGroups >= 64 ? 8 : 4) != 0;
        int task = structural ? 8 : redirect ? (int)(h.RedirectedGroups++ % 8) : -1;
        if (structural)
            redirect = true;
        int[]? exactSeed = null;
        bool explore = source?.Length == 48 * Width && ceiling == 48;
        // Keep an independent sample of small coordinated releases even when
        // the general group selector is redirecting dry visits to exact walks.
        if (explore && rank == 47 && visit % 8 == 3 && h.RepairPool.Length > 0 && h.Bases.Length > 0 &&
            h.Representatives.FirstOrDefault(p => Profile(p).Minimum is >= 11 and <= 22) is { } root)
            return SearchGroups(h, rank, round, random, ref ms, root);
        bool dry = h.ProtectedVisits >= 12 && h.ProtectedSurvived == 0;
        if (task == 0 && dry && explore && h.RedirectedGroups / 8 % 4 != 0)
            task = 8;
        if (task == 0 && h.LocalPool.Length > 0)
            return h.Protected.Length > 0 ? GrowProtected(h, random, round, ref ms) : RevisitLocal(h, round, random, ref ms, true);
        if (task == 1 && leaders.Length > 0)
        {
            if (h.GuidedReconstructions < 12 || h.GuidedRecords + h.GuidedStructural > 0 || h.RedirectedGroups % 64 == 2)
                return GuidedReconstruction(h, leaders, round, random, ref ms);
            h.GuidedSkipped++;
            task = explore ? 8 : 4;
        }
        if (explore && task == 7)
            task = 8;
        if (task == 8)
        {
            int top = Array.IndexOf(ranks, 47);
            var owner = top < 0 ? h : history[top];
            h.StructuralRedirects++;
            var solution = ExactWalk(owner, source, random, out exactSeed);
            if (solution != null)
                return solution;
            if (top >= 0 && exactSeed != null && owner.ExactWalks % 3 != 0)
            {
                solution = CompressWalk(owner, exactSeed, round, random, ref ms);
                if (solution != null)
                    return solution;
            }
        }
        if (task is 4 or 6 or 7)
            return SearchResidual(h, rank, round, random, ceiling, ranks, history, ref ms, task == 4);
        if (group && !redirect)
        {
            long prior = h.InvariantWins;
            var answer = SearchGroups(h, rank, round, random, ref ms);
            if (h.InvariantWins > prior)
                h.DryRepairs = 0;
            return answer;
        }
        int[]? f = null;
        int d = 0;
        if (exactSeed != null)
        {
            d = WalkGrid;
            f = DropProducts(exactSeed, d, rank, random, true, h.ExactSeeds++ % 3 == 2);
        }
        int arm = -1;
        bool follow = false;
        if ((task is 2 or 5 || !redirect && cycle % 4 == 3) && h.RepairPool.Length > 0)
        {
            f = TryTransfer(h, rank, history, ranks, random, out d, out arm, out follow, ceiling);
            if (f != null && f.Length != rank * Width)
                return VerifiedGrid(f, d) ?? throw new InvalidOperationException("Invalid intermediate rank");
        }
        if (!redirect && cycle % 4 == 0 || h.RepairPool.Length == 0)
        {
            int variant = cycle == 0 ? 0 : (int)((cycle / 4 - 1) * 37 % 72) + 1;
            bool compound = cycle > 0 && cycle % 12 != 0;
            int[]? control = compound ? CompoundControl(source, random, out d) : null;
            if (control != null)
                h.CompoundSeeds++;
            else
                control = RepairControl(source, variant, out d);
            if (rank <= 44 && cycle > 0 && cycle % 12 == 0)
            {
                d = 4;
                var tensor = cycle % 24 == 0 ? RecursiveSeed : MixedSeed;
                control = Array.ConvertAll(tensor, v => (int)(v * 4));
                if (VerifiedGrid(control, d) == null)
                    throw new InvalidOperationException("Invalid tensor seed");
                h.TensorDeletions++;
            }
            if (control != null)
            {
                f = DropProducts(control, d, rank, random, cycle > 0 && (cycle % 8 == 0 ^ cycle / 288 % 2 == 1), compound && cycle % 8 == 0);
                h.RepairDeletions++;
                if (variant != 0)
                    h.RepairTransforms++;
                if (!NewStructure(h, f, d, []) && h.RepairPool.Length > 0 && cycle % 16 != 0 && h.DryGroups < 24)
                {
                    h.DivertedRepairs++;
                    return SearchGroups(h, rank, round, random, ref ms);
                }
            }
        }
        if (f == null)
        {
            RepairPoint? p = redirect || cycle % 4 == 2 ? ObjectiveParent(h, random) : h.Walker;
            if (p != null)
                (f, d) = (p.Values, p.D);
            else if (h.GridLeaders.OfType<GridLeader>().MinBy(g => new GridCost(g.RequiredMisses,
                         g.Errors - g.RequiredMisses, g.Squared).Energy(g.Denominator)) is { } g)
                (f, d) = (g.Values, g.Denominator);
            else
                return null;
        }
        double before = h.RepairGpuMs;
        long previous = h.InvariantWins;
        double oldEnergy = h.RepairPool.FirstOrDefault()?.Energy ?? double.MaxValue;
        int objective = follow ? random.Next(1, 3) : redirect || cycle % 4 == 2 ? (int)(h.ObjectiveVisits % 3) : 0;
        int[]? exact = WalkRepairs(h, f, d, round, random, productive || arm >= 0 ? 6 : 4, objective: objective);
        if (arm >= 0)
            RewardTransfer(h, arm, follow, previous, oldEnergy);
        h.DryRepairs = h.InvariantWins > previous ? 0 : h.DryRepairs + 1;
        ms += h.RepairGpuMs - before;
        return exact;
    }

    // Correct a whole residual fiber with one new product on the same grid.
    // The factors on the other two axes are scaled coordinate vectors.
    private static int[]? LiftGrid(Progress lower, Progress h, out int d, int steps = 1)
    {
        d = 0;
        foreach (var p in TransferParents(lower))
        {
            ulong key = CoordinateId(p);
            if (h.LiftSources.Contains(key) || p.Cost.Squared == 0)
                continue;
            h.LiftSources = [.. h.LiftSources.TakeLast(127), key];
            int[] current = p.Values;
            for (int i = 0; i < steps; i++)
            {
                int[]? next = ExtendFiber(current, p.D);
                if (next == null)
                    break;
                current = next;
            }
            if (current.Length != p.Values.Length + steps * Width && GridResidual(current, p.D).AsSpan().ContainsAnyExcept(0))
                continue;
            d = p.D;
            return current;
        }
        return null;
    }

    private static int[]? ExtendFiber(int[] current, int den)
    {
        int[] r = GridResidual(current, den);
        int[]? best = null;
        double gain = 0;
        int scale = den * den;
        foreach (int n in Enumerable.Range(0, 4096).Where(i => r[i] != 0)
                     .OrderByDescending(i => CellWeight(i) * Math.Abs((long)r[i])).Take(16))
        {
            int[] coord = [n >> 8, n >> 4 & 15, n & 15];
            for (int l = 0; l < 3; l++)
            {
                int a = (l + 1) % 3, b = (l + 2) % 3;
                int[] product = new int[Width];
                product[16 * a + coord[a]] = product[16 * b + coord[b]] = den;
                double improvement = 0;
                for (int k = 0; k < 16; k++)
                {
                    int cell = SliceIndex(l, k, coord[a], coord[b]);
                    int v = r[cell];
                    if (v == 0 || v % scale != 0 || Math.Abs(v / scale) > GridLimit(16 * l, den))
                        continue;
                    product[16 * l + k] = v / scale;
                    improvement += CellWeight(cell) + .25 * v * (double)v / Math.Pow(den, 6);
                }
                if (improvement > gain)
                    (best, gain) = (product, improvement);
            }
        }
        return best == null ? null : [.. current, .. best];
    }
}
