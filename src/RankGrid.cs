internal static partial class RankGpu
{
    private static readonly int[] Grids = [1, 2, 4, 8, 3, 6, 12, 16];
    internal sealed record GridLeader(int Denominator, int Errors, long Squared, int Round, int[] Values, int RequiredMisses = -1);
    private static readonly int[] RequiredCells = Formulas.Target(4);
    private const int TargetWeight = 8;
    private static int CellWeight(int n) => RequiredCells[n] == 1 ? TargetWeight : 1;
    internal readonly record struct GridCost(int RequiredMisses, int Extra, long Squared)
    {
        public double Energy(int d) => TargetWeight * RequiredMisses + Extra + .25 * Squared / Math.Pow(d, 6);
    }

    private static GridCost SplitCost(int[] residual)
    {
        int missing = 0, extra = 0;
        long squared = 0;
        for (int n = 0; n < residual.Length; n++)
        {
            int r = residual[n];
            if (r == 0)
                continue;
            if (RequiredCells[n] == 1)
                missing++;
            else
                extra++;
            squared += (long)r * r;
        }
        return new(missing, extra, squared);
    }
    internal sealed partial class Progress
    {
        // Replace records and arrays on improvement so a pending checkpoint owns a stable view.
        public GridLeader?[] GridLeaders { get; set; } = new GridLeader?[Grids.Length];
        public long Boxes { get; set; }
        public long Infeasible { get; set; }
        public long Expanded { get; set; }
        public long Forced { get; set; }
        public long Branches { get; set; }
        public long Cutoffs { get; set; }
        public int MaxVariables { get; set; }
        public long FreezeStages { get; set; }
        public long ExactLegTests { get; set; }
        public long EquationWins { get; set; }
        public long GridSeeds { get; set; }
        public long CoverageHits { get; set; }
        public long CoverageMisses { get; set; }
        internal double EquationGain;
    }

    private static object GridSummary(Progress h) => new
    {
        h.Boxes,
        h.Infeasible,
        h.Expanded,
        h.Forced,
        h.Branches,
        h.Cutoffs,
        h.MaxVariables,
        h.FreezeStages,
        h.ExactLegTests,
        h.EquationWins,
        h.GridSeeds,
        h.CoverageHits,
        h.CoverageMisses,
        joint = new { h.JointSystems, h.JointConflicts, h.JointConsistent, h.JointAssignments, h.JointExact, h.JointWidth },
        repair = RepairSummary(h),
        leaders = h.GridLeaders.OfType<GridLeader>().Select(g => new
        {
            g.Denominator,
            g.Errors,
            g.Squared,
            g.Round,
            g.RequiredMisses,
            extra = g.Errors - g.RequiredMisses,
            correctTargets = 64 - g.RequiredMisses
        })
    };

    private static void ValidateGrids(Progress h, int rank)
    {
        ValidateRepair(h, rank);
        if (h.JointSystems < 0 || h.JointConflicts < 0 || h.JointConsistent < 0 || h.JointAssignments < 0 ||
           h.JointExact < 0 || h.JointExact > h.JointAssignments || h.JointWidth < 0 || h.JointWidth > rank * 16 ||
           h.JointConflicts + h.JointConsistent != h.JointSystems)
            throw new InvalidDataException("Invalid joint solver counters");
        if (h.CoverageHits < 0 || h.CoverageMisses < 0 || h.GridLeaders.Length != Grids.Length || h.Boxes < 0 || h.Infeasible < 0 || h.Infeasible > h.Boxes ||
            h.Expanded < 0 || h.Expanded > h.Boxes || h.Forced < 0 || h.Branches < 0 || h.Cutoffs < 0 ||
            h.MaxVariables is < 0 or > 96 || h.FreezeStages < 0 || h.ExactLegTests < 0 ||
            h.EquationWins < 0 || h.GridSeeds < 0)
            throw new InvalidDataException("Invalid grid-search counters");
        for (int i = 0; i < Grids.Length; i++)
        {
            if (h.GridLeaders[i] is not { } g)
                continue;
            if (g.Denominator != Grids[i] || g.Values.Length != rank * Width || !HasProducts(g.Values) ||
                g.Values.Where((x, j) => Math.Abs((long)x) > GridLimit(j, g.Denominator)).Any() ||
                GridScore(GridResidual(g.Values, g.Denominator)) != (g.Errors, g.Squared))
                throw new InvalidDataException("Incorrect grid leader");
            int missing = SplitCost(GridResidual(g.Values, g.Denominator)).RequiredMisses;
            if (g.RequiredMisses == -1)
                h.GridLeaders[i] = g with { RequiredMisses = missing };
            else if (g.RequiredMisses != missing)
                throw new InvalidDataException("Incorrect target count");
        }
    }

    // Unit peaks on the first two legs keep products and residuals within Int32.
    private static int GridLimit(int site, int d) => site % Width < 32 ? d : 64 * d;

    internal static int[] GridResidual(int[] f, int d)
    {
        int[] r = Formulas.Target(4);
        for (int n = 0; n < r.Length; n++)
            r[n] *= d * d * d;
        for (int t = 0; t < f.Length; t += Width)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int ab = f[t + i] * f[t + 16 + j];
                    if (ab == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        r[256 * i + 16 * j + k] -= ab * f[t + 32 + k];
                }
        return r;
    }

    private static (int Errors, long Squared) GridScore(int[] residual)
    {
        int count = 0;
        long sum = 0;
        foreach (int r in residual)
            if (r != 0)
            {
                count++;
                sum += (long)r * r;
            }
        return (count, sum);
    }

    private static void KeepGrid(Progress h, int slot, int[] f, int[] residual, int round)
    {
        if (!HasProducts(f))
            return;
        var score = SplitCost(residual);
        int errors = score.RequiredMisses + score.Extra;
        var old = h.GridLeaders[slot];
        if (old != null)
        {
            var previous = new GridCost(old.RequiredMisses, old.Errors - old.RequiredMisses, old.Squared);
            if (score.Energy(Grids[slot]) >= previous.Energy(Grids[slot]))
                return;
            if (errors < old.Errors)
            {
                h.EquationWins++;
                int before = InvariantScore(GridResidual(old.Values, old.Denominator));
                int after = InvariantScore(residual);
                // A coordinate-only improvement earns limited scheduling credit.
                // Keep proof and invariant counters separate.
                double fraction = (double)(old.Errors - errors) / old.Errors;
                if (after <= before)
                    h.EquationGain = Math.Max(h.EquationGain, .025 * fraction);
                if (before > after)
                    h.EquationGain = Math.Max(h.EquationGain, (double)(before - after) / before);
            }
        }
        var updated = (GridLeader?[])h.GridLeaders.Clone();
        updated[slot] = new(Grids[slot], errors, score.Squared, round, (int[])f.Clone(), score.RequiredMisses);
        h.GridLeaders = updated;
        if (f.Length <= 47 * Width && h.RepairPool.Length != 0 && errors > 0 &&
            score.Energy(Grids[slot]) < Math.Min(h.RepairPool[0].Energy, h.PriorityPoint?.Energy ?? double.MaxValue))
            h.PriorityPoint = new(Grids[slot], updated[slot]!.Values, score, ResidualPattern(residual), round);
    }

    internal static int SliceIndex(int leg, int coordinate, int b, int c) => leg switch
    {
        0 => coordinate * 256 + b * 16 + c,
        1 => c * 256 + coordinate * 16 + b,
        _ => b * 256 + c * 16 + coordinate
    };

    private static int[]? VerifiedGrid(int[] f, int d)
    {
        if (!HasProducts(f))
            return null;
        int[] scaled = Array.ConvertAll(f, x => x * (Scale / d));
        return Exact(scaled) ? scaled : null;
    }
}
