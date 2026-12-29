using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed record SkewTrial(int B, long Pairs = 0, long Wins = 0, long Losses = 0, long BelowOne = 0,
        long ControlBelowOne = 0, double? Best = null, double? ControlBest = null, double Ms = 0, long Steps = 0, long ControlSteps = 0,
        double? FixedBest = null, double? ControlFixedBest = null, long FixedWins = 0);
    private sealed record SkewTerm(int[] Coefficients, int[] Powers);
    private sealed record SkewRecipe(int Denominator, SkewTerm[] Products);
    private static readonly Lazy<CoreChart[]> SkewCharts = new(BuildSkewCharts);

    private static CoreChart[] BuildSkewCharts()
    {
        using var stream = SolverTables.Embedded("RankSkewFamily.json");
        var recipe = JsonSerializer.Deserialize<SkewRecipe>(stream)!;
        if (recipe.Denominator != 1024 || recipe.Products.Length != 48 ||
           recipe.Products.Any(t => t.Coefficients.Length != Width || t.Powers.Length != Width ||
               t.Powers.Any(v => v is < -1 or > 1) || t.Coefficients.Any(v => Math.Abs((long)v) > 4096)))
            throw new InvalidDataException("Invalid skew family");

        // At b=1 multiply the first leg by four and divide all three by 16.
        // Check the full tensor before projecting the 16-term tail to a new target.
        var seed = recipe.Products.SelectMany(t => t.Coefficients.Select((v, i) => i < 16 ? 4 * v : v)).ToArray();
        if (!HasProducts(seed) || !ExactSkewControl(seed))
            throw new InvalidDataException("Invalid 48-product control");
        var tail = seed[(32 * Width)..];
        CoreChart Build(int a, int b)
        {
            var (fixed32, d) = SkewFrames.Build(ExpansionControl.Value, a, b);
            int[] tensor = GridResidual(fixed32, d);
            var axes = Enumerable.Range(0, 3).Select(i => FiberBasis(tensor, i)).ToArray();
            if (axes.Any(q => q.Length != 8))
                throw new InvalidDataException("Skew residual dimension");
            float[] target = CompressTarget(tensor, d, axes);
            if (Math.Abs(target.Sum(x => (double)x * x) - tensor.Sum(x => (double)x * x) / Math.Pow(d, 6)) > 1e-4)
                throw new InvalidDataException("Skew projection energy");
            float[] parent = LocalStarts(tail, 16, Enumerable.Range(0, 16).ToArray(), axes, 1, new Random(0));
            for (int t = 0; t < 16; t++)
            {
                double[] norms = Enumerable.Range(0, 3).Select(axis => Math.Sqrt(Enumerable.Range(0, 8)
                    .Sum(j => Math.Pow(parent[t * Width + axis * 16 + j], 2)))).ToArray();
                double size = Math.Cbrt(norms.Aggregate(1d, (x, y) => x * y));
                if (!(size > 0))
                    throw new InvalidDataException("Dead projected product");
                for (int l = 0; l < 3; l++)
                    for (int j = 0; j < 8; j++)
                        parent[t * Width + 16 * l + j] *= (float)(size / norms[l]);
            }
            return new(fixed32, axes, target, parent, OriginalCore, d);
        }
        var control = Build(1, 1);
        if (Loss(ExpandCore(control, control.Control)) > 1e-8)
            throw new InvalidDataException("Skew positive control");
        var charts = new[] { Build(-1, 1), Build(-1, 2) };
        if (charts.Any(c => Loss(ExpandCore(c, c.Control)) < 1))
            throw new InvalidDataException("Skew negative control");
        return [.. charts, control];
    }

    private static bool ExactSkewControl(int[] seed)
    {
        var target = Formulas.Target(4);
        for (int pos = 0; pos < 4096; pos++)
        {
            long total = 0;
            for (int j = 0; j < seed.Length; j += Width)
                total += (long)seed[j + pos / 256] * seed[j + 16 + pos / 16 % 16] * seed[j + 32 + pos % 16];
            if (total != 4096L * target[pos])
                return false;
        }
        return true;
    }

    private static bool SkewDue(CorePlan plan, long visits)
    {
        if (visits <= 0)
            return false;
        if (plan.Skew.Any(s => s.Pairs == 0))
            return true;
        if (visits % 64 != 23)
            return false;
        var s = plan.Skew[(visits / 64) % 2];
        return s.Pairs < 24 || s.Wins > s.Losses || visits / 128 % 4 == 0;
    }

    private static int[]? SkewRound(ref CorePlan plan, Random source, int count, ref CoreArm arm, ref double ms)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        int index = Array.FindIndex(plan.Skew, s => s.Pairs == 0);
        if (index < 0)
            index = (int)((arm.Visits / 64) % 2);
        var stat = plan.Skew[index];
        int seed = source.Next();
        var losses = new double[2];
        var fixedLoss = new double[2];
        var steps = new int[2];
        for (int pass = 0; pass < 2; pass++)
        {
            int side = (int)((stat.Pairs + pass) % 2);
            var chart = SkewCharts.Value[side == 0 ? 2 : index];
            // Independent parents prevent mixing coordinates between the two bases.
            var trial = new CoreArm("skew");
            var isolated = plan;
            var solution = NumericalCore(ref isolated, 0, new Random(seed), count, ref trial, ref ms, chart, null, out _);
            arm = arm with
            {
                Starts = arm.Starts + trial.Starts,
                Polished = arm.Polished + trial.Polished,
                Releases = arm.Releases + trial.Releases,
                ReleaseGains = arm.ReleaseGains + trial.ReleaseGains,
                NearFits = arm.NearFits + trial.NearFits
            };
            if (solution != null)
                return solution;
            if (isolated != plan)
                throw new InvalidDataException("Skew trial modified search state");
            fixedLoss[side] = trial.Best ?? throw new InvalidDataException("Missing fixed loss");
            var full = trial.Released ?? throw new InvalidDataException("Missing skew release");
            for (int j = 0; j < 110; j++)
            {
                var next = LocalNewton(full, CoreAll, null, ref ms, true);
                if (next == full)
                    break;
                full = next;
                steps[side]++;
            }
            var loss = losses[side] = Loss(full);
            if (!double.IsFinite(loss))
                throw new InvalidDataException("Nonfinite skew release");
            if (loss < .01 && CheckCoreIdentity(full) is { } exact)
                return exact;
            if (arm.ReleasedLoss == null || loss < arm.ReleasedLoss)
                arm = arm with { Released = full, ReleasedLoss = loss };
        }
        var updated = plan.Skew.ToArray();
        updated[index] = stat with
        {
            Pairs = stat.Pairs + 1,
            Wins = stat.Wins + (losses[1] < losses[0] ? 1 : 0),
            Losses = stat.Losses + (losses[1] > losses[0] ? 1 : 0),
            BelowOne = stat.BelowOne + (losses[1] < 1 ? 1 : 0),
            ControlBelowOne = stat.ControlBelowOne + (losses[0] < 1 ? 1 : 0),
            Steps = stat.Steps + steps[1],
            FixedBest = Math.Min(stat.FixedBest ?? double.MaxValue, fixedLoss[1]),
            ControlFixedBest = Math.Min(stat.ControlFixedBest ?? double.MaxValue, fixedLoss[0]),
            FixedWins = stat.FixedWins + (fixedLoss[1] < fixedLoss[0] ? 1 : 0),
            ControlSteps = stat.ControlSteps + steps[0],
            Best = Math.Min(stat.Best ?? double.MaxValue, losses[1]),
            ControlBest = Math.Min(stat.ControlBest ?? double.MaxValue, losses[0]),
            Ms = stat.Ms + timer.Elapsed.TotalMilliseconds
        };
        plan = plan with { Skew = updated };
        return null;
    }

    private static void ValidateSkew(SkewTrial[] trials)
    {
        if (trials.Length != 2 || trials.Where((s, i) => s.B != i + 1 || s.Pairs < 0 || s.Wins < 0 || s.Losses < 0 ||
            s.Wins + s.Losses > s.Pairs || s.BelowOne < 0 || s.BelowOne > s.Pairs || s.ControlBelowOne < 0 ||
            s.ControlBelowOne > s.Pairs || !double.IsFinite(s.Ms) || s.Ms < 0 || s.Steps < 0 || s.ControlSteps < 0 ||
            s.Steps > 110 * s.Pairs || s.ControlSteps > 110 * s.Pairs || s.Best < 0 || s.ControlBest < 0 ||
            s.FixedWins < 0 || s.FixedWins > s.Pairs || s.FixedBest < 0 || s.ControlFixedBest < 0 ||
            s.FixedBest.HasValue != (s.Pairs > 0) || s.ControlFixedBest.HasValue != (s.Pairs > 0) ||
            s.Best.HasValue != (s.Pairs > 0) || s.ControlBest.HasValue != (s.Pairs > 0)).Any())
            throw new InvalidDataException("Invalid skew results");
    }
}
