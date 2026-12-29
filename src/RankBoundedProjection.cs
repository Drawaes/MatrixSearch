using System.Diagnostics;

internal static partial class RankGpu
{
    internal sealed record ReleaseStudy(long Measured = 0, long Concentrated = 0, long Repeats = 0, long Shortened = 0,
        long Controls = 0, long Escapes = 0, long Novel = 0, double[][]? Directions = null, ulong[]? Sources = null, long Rerolls = 0, long ControlEscapes = 0)
    {
        public object Report() => new
        {
            Measured,
            Concentrated,
            Repeats,
            Shortened,
            Controls,
            Escapes,
            Novel,
            Rerolls,
            ControlEscapes,
            retained = Directions?.Length ?? 0
        };
    }

    // Alternating contractions give a lower bound on the energy explained
    // by one product. Use the full signed tensor cosine across all three legs.
    private static double[]? DefectDirection(double[] residual, double loss)
    {
        if (loss is < .999 or > 1.18)
            return null;
        int max = 0;
        for (int i = 1; i < 4096; i++)
            if (Math.Abs(residual[i]) > Math.Abs(residual[max]))
                max = i;
        var v = new double[48];
        v[max / 256] = v[16 + max / 16 % 16] = v[32 + max % 16] = 1;
        double scale = 0;
        for (int pass = 0; pass < 3; pass++)
            for (int a = 0; a < 3; a++)
            {
                var x = v.AsSpan(a * 16, 16);
                x.Clear();
                int b = (a + 1) % 3, c = (a + 2) % 3;
                int sa = 256 >> (4 * a), sb = 256 >> (4 * b), sc = 256 >> (4 * c);
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        for (int k = 0; k < 16; k++)
                            x[i] += residual[i * sa + j * sb + k * sc] * v[16 * b + j] * v[16 * c + k];
                scale = Math.Sqrt(Inner(x, x));
                if (!(scale > 0))
                    return null;
                for (int i = 0; i < 16; i++)
                    x[i] /= scale;
            }
        return scale * scale >= .95 * loss ? v : null;
    }
    private static bool SameDefect(double[] x, double[] y)
    {
        double similarity = 1;
        for (int i = 0; i < 48; i += 16)
            similarity *= Inner(x.AsSpan(i, 16), y.AsSpan(i, 16));
        return similarity >= .995;
    }
    private static bool SkipPlateau(ref CorePlan plan, double[] full, Random rng, out bool control)
    {
        var e = new double[4096];
        double loss = Loss(full, e);
        var direction = DefectDirection(e, loss);
        var s = plan.Plateau;
        bool repeat = direction != null && (s.Directions ?? []).Any(d => SameDefect(direction, d));
        bool skip = repeat && rng.Next(8) != 0;
        control = repeat && !skip;
        plan = plan with
        {
            Plateau = s with
            {
                Measured = s.Measured + 1,
                Concentrated = s.Concentrated + (direction != null ? 1 : 0),
                Repeats = s.Repeats + (repeat ? 1 : 0),
                Shortened = s.Shortened + (skip ? 1 : 0),
                Controls = s.Controls + (repeat && !skip ? 1 : 0)
            }
        };
        return skip;
    }
    private static void TrackRelease(ref CorePlan plan, double[] full, double loss, bool control)
    {
        var s = plan.Plateau;
        if (loss < .999)
        {
            plan = plan with { Plateau = s with { Escapes = s.Escapes + 1, ControlEscapes = s.ControlEscapes + (control ? 1 : 0) } };
            return;
        }
        if (loss > 1.18)
            return;
        var e = new double[4096];
        Loss(full, e);
        if (DefectDirection(e, loss) is not { } v)
            return;
        var cache = s.Directions ?? [];
        if (!cache.Any(d => SameDefect(v, d)))
            plan = plan with { Plateau = s with { Novel = s.Novel + 1, Directions = [.. cache.TakeLast(31), v] } };
    }

    internal sealed record ProjectionCell(int Limit, long Pairs = 0, long Wins = 0, long Losses = 0, double ProjectedMs = 0,
        double OrdinaryMs = 0, double? Projected = null, double? Ordinary = null, int Wrong = 4097, double? Rounded = null,
        int OrdinaryWrong = 4097, double? OrdinaryRounded = null, long Steps = 0, long OrdinarySteps = 0, long Solves = 0,
        long ConstrainedPairs = 0, long ConstrainedWins = 0, long ConstrainedLosses = 0, double MatchedMs = 0, double ControlMs = 0,
        long Refinements = 0, Candidate? Left = null, Candidate? Right = null, double LeftMs = 0, double RightMs = 0,
        long LeftGains = 0, long RightGains = 0, long Rotations = 0, long Retries = 0);
    internal sealed record ProjectionStudy
    {
        public ProjectionCell[] Cells { get; init; } = [new(256), new(1024), new(3072), new(4608)];
        public BalanceCell[] Balanced { get; init; } = [new(10), new(30), new(100)];
        public long BalanceStarts => Balanced.Sum(c => c.Starts);
        public string[] Roots { get; init; } = [];
        public Candidate?[] Champions { get; init; } = new Candidate?[4];
        public long Identities { get; init; }
        public long Improvements { get; init; }
        public long Skipped { get; init; }
        public long Pairs => Cells.Sum(t => t.Pairs);
        public long Refinements => Cells.Sum(t => t.Refinements);
        public long Wins => Cells.Sum(t => t.Wins);
        public long Losses => Cells.Sum(t => t.Losses);
        public object Report() => new
        {
            Pairs,
            Wins,
            Losses,
            Refinements,
            Identities,
            Skipped,
            Improvements,
            roots = Roots.Length,
            BalanceStarts,
            balanced = Balanced.Select(v => new
            {
                v.Cap,
                v.Starts,
                v.Fresh,
                v.Gauges,
                v.Records,
                v.Wrong,
                v.Ms,
                v.Mu,
                v.Commutator,
                v.Projection,
                v.Smooth,
                sources = v.Sources?.Select(a => new { a.Kind, a.Starts, a.Fresh, a.Wrong, error = Relative(a.Best) }),
                error = Relative(v.Leader?.Loss)
            }),
            caps = Cells.Select(t => new
            {
                t.Limit,
                t.Pairs,
                t.Wins,
                t.Losses,
                t.ProjectedMs,
                t.OrdinaryMs,
                t.Steps,
                t.OrdinarySteps,
                t.Solves,
                t.ConstrainedPairs,
                t.ConstrainedWins,
                t.ConstrainedLosses,
                t.MatchedMs,
                t.ControlMs,
                t.Refinements,
                t.LeftMs,
                t.RightMs,
                t.LeftGains,
                t.RightGains,
                t.Rotations,
                t.Retries,
                privateProjected = Relative(t.Left?.Loss),
                privateControl = Relative(t.Right?.Loss),
                projectedError = Relative(t.Projected),
                ordinaryError = Relative(t.Ordinary),
                t.Wrong,
                roundedError = Relative(t.Rounded),
                t.OrdinaryWrong,
                ordinaryRoundedError = Relative(t.OrdinaryRounded)
            })
        };
        static double? Relative(double? loss) => loss is { } x ? Math.Sqrt(x) / 8 : null;
    }

    // Fit one leg of every product simultaneously. Solve for a correction
    // using the two normalized fixed legs and a small ridge for dependent pairs.
    private static double[] ModeCorrection(double[] f, int axis) => ModeRidge(f, axis, 0);
    private static double[] ModeRidge(double[] f, int axis, double mu)
    {
        int n = f.Length / Width;
        var residual = new double[4096];
        Loss(f, residual);
        int a = (axis + 1) % 3, b = (axis + 2) % 3;
        var pairs = new double[256 * n];
        var scale = new double[n];
        var gram = new double[n * n];
        var rhs = new double[n * 16];
        for (int i = 0; i < n; i++)
        {
            var p = pairs.AsSpan(i * 256, 256);
            for (int j = 0; j < 256; j++)
                p[j] = f[i * Width + 16 * a + j / 16] * f[i * Width + 16 * b + j % 16];
            scale[i] = Math.Sqrt(Inner(p, p));
            if (!(scale[i] > 1e-20))
                return f;
            for (int j = 0; j < 256; j++)
                p[j] /= scale[i];
            for (int j = 0; j <= i; j++)
            {
                double s = Inner(p, pairs.AsSpan(j * 256, 256));
                for (int k = 0; k < j; k++)
                    s -= gram[n * i + k] * gram[n * j + k];
                gram[n * i + j] = i == j ? Math.Sqrt(Math.Max(1e-12, s + 1e-10 + mu / (scale[i] * scale[i]))) : s / gram[n * j + j];
            }
            for (int h = 0; h < 16; h++)
            {
                double s = 0;
                for (int j = 0; j < 256; j++)
                    s += p[j] * residual[(h << (8 - 4 * axis)) + ((j / 16) << (8 - 4 * a)) + ((j % 16) << (8 - 4 * b))];
                for (int k = 0; k < i; k++)
                    s -= gram[n * i + k] * rhs[k * 16 + h];
                rhs[i * 16 + h] = s / gram[n * i + i];
            }
        }
        var next = f.ToArray();
        for (int i = n - 1; i >= 0; i--)
            for (int h = 0; h < 16; h++)
            {
                double s = rhs[i * 16 + h];
                for (int k = i + 1; k < n; k++)
                    s -= gram[k * n + i] * rhs[k * 16 + h];
                rhs[i * 16 + h] = s / gram[n * i + i];
                next[i * Width + 16 * axis + h] += rhs[i * 16 + h] / scale[i];
            }
        return next;
    }
    private static double[] WithinCap(double[] current, double[] proposed, int cap)
    {
        if (ReferenceEquals(current, proposed))
            return current;
        double loss = Loss(current);
        for (int step = 0; step < 12; step++)
        {
            if (FitsScale(proposed) && NormRatio(proposed) <= cap && Loss(proposed) < loss)
                return proposed;
            for (int j = 0; j < current.Length; j++)
                proposed[j] = (current[j] + proposed[j]) * .5;
        }
        return current;
    }

    private readonly record struct FollowResult(double[] Best, int Steps, int Solves, double Ms, int Rotations, int Retries);
    private static FollowResult Follow(double[] parent, bool project, int axis, int cap, double budget, bool deep, ref double gpu)
    {
        var timer = Stopwatch.StartNew();
        var x = parent;
        int n = 0, solves = 0, rotations = 0, retries = 0;
        do
        {
            double prior = Loss(x);
            if (LargestPeak(x) > 63.99995)
            {
                var rotated = Constrained.PolishPeak(x, deep ? 12 : 3);
                if (LargestPeak(rotated) < LargestPeak(x) && FitsScale(rotated) && NormRatio(rotated) <= cap &&
                    Math.Abs(Loss(rotated) - prior) < 1e-10)
                {
                    x = rotated;
                    rotations++;
                }
            }
            if (project)
            {
                var y = WithinCap(x, ModeCorrection(x, (axis + n) % 3), cap);
                if (!ReferenceEquals(x, y))
                    solves++;
                x = y;
            }
            x = Constrained.Tangent(x, cap, ref gpu, deep ? 128 : 48);
            n++;
            if (Loss(x) >= prior - 1e-14)
            {
                if (deep && retries == 0 && LargestPeak(x) > 63.99995)
                {
                    retries++;
                    var y = Constrained.Change(x, cap);
                    if (!ReferenceEquals(y, x))
                    {
                        x = y;
                        continue;
                    }
                }
                break;
            }
        } while (n < 12 && timer.Elapsed.TotalMilliseconds < budget);
        if (Loss(x) > Loss(parent))
            x = parent;
        return new(x, n, solves, timer.Elapsed.TotalMilliseconds, rotations, retries);
    }

    private static (double Error, int Wrong, int[]? Proof) FractionProbe(double[] x)
    {
        var input = CanonicalGridInput(x);
        if (input == null)
            return (double.MaxValue, 4097, null);
        var f = Array.ConvertAll(input, RoundFraction);
        var target = Formulas.Target(4);
        Int128 cube = (Int128)Scale * Scale * Scale;
        double loss = 0;
        int wrong = 0;
        for (int j = 0; j < 4096; j++)
        {
            Int128 delta = target[j] * cube;
            for (int i = 0; i < f.Length; i += Width)
                delta -= (Int128)f[i + j / 256] * f[i + 16 + j / 16 % 16] * f[i + 32 + j % 16];
            if (delta != 0)
                wrong++;
            double e = (double)delta / (double)cube;
            loss += e * e;
        }
        return (loss, wrong, wrong == 0 && HasProducts(f) && Exact(f) ? f : null);
    }

    private static int[]? ProjectionRound(ref CorePlan plan, ref CoreArm arm, Progress h, Candidate[]? population, Random rng, int round, ref double gpu)
    {
        var p = plan.Projection;
        int j = (int)(arm.Visits % 4);
        var cell = p.Cells[j];
        var pool = (population ?? []).Concat(h.BoundPools.SelectMany(t => t.Members))
            .Concat(p.Champions.OfType<Candidate>()).Where(t => t.Rank == 47 && FitsScale(t.Factors) && NormRatio(t.Factors) <= cell.Limit)
            .OrderBy(t => t.Loss).DistinctBy(RootOf).ToArray();
        if (pool.Length == 0)
        {
            plan = plan with { Projection = p with { Skipped = p.Skipped + 1 } };
            return null;
        }
        bool deep = cell.Refinements == 0 || cell.ConstrainedPairs >= 2 * cell.Refinements;
        var source = deep || rng.Next(3) == 0 ? pool[0] : pool.OrderBy(t => Array.LastIndexOf(p.Roots, RootOf(t))).First();
        var root = RootOf(source);
        // Only private continuations can advance these two descendants. Their
        // different parents preclude counting them as matched comparisons.
        var left = deep ? cell.Left ?? source : source;
        var right = deep ? cell.Right ?? source : source;
        int mode = rng.Next(3);
        double budget = deep ? 32 : 12;
        double debt = Math.Clamp((deep ? cell.LeftMs - cell.RightMs : cell.MatchedMs - cell.ControlMs) / 2, -budget / 2, budget / 2);
        bool first = rng.Next(2) == 0;
        var a = Follow((first ? left : right).Factors, first, mode, cell.Limit, budget + (first ? -debt : debt), deep, ref gpu);
        var b = Follow((first ? right : left).Factors, !first, mode, cell.Limit, budget + (first ? debt : -debt), deep, ref gpu);
        if (!first)
            (a, b) = (b, a);
        double x = Loss(a.Best), y = Loss(b.Best);
        var px = FractionProbe(a.Best);
        var py = FractionProbe(b.Best);
        int[]? proof = px.Proof ?? py.Proof;
        if (proof == null && ((cell.Pairs + cell.Refinements) % 32 == 0 || Math.Min(x, y) < 1e-9))
            proof = CheckCoreIdentity(a.Best) ?? CheckCoreIdentity(b.Best);
        double tolerance = 1e-12 * Math.Max(1, source.Loss);
        var cells = p.Cells.ToArray();
        var champions = p.Champions.ToArray();
        Candidate Child(bool projected) => Link(new(47, round, -1, 0, 0, "rebuild", projected ? x : y, projected ? a.Best : b.Best),
            projected ? left : right, projected ? "tangent-projection" : "tangent-control");
        cell = cell with
        {
            Rotations = cell.Rotations + a.Rotations + b.Rotations,
            Retries = cell.Retries + a.Retries + b.Retries,
            Projected = Math.Min(x, cell.Projected ?? double.MaxValue),
            Ordinary = Math.Min(y, cell.Ordinary ?? double.MaxValue),
            Wrong = Math.Min(px.Wrong, cell.Wrong),
            OrdinaryWrong = Math.Min(py.Wrong, cell.OrdinaryWrong),
            Rounded = Math.Min(px.Error, cell.Rounded ?? double.MaxValue),
            OrdinaryRounded = Math.Min(py.Error, cell.OrdinaryRounded ?? double.MaxValue)
        };
        if (deep)
        {
            cells[j] = cell with
            {
                Refinements = cell.Refinements + 1,
                Left = Child(true),
                Right = Child(false),
                LeftMs = cell.LeftMs + a.Ms,
                RightMs = cell.RightMs + b.Ms,
                LeftGains = cell.LeftGains + (x < left.Loss - 1e-14 ? 1 : 0),
                RightGains = cell.RightGains + (y < right.Loss - 1e-14 ? 1 : 0)
            };
        }
        else
        {
            bool win = x + tolerance < y, lose = y + tolerance < x;
            cells[j] = cell with
            {
                Pairs = cell.Pairs + 1,
                Wins = cell.Wins + (win ? 1 : 0),
                Losses = cell.Losses + (lose ? 1 : 0),
                ConstrainedPairs = cell.ConstrainedPairs + 1,
                ConstrainedWins = cell.ConstrainedWins + (win ? 1 : 0),
                ConstrainedLosses = cell.ConstrainedLosses + (lose ? 1 : 0),
                MatchedMs = cell.MatchedMs + a.Ms,
                ControlMs = cell.ControlMs + b.Ms,
                ProjectedMs = cell.ProjectedMs + a.Ms,
                OrdinaryMs = cell.OrdinaryMs + b.Ms,
                Steps = cell.Steps + a.Steps,
                OrdinarySteps = cell.OrdinarySteps + b.Steps,
                Solves = cell.Solves + a.Solves
            };
        }
        double loss = Math.Min(x, y);
        var best = x < y ? a.Best : b.Best;
        bool improved = loss < (champions[j]?.Loss ?? double.MaxValue);
        if (improved)
            champions[j] = Child(x < y);
        plan = plan with
        {
            Projection = p with
            {
                Cells = cells,
                Champions = champions,
                Improvements = p.Improvements + (improved ? 1 : 0),
                Roots = [.. p.Roots.Where(t => t != root).TakeLast(127), root],
                Identities = p.Identities + (proof != null ? 1 : 0)
            }
        };
        arm = arm with
        {
            Starts = arm.Starts + 2,
            Polished = arm.Polished + 2,
            NearFits = arm.NearFits + (x < .01 ? 1 : 0) + (y < .01 ? 1 : 0)
        };
        if (loss < (arm.ReleasedLoss ?? double.MaxValue))
            arm = arm with { ReleasedLoss = loss, Released = best, Records = arm.Records + 1, LastRecord = arm.Visits + 1 };
        return proof;
    }

    private static void ValidateExperiments(CorePlan p)
    {
        var q = p.Projection;
        var r = p.Plateau;
        var z = p.Sums;
        if (!q.Balanced.Select(v => v.Cap).SequenceEqual(new[] { 10, 30, 100 }) || q.Balanced.Any(v => v.Starts < 0 || v.Fresh > v.Starts ||
            v.Projection is { } trial && (trial.Pairs < 0 || trial.Pairs > v.Starts || trial.Wins + trial.Losses > trial.Pairs ||
                trial.Taken > trial.Pairs || !double.IsFinite(trial.Ms + (trial.Energy ?? 0) + (trial.BalancedEnergy ?? 0) + (trial.BalancedError ?? 0))) ||
            v.Commutator is { } c0 && (c0.Trials > v.Starts || c0.Invertible > c0.Trials || c0.Predicted > c0.Invertible ||
                c0.Accepted > c0.Predicted || c0.AlignedAccepted > c0.Accepted || !double.IsFinite(c0.Saved + c0.Ms)) ||
            v.Kind is < 0 or > 3 || v.Sources is { Length: not 4 } || v.Sources?.Sum(a => a.Starts) > v.Starts || !double.IsFinite(v.Ms + v.Mu) || new[] { v.Parent, v.Leader }.Any(c => c == null ? v.Starts != 0 : !ValidTrace(c) ||
                c.Rank != 47 || c.Factors.Length != 47 * Width || !FitsScale(c.Factors) || NormRatio(c.Factors) > v.Cap ||
                !double.IsFinite(c.Loss) || Math.Abs(Loss(c.Factors) - c.Loss) > 1e-9)))
            throw new InvalidDataException("Invalid balanced candidate");
        foreach (var cell in q.Cells)
        {
            if (cell.Refinements < 0 || cell.ConstrainedPairs < 0 || cell.ConstrainedPairs > cell.Pairs ||
               cell.ConstrainedWins + cell.ConstrainedLosses > cell.ConstrainedPairs ||
               !double.IsFinite(cell.LeftMs + cell.RightMs + cell.MatchedMs + cell.ControlMs) ||
               new[] { cell.Left, cell.Right }.Any(c => c == null ? cell.Refinements != 0 :
                   !ValidTrace(c) || c.Rank != 47 || c.Factors.Length != 47 * Width || !FitsScale(c.Factors) ||
                   NormRatio(c.Factors) > cell.Limit || !double.IsFinite(c.Loss) || Math.Abs(c.Loss - Loss(c.Factors)) > 1e-9))
                throw new InvalidDataException("Invalid private projection history");
        }
        if (q.Pairs + q.Refinements + q.Skipped != p.Arms[19].Visits || (q.Pairs + q.Refinements) * 2 + q.BalanceStarts != p.Arms[19].Starts || q.Champions.Length != 4 ||
            !q.Cells.Select(c => c.Limit).SequenceEqual(new[] { 256, 1024, 3072, 4608 }) || q.Roots.Length > 128 ||
            q.Cells.Any(c => c.Wins + c.Losses > c.Pairs || c.Wins < 0 || c.Losses < 0 || !double.IsFinite(c.ProjectedMs + c.OrdinaryMs)) ||
            q.Champions.Where((t, i) => t != null && (!ValidTrace(t) || t.Rank != 47 || t.Factors.Length != 47 * Width || !FitsScale(t.Factors) ||
                NormRatio(t.Factors) > q.Cells[i].Limit || Math.Abs(t.Loss - Loss(t.Factors)) > 1e-9)).Any() ||
            r.ControlEscapes > r.Controls || r.Repeats != r.Shortened + r.Controls || r.Concentrated > r.Measured || r.Directions?.Length > 32 ||
            r.Directions?.Any(d => d.Length != 48 || d.Any(x => !double.IsFinite(x))) == true || r.Sources?.Length > 32 ||
            z.AtWeight1 + z.AtWeight2 + z.AtWeight3 + z.AtWeight4 > z.CodeRejected || z.ShortByOne > z.CodeRejected || z.Proposals != p.Arms[18].Visits || z.Starts != p.Arms[18].Starts || z.Fits > z.GeometryChecks ||
            z.Proposals != z.NoPair + z.RankRejected + z.Stored + z.Families || z.Screened != z.CodeRejected + z.GeometryChecks ||
            z.GeometryChecks != z.SpanRejected + z.GeometryRejected + z.JointRejected + z.Fits + z.Deferred ||
            z.Families != z.FamilyRejected + z.FamilyRepeats + z.Repeated + z.DuplicateSpans + z.Screened ||
            z.Covered < 0 || z.Covered > z.FamilyRejected + z.DuplicateSpans + 2 * z.Screened || z.Hits < z.Lifts || z.Cursor < 0 || z.Cursor >= Pencils.SumProfileCount)
            throw new InvalidDataException("Invalid sum search, projection or release history");
    }
}
