using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_rank", EntryPoint = "rank_orbit")]
    private static unsafe partial int FitOrbit(double* factors, int* masks, int* policies, int rank, int count,
        int sweeps, int cycles, double penalty, double* losses, int* steps, float* milliseconds,
        double* endpoint, double* endpointLoss, int* action);

    private static unsafe double SolveOrbitBatch(Batch batch, int rank, int sweeps, int[] map, Batch? final = null)
    {
        if (map.Length != rank * Width || batch.Factors.Length != batch.Masks.Length * map.Length)
            throw new InvalidOperationException("Inconsistent projected batch");
        fixed (double* f = batch.Factors, l = batch.Losses, end = final?.Factors, loss = final?.Losses)
        fixed (int* masks = batch.Masks, p = batch.Policies, s = batch.Steps, g = map)
        {
            float ms = 0;
            int status = FitOrbit(f, masks, p, rank, batch.Masks.Length, sweeps, 1, 0, l, s, &ms, end, loss, g);
            if (status != 0)
                throw new InvalidOperationException($"CUDA orbit fit failed with status {status}");
            return ms;
        }
    }

    internal sealed record Comparison(long Starts = 0, long Bounded = 0, long Wins = 0, double? Best = null,
        double? Peak = null, double? BestBounded = null, double[]? Window = null);
    internal sealed record ReleaseCell(string Source, double Noise, long Trials = 0, long SmoothBetter = 0,
        long SmoothWorse = 0, long ImmediateBetter = 0, long ImmediateWorse = 0, long SmoothBeatsImmediate = 0,
        long ImmediateBeatsSmooth = 0, double? BestFixed = null, double? BestSmooth = null, double? BestImmediate = null);
    internal sealed record Relaxation(long Pairs = 0, long Wins = 0, long Improved = 0, long Worse = 0,
        double? BestFree = null, double? BestFixed = null, double? BestBounded = null, double GpuMs = 0, ReleaseCell[]? Cells = null);
    internal sealed record OrbitFits(int Plan, long Batches, Comparison[] Arms, Candidate?[] Leaders, double GpuMs,
        Relaxation? Release = null, ReleaseFollowup? Followup = null);
    internal sealed partial class Progress
    {
        public OrbitFits[] SymmetricFits { get; set; } = [];
        public long SymmetricVisits { get; set; }
    }
    private static readonly string[] OrbitArms = ["free", "symmetric", "pulse", "symmetric-pulse"];
    private static object OrbitFitSummary(Progress h)
    {
        return h.SymmetricFits.Select(f => new
        {
            plan = OrbitPlans.Value[f.Plan].Name,
            f.Batches,
            f.GpuMs,
            f.Release,
            followup = FollowupSummary(f.Followup),
            arms = f.Arms.Select((a, i) =>
            {
                var sample = (a.Window ?? []).Order().ToArray();
                double? Percentile(double q) => sample.Length == 0 ? null : sample[(int)((sample.Length - 1) * q)];
                return new
                {
                    name = OrbitArms[i],
                    a.Starts,
                    a.Bounded,
                    a.Wins,
                    a.Best,
                    a.Peak,
                    a.BestBounded,
                    median = Percentile(.5),
                    p10 = Percentile(.1),
                    samples = sample.Length,
                    refined = f.Leaders[i] is Candidate c ? Math.Sqrt(c.Loss) / 8 : (double?)null
                };
            }).ToArray()
        }).ToArray();
    }

    private static void ValidateOrbitFits(Progress h, int rank)
    {
        if (h.SymmetricVisits < 0 || h.SymmetricFits.Length > 19 ||
           h.SymmetricFits.Select(x => x.Plan).Distinct().Count() != h.SymmetricFits.Length ||
           h.SymmetricFits.Any(f => f.Plan is < 0 or >= 19 || OrbitPlans.Value[f.Plan].Target != rank ||
             f.Arms.Length != 4 || f.Leaders.Length != 4 || f.Batches < 0 || f.GpuMs < 0 ||
             f.Release is { } stats && (stats.Cells is { } cells && (cells.Length != 4 || cells.Any(c => c.Trials < 0 || c.SmoothBetter + c.SmoothWorse > c.Trials)) || stats.Pairs < 0 || stats.Improved < 0 || stats.Worse < 0 ||
                stats.Wins < stats.Improved || stats.Wins + stats.Worse > stats.Pairs || !double.IsFinite(stats.GpuMs)) ||
             f.Followup is { } x && (x.Sample.Trials != x.Selected.Trials || x.Sample.Trials < 0 ||
                x.BeforeSample?.Trials != x.BeforeSelected?.Trials || x.BeforeSample?.Trials > x.Sample.Trials ||
                x.Immediate != null && !ValidCandidate(x.Immediate, rank) ||
                !double.IsFinite(x.Ms) || x.Ms < 0 || x.Leader == null || !ValidCandidate(x.Leader, rank) ||
                x.Bounded != null && (!ValidCandidate(x.Bounded, rank) || !FitsScale(x.Bounded.Factors))) ||
             f.Leaders.Any(c => c != null && !ValidCandidate(c, rank)) ||
             f.Arms.Any(a => a.Bounded < 0 || a.Bounded > a.Starts || a.Wins < 0 || a.Wins > a.Starts || a.Window?.Length > 256)))
            throw new InvalidDataException("Invalid matched orbit fits");
    }

    private static double[] BalanceOrbit(double[] f)
    {
        var g = (double[])f.Clone();
        Span<double> norms = stackalloc double[3];
        for (int i = 0; i < f.Length; i += Width)
        {
            for (int k = 0; k < 3; k++)
            {
                var leg = f.AsSpan(i + k * 16, 16);
                norms[k] = Math.Sqrt(Inner(leg, leg));
            }
            double mean = Math.Cbrt(norms[0] * norms[1] * norms[2]);
            if (mean > 0)
                for (int j = 0; j < Width; j++)
                    g[i + j] *= mean / norms[j / 16];
        }
        return g;
    }

    // Noise level is the relative Frobenius norm of the full perturbation.
    private static double[] OrbitNoise(double[] source, Random rng, double level, OrbitPlan? plan, int[] map)
    {
        double[] v = new double[source.Length];
        for (int i = 0; i < v.Length; i++)
            v[i] = 2 * rng.NextDouble() - 1;
        plan?.Project(v, map);
        double scale = level * Math.Sqrt(Inner(source, source) / Inner(v, v));
        for (int i = 0; i < v.Length; i++)
            v[i] = source[i] + scale * v[i];
        return v;
    }

    // In an orthogonal symmetry subspace the Jacobian normal operator
    // preserves invariant directions. Reproject each damped step to remove
    // roundoff, keeping basis rotations and asymmetric clipping out of the fit.
    private static double OrbitPolish(Candidate[] leaders, OrbitPlan plan, int[] map, int passes, int round,
        bool allProjected = false, bool unrestricted = false, ProductGroup? group = null)
    {
        double ms = 0;
        var damping = Enumerable.Repeat(1e-5, leaders.Length).ToArray();
        for (int pass = 0; pass < passes; pass++)
        {
            List<Job> jobs = [];
            List<int> indices = [];
            for (int i = 0; i < leaders.Length; i++)
            {
                var c = leaders[i];
                if (c.Loss < 1e-24)
                    continue;
                var job = new Job(c, new(), null)
                {
                    Unit = new double[map.Length],
                    Scale = new double[map.Length / 16],
                    Image = new double[4096],
                    Rule = damping[i]
                };
                if (!NormalizeLegs(c.Factors, job.Unit, job.Scale))
                    continue;
                Loss(c.Factors, job.Image);
                jobs.Add(job);
                indices.Add(i);
            }
            if (jobs.Count == 0)
                break;
            ms += SolveJobs(jobs.ToArray(), passes > 4 ? 96 : 32);
            Parallel.For(0, jobs.Count, index =>
            {
                int lane = indices[index];
                var job = jobs[index];
                var c = job.Seed;
                bool regular = group?.Regularized == true && (lane & 1) != 0 && !unrestricted;
                double gamma = regular ? Math.Pow(10, -2 + 2.0 * pass / Math.Max(1, passes - 1)) : 0;
                double threshold = regular ? c.Loss + gamma * ProductGroup.Moment(c.Factors) : c.Loss;
                for (double amount = 1; amount >= .0625; amount *= .5)
                {
                    double[] f = new double[map.Length];
                    for (int j = 0; j < f.Length; j++)
                        f[j] = c.Factors[j] + job.Step[j] * job.Scale[j / 16] * amount;
                    if (!unrestricted && (allProjected || (lane & 1) != 0))
                    {
                        if (group == null)
                            plan.Project(f, map);
                        else
                            group.Project(f);
                    }
                    if (regular && !group!.Correct(f))
                        continue;
                    if (FitsScale(c.Factors) && !FitsScale(f))
                        continue;
                    double loss = Loss(f);
                    if (!((regular ? loss + gamma * ProductGroup.Moment(f) : loss) < threshold))
                        continue;
                    leaders[lane] = Link(c with { Factors = f, Loss = loss, Round = round }, c, "orbit-jacobian");
                    damping[lane] = Math.Max(1e-10, damping[lane] * .4);
                    return;
                }
                damping[lane] = Math.Min(.1, damping[lane] * 4);
            });
        }
        return ms;
    }

    private const int OrbitSamples = 64;
    private sealed class TrialResults(string name)
    {
        public string Name => name;
        public long Matched { get; private set; }
        public double GpuMs { get; set; }
        public long[] Wins { get; } = new long[4];
        public long[] ImprovedOnePercent { get; } = new long[4];
        public long[] WorseOnePercent { get; } = new long[4];
        public double[]? Best { get; private set; }
        public double?[] BestBounded { get; } = new double?[4];

        internal void Measure(Batch batch, int size)
        {
            Best ??= Enumerable.Repeat(double.MaxValue, 4).ToArray();
            for (int lane = 0; lane < batch.Losses.Length; lane++)
            {
                int arm = lane % 4;
                double e = Math.Sqrt(batch.Losses[lane]) / 8;
                Best[arm] = Math.Min(Best[arm], e);
                if (e < (BestBounded[arm] ?? double.MaxValue) && FitsScale(batch.Factors.AsSpan(lane * size, size)))
                    BestBounded[arm] = e;
                if (arm == 0)
                {
                    Matched++;
                    continue;
                }
                double baseline = Math.Sqrt(batch.Losses[lane - (arm == 1 ? 1 : 2)]) / 8;
                if (e < baseline)
                    Wins[arm]++;
                if (e < baseline && e <= .99 * baseline)
                    ImprovedOnePercent[arm]++;
                if (e > baseline && e >= 1.01 * baseline)
                    WorseOnePercent[arm]++;
            }
        }
    }

    private sealed class SymmetryTrial(DateTime started, int seconds)
    {
        public DateTime StartedUtc => started;
        public DateTime UntilUtc => started.AddSeconds(seconds);
        public DateTime? EndedUtc { get; private set; }
        public string[] Arms => OrbitArms;
        public TrialResults[] Results { get; } = [new("49-reversal"), new("49-cyclic"), new("48-pairs")];
        public int Batches { get; private set; }
        internal int NextPlan => (Batches % 3) switch { 0 => 1, 1 => 0, _ => 2 + Batches / 3 % 17 };
        internal void Complete(double milliseconds)
        {
            Results[Batches % 3].GpuMs += milliseconds;
            Batches++;
        }
        internal void End(string directory)
        {
            if (EndedUtc != null)
                return;
            EndedUtc = DateTime.UtcNow;
            Program.Save(Path.Combine(directory, $"symmetry-{started:yyyyMMdd-HHmmss}.json"), this);
        }
    }

    private static (int Group, int Level, int Parent) OrbitDraw(int groups, long visit, int lane)
    {
        long fresh = visit * (OrbitSamples / 2) + lane;
        return lane < OrbitSamples / 2
            ? ((int)(fresh % groups), (int)(fresh / groups % 4), -1)
            : ((int)(fresh % groups), lane % 4, 1 + 2 * (int)((lane / 4 + visit) % 2));
    }

    // Each matched triple uses the same endpoint and noise direction. Compare
    // final states, retaining earlier minima separately for reconstruction.
    private static Relaxation RelaxOrbit(OrbitPlan plan, int[] map, Batch initial, Random rng,
        int round, List<Candidate> output, Relaxation stats, bool[] retained, out Batch final)
    {
        int size = map.Length, rank = plan.Target, count = 6 * OrbitSamples;
        var batch = Batch.Create(count, rank);
        final = Batch.Create(count, rank);
        var endpoints = final;
        int projection = plan.Order == 3 ? 512 : 32768;
        for (int i = 0; i < OrbitSamples; i++)
        {
            var f = initial.Factors.AsSpan((4 * i + 1) * size, size).ToArray();
            var noisy = OrbitNoise(f, rng, .03, null, map);
            for (int level = 0; level < 2; level++)
            {
                int start = 6 * i + level * 3;
                var x = batch.Factors.AsSpan(start * size, size);
                for (int j = 0; j < size; j++)
                    x[j] = level == 0 ? f[j] + .1 * (noisy[j] - f[j]) : noisy[j];
                for (int k = 0; k < 3; k++)
                {
                    int lane = start + k;
                    x.CopyTo(batch.Factors.AsSpan(lane * size, size));
                    final.Families[lane] = batch.Families[lane] = Modes.Length - 1;
                    final.Operations[lane] = batch.Operations[lane] = k switch
                    { 0 => "orbit-fixed", 1 => "orbit-smooth", _ => "orbit-immediate" };
                    batch.Policies[lane] = k switch { 0 => projection, 1 => projection | 65536, _ => 0 };
                    final.Steps[lane] = 72;
                }
            }
        }
        double ms = SolveOrbitBatch(batch, rank, 72, map, final);
        var cells = stats.Cells?.ToArray() ?? [new("fresh", .003), new("fresh", .03), new("retained", .003), new("retained", .03)];
        int wins = 0, improved = 0, worse = 0;
        double? bounded = stats.BestBounded;
        static bool Better(double a, double b) => a < b && a <= .99 * b;
        static double Min(double? old, double x) => Math.Min(old ?? double.MaxValue, x);
        for (int lane = 0; lane < count; lane += 3)
        {
            double fixedError = Math.Sqrt(final.Losses[lane]) / 8, smooth = Math.Sqrt(final.Losses[lane + 1]) / 8,
                immediate = Math.Sqrt(final.Losses[lane + 2]) / 8;
            if (!double.IsFinite(smooth + fixedError + immediate))
                throw new InvalidOperationException("Nonfinite continuation");
            if (smooth < fixedError)
                wins++;
            bool better = Better(smooth, fixedError), bad = smooth > fixedError && smooth >= 1.01 * fixedError;
            if (better)
                improved++;
            if (bad)
                worse++;
            int index = (retained[lane / 6] ? 2 : 0) + (lane / 3) % 2;
            var c = cells[index];
            cells[index] = c with
            {
                Trials = c.Trials + 1,
                SmoothBetter = c.SmoothBetter + (better ? 1 : 0),
                SmoothWorse = c.SmoothWorse + (bad ? 1 : 0),
                ImmediateBetter = c.ImmediateBetter + (Better(immediate, fixedError) ? 1 : 0),
                ImmediateWorse = c.ImmediateWorse + (immediate > fixedError && immediate >= 1.01 * fixedError ? 1 : 0),
                SmoothBeatsImmediate = c.SmoothBeatsImmediate + (Better(smooth, immediate) ? 1 : 0),
                ImmediateBeatsSmooth = c.ImmediateBeatsSmooth + (Better(immediate, smooth) ? 1 : 0),
                BestFixed = Min(c.BestFixed, fixedError),
                BestSmooth = Min(c.BestSmooth, smooth),
                BestImmediate = Min(c.BestImmediate, immediate)
            };
            if ((bounded == null || smooth < bounded) && FitsScale(final.Factors.AsSpan((lane + 1) * size, size)))
                bounded = smooth;
        }
        for (int lane = 0; lane < count; lane++)
            if (batch.Losses[lane] <= Near)
                output.Add(Inspect(batch, lane, rank, round) with { Policy = 0 });
        double Best(int arm)
        {
            int lane = Enumerable.Range(0, count / 3).Select(i => 3 * i + arm).MinBy(i => endpoints.Losses[i]);
            var c = Inspect(endpoints, lane, rank, round);
            output.Add(c);
            int early = Enumerable.Range(0, count / 3).Select(i => 3 * i + arm).Where(i => batch.Steps[i] > 0)
                .OrderBy(i => batch.Losses[i]).FirstOrDefault(-1);
            if (early >= 0 && batch.Losses[early] < endpoints.Losses[lane] && batch.Losses[early] > Near)
                output.Add(Inspect(batch, early, rank, round) with { Policy = 0 });
            return Math.Sqrt(c.Loss) / 8;
        }
        Best(2);
        return new(stats.Pairs + 2 * OrbitSamples, stats.Wins + wins, stats.Improved + improved, stats.Worse + worse,
            Min(stats.BestFree, Best(1)), Min(stats.BestFixed, Best(0)), bounded, stats.GpuMs + ms, cells);
    }

    private static OrbitFits FitPartition(OrbitPlan plan, OrbitFits? saved, int seed, int round, List<Candidate> output, TrialResults? trial = null)
    {
        int rank = plan.Target;
        var map = plan.Projection(rank);
        long visit = saved?.Batches ?? 0;
        var rng = new Random(unchecked(seed ^ (int)visit * 312587 ^ plan.Id * 703921));
        var batch = Batch.Create(4 * OrbitSamples, rank);
        var retained = new bool[OrbitSamples];
        var prior = saved?.Leaders ?? new Candidate?[4];
        for (int i = 0; i < OrbitSamples; i++)
        {
            var draw = OrbitDraw(plan.Groups, visit, i);
            // Revisit successful *projected* fits with the same perturbation
            // in all arms. Half the starts always come from fresh deletions.
            retained[i] = draw.Parent >= 0 && prior[draw.Parent] != null;
            var f = draw.Parent >= 0 && prior[draw.Parent] is Candidate parent ? parent.Factors : plan.Delete(draw.Group);
            double level = draw.Level switch { 0 => .001, 1 => .02, 2 => .07, _ => .15 };
            var center = BalanceOrbit(f);
            var x = OrbitNoise(center, rng, level, null, map);
            var projected = (double[])x.Clone();
            plan.Project(projected, map);
            // Projection discards part of the noise. Restore equal initial
            // perturbation norms without leaving the symmetry subspace.
            plan.Project(center, map);
            for (int j = 0; j < map.Length; j++)
                projected[j] -= center[j];
            double scale = level * Math.Sqrt(Inner(center, center) / Inner(projected, projected));
            for (int j = 0; j < map.Length; j++)
                projected[j] = center[j] + scale * projected[j];
            for (int arm = 0; arm < 4; arm++)
            {
                int lane = 4 * i + arm;
                (arm % 2 == 0 ? x : projected).CopyTo(batch.Factors, lane * map.Length);
                batch.Policies[lane] = ((arm & 1) != 0 ? (plan.Order == 3 ? 512 : 32768) : 0) | (arm >= 2 ? 16384 : 0);
                batch.Families[lane] = Modes.Length - 1;
                batch.Operations[lane] = plan.Name + "-" + OrbitArms[arm];
            }
        }
        double elapsed = SolveOrbitBatch(batch, rank, 128, map);
        var arms = new Comparison[4];
        var leaders = new Candidate[4];
        for (int arm = 0; arm < 4; arm++)
        {
            var a = saved?.Arms[arm] ?? new Comparison();
            List<double> sample = [.. a.Window ?? []];
            int wins = 0, bounded = 0, best = -1;
            double? bestBounded = a.BestBounded;
            for (int lane = arm; lane < batch.Losses.Length; lane += 4)
            {
                double loss = batch.Losses[lane];
                if (!double.IsFinite(loss))
                    throw new InvalidOperationException("Nonfinite orbit result");
                if (best < 0 || loss < batch.Losses[best])
                    best = lane;
                // Arm 1 vs 0 measures symmetry. Arms 2 and 3 measure the
                // regularisation effect with symmetry off and on respectively.
                if (arm > 0 && loss < batch.Losses[lane - (arm == 1 ? 1 : 2)])
                    wins++;
                if (FitsScale(batch.Factors.AsSpan(lane * map.Length, map.Length)))
                {
                    double e = Math.Sqrt(loss) / 8;
                    sample.Add(e);
                    bestBounded = Math.Min(bestBounded ?? double.MaxValue, e);
                    bounded++;
                }
                if (loss <= Near)
                    output.Add(Inspect(batch, lane, rank, round) with { Policy = 0 });
            }
            Candidate winner = Inspect(batch, best, rank, round) with { Policy = 0 };
            double error = Math.Sqrt(winner.Loss) / 8;
            bool improved = a.Best == null || error < a.Best;
            arms[arm] = new(a.Starts + OrbitSamples, a.Bounded + bounded, a.Wins + wins, improved ? error : a.Best,
                improved ? PeakTermNorm(winner.Factors) : a.Peak, bestBounded, sample.TakeLast(256).ToArray());
            leaders[arm] = prior[arm] is Candidate old && old.Loss < winner.Loss && visit % 3 != 0 ? old : winner;
            output.Add(winner);
        }
        trial?.Measure(batch, map.Length);
        var previous = saved?.Release ?? new Relaxation();
        var release = RelaxOrbit(plan, map, batch, rng, round, output, previous, retained, out var final);
        var follow = FollowRelease(plan, map, final, round, visit, saved?.Followup, output);
        elapsed += follow.Ms - (saved?.Followup?.Ms ?? 0);
        elapsed += release.GpuMs - previous.GpuMs;
        elapsed += OrbitPolish(leaders, plan, map, 3, round);
        output.AddRange(leaders);
        for (int i = 0; i < 4; i++)
            if (prior[i] is Candidate old && old.Loss < leaders[i].Loss)
                leaders[i] = old;
        return new(plan.Id, visit + 1, arms, leaders, elapsed + (saved?.GpuMs ?? 0), release, follow);
    }

    private static double OrbitTrial(Progress h, int rank, int seed, int round, List<Candidate> output, SymmetryTrial? trial = null)
    {
        long visit = h.SymmetricVisits++;
        int id = trial?.NextPlan ?? SelectOrbitPlan(rank, visit);
        if (OrbitPlans.Value[id].Target != rank)
            throw new InvalidOperationException("Incorrect orbit target");
        OrbitFits? prior = h.SymmetricFits.FirstOrDefault(x => x.Plan == id);
        var fit = FitPartition(OrbitPlans.Value[id], prior, seed, round, output, trial?.Results[trial.Batches % 3]);
        h.SymmetricFits = [.. h.SymmetricFits.Where(x => x.Plan != id), fit];
        double elapsed = fit.GpuMs - (prior?.GpuMs ?? 0);
        trial?.Complete(elapsed);
        return elapsed;
    }
}
