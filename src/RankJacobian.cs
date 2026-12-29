using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed record Refinement
    {
        public double Damping { get; set; } = 1e-5;
        public long Attempts { get; set; }
        public long Accepted { get; set; }
        public long Warnings { get; set; }
        public long Rotations { get; set; }
        public long ReframeTrials { get; set; }
        public long ReframeWins { get; set; }
        public long ReframeFailures { get; set; }
        public double ReframeGain { get; set; }
        public double ReframeMs { get; set; }
        public long ProjectionTrials { get; set; }
        public long ProjectionWins { get; set; }
        public long ProjectionFailures { get; set; }
        public double ProjectionGain { get; set; }
        public double ProjectionMs { get; set; }
        public long JointProbes { get; set; }
        public long JointRotations { get; set; }
        public double JointReduction { get; set; }
        public double JointMs { get; set; }
        public long SecantAttempts { get; set; }
        public long SecantAccepted { get; set; }
        public double SecantGain { get; set; }
        public double? RelationNorm { get; set; }
        public double? InputRatio { get; set; }
        public double? InputLoss { get; set; }
        public double? OutputLoss { get; set; }
        public double? OutputRatio { get; set; }
    }

    private static bool ValidRefinement(Refinement r) => r != null && r.Damping is >= 1e-8 and <= .1 &&
        r.ReframeTrials >= 0 && r.ReframeWins >= 0 && r.ReframeFailures >= 0 &&
        r.ReframeWins <= r.ReframeTrials - r.ReframeFailures &&
        r.ReframeGain >= 0 && r.ReframeGain <= r.ReframeWins &&
        r.ReframeMs >= 0 && double.IsFinite(r.ReframeMs) &&
        r.ProjectionTrials >= 0 && r.ProjectionWins >= 0 && r.ProjectionFailures >= 0 &&
        r.ProjectionWins <= r.ProjectionTrials - r.ProjectionFailures &&
        r.ProjectionGain >= 0 && r.ProjectionGain <= r.ProjectionWins &&
        r.ProjectionMs >= 0 && double.IsFinite(r.ProjectionMs) &&
        r.JointProbes >= 0 && r.JointRotations >= 0 && r.JointRotations <= r.JointProbes &&
        double.IsFinite(r.JointReduction) && r.JointReduction >= 0 &&
        double.IsFinite(r.JointMs) && r.JointMs >= 0 &&
        r.Attempts >= 0 && r.Accepted >= 0 && r.Accepted <= r.Attempts &&
        r.SecantAttempts >= 0 && r.SecantAccepted >= 0 && r.SecantAccepted <= r.SecantAttempts &&
        r.SecantGain >= 0 && r.SecantGain <= r.SecantAccepted;

    internal static double Inner(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
            sum += a[i] * b[i];
        return sum;
    }

    // Work in coordinates where a factor update is multiplied by the other two norms.
    // Every column of J then has unit norm. The norm-sum gradient concatenates the unit vectors.
    private static bool NormalizeLegs(double[] factors, double[] unit, double[] steps)
    {
        Span<double> length = stackalloc double[3];
        for (int offset = 0; offset < factors.Length; offset += Width)
        {
            for (int leg = 0; leg < 3; leg++)
            {
                int start = offset + 16 * leg;
                ReadOnlySpan<double> v = factors.AsSpan(start, 16);
                length[leg] = Math.Sqrt(Inner(v, v));
                if (!double.IsFinite(length[leg]) || length[leg] < 1e-12)
                    return false;
                for (int i = 0; i < 16; i++)
                    unit[start + i] = v[i] / length[leg];
            }
            for (int leg = 0; leg < 3; leg++)
                steps[offset / 16 + leg] = 1 / (length[(leg + 1) % 3] * length[(leg + 2) % 3]);
        }
        return true;
    }

    private static void Differential(double[] u, double[] delta, double[] image)
    {
        Array.Clear(image);
        for (int t = 0; t < u.Length; t += Width)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    double ab = u[t + i] * u[t + 16 + j];
                    double change = delta[t + i] * u[t + 16 + j] + u[t + i] * delta[t + 16 + j];
                    int row = 256 * i + 16 * j;
                    for (int k = 0; k < 16; k++)
                        image[row + k] += change * u[t + 32 + k] + ab * delta[t + 32 + k];
                }
    }

    internal static void Adjoint(double[] u, double[] image, double[] result)
    {
        Array.Clear(result);
        for (int t = 0; t < u.Length; t += Width)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    double ab = u[t + i] * u[t + 16 + j], dot = 0;
                    int row = 256 * i + 16 * j;
                    for (int k = 0; k < 16; k++)
                    {
                        dot += image[row + k] * u[t + 32 + k];
                        result[t + 32 + k] += image[row + k] * ab;
                    }
                    result[t + i] += dot * u[t + 16 + j];
                    result[t + 16 + j] += dot * u[t + i];
                }
    }

    private static void ProjectTangent(double[] u, double[] v)
    {
        double scalar = Inner(u, v) / Inner(u, u);
        for (int i = 0; i < v.Length; i++)
            v[i] -= scalar * u[i];
    }

    // Pivoted Cholesky of the normalized product Gram matrix. A triangular solve gives
    // an explicit near-dependence relation. Re-evaluate it on all 4096 coordinates.
    private static double RelationNorm(double[] unit)
    {
        int n = unit.Length / Width;
        double[,] gram = new double[n, n], l = new double[n, n];
        int[] order = Enumerable.Range(0, n).ToArray();
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                double product = 1;
                for (int leg = 0; leg < Width; leg += 16)
                    product *= Inner(unit.AsSpan(i * Width + leg, 16), unit.AsSpan(j * Width + leg, 16));
                gram[i, j] = gram[j, i] = product;
            }
        int last = n - 1;
        for (int k = 0; k < n - 1; k++)
        {
            int pivot = k;
            for (int j = k + 1; j < n; j++)
                if (gram[order[j], order[j]] > gram[order[pivot], order[pivot]])
                    pivot = j;
            (order[k], order[pivot]) = (order[pivot], order[k]);
            int p = order[k];
            if (gram[p, p] <= 1e-14)
            {
                last = k;
                break;
            }
            l[p, k] = Math.Sqrt(gram[p, p]);
            for (int j = k + 1; j < n; j++)
            {
                int q = order[j];
                double value = gram[q, p];
                for (int i = 0; i < k; i++)
                    value -= l[q, i] * l[p, i];
                l[q, k] = value / l[p, k];
                gram[q, q] -= l[q, k] * l[q, k];
            }
        }
        double[] coeff = new double[n];
        coeff[order[last]] = 1;
        for (int k = last - 1; k >= 0; k--)
        {
            double sum = 0;
            for (int j = k + 1; j <= last; j++)
                sum += coeff[order[j]] * l[order[j], k];
            coeff[order[k]] = -sum / l[order[k], k];
        }
        double[] delta = new double[unit.Length], image = new double[4096];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 16; j++)
                delta[i * Width + j] = coeff[i] * unit[i * Width + j];
        Differential(unit, delta, image);
        return Math.Sqrt(Inner(image, image) / Inner(coeff, coeff));
    }

    private sealed record Job(Candidate Seed, Refinement Stats, int? Limit)
    {
        public Candidate Current { get; set; } = Seed;
        public bool Active { get; set; } = true;
        public double[] Start = [], Unit = [], Scale = [], Image = [], Step = [];
        public double Budget, Rule;
        public double[]? InitialImage, InitialFactors;
        public bool ChangedBasis;
    }

    private static void Prepare(Job job)
    {
        Candidate seed = job.Current;
        Refinement stats = job.Stats;
        int n = seed.Factors.Length;
        bool bounded = FitsScale(seed.Factors);
        double[] start = bounded ? RelaxPeaks(seed.Factors) : seed.Factors;
        // Keep the same coefficient cap and term-norm budget. Probe occasionally
        // when single-plane steps leave a rank-47 input against the boundary.
        if (bounded && seed.Rank == 47 && stats.Attempts % 8 == 0 && LargestPeak(start) >= 63.8)
        {
            long tick = System.Diagnostics.Stopwatch.GetTimestamp();
            double[] rotated = JointPeakRotation(start);
            if (rotated != start && FitsScale(rotated) &&
                Math.Abs(Loss(rotated) - seed.Loss) <= 1e-9 * Math.Max(1, seed.Loss))
            {
                stats.JointReduction += LargestPeak(start) - LargestPeak(rotated);
                stats.JointRotations++;
                start = rotated;
            }
            stats.JointMs += System.Diagnostics.Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            stats.JointProbes++;
        }
        double[] u = new double[n], steps = new double[n / 16];
        if (!NormalizeLegs(start, u, steps))
        {
            job.Active = false;
            return;
        }
        stats.Attempts++;
        if (start != seed.Factors)
            stats.Rotations++;
        double ratio = NormRatio(seed.Factors), relation = RelationNorm(u);
        double budget = job.Limit ?? ratio;
        bool atLimit = ratio >= .9999 * budget;
        stats.InputRatio = stats.OutputRatio = ratio;
        stats.InputLoss = stats.OutputLoss = seed.Loss;
        stats.RelationNorm = relation;
        bool warning = ratio > 512 && relation < .001;
        if (warning)
            stats.Warnings++;
        double damping = warning ? Math.Max(.001, stats.Damping) : stats.Damping;
        job.Budget = budget;
        job.Rule = atLimit ? -damping : damping;
        job.Unit = u;
        job.Scale = steps;
        job.Start = start;
        job.Image = new double[4096];
        Loss(start, job.Image);
        if (job.InitialImage != null && start != seed.Factors)
            job.ChangedBasis = true;
        job.InitialFactors ??= start;
        job.InitialImage ??= job.Image;
    }

    // Independent CPU reference for the CUDA normal-equation solver.
    private static double[] ReferenceStep(Job job, int iterations)
    {
        int n = job.Unit.Length;
        double[] u = job.Unit, image = (double[])job.Image.Clone();
        bool atLimit = job.Rule < 0;
        double damping = Math.Abs(job.Rule);
        double[] residual = new double[n], step = new double[n], normal = new double[n];
        Adjoint(u, image, residual);
        if (atLimit)
            ProjectTangent(u, residual);
        double[] direction = (double[])residual.Clone();
        double squared = Inner(residual, residual);
        for (int iteration = 0; iteration < iterations && squared > 1e-25; iteration++)
        {
            Differential(u, direction, image);
            Adjoint(u, image, normal);
            if (atLimit)
                ProjectTangent(u, normal);
            double denominator = Inner(image, image) + damping * Inner(direction, direction);
            if (!(denominator > 0))
                break;
            double alpha = squared / denominator;
            for (int i = 0; i < n; i++)
            {
                step[i] += alpha * direction[i];
                residual[i] -= alpha * (normal[i] + damping * direction[i]);
            }
            double next = Inner(residual, residual);
            for (int i = 0; i < n; i++)
                direction[i] = residual[i] + next / squared * direction[i];
            squared = next;
        }

        return step;
    }

    [LibraryImport("matrix_rank", EntryPoint = "rank_jacobian")]
    private static unsafe partial int SolveJacobian(double* unit, double* image, double* rules, double* steps,
        int rank, int count, int iterations, float* milliseconds);

    private static unsafe double SolveJobs(Job[] jobs, int iterations)
    {
        int n = jobs[0].Unit.Length;
        double[] units = new double[jobs.Length * n], images = new double[jobs.Length * 4096];
        double[] rules = new double[jobs.Length], steps = new double[units.Length];
        for (int i = 0; i < jobs.Length; i++)
        {
            jobs[i].Unit.CopyTo(units, i * n);
            jobs[i].Image.CopyTo(images, i * 4096);
            rules[i] = jobs[i].Rule;
        }
        float ms = 0;
        fixed (double* u = units, r = rules, y = images, d = steps)
        {
            int status = SolveJacobian(u, y, r, d, n / Width, jobs.Length, iterations, &ms);
            if (status != 0)
                throw new InvalidOperationException($"CUDA Jacobian solver failed with status {status}");
        }
        for (int i = 0; i < jobs.Length; i++)
            jobs[i].Step = steps.AsSpan(i * n, n).ToArray();
        return ms;
    }

    private static Candidate? AcceptStep(Job job, int round)
    {
        Candidate seed = job.Current;
        Refinement stats = job.Stats;
        bool bounded = FitsScale(seed.Factors), atLimit = job.Rule < 0;
        double budget = job.Budget, ratio = stats.InputRatio!.Value;
        double[] start = job.Start, u = job.Unit, steps = job.Scale, step = job.Step;
        int n = u.Length;
        double[] trial = new double[n];
        double first = 1;
        double growth = Inner(u, step) / 8;
        if (!atLimit && growth > 0)
            first = Math.Min(1, (budget - ratio) / growth);
        for (double fraction = first; fraction > 0 && fraction >= first / 1024; fraction *= .5)
        {
            for (int i = 0; i < n; i++)
                trial[i] = start[i] + fraction * steps[i / 16] * step[i];
            double scale = NormRatio(trial);
            if (!double.IsFinite(scale))
                continue;
            if (scale > budget)
                for (int offset = 0; offset < n; offset += Width)
                    for (int i = 0; i < 16; i++)
                        trial[offset + i] *= budget / scale * (1 - 1e-14);
            if (NormRatio(trial) > budget || bounded && !FitsScale(trial))
                continue;
            double loss = Loss(trial);
            if (!(loss < seed.Loss))
                continue;
            stats.Accepted++;
            stats.OutputRatio = NormRatio(trial);
            stats.OutputLoss = loss;
            stats.Damping = Math.Clamp(stats.Damping * (fraction >= .5 ? .5 : 2), 1e-8, .1);
            return Link(new(seed.Rank, round, -1, 0, 0, Modes[JacobianMode], loss, trial), seed, "jacobian");
        }
        stats.Damping = Math.Min(.1, stats.Damping * 4);
        return null;
    }

    // Minimize the residual along the secant through the last batch of corrections.
    // The factor path is cubic in tensor space. Test the actual tensor after projection.
    private static void ExtendStep(Job job, int round)
    {
        Candidate current = job.Current;
        if (current == job.Seed || current.Loss <= 0 || job.ChangedBasis ||
            job.InitialImage is not { } previous || job.InitialFactors is not { } start)
            return;
        Refinement stats = job.Stats;
        stats.SecantAttempts++;
        double[] end = current.Factors;
        Span<double> image = stackalloc double[4096];
        Loss(end, image);
        double dot = 0, squared = 0;
        for (int i = 0; i < image.Length; i++)
        {
            double change = previous[i] - image[i];
            dot += image[i] * change;
            squared += change * change;
        }
        if (!(dot > 0 && squared > 0))
            return;
        double extent = Math.Min(32, dot / squared);
        double budget = job.Limit ?? NormRatio(end);
        bool bounded = FitsScale(end);
        double[] trial = new double[end.Length];
        for (double fraction = extent; fraction > .02 && fraction > extent / 16; fraction *= .5)
        {
            for (int i = 0; i < end.Length; i++)
                trial[i] = end[i] + fraction * (end[i] - start[i]);
            double ratio = NormRatio(trial);
            if (!double.IsFinite(ratio))
                continue;
            if (ratio > budget)
            {
                double factor = budget / ratio * (1 - 1e-14);
                for (int offset = 0; offset < trial.Length; offset += Width)
                    for (int i = 0; i < 16; i++)
                        trial[offset + i] *= factor;
                ratio = NormRatio(trial);
            }
            if (!(ratio <= budget) || bounded && !FitsScale(trial))
                continue;
            double loss = Loss(trial);
            if (!(loss < current.Loss))
                continue;
            stats.SecantAccepted++;
            stats.SecantGain += 1 - loss / current.Loss;
            stats.OutputRatio = ratio;
            stats.OutputLoss = loss;
            job.Current = Link(new(current.Rank, round, -1, 0, 0, Modes[JacobianMode], loss, trial), current, "secant");
            break;
        }
    }

    private static int[] PickTiers(Progress progress, bool[] eligible)
    {
        int[] choices = Enumerable.Range(0, eligible.Length)
            .Select(i => (i + progress.TierCursor) % eligible.Length).Where(i => eligible[i]).ToArray();
        if (choices.Length == 0)
            return [];
        progress.TierCursor = (choices[0] + 1) % eligible.Length;
        return choices.Length == 1 ? choices :
            [choices[0], choices.Skip(1).MaxBy(i => progress.Tiers[i].RefinementRate)];
    }

    private static void ReframeSeed(Candidate seed, Refinement stats, int round, List<Candidate> results)
    {
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        stats.ReframeTrials++;
        try
        {
            var residual = new double[4096];
            Loss(seed.Factors, residual);
            var next = RankVariableProjection.Reframe(seed.Factors, residual, 26);
            if (ReferenceEquals(next, seed.Factors))
                return;
            double loss = Loss(next);
            if (!(loss < seed.Loss && RankVariableProjection.Peak(next) <= RankVariableProjection.Peak(seed.Factors) &&
                  RankVariableProjection.Energy(next) <= RankVariableProjection.Energy(seed.Factors)))
                throw new ArithmeticException();
            stats.ReframeWins++;
            stats.ReframeGain += 1 - loss / seed.Loss;
            results.Add(Link(new(seed.Rank, round, -1, 0, 0, Modes[JacobianMode], loss, next), seed, "constrained basis change"));
        }
        catch (ArithmeticException)
        {
            stats.ReframeFailures++;
        }
        finally
        {
            stats.ReframeMs += System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
    }

    internal static void ProjectLeg(Candidate seed, Refinement stats, int round, List<Candidate> results)
    {
        if (seed.Loss <= Near || seed.Rank is < OrdinaryFloor or > 47)
            return;
        if (seed.Loss < 1 || seed.Rank < 44)
            ReframeSeed(seed, stats, round, results);
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        long index = stats.ProjectionTrials++;
        try
        {
            double peak = Math.Max(64, RankVariableProjection.Peak(seed.Factors));
            double energy = RankVariableProjection.Energy(seed.Factors);
            if (!(energy > 0 && double.IsFinite(energy)))
                throw new ArithmeticException();
            // Rotate the eliminated leg. Compare residual-only fitting with a
            // scale-invariant penalty on the squared norms of the products.
            double weight = index % 2 == 0 ? 0 : .15 * seed.Loss / energy;
            var trial = RankVariableProjection.Refine(seed.Factors, (int)(index % 3), 64, weight, peak);
            if (!(RankVariableProjection.Peak(trial) <= peak) || FitsScale(seed.Factors) && !FitsScale(trial))
                throw new ArithmeticException();
            double loss = Loss(trial);
            if (!double.IsFinite(loss))
                throw new ArithmeticException();
            if (loss >= seed.Loss * (1 - 1e-8))
                return;
            stats.ProjectionWins++;
            stats.ProjectionGain += 1 - loss / seed.Loss;
            results.Add(Link(new(seed.Rank, round, -1, 0, 0, Modes[JacobianMode], loss, trial), seed, "variable projection"));
        }
        catch (ArithmeticException)
        {
            stats.ProjectionFailures++;
        }
        finally
        {
            stats.ProjectionMs += System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
    }

    private static double RefineBatch(Candidate[] ordered, Progress progress, int round, bool timed, List<Candidate> results)
    {
        Candidate best = ordered[0];
        Candidate? bounded = ordered.FirstOrDefault(c => FitsScale(c.Factors));
        Candidate? adjusted = null;
        double peak = LargestPeak(best.Factors);
        Candidate? target = peak is > 64 and <= 96 ? best : bounded;
        if (target != null && LargestPeak(target.Factors) >= 63 &&
            (progress.PeakAttempts == 0 || progress.LastPeakVisit + 32 <= progress.Visits))
        {
            progress.PeakAttempts++;
            progress.LastPeakVisit = progress.Visits;
            adjusted = OptimizeBasis(target, round, 24);
            if (adjusted != null)
            {
                if (!FitsScale(target.Factors))
                    progress.PeakConversions++;
                results.Add(adjusted);
            }
        }

        bool redirect = progress.Throttled && bounded != null && bounded != best && progress.Visits % 8 != 0;
        if (redirect)
            progress.Redirected++;
        List<Job> jobs = [new(redirect ? bounded! : best, progress.Jacobian, null)];
        Candidate? other = adjusted ?? (bounded != best ? bounded : null) ??
            ordered.FirstOrDefault(c => c != best && c.Mode != best.Mode && c.Loss < best.Loss * 2);
        if (redirect)
            other = QualityLeader(ordered, bounded!);
        int? otherLimit = null;
        if (progress.Visits % 3 == 0)
        {
            var alternatives = progress.BoundPools.SelectMany(p => p.Members.OrderByDescending(c => RootOf(c) == p.ProtectedRoot)
                .Select(c => (Seed: c, Limit: NormLimits[p.Tier]))).Where(a => RootOf(a.Seed) != RootOf(jobs[0].Seed)).ToArray();
            if (alternatives.Length > 0)
            {
                var pick = alternatives[progress.AlternativeRefinements++ % alternatives.Length];
                other = pick.Seed;
                otherLimit = pick.Limit;
            }
        }
        if (other != null && other != jobs[0].Seed)
            jobs.Add(new(other, progress.Secondary, otherLimit));
        Candidate?[] leaders = NormLeaders(ordered);
        int[] selected = PickTiers(progress, leaders.Select(c => c != null && MissingProducts(c, true) == null).ToArray());
        foreach (int i in selected)
            jobs.Add(new(leaders[i]!, progress.Tiers[i].Jacobian, NormLimits[i]));

        double milliseconds = 0;
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        if (timed && progress.Visits % 4 == 0)
        {
            if (progress.Visits % 8 == 4 && bounded != null && bounded != best)
                ProjectLeg(bounded, progress.Secondary, round, results);
            else
                ProjectLeg(best, progress.Jacobian, round, results);
        }
        bool escalate = best.Loss <= Near && NormRatio(best.Factors) <= 4096;
        int passes = escalate ? 8 : 3;
        for (int pass = 0; pass < passes; pass++)
        {
            Job[] eligible = jobs.Where(j => j.Active && (!escalate || NormRatio(j.Current.Factors) <= 4096)).ToArray();
            Parallel.ForEach(eligible, Prepare);
            Job[] active = eligible.Where(j => j.Active).ToArray();
            if (active.Length == 0)
                break;
            milliseconds += SolveJobs(active, escalate ? 96 : 48);
            progress.JacobianBatches++;
            Parallel.ForEach(active, job =>
            {
                Candidate? next = AcceptStep(job, round);
                job.Active = next != null && next.Loss < job.Current.Loss * (1 - 1e-7);
                if (next != null)
                    job.Current = next;
            });
        }
        if (best.Rank >= 36)
            Parallel.ForEach(jobs, job => ExtendStep(job, round));
        if (bounded != null && progress.Visits % (progress.Throttled ? 4 : 16) == 0)
            milliseconds += Tighten(bounded, progress, round, results);
        if (timed)
            progress.JacobianMs += milliseconds;
        double cost = timed ? Math.Max(.01, System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds) : 1;
        foreach (Job job in jobs)
        {
            if (job.Current != job.Seed)
                results.Add(job.Current);
            ReturnRefinement(progress, job.Seed, job.Current);
            if (job.Limit == null)
                continue;
            TierState tier = progress.Tiers[Array.IndexOf(NormLimits, job.Limit.Value)];
            double gain = job.Seed.Loss == 0 ? 0 : 1 - job.Current.Loss / job.Seed.Loss;
            tier.RefinementRate = .8 * tier.RefinementRate + .2 * gain / cost;
        }
        return milliseconds;
    }
}
