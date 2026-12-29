internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public long ContinuationTrials { get; set; }
        public long MatchedTrials { get; set; }
        public long MatchedDirectWins { get; set; }
        public double MatchedDirectMs { get; set; }
        public long ContinuationWins { get; set; }
        public double ContinuationMs { get; set; }
        public long LocalSteps { get; set; }
        public long LocalGains { get; set; }
        public double StepMs { get; set; }
        public long Releases { get; set; }
        public long ReleaseGains { get; set; }
        public double ReleaseMs { get; set; }
    }

    // Interpolate the projected local target from the existing terms.
    // Keep the original direct starts so staging cannot discard a winner.
    private static double ContinueLocal(float[] starts, float[] original, float[] target, float[] losses, int k, int x, int y, int z, Progress? h)
    {
        int n = Math.Min(128, losses.Length / 4), stride = k * Width;
        if (n == 0)
            return 0;
        if (h != null && h.GroupLanes.Sum(l => l.Fitted) % 48 != 0 &&
            (h.MatchedTrials < 16 || h.MatchedDirectWins * 4 >= 3 * h.MatchedTrials))
        {
            float[] directCosts = new float[n];
            double elapsed = RunLocal(original, target, directCosts, k, x, y, z, 48);
            for (int j = 0; j < n; j++)
                if (float.IsFinite(directCosts[j]) && (!float.IsFinite(losses[j]) || directCosts[j] < losses[j]))
                {
                    losses[j] = directCosts[j];
                    Array.Copy(original, j * stride, starts, j * stride, stride);
                }
            return elapsed;
        }
        float[] old = new float[target.Length], stage = new float[target.Length], batch = original[..(stride * n)], costs = new float[n];
        for (int t = 0; t < stride; t += Width)
            for (int a = 0; a < x; a++)
                for (int b = 0; b < y; b++)
                    for (int c = 0; c < z; c++)
                        old[(a * y + b) * z + c] += original[t + a] * original[t + 16 + b] * original[t + 32 + c];
        double ms = 0;
        foreach (float portion in new[] { .25f, .625f, 1f })
        {
            for (int j = 0; j < target.Length; j++)
                stage[j] = portion == 1 ? target[j] : old[j] + portion * (target[j] - old[j]);
            ms += RunLocal(batch, stage, costs, k, x, y, z, portion == 1 ? 24 : 12);
        }
        if (h != null)
        {
            h.ContinuationTrials++;
            h.ContinuationMs += ms;
        }
        if (h != null)
        {
            float[] baseline = new float[n];
            double fair = RunLocal(original, target, baseline, k, x, y, z, 48);
            h.MatchedTrials++;
            h.MatchedDirectMs += fair;
            ms += fair;
            if (baseline.Where(float.IsFinite).DefaultIfEmpty(float.MaxValue).Min() <= costs.Where(float.IsFinite).DefaultIfEmpty(float.MaxValue).Min())
                h.MatchedDirectWins++;
            for (int j = 0; j < n; j++)
                if (float.IsFinite(baseline[j]) && (!float.IsFinite(losses[j]) || baseline[j] < losses[j]))
                {
                    losses[j] = baseline[j];
                    Array.Copy(original, j * stride, starts, j * stride, stride);
                }
        }
        int[] order = LocalLeaders(costs, n);
        if (order.Length == 0)
            return ms;
        int[] direct = LocalLeaders(losses, 1);
        if (h != null && (direct.Length == 0 || costs[order[0]] < losses[direct[0]]))
            h.ContinuationWins++;
        int[] replace = Enumerable.Range(0, losses.Length).OrderByDescending(i => float.IsFinite(losses[i]) ? losses[i] : float.MaxValue).Take(n).ToArray();
        for (int j = 0; j < order.Length; j++)
        {
            int a = order[j], b = replace[j];
            if (float.IsFinite(losses[b]) && costs[a] >= losses[b])
                break;
            Array.Copy(batch, a * stride, starts, b * stride, stride);
            losses[b] = costs[a];
        }
        return ms;
    }

    // Differentiate only the active products against the full residual.
    private static double[] LocalNewton(double[] full, int[] slots, Progress? h, ref double ms, bool expanded)
    {
        var residual = new double[4096];
        double before = Loss(full, residual);
        int n = slots.Length * Width;
        double[] local = new double[n], unit = new double[n], scale = new double[n / 16];
        for (int i = 0; i < slots.Length; i++)
            Array.Copy(full, slots[i] * Width, local, i * Width, Width);
        if (!NormalizeLegs(local, unit, scale))
            return full;
        Candidate seed = new(slots.Length, 0, 0, 0, 0, "rebuild", before, local);
        double damping = h?.LocalDamping ?? .001;
        double initial = before, predicted = 0;
        var jobs = new[] { .00001, .003, damping }.Select(d => new Job(seed, new(), null) { Unit = unit, Image = residual, Rule = d }).ToArray();
        double elapsed = SolveJobs(jobs, 48);
        ms += elapsed;
        if (h != null)
        {
            if (expanded)
            {
                h.Releases++;
                h.ReleaseMs += elapsed;
            }
            else
            {
                h.LocalSteps++;
                h.StepMs += elapsed;
            }
        }
        double[] best = full;
        foreach (var job in jobs)
            for (double alpha = 1; alpha >= .03125; alpha *= .5)
            {
                var trial = (double[])full.Clone();
                for (int j = 0; j < n; j++)
                    trial[slots[j / Width] * Width + j % Width] += alpha * job.Step[j] * scale[j / 16];
                if (!FitsScale(trial))
                    continue;
                double v = Loss(trial);
                if (v < before)
                {
                    before = v;
                    best = trial;
                    var image = new double[4096];
                    Differential(unit, job.Step, image);
                    predicted = alpha * (2 * Inner(residual, image) - alpha * Inner(image, image));
                    break;
                }
            }
        if (h != null)
        {
            double reduction = initial - before;
            double ratio = predicted > 0 ? reduction / predicted : 0;
            h.LocalDamping = Math.Clamp(damping * (ratio < .25 ? 4 : ratio > .75 ? .5 : 1), 1e-8, .1);
            h.StepAttempts++;
            h.StepReduction += reduction;
            if (best != full)
            {
                if (expanded)
                {
                    h.ReleaseGains++;
                    h.ReleaseReduction += reduction;
                }
                else
                {
                    h.LocalGains++;
                    h.LocalReduction += reduction;
                }
            }
        }
        return best;
    }

    private static int[] ReleaseByGradient(double[] full, int[] slots, int count)
    {
        double[] unit = new double[full.Length], scale = new double[full.Length / 16], residual = new double[4096], g = new double[full.Length];
        if (!NormalizeLegs(full, unit, scale))
            return slots;
        Loss(full, residual);
        Adjoint(unit, residual, g);
        return [..slots,..Enumerable.Range(0,full.Length/Width).Except(slots)
            .OrderByDescending(t=>Inner(g.AsSpan(t*Width,Width),g.AsSpan(t*Width,Width))).Take(count)];
    }
}
