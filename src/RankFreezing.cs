internal static partial class RankGpu
{
    private static double[]? CanonicalGridInput(double[] source, double limit = 64)
    {
        double[] raw = new double[source.Length];
        for (int t = 0; t < raw.Length; t += Width)
        {
            double a = 0, b = 0;
            for (int k = 0; k < 16; k++)
            {
                a = Math.Max(a, Math.Abs(source[t + k]));
                b = Math.Max(b, Math.Abs(source[t + 16 + k]));
            }
            if (!(a > 0 && b > 0))
                return null;
            for (int k = 0; k < Width; k++)
            {
                double x = source[t + k] * (k < 16 ? 1 / a : k < 32 ? 1 / b : a * b);
                if (!double.IsFinite(x) || Math.Abs(x) > limit + .00001)
                    return null;
                raw[t + k] = x;
            }
        }
        return raw;
    }

    // Coordinate least squares. Keep an explicit residual so frozen entries are
    // never changed by a rescaling or by a subsequent unconstrained sweep.
    private static void RefitFree(double[] x, bool[] locked, int firstLeg)
    {
        double[] residual = new double[4096];
        Loss(x, residual);
        for (int pass = 0; pass < 3; pass++)
        {
            int leg = (firstLeg + pass) % 3;
            double limit = leg == 2 ? 64 : 1;
            for (int t = 0; t < x.Length; t += Width)
            {
                int a = t + 16 * ((leg + 1) % 3), b = t + 16 * ((leg + 2) % 3);
                double norm = Inner(x.AsSpan(a, 16), x.AsSpan(a, 16)) * Inner(x.AsSpan(b, 16), x.AsSpan(b, 16));
                if (norm < 1e-16)
                    continue;
                for (int k = 0; k < 16; k++)
                {
                    int site = t + leg * 16 + k;
                    if (locked[site])
                        continue;
                    double dot = 0;
                    for (int i = 0; i < 16; i++)
                        for (int j = 0; j < 16; j++)
                            dot += residual[SliceIndex(leg, k, i, j)] * x[a + i] * x[b + j];
                    double next = Math.Clamp(x[site] + dot / norm, -limit, limit);
                    double delta = next - x[site];
                    x[site] = next;
                    if (delta == 0)
                        continue;
                    for (int i = 0; i < 16; i++)
                        for (int j = 0; j < 16; j++)
                            residual[SliceIndex(leg, k, i, j)] -= delta * x[a + i] * x[b + j];
                }
            }
        }
    }

    // Each vote names the integer increment satisfying one equation exactly.
    // Keep ties at the current value and never remove the last entry of a vector.
    private static void RepairGridLeg(int[] f, int d, int[] residual, int leg, int[]? active = null)
    {
        int limit = leg == 2 ? 64 * d : d;
        int[] votes = new int[4 * limit + 1];
        int[] touched = new int[256];
        for (int t = 0; t < f.Length; t += Width)
        {
            if (active != null && !active.Contains(t / Width))
                continue;
            int a = t + 16 * ((leg + 1) % 3), b = t + 16 * ((leg + 2) % 3);
            int count = 0;
            for (int k = 0; k < 16; k++)
                if (f[t + 16 * leg + k] != 0)
                    count++;
            for (int k = 0; k < 16; k++)
            {
                int site = t + 16 * leg + k, n = 0, offset = 2 * limit;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                    {
                        int w = f[a + i] * f[b + j];
                        if (w == 0)
                            continue;
                        int r = residual[SliceIndex(leg, k, i, j)];
                        if (r % w != 0)
                            continue;
                        int step = r / w;
                        if (Math.Abs(f[site] + step) > limit || (count == 1 && f[site] != 0 && f[site] + step == 0))
                            continue;
                        if (votes[offset + step] == 0)
                            touched[n++] = offset + step;
                        votes[offset + step] += CellWeight(SliceIndex(leg, k, i, j));
                    }
                int chosen = offset;
                for (int m = 0; m < n; m++)
                    if (votes[touched[m]] > votes[chosen])
                        chosen = touched[m];
                for (int m = 0; m < n; m++)
                    votes[touched[m]] = 0;
                int delta = chosen - offset;
                if (delta == 0)
                    continue;
                if (f[site] == 0)
                    count++;
                f[site] += delta;
                if (f[site] == 0)
                    count--;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        residual[SliceIndex(leg, k, i, j)] -= delta * f[a + i] * f[b + j];
            }
        }
    }

    // Independent nearest rounding can erase a whole leg. The nearest nonzero
    // integer vector then has one unit on a coordinate of maximum magnitude.
    private static int[] RoundGrid(double[] x, int d, bool[]? locked = null)
    {
        int[] f = Array.ConvertAll(x, v => (int)Math.Round(v * d));
        for (int i = 0; i < f.Length; i += 16)
        {
            if (f.AsSpan(i, 16).ContainsAnyExcept(0))
                continue;
            int peak = -1;
            for (int k = i; k < i + 16; k++)
                if (locked?[k] != true && (peak < 0 || Math.Abs(x[k]) > Math.Abs(x[peak])))
                    peak = k;
            if (peak < 0)
                throw new InvalidOperationException("Cannot freeze a zero vector");
            f[peak] = x[peak] < 0 ? -1 : 1;
        }
        return f;
    }

    private static int[]? DiscreteSolve(double[] source, Progress h, int round = 0, Candidate[]? population = null)
    {
        int slot = (int)(h.DiscreteTrials++ % Grids.Length), d = Grids[slot];
        int leg = (int)((h.DiscreteTrials - 1) / Grids.Length % 3);
        var previous = h.GridLeaders[slot];
        double[]? x = previous != null && leg == 1
            ? Array.ConvertAll(previous.Values, z => (double)z / d) : CanonicalGridInput(source);
        if (x == null)
            return null;
        int[] f = RoundGrid(x, d), residual = GridResidual(f, d);
        if (population != null)
        {
            // Include sparse and structural families even if their floating-point
            // residuals are worse. Preserve separate exploratory visits as well.
            foreach (Candidate item in population.Where(c => FitsScale(c.Factors))
                         .DistinctBy(c => c.Mode).Concat(NormLeaders(population).OfType<Candidate>()).Distinct())
            {
                if (item.Factors == source || CanonicalGridInput(item.Factors) is not { } alternative)
                    continue;
                int[] rounded = RoundGrid(alternative, d);
                int[] other = GridResidual(rounded, d);
                if (SplitCost(other).Energy(d) < SplitCost(residual).Energy(d))
                    (x, f, residual) = (alternative, rounded, other);
            }
        }
        KeepGrid(h, slot, f, residual, round);
        int[]? Finish(int[]? exact)
        {
            if (exact == null)
                return null;
            h.DiscreteMatches++;
            return exact;
        }
        if (!residual.AsSpan().ContainsAnyExcept(0) && HasProducts(f))
            return Finish(VerifiedGrid(f, d));
        bool linear = h.JointSystems < 48 || h.JointConsistent > 0 || h.DiscreteTrials % 9 == 0 || GridScore(residual).Errors <= 32;
        int[]? result = null;
        if (linear)
        {
            result = JointGrid(f, d, residual, Enumerable.Repeat(leg, f.Length / Width).ToArray(), h);
            if (result == null)
                result = JointGrid(f, d, residual, JointAxes(f, residual, leg), h);
            if (result != null)
                return Finish(result);

        }
        else
            h.SkippedLinear++;
        var random = new Random(unchecked(round * 397 + slot * 17 + f.Length));
        var block = h.BlockParent != null && h.BlockAge < 6 && h.DiscreteTrials % 3 != 0 ? h.BlockParent :
            h.RepairPool.Length > 0 && h.DiscreteTrials % 5 != 0 ? h.RepairPool[random.Next(h.RepairPool.Length)] : null;
        if (block == h.BlockParent && block != null)
            h.BlockAge++;
        var input = block?.Values ?? f;
        int den = block?.D ?? d;
        if (h.DiscreteTrials % 5 == 0 || input.Length > 48 * Width)
            result = NonlinearBlock(input, den, round, h, random);
        else
            result = BlockSearch(input, den, round, h, random, 3 + (int)(h.DiscreteTrials % 2));
        if (result != null)
            return Finish(result);
        // Rotate the unknown leg between visits to this grid. Within one visit
        // it remains free, so all locked entries survive every exact refit.
        bool[] locked = new bool[x.Length];
        int[] order = Enumerable.Range(0, x.Length).OrderBy(i => Math.Abs(x[i] * d - f[i])).ToArray();
        foreach (int fraction in new[] { 20, 45, 70 })
        {
            int increments = x.Length * 2 / 3 * fraction / 100 - locked.Count(v => v);
            foreach (int i in order)
            {
                if (increments == 0)
                    break;
                if (locked[i] || i / 16 % 3 == leg)
                    continue;
                locked[i] = true;
                x[i] = f[i] / (double)d;
                increments--;
            }
            h.FreezeStages++;
            RefitFree(x, locked, leg);
            f = RoundGrid(x, d, locked);
            int[] exact = Array.ConvertAll(f, v => v * (Scale / d));
            h.ExactLegTests++;
            if (CompleteLeg(exact, leg) && HasProducts(exact))
                return Finish(exact);
            residual = GridResidual(f, d);
            RepairGridLeg(f, d, residual, leg);
            KeepGrid(h, slot, f, residual, round);
            if (!residual.AsSpan().ContainsAnyExcept(0) && HasProducts(f))
                return Finish(VerifiedGrid(f, d));
            for (int i = 0; i < x.Length; i++)
                if (!locked[i] && i / 16 % 3 == leg)
                    x[i] = (double)f[i] / d;
        }
        // Revisit the strongest discrete candidate in one exact linear slice.
        if (h.GridLeaders[slot] is not { } leader)
            return null;
        f = (int[])leader.Values.Clone();
        residual = GridResidual(f, d);
        for (int step = 0; step < 3; step++)
            RepairGridLeg(f, d, residual, (leg + step) % 3);
        KeepGrid(h, slot, f, residual, round);
        if (!residual.AsSpan().ContainsAnyExcept(0))
            return Finish(VerifiedGrid(f, d));
        if (!linear)
            return null;
        int[] axes = Enumerable.Repeat((leg + 1) % 3, f.Length / Width).ToArray();
        if (h.DiscreteTrials % 2 == 0)
        {
            axes = JointAxes(f, residual, (leg + 1) % 3);
            for (int t = 0; t < axes.Length; t++)
                if (random.Next(3) == 0)
                    axes[t] = (axes[t] + 1 + random.Next(2)) % 3;
        }
        return Finish(JointGrid(f, d, residual, axes, h));
    }
}
