using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_rank", EntryPoint = "rank_group_fit")]
    private static unsafe partial int FitGroupKernel(float* starts, float* target, float* losses, int k, int x, int y, int z,
        int count, int sweeps, float* ms);

    private sealed record LocalFit(int[]? Exact, int[]? Grid, double Loss, int Volume, float Milliseconds, double[]? Seed = null);

    private static LocalFit FitLocal(int[] f, int d, int[] slots, int[] tensor, Random rng, int count, int sweeps,
        Progress? history = null, bool frozen = false)
    {
        int k = slots.Length, stride = k * Width;
        var q = Enumerable.Range(0, 3).Select(l => FiberBasis(tensor, l)).ToArray();
        int x = q[0].Length, y = q[1].Length, z = q[2].Length;
        if (x * y * z == 0)
            return new(null, null, double.MaxValue, 0, 0);
        if (history != null && x * y * z < 4096)
            history.SubspaceFits++;
        var target = CompressTarget(tensor, d, q);
        float[] starts = LocalStarts(f, d, slots, q, count, rng), costs = new float[count];
        var staged = starts[..(Math.Min(128, count / 4) * stride)];
        double ms = RunLocal(starts, target, costs, k, x, y, z, sweeps);
        ms += ContinueLocal(starts, staged, target, costs, k, x, y, z, history);
        int[] leaders = LocalLeaders(costs, 64);
        if (leaders.Length == 0)
            return new(null, null, double.MaxValue, target.Length, (float)ms);
        // Preserve the short-run finalists. Stop when further sweeps stall.
        List<float[]> candidates = [];
        void Keep(int n)
        {
            foreach (int i in leaders.Take(n))
                candidates.Add(starts.AsSpan(i * stride, stride).ToArray());
        }
        Keep(32);
        float previous = costs[leaders[0]];
        int depth = sweeps;
        double initial = GridScore(GridResidual(f, d)).Squared / Math.Pow(d, 6);
        while (depth < 2048 && previous > 1e-12f && previous < (depth < 96 ? Math.Max(.5, initial * .8) : depth < 384 ? Math.Max(.05, initial * .1) : .001))
        {
            int take = Math.Min(leaders.Length, depth < 96 ? 64 : depth < 384 ? 16 : 8);
            int steps = Math.Min(depth < 96 ? 72 : 96, 2048 - depth);
            float[] follow = new float[take * stride];
            for (int i = 0; i < take; i++)
                Array.Copy(starts, leaders[i] * stride, follow, i * stride, stride);
            starts = follow;
            costs = new float[take];
            ms += RunLocal(starts, target, costs, k, x, y, z, steps);
            if (history != null)
            {
                if (depth == sweeps)
                    history.DeepFits++;
                history.ExtraSweeps += (long)take * steps;
            }
            depth += steps;
            leaders = LocalLeaders(costs, take);
            if (leaders.Length == 0)
                break;
            Keep(depth <= 96 ? 12 : 4);
            float current = costs[leaders[0]];
            if (current >= previous * .999f)
                break;
            previous = current;
        }
        int[]? grid = null;
        double[]? seed = null;
        double best = double.MaxValue, bestGrid = double.MaxValue;

        foreach (float[] candidate in candidates)
        {
            double[] local = new double[stride];
            for (int t = 0; t < k; t++)
                for (int leg = 0; leg < 3; leg++)
                    for (int i = 0; i < q[leg].Length; i++)
                        for (int j = 0; j < 16; j++)
                            local[t * Width + leg * 16 + j] += q[leg][i][j] * candidate[t * Width + leg * 16 + i];
            if (CanonicalGridInput(local) is not { } normalized)
                continue;
            double[] full = Array.ConvertAll(f, v => (double)v / d);
            for (int t = 0; t < k; t++)
                Array.Copy(normalized, t * Width, full, slots[t] * Width, Width);
            double loss = Loss(full);
            if (loss < best && FitsScale(full))
            {
                best = loss;
                seed = full;
            }
            if (loss < 1e-4)
            {
                int[] rational = Array.ConvertAll(f, v => v * (Scale / d));
                for (int i = 0; i < stride; i++)
                    rational[slots[i / Width] * Width + i % Width] = RoundFraction(normalized[i]);
                if (HasProducts(rational) && Exact(rational))
                    return new(rational, null, loss, target.Length, (float)ms);
            }
            int[] rounded = RoundGrid(normalized, d);
            int[] next = (int[])f.Clone();
            for (int t = 0; t < k; t++)
                Array.Copy(rounded, t * Width, next, slots[t] * Width, Width);
            int[] r = GridResidual(next, d);

            double score = SplitCost(r).Energy(d);
            if (score == 0)
                return new(VerifiedGrid(next, d), next, loss, target.Length, (float)ms);
            if (score < bestGrid)
            {
                bestGrid = score;
                grid = next;
            }
        }
        if (seed != null && best > 1e-15)
        {
            if (frozen)
            {
                for (int i = 0; i < 3; i++)
                {
                    var next = LocalNewton(seed, slots, null, ref ms, false);
                    if (next == seed)
                        break;
                    seed = next;
                }
            }
            else
                seed = ExploreLocal(seed, slots, history, ref ms);
            best = Loss(seed);
            if (CanonicalGridInput(seed) is { } canonical)
            {
                if (best < 1e-4)
                {
                    int[] rational = Array.ConvertAll(canonical, RoundFraction);
                    if (frozen)
                        for (int i = 0; i < rational.Length; i++)
                            if (!slots.Contains(i / Width))
                                rational[i] = f[i] * (Scale / d);
                    if (HasProducts(rational) && Exact(rational))
                        return new(rational, null, best, target.Length, (float)ms, seed);
                }
                var trial = RoundGrid(canonical, d);
                if (frozen)
                    for (int i = 0; i < trial.Length / Width; i++)
                        if (!slots.Contains(i))
                            Array.Copy(f, i * Width, trial, i * Width, Width);
                var score = SplitCost(GridResidual(trial, d)).Energy(d);
                if (score == 0 && VerifiedGrid(trial, d) is { } solution)
                    return new(solution, trial, best, target.Length, (float)ms, seed);
                if (score < bestGrid && HasProducts(trial))
                {
                    grid = trial;
                    bestGrid = score;
                }
            }
        }
        if (grid != null && HasProducts(grid))
        {
            // Rounding can leave a few correctable equations after the continuous solve.
            var trial = (int[])grid.Clone();
            var residual = GridResidual(trial, d);
            for (int pass = 0; pass < 2; pass++)
            {
                for (int l = 0; l < 3; l++)
                    RepairGridLeg(trial, d, residual, (pass + l) % 3, frozen ? slots : null);
                double energy = SplitCost(residual).Energy(d);
                if (energy == 0 && VerifiedGrid(trial, d) is { } answer)
                    return new(answer, trial, best, target.Length, (float)ms, seed);
                if (energy >= bestGrid)
                    break;
                bestGrid = energy;
                grid = (int[])trial.Clone();
            }
        }
        if (history != null && best < double.MaxValue && (history.BestGroupLoss == null || best < history.BestGroupLoss))
            history.BestGroupLoss = best;
        return new(null, grid, best, target.Length, (float)ms, seed);
    }
}
