using System.Diagnostics;

static class Repair
{
    // Use a short local warmup, then re-optimize whole groups of terms. Frozen
    // products move to the RHS so each MaxSAT subproblem scores the full tensor.
    public static Answer Run(Template t, int budget, int seed, bool pairs = false)
    {
        var total = Stopwatch.StartNew();
        var initial = Local.Run(t, Math.Max(1, budget / 5), seed);
        var x = initial.Values!;
        var rows = t.Cells();
        var rng = new Random(seed);
        int best = t.Verify(x), attempts = 0, solved = 0;
        var tried = new HashSet<(int, int)>();
        while (best != 0 && total.ElapsedMilliseconds + 10 < budget)
        {
            int[] residual = (int[])t.Target.Clone();
            List<int> errors = [];
            for (int u = 0; u < rows.Length; ++u)
            {
                foreach (var q in rows[u])
                    residual[u] -= x[q.A] * x[q.B] * x[q.C];
                if (t.Wrong(residual[u]))
                    errors.Add(u);
            }
            if (errors.Count != best)
                throw new InvalidDataException("Residual");
            int focus = errors[rng.Next(errors.Count)];
            int[] weight = new int[x.Length / 48];
            foreach (int u in errors)
                foreach (var q in rows[u])
                    weight[q.A / 48] += u == focus ? 100 : 1;
            int size = 3 + attempts % 6;
            var free = Enumerable.Range(0, weight.Length)
                .OrderByDescending(j => (weight[j] + 1) * rng.NextDouble()).Take(size).ToArray();
            if (pairs)
            {
                // Prioritize pairs with broad coverage of wrong cells and small masks.
                var cover = new HashSet<int>[weight.Length];
                int[] cost = new int[weight.Length];
                for (int i = 0; i < weight.Length; i++)
                {
                    cover[i] = [];
                    cost[i] = t.Legs[i * 3].Length * t.Legs[i * 3 + 1].Length * t.Legs[i * 3 + 2].Length;
                }
                foreach (int u in errors)
                    foreach (var q in rows[u])
                        cover[q.A / 48].Add(u);
                double high = -1;
                for (int i = 0; i < weight.Length; i++)
                    for (int j = i + 1; j < weight.Length; j++)
                    {
                        if (tried.Contains((i, j)) || cover[i].Count + cover[j].Count == 0)
                            continue;
                        int overlap = 0;
                        foreach (int u in cover[i])
                            if (cover[j].Contains(u))
                                overlap++;
                        double gain = (cover[i].Count + cover[j].Count - 0.6 * overlap) / Math.Sqrt(100 + cost[i] + cost[j]);
                        if (gain <= high)
                            continue;
                        high = gain;
                        free = [i, j];
                    }
                if (high < 0)
                    break;
                tried.Add((free[0], free[1]));
            }
            var selected = new bool[weight.Length];
            foreach (int j in free)
                selected[j] = true;
            for (int u = 0; u < rows.Length; ++u)
            {
                foreach (var q in rows[u])
                    if (selected[q.A / 48])
                        residual[u] += x[q.A] * x[q.B] * x[q.C];
                if (t.P != 0)
                    residual[u] = (residual[u] % t.P + t.P) % t.P;
            }
            var sub = new Template("repair", t.P, residual,
                free.SelectMany(j => x[(j * 48)..(j * 48 + 48)]).ToArray(),
                free.SelectMany(j => t.Mask[(j * 48)..(j * 48 + 48)]).ToArray(), t.Optional);
            ++attempts;
            int limit = Math.Clamp(budget - (int)total.ElapsedMilliseconds, 1, 120);
            var a = Solvers.Z3(sub, limit, "maxsat");
            if (a.Values is not { } y)
                continue;
            ++solved;
            int next = sub.Verify(y);
            if (next > best)
                throw new InvalidDataException("Worse optimum");
            if (next == best && (pairs || rng.Next(3) != 0))
                continue;
            if (next < best)
                tried.Clear();
            for (int i = 0; i < free.Length; i++)
                Array.Copy(y, i * 48, x, free[i] * 48, 48);
            if (t.Verify(x) != next)
                throw new InvalidDataException("Repair mismatch");
            best = next;
        }
        return new(best == 0 ? "SAT" : "BEST", x, initial.Build, total.Elapsed.TotalMilliseconds - initial.Build,
            initial.Sweeps, attempts, solved);
    }
}

