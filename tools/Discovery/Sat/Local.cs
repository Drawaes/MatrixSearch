using System.Diagnostics;

static class Local
{
    readonly record struct Link(int Cell, int Left, int Right);

    // Random-order coordinate descent. Maintain residuals incrementally, then perturb
    // the best solution or restart uniformly after each strict local minimum.
    public static Answer Run(Template t, int budget, int seed)
    {
        var timer = Stopwatch.StartNew();
        var links = Enumerable.Range(0, t.Mask.Length).Select(_ => new List<Link>()).ToArray();
        var rows = t.Cells();
        for (int u = 0; u < rows.Length; ++u)
            foreach (var (a, b, c) in rows[u])
            {
                links[a].Add(new(u, b, c));
                links[b].Add(new(u, a, c));
                links[c].Add(new(u, a, b));
            }
        var rng = new Random(seed);
        int[] values = t.P == 2 ? [0, 1] : t.Optional ? [-1, 0, 1] : [-1, 1];
        var order = t.Legs.SelectMany(leg => leg).ToArray();
        int[] residual = new int[4096], counts = new int[t.Legs.Length];
        int[] x = new int[t.Start.Length], best = new int[x.Length];
        int score = int.MaxValue, sweeps = 0, round = 0;
        void RandomStart()
        {
            foreach (int i in order)
                x[i] = values[rng.Next(values.Length)];
        }
        bool warm = !t.Name.Contains("planted") && !t.Name.Contains("restricted") && !t.Name.Contains("corrupt");
        double build = timer.Elapsed.TotalMilliseconds;
        timer.Restart();
        do
        {
            if (round == 0 && warm)
                t.Start.CopyTo(x, 0);
            else if (round % 5 == 0)
                RandomStart();
            else
            {
                best.CopyTo(x, 0);
                int edits = rng.Next(2, 2 + order.Length / 12);
                for (int n = 0; n < edits; n++)
                    x[order[rng.Next(order.Length)]] = values[rng.Next(values.Length)];
            }
            round++;
            for (int i = 0; i < counts.Length; ++i)
            {
                var leg = t.Legs[i];
                counts[i] = 0;
                foreach (int j in leg)
                    if (x[j] != 0)
                        ++counts[i];
                if (counts[i] == 0)
                {
                    x[leg[rng.Next(leg.Length)]] = 1;
                    counts[i]++;
                }
            }
            int errors = 0;
            for (int u = 0; u < rows.Length; ++u)
            {
                int d = -t.Target[u];
                foreach (var q in rows[u])
                    d += x[q.A] * x[q.B] * x[q.C];
                residual[u] = d;
                if (t.Wrong(d))
                    ++errors;
            }
            bool progress;
            do
            {
                progress = false;
                ++sweeps;
                rng.Shuffle(order);
                foreach (int i in order)
                {
                    int v = x[i], change = 0;
                    foreach (int candidate in values)
                    {
                        if (candidate == x[i] || candidate == 0 && counts[i / 16] == 1)
                            continue;
                        int gain = 0;
                        foreach (var q in links[i])
                        {
                            int d = residual[q.Cell];
                            int next = d + (candidate - x[i]) * x[q.Left] * x[q.Right];
                            gain += (t.Wrong(d) ? 1 : 0) - (t.Wrong(next) ? 1 : 0);
                        }
                        if (gain > change)
                            (change, v) = (gain, candidate);
                    }
                    if (change == 0)
                        continue;
                    foreach (var q in links[i])
                        residual[q.Cell] += (v - x[i]) * x[q.Left] * x[q.Right];
                    counts[i / 16] += Math.Abs(v) - Math.Abs(x[i]);
                    x[i] = v;
                    errors -= change;
                    progress = true;
                }
            } while (progress && errors != 0 && timer.ElapsedMilliseconds < budget);
            if (errors < score)
            {
                x.CopyTo(best, 0);
                score = errors;
            }
        } while (score != 0 && timer.ElapsedMilliseconds < budget);
        double solve = timer.Elapsed.TotalMilliseconds;
        if (t.Verify(best) != score)
            throw new InvalidDataException("Incremental score");
        return new(score == 0 ? "SAT" : "BEST", best, build, solve, sweeps);
    }
}
