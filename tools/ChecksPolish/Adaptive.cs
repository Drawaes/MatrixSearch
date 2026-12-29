using static RankGpu;

internal static unsafe partial class PolishChecks
{
    // Scalar reference implementations of RankJacobian's adjoint and differential.
    private static void Adjoint(double[] x, double[] e, double[] g)
    {
        Array.Clear(g);
        for (int t = 0; t < x.Length; t += 48)
            for (int h = 0; h < 4096; h++)
            {
                int a = t + h / 256, b = t + 16 + h / 16 % 16, c = t + 32 + h % 16;
                g[a] += e[h] * x[b] * x[c];
                g[b] += e[h] * x[c] * x[a];
                g[c] += e[h] * x[a] * x[b];
            }
    }

    private static void Differential(double[] x, double[] d, double[] image)
    {
        Array.Clear(image);
        for (int t = 0; t < x.Length; t += 48)
            for (int h = 0; h < 4096; h++)
            {
                int a = t + h / 256, b = t + 16 + h / 16 % 16, c = t + 32 + h % 16;
                image[h] += d[a] * x[b] * x[c] + x[a] * d[b] * x[c] + x[a] * x[b] * d[c];
            }
    }

    private static double[] Descent(double[] x, ReleasePlan plan)
    {
        var start = (double[])x.Clone();
        LiveTemplate.SeedDescent(x, plan, start);
        return start;
    }

    // Differentiate the tensor entry by entry, then compare the old and new
    // projectors. This checks the selected direction on nontrivial orbits.
    private static void CheckDirection(double[] x, LiveTemplate original, LiveTemplate relaxed,
        bool[] previous, ReleasePlan plan)
    {
        var gradient = new double[x.Length];
        Reference(x, 0, gradient);
        var strict = Project(gradient, original);
        var next = Project(gradient, relaxed);
        double total = 0, gain = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double blocked = previous[i / 48] ? 0 : strict[i] - gradient[i];
            double added = previous[i / 48] ? 0 : strict[i] - next[i];
            total += blocked * blocked;
            gain += added * added;
            Close(plan.Decision.CapturedShare == null ? 0 : added, plan.Direction[i], "released direction");
        }
        Close(Math.Sqrt(total), plan.Decision.BlockedNorm, "catalog blocked norm");
        if (plan.Decision.CapturedShare is double share)
            Close(gain / total, share, "catalog captured share");
    }

    private static void CheckAdaptive()
    {
        // Independent product blocks forbid only coordinate zero of the output
        // leg. The last product has a large gradient in an allowed coordinate.
        const int rank = 8, n = 48 * rank;
        int[] active = Enumerable.Range(0, n).Where(i => i % 48 != 32).ToArray();
        int m = active.Length;
        int[] rows = new int[m + n + 1];
        for (int i = 0; i <= m; i++)
            rows[i] = i;
        for (int i = 0; i < n; i++)
            rows[m + i + 1] = rows[m + i] + (i % 48 == 32 ? 0 : 1);
        double[] x = new double[n];
        var template = new LiveTemplate(rank, m, x, rows, [.. active, .. Enumerable.Range(0, m)], Enumerable.Repeat(1d, 2 * m).ToArray());
        for (int i = 0; i < rank; i++)
            x[48 * i + 16] = 1;
        x[n - 48 + 4] = 100;
        var (symmetric, _) = template.Plan(x, 1);
        if (symmetric.Decision.CapturedShare != null || symmetric.Decision.BlockedNorm != 0)
            throw new Exception("Mistook an allowed direction for symmetry breaking");
        for (int i = 0; i < rank - 1; i++)
            x[48 * i] = .125;
        x[0] = 1;
        var (single, _) = template.Plan(x, 1);
        if (single.Decision.FreeMask != 1)
            throw new Exception("Concentrated gradient");
        Close(Math.Sqrt(1 + 6d / 64), single.Decision.BlockedNorm, "blocked norm");
        Close(64d / 70, single.Decision.CapturedShare!.Value, "energy share");
        x[48] = x[96] = 1;
        var (spread, _) = template.Plan(x, 1);
        if (spread.Decision.FreeMask != 7)
            throw new Exception("Distributed gradient");
        if (Loss(Descent(x, spread)) >= Loss(x))
            throw new Exception("Transverse step did not descend");
        var (saved, _) = template.Plan(x, 2, 128);
        if (!saved.Free[7])
            throw new Exception("Lost an explicitly released symmetric orbit");
        try
        {
            template.Plan(x, 2, 127);
            throw new Exception("Accepted a path without enough constrained orbits");
        }
        catch (InvalidDataException) { }
        x[n - 16] = .02;
        var (legacy, _) = template.Plan(x, 2);
        if (!legacy.Free[7])
            throw new Exception("Lost a legacy release");
        // Central differences of the actual tensor loss independently check
        // both the sign and the scaling of the selected direction.
        var d = spread.Direction;
        x[n - 16] = 0;
        const double h = 1e-5;
        double[] Shift(double step) => x.Select((v, i) => v + step * d[i]).ToArray();
        Close(-Square(d), (Loss(Shift(h)) - Loss(Shift(-h))) / (4 * h), "half-SSE derivative");
        Console.WriteLine("Adaptive selection verified for tangential, concentrated and distributed gradients.");
    }
}
