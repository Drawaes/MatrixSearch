internal static partial class RankGpu
{
    internal sealed record CubicStats(long Probes = 0, long Linear = 0, long Homogeneous = 0, long Directions = 0, long Trials = 0,
        long Improved = 0, long Hits = 0, long Lifts = 0, double Ms = 0, int Best = 4097);
    // J d = E, after removing two scale coordinates from each term.
    // Free-variable corrections give a parameterized affine space. Evaluate
    // all quadratic and cubic cross terms by exact tensor substitution.
    private static int[]? CubicRepair(int[] x, int p, int[] selected, ref CubicStats stats)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var e = FieldResidual(x, p);
        int old = e.Count(z => z != 0), best = old;
        bool[] locked = Enumerable.Repeat(true, x.Length).ToArray();
        foreach (int t in selected)
        {
            int i = t * 48;
            Array.Clear(locked, i, 48);
            for (int a = 0; a < 2; a++)
            {
                int k = Array.FindIndex(x, i + 16 * a, 16, v => v != 0);
                if (k < 0)
                    throw new InvalidDataException("Missing tangent pivot");
                locked[k] = true;
            }
        }
        int dirs = p == 3 ? 4 : 3;
        var branches = LiftCorrections(x, p, 1, false, e, locked, dirs);
        bool linear = branches != null;
        branches ??= LiftCorrections(x, p, 1, false, new int[4096], locked, dirs)!;
        int count = 1;
        for (int j = 1; j < branches.Length; j++)
            count *= p;
        int[]? result = null;
        int trials = 0;
        for (int code = linear ? 0 : 1; code < count; code++)
        {
            int[] f = new int[x.Length];
            for (int k = 0; k < f.Length; k++)
            {
                int delta = branches[0][k], c = code;
                for (int j = 1; j < branches.Length; j++)
                {
                    delta += (c % p) * (branches[j][k] - branches[0][k]);
                    c /= p;
                }
                f[k] = Mod(x[k] + delta, p);
            }
            int wrong = CountFieldErrors(f, p);
            trials++;
            if (wrong >= best)
                continue;
            if (wrong != 0 && (!HasProducts(f) || SingleDefect(FieldResidual(f, p), p) || !FullImage(FieldResidual(f, p), p)))
                continue;
            best = wrong;
            result = f;
            if (best == 0)
                break;
        }
        stats = stats with
        {
            Probes = stats.Probes + 1,
            Linear = stats.Linear + (linear ? 1 : 0),
            Homogeneous = stats.Homogeneous + (linear ? 0 : 1),
            Directions = stats.Directions + branches.Length - 1,
            Trials = stats.Trials + trials,
            Improved = stats.Improved + (best < old ? 1 : 0),
            Hits = stats.Hits + (best == 0 ? 1 : 0),
            Best = Math.Min(stats.Best, result == null ? 4097 : best),
            Ms = stats.Ms + timer.Elapsed.TotalMilliseconds
        };
        return result;
    }
    private static int[] CubicMask(int[] f, int p, Random rng, int n)
    {
        var err = FieldResidual(f, p);
        var active = new bool[48];
        for (int i = 0; i < 4096; i++)
            if (err[i] != 0)
                for (int a = 0; a < 3; a++)
                    active[16 * a + (i >> (8 - 4 * a) & 15)] = true;
        int Score(int t)
        {
            int used = 0;
            for (int j = 0; j < 48; j++)
                if (active[j] && f[48 * t + j] != 0)
                    used |= 1 << (j / 16);
            return System.Numerics.BitOperations.PopCount((uint)used);
        }
        var order = Enumerable.Range(0, 47).OrderBy(_ => rng.Next()).OrderByDescending(Score).ToArray();
        var chosen = order.Take(n / 2).ToArray();
        var neighbors = new bool[48];
        foreach (int t in chosen)
            for (int k = 0; k < 48; k++)
                if (f[48 * t + k] != 0)
                    neighbors[k] = true;
        return chosen.Concat(order.Skip(n / 2).OrderByDescending(t => Enumerable.Range(0, 48)
            .Count(j => neighbors[j] && f[48 * t + j] != 0))).Take(n).ToArray();
    }

    private static void TestCubic()
    {
        foreach (int p in new[] { 3, 5 })
        {
            var f = FieldPoint(CoreFixture.Value.Full, 4, p, out _)!;
            for (int j = 0; j < 4; j++)
                f[32 + j] = (f[32 + j] + 1) % p;
            var stats = new CubicStats();
            var sol = CubicRepair(f, p, [0], ref stats);
            if (sol == null || stats.Hits != 1 || FieldResidual(sol, p).Any(t => t != 0))
                throw new Exception("Pinned local solve failed");
        }
        Console.WriteLine("Pinned tangent exact substitutions recovered both damaged four-coordinate controls.");
    }
}
