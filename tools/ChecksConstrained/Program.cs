using System.Diagnostics;
using System.Text.Json;
using static RankGpu;
using static RankGpu.LiveState;

internal static unsafe class ConstrainedChecks
{
    private static void Main(string[] args)
    {
        TangentCheck();
        CoupledCheck();
        if (args.Length == 0)
            return;
        using var input = File.Open(args[0], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var doc = JsonDocument.Parse(input);
        using var state = new LiveState
        {
            Leaders = doc.RootElement.GetProperty("Live").GetProperty("Leaders").Deserialize<Candidate?[]>()!
        };
        for (int slot = 0; slot < 2; slot++)
        {
            if (args.Length > 1 && args[1] == "--scheduler")
                state.CheckPolish(slot);
            else
                state.Benchmark(slot);
        }
    }

    private static void NearValue(double a, double b, double tolerance = 1e-10)
    {
        if (!(Math.Abs(a - b) <= tolerance * (1 + Math.Abs(b))))
            throw new Exception($"Expected {b:G17}, got {a:G17}");
    }

    private static void RetractReference(Span<double> x, double cap)
    {
        double ratio = NormRatio(x), target = cap * (1 - 1e-13);
        if (ratio <= target)
            return;
        double factor = Math.Cbrt(target / ratio);
        for (int j = 0; j < x.Length; j++)
            x[j] *= factor;
    }

    private static void TangentCheck()
    {
        // Rank one with u=.8 e0+.6 e5, v=w=e0 and allowed product mass .5.
        // Its unconstrained gradient increases mass. Removing the normal
        // leaves only rotation of u toward e0. The other lanes exercise
        // an inward direction and a zero leg.
        double[] x = new double[3 * Width], caps = [.0625, 1, .25], stats = new double[15];
        x[0] = .8;
        x[5] = .6;
        x[16] = x[32] = 1;
        x[48] = x[64] = x[80] = 2;
        x[112] = x[128] = 1;
        var expected = (double[])x.Clone();
        RetractReference(expected.AsSpan(0, Width), caps[0]);
        double s = expected[16], g0 = -.36 * s * s, g1 = .48 * s * s;
        double initial = Loss(expected.AsSpan(0, Width));
        expected[0] -= g0;
        expected[5] -= g1;
        RetractReference(expected.AsSpan(0, Width), caps[0]);
        fixed (double* a = x, b = stats, c = caps)
        {
            foreach (double limit in new[] { 0, -1, double.NaN, double.PositiveInfinity })
            {
                caps[1] = limit;
                if (PolishConstrained(a, b, 1, 3, 1, 1, out _, c) == 0)
                    throw new Exception("Invalid cap");
            }
            caps[1] = 1;
            if (PolishConstrained(a, b, 1, 3, 1, 1, out _, c) != 0)
                throw new Exception("CUDA tangent solve");
            NearValue(stats[0], initial);
            NearValue(stats[2], g0 * g0 + g1 * g1, 1e-12);
            for (int i = 0; i < Width; i++)
                NearValue(x[i], expected[i], 1e-12);
            if (!(NormRatio(x.AsSpan(48, 48)) < .99 && stats[6] < stats[5] && stats[11] < stats[10]))
                throw new Exception("Inward step or zero leg");
            for (int i = 0; i < 3; i++)
                NearValue(stats[5 * i + 1], Loss(x.AsSpan(i * Width, Width)));
            if (PolishConstrained(a, b, 1, 3, 12, 1, out _, c) != 0)
                throw new Exception("CUDA continuation");
            for (int i = 0; i < 3; i++)
            {
                var f = x.AsSpan(i * Width, Width);
                if (!(NormRatio(f) <= caps[i] && stats[5 * i + 1] <= stats[5 * i]))
                    throw new Exception("Feasibility");
                NearValue(stats[5 * i + 1], Loss(f));
            }
        }
        Console.WriteLine("Projected gradient, retraction, inward direction, zero leg and invalid cap passed.");
    }

    private static void CoupledCheck()
    {
        // Disjoint diagonal products have an analytic gradient (mass-1)*N,
        // where N is the derivative of each product mass. A single multiplier
        // transfers mass between the two, even with unequal leg lengths.
        double[] x = new double[2 * Width], stats = new double[5], caps = [.075];
        x[0] = .5;
        x[16] = .4;
        x[32] = 1;
        x[53] = 2;
        x[69] = 1;
        x[85] = .2;
        var initial = (double[])x.Clone();
        RetractReference(initial, caps[0]);
        double[] normal = new double[x.Length], gradient = new double[x.Length];
        double dot = 0, square = 0;
        for (int t = 0; t < 2; t++)
        {
            double mass = TermNorm(initial, t * Width);
            for (int leg = 0; leg < 3; leg++)
            {
                int k = t * Width + leg * 16 + 5 * t;
                normal[k] = mass / initial[k];
                gradient[k] = (mass - 1) * normal[k];
                dot += gradient[k] * normal[k];
                square += normal[k] * normal[k];
            }
        }
        for (int k = 0; k < x.Length; k++)
            gradient[k] -= normal[k] * dot / square;
        double slope = gradient.Sum(p => p * p);
        double[] expected = new double[x.Length];
        for (double a = 1; ; a *= .5)
        {
            if (a < 1e-6)
                throw new Exception("No descent along analytic tangent");
            for (int k = 0; k < x.Length; k++)
                expected[k] = initial[k] - a * gradient[k];
            RetractReference(expected, caps[0]);
            if (Loss(expected) <= Loss(initial) - 2e-4 * a * slope)
                break;
        }
        fixed (double* a = x, b = stats, c = caps)
            if (PolishConstrained(a, b, 2, 1, 1, 1, out _, c) != 0)
                throw new Exception("CUDA coupled solve");
        NearValue(stats[2], slope, 1e-12);
        for (int k = 0; k < x.Length; k++)
            NearValue(x[k], expected[k], 1e-12);
        if (!(TermNorm(x, 0) > .2 && TermNorm(x, Width) < .4 && NormRatio(x) <= caps[0]))
            throw new Exception("Expected a feasible transfer between products");
        Console.WriteLine("Unequal-leg two-product tangent and first accepted step passed.");
    }

    internal static void Benchmark(this LiveState state, int slot)
    {
        int rank = 47 - slot, n = rank * Width;
        var wall = Stopwatch.StartNew();
        var batch = state.LowStarts(slot, 713, []);
        double preparation = wall.Elapsed.TotalMilliseconds;
        var baseline = (double[])batch.Data.Clone();
        double ms = 0, maxError = 0;
        int accepted = 0, feasible = 0;
        var reference = new double[n];
        double[] lastCaps = [.. batch.Start];
        for (int stage = 1; stage <= LowStages; stage++)
        {
            batch.PrepareStage(stage);
            var before = (double[])batch.Data.Clone();
            ms += batch.Step(stage);
            for (int i = 0; i < LowCount; i++)
            {
                int target = Caps[i % LowTiers];
                if (!(batch.Limits[i] >= target && batch.Limits[i] <= lastCaps[i] &&
                    (stage != LowStages || batch.Limits[i] == target)))
                    throw new Exception("Invalid continuation");
                lastCaps[i] = batch.Limits[i];
                before.AsSpan(i * n, n).CopyTo(reference);
                if (stage > 1 && batch.Start[i] == target && NormRatio(reference) > target)
                    throw new Exception("Direct path exceeded its limit");
                RetractReference(reference, batch.Limits[i]);
                NearValue(batch.Stats[i * 5], Loss(reference));
                double end = Loss(batch.Lane(i));
                maxError = Math.Max(maxError, Math.Abs(end - batch.Stats[i * 5 + 1]));
                NearValue(batch.Stats[i * 5 + 1], end);
                accepted += (int)batch.Stats[i * 5 + 3];
                feasible++;
            }
        }
        double matched = 0;
        var stats = new double[5 * LowCount];
        fixed (double* a = baseline, b = stats)
        {
            foreach (double fraction in new[] { .01, .001 })
            {
                if (PolishMatched(a, b, rank, LowCount, 128, 1, out float elapsed, fraction) != 0)
                    throw new Exception("Matched baseline");
                matched += elapsed;
            }
        }
        for (int i = 0; i < LowCount; i++)
            NearValue(stats[i * 5 + 1], Loss(baseline.AsSpan(i * n, n)));
        Console.WriteLine($"r{rank} prep={preparation:F2} ms CUDA constrained={ms:F2} matched={matched:F2} ms stages={feasible} accepted={accepted} maxReplay={maxError:E2}");
        for (int tier = 0; tier < LowTiers; tier++)
        {
            int cap = Caps[tier];
            var lanes = Enumerable.Range(0, LowCount).Where(i => i % LowTiers == tier).ToArray();
            var soft = lanes.Where(i => NormRatio(baseline.AsSpan(i * n, n)) <= cap).ToArray();
            var direct = lanes.Where(i => batch.Start[i] == cap).ToArray();
            var higher = lanes.Except(direct).ToArray();
            if (higher.Length == 0)
                throw new Exception("Expected a continuation from a higher leader");
            int winner = lanes.MinBy(i => batch.Stats[5 * i + 1]);
            double Ratio(int i) => Math.Sqrt(batch.Stats[5 * i + 1]) / 8;
            double parent = Math.Sqrt(state.Leaders[slot * Caps.Length + tier]!.Loss) / 8;
            double bestSoft = soft.Select(i => Math.Sqrt(stats[5 * i + 1]) / 8).DefaultIfEmpty(double.PositiveInfinity).Min();
            Console.WriteLine($"  cap={cap} parent={parent:G10} direct={direct.Min(Ratio):G10} continuation={higher.Min(Ratio):G10} norm={NormRatio(batch.Lane(winner)):G14} wins={lanes.Count(i => Ratio(i) < parent)} matched={soft.Length}/{lanes.Length} bestMatched={bestSoft:G10}");
        }
    }

    internal static void CheckPolish(this LiveState state, int slot)
    {
        var parents = state.Parents(slot, []);
        List<Candidate> results = [];
        var wall = Stopwatch.StartNew();
        double ms = state.Polish(slot, 27, 713, parents, results);
        if (state.Polished[slot] != 256 + LowCount || state.PolishMs < ms)
            throw new Exception("Polish accounting");
        var low = results.Where(c => c.Trace!.Recent[^1].Operation.StartsWith("GPU ")).ToArray();
        if (low.Length is 0 or > LowTiers)
            throw new Exception("Missing hard-cap candidates");
        foreach (var c in low)
        {
            if (!ValidTrace(c) || (c.Trace!.Engines & 4) == 0 || NormRatio(c.Factors) > 512)
                throw new Exception("Invalid ancestry or norm");
            NearValue(c.Loss, Loss(c.Factors));
        }
        Console.WriteLine($"r{47 - slot} scheduler CUDA={ms:F2} wall={wall.Elapsed.TotalMilliseconds:F2} ms regular={results.Count - low.Length} constrained={low.Length} tierGain={state.Remember(slot, low, 2):G8}");
        var repeat = state.LowStarts(slot, 715, parents);
        for (int tier = 0; tier < LowTiers; tier++)
        {
            var path = state.lowPaths[slot * LowTiers + tier] ?? throw new Exception("Missing continuation");
            if (NormRatio(path.Factors) > Caps[tier] || !repeat.Lane(6 * LowTiers + tier).SequenceEqual(path.Factors))
                throw new Exception("Continuation was lost");
        }
    }
}
