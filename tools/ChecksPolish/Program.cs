using System.Runtime.InteropServices;
using System.Text.Json;
using static RankGpu;

internal static unsafe partial class PolishChecks
{
    [LibraryImport("matrix_discovery", EntryPoint = "polish_regularized")]
    private static partial int Regular(double* x, double* s, int r, int count, int steps, int history, out float ms, double lambda);

    [LibraryImport("matrix_discovery", EntryPoint = "polish_matched")]
    private static partial int Matched(double* x, double* s, int r, int count, int steps, int history, out float ms, double fraction);

    [LibraryImport("matrix_discovery", EntryPoint = "polish_projected_regularized")]
    private static partial int ProjectedDiscovery(double* data, double* stats, int rank, int count, int steps,
        int history, out float ms, int dim, int* offsets, int* index, double* weights, double lambda);

    [LibraryImport("matrix_discovery", EntryPoint = "polish")]
    private static partial int Legacy(double* x, double* s, int r, int count, int steps, int history, out float ms);

    [LibraryImport("matrix_discovery", EntryPoint = "polish_projected")]
    private static partial int LegacyProjected(double* x, double* s, int r, int count, int steps, int history, out float ms,
        int dim, int* offset, int* index, double* weight);

    private static double NormRatio(ReadOnlySpan<double> x)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i += 48)
            sum += Math.Sqrt(Square(x.Slice(i, 16)) * Square(x.Slice(i + 16, 16)) * Square(x.Slice(i + 32, 16)));
        return sum / 8;
    }

    private static double Square(ReadOnlySpan<double> x)
    {
        double s = 0;
        foreach (double v in x)
            s += v * v;
        return s;
    }

    // Compute the penalty by summing individual squared tensor entries. This
    // checks the GPU's factored norm calculation even when one leg is zero.
    private static double Loss(ReadOnlySpan<double> x, Span<double> residual = default) => Reference(x, 0, null, residual).Sse;

    private static (double Sse, double Objective, double Squares) Reference(ReadOnlySpan<double> x, double lambda, double[]? gradient, Span<double> residual = default)
    {
        double sse = 0, penalty = 0;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    double error = i / 4 == k % 4 && j / 4 == i % 4 && k / 4 == j % 4 ? -1 : 0;
                    for (int t = 0; t < x.Length; t += 48)
                    {
                        double product = x[t + i] * x[t + j + 16] * x[t + k + 32];
                        error += product;
                        penalty += product * product;
                    }
                    sse += error * error;
                    if (!residual.IsEmpty)
                        residual[i * 256 + j * 16 + k] = -error;
                    if (gradient == null)
                        continue;
                    for (int t = 0; t < x.Length; t += 48)
                    {
                        int a = t + i, b = t + 16 + j, c = t + 32 + k;
                        double w = error + lambda * x[a] * x[b] * x[c];
                        gradient[a] += w * x[b] * x[c];
                        gradient[b] += w * x[c] * x[a];
                        gradient[c] += w * x[a] * x[b];
                    }
                }
        return (sse, sse + lambda * penalty, penalty);
    }

    private static double Coefficient(ReadOnlySpan<double> x, double fraction)
    {
        var m = Reference(x, 0, null);
        return m.Squares == 0 ? 0 : fraction * m.Sse / m.Squares;
    }

    private static double[] Project(double[] g, LiveTemplate template)
    {
        var y = new double[template.Dim];
        var p = new double[g.Length];
        for (int i = 0; i < y.Length; i++)
        {
            for (int j = template.Offsets[i]; j < template.Offsets[i + 1]; j++)
                y[i] += template.Weights[j] * g[template.Index[j]];
            for (int j = template.Offsets[i]; j < template.Offsets[i + 1]; j++)
                p[template.Index[j]] += template.Weights[j] * y[i];
        }
        return p;
    }

    private static double maxSseError, maxGradientError;
    private static void Close(double a, double b, string test)
    {
        double error = Math.Abs(a - b) / (1 + Math.Abs(a));
        if (test is "initial SSE" or "final SSE")
            maxSseError = Math.Max(maxSseError, error);
        if (test == "initial gradient")
            maxGradientError = Math.Max(maxGradientError, error);
        if (!double.IsFinite(a) || !double.IsFinite(b) || Math.Abs(a - b) > 2e-9 * (1 + Math.Abs(a)))
            throw new InvalidDataException($"{test}: {a} vs {b}");
    }

    private static double[] Check(double[] start, int r, int steps, int history, double scale,
        LiveTemplate? template = null, bool legacy = false, bool matched = false)
    {
        int n = r * 48, count = start.Length / n;
        var x = (double[])start.Clone();
        var stats = new double[5 * count];
        float ms;
        int rc;
        fixed (double* a = x, s = stats, w = template?.Weights)
        fixed (int* offsets = template?.Offsets, index = template?.Index)
        {
            if (template == null)
                rc = legacy ? Legacy(a, s, r, count, steps, history, out ms)
                                 : matched ? Matched(a, s, r, count, steps, history, out ms, scale)
                                         : Regular(a, s, r, count, steps, history, out ms, scale);
            else
                rc = legacy ? LegacyProjected(a, s, r, count, steps, history, out ms, template.Dim, offsets, index, w)
                   : matched ? ProjectedMatched(a, s, r, count, steps, history, out ms, template.Dim, offsets, index, w, scale)
                           : ProjectedDiscovery(a, s, r, count, steps, history, out ms, template.Dim, offsets, index, w, scale);
        }
        if (rc != 0 || !float.IsFinite(ms) || ms <= 0)
            throw new Exception($"CUDA error {rc}, {ms} ms");
        for (int lane = 0; lane < count; lane++)
        {
            int h = 5 * lane;
            var g = new double[n];
            var input = start.AsSpan(lane * n, n);
            var output = x.AsSpan(lane * n, n);
            double lambda = matched ? Coefficient(input, scale) : scale;
            var before = Reference(input, lambda, g);
            var after = Reference(output, lambda, null);
            if (template != null)
            {
                g = Project(g, template);
                var projected = Project(output.ToArray(), template);
                for (int i = 0; i < n; i++)
                    Close(projected[i], output[i], "projected endpoint");
            }
            Close(before.Sse, stats[h], "initial SSE");
            Close(after.Sse, stats[h + 1], "final SSE");
            Close(Square(g), stats[h + 2], "initial gradient");
            if (after.Objective > before.Objective + 1e-10 * (1 + before.Objective) || stats[h + 3] > steps ||
               stats[h + 4] < stats[h + 3] + 1 || !double.IsFinite(after.Objective))
                throw new Exception("Objective or counters");
            if (steps == 1 && Square(g) > 0)
            {
                double slope = Square(g), alpha = Math.Min(1, 1 / Math.Sqrt(slope));
                int calls = 1;
                var trial = new double[n];
                do
                {
                    for (int i = 0; i < n; i++)
                        trial[i] = input[i] - alpha * g[i];
                    calls++;
                    if (Reference(trial, lambda, null).Objective <= before.Objective - 2e-4 * alpha * slope)
                        break;
                    alpha *= .5;
                } while (calls < 61);
                for (int i = 0; i < n; i++)
                    Close(trial[i], output[i], "Armijo step");
                Close(calls, stats[h + 4], "evaluations");
            }
        }
        Console.WriteLine($"r{r} count={count} steps={steps} accepted={stats[3]} calls={stats[4]} {(matched ? "fraction" : "lambda")}={scale} SSE={stats[0]:G7}->{stats[1]:G7} {ms:F3} ms");
        return x;
    }

    // Dyadic coordinates make the initial sums exact in either reduction order.
    // A matched batch must follow the same trajectory as independent fixed-lambda
    // calls, even after several history wraps and changes in the product norms.
    private static void CheckFrozenCoefficient()
    {
        const int r = 3, n = r * 48;
        var rng = new Random(23);
        var x = new double[3 * n];
        for (int i = 0; i < 2 * n; i++)
            x[i] = rng.Next(-4, 5) / (i < n ? 16d : 4d);
        x[2 * n + 16] = x[2 * n + 32] = 1; // zero product mass with a nonzero SSE gradient
        int[] active = Enumerable.Range(0, n).Where(i => i % 4 != 3).ToArray();
        var rows = new int[active.Length + n + 1];
        for (int i = 0; i < active.Length; i++)
            rows[i + 1] = i + 1;
        for (int i = 0; i < n; i++)
        {
            rows[active.Length + i + 1] = rows[active.Length + i] + (i % 4 == 3 ? 0 : 1);
            if (i % 4 == 3)
                for (int lane = 0; lane < 3; lane++)
                    x[lane * n + i] = 0;
        }
        var template = new LiveTemplate(r, active.Length, x[..n], rows, [.. active, .. Enumerable.Range(0, active.Length)],
            Enumerable.Repeat(1d, 2 * active.Length).ToArray());
        foreach (var t in new LiveTemplate?[] { null, template })
        {
            var matched = Check(x, r, 48, 1, .01, t, matched: true);
            for (int i = 0; i < 3; i++)
            {
                var lane = x.AsSpan(i * n, n).ToArray();
                var single = Check(lane, r, 48, 1, Coefficient(lane, .01), t);
                if (!single.AsSpan().SequenceEqual(matched.AsSpan(i * n, n)))
                    throw new Exception("Changed penalty during call");
            }
            if (matched[2 * n] == 0)
                throw new Exception("Zero-mass gradient was lost");
        }
        var s = new double[15];
        fixed (double* a = x, b = s)
            foreach (double invalid in new[] { -1d, double.NaN, double.PositiveInfinity })
                if (Matched(a, b, r, 3, 1, 1, out _, invalid) == 0)
                    throw new Exception("Accepted invalid fraction");
    }

    private static void CheckPenaltyStep()
    {
        // This product exactly fits one target entry. Only the penalty can move
        // it, and the accepted step must increase raw SSE from 63.
        foreach (int r in new[] { 1, 49 })
        {
            var x = new double[48 * r];
            x[0] = x[16] = x[32] = 1;
            int[] rows = new int[4 + x.Length];
            rows[1] = 1;
            rows[2] = 2;
            rows[3] = 3;
            for (int i = 0; i < x.Length; i++)
                rows[4 + i] = rows[3 + i] + (x[i] == 1 ? 1 : 0);
            var t = new LiveTemplate(r, 3, x, rows, [0, 16, 32, 0, 1, 2], [1, 1, 1, 1, 1, 1]);
            var output = Check(x, r, 1, 0, .01, t, matched: true);
            if (Loss(output) <= 63)
                throw new Exception("Rejected a valid matched Armijo step");
            if (!output.SequenceEqual(Check(x, r, 1, 0, .01, matched: true)))
                throw new Exception("Projection changed an in-span step");
        }
    }

    private static void Main(string[] args)
    {
        if (args is ["--release", "--cpu"])
        {
            CheckRelease(["--cpu"]);
            return;
        }
        var discovery = OperatingSystem.IsWindows() ? "matrix_discovery.dll" : "libmatrix_discovery.so";
        var dll = NativeLibrary.Load(Path.Combine(AppContext.BaseDirectory, discovery));
        DllImportResolver resolve = (name, _, _) => name == "matrix_discovery" ? dll : 0;
        NativeLibrary.SetDllImportResolver(typeof(PolishChecks).Assembly, resolve);
        NativeLibrary.SetDllImportResolver(typeof(RankGpu).Assembly, resolve);
        if (args is ["--replay", var path])
        {
            Replay(path);
            return;
        }
        if (args is ["--orbits", var checkpoint])
        {
            ReplayOrbits(checkpoint);
            return;
        }
        if (args is ["--release", .. var labels])
        {
            CheckRelease(labels);
            return;
        }
        if (args.Length != 0)
            throw new ArgumentException("Expected [--replay|--orbits <checkpoint.json>] or [--release [labels]]");
        var rng = new Random(235);
        double[] RandomBatch(int r, int count) => Enumerable.Range(0, r * 48 * count).Select(_ => rng.NextDouble() - .5).ToArray();
        var data = RandomBatch(47, 4);
        Array.Clear(data, 16, 16);
        for (int i = 0; i < 16; i++)
        {
            data[48 + i] *= 25;
            data[64 + i] /= 25;
        }
        Check(data, 47, 1, 0, .35);
        Check(data, 47, 24, 1, .01);
        Check(data, 47, 4, 0, 0);
        Check(RandomBatch(49, 2), 49, 15, 1, .005);
        var x = Check(data, 47, 17, 1, 0, legacy: true);
        if (!x.SequenceEqual(Check(data, 47, 17, 1, 0)))
            throw new Exception("Legacy polish disagreement");
        if (!x.SequenceEqual(Check(data, 47, 17, 1, 0, matched: true)))
            throw new Exception("Zero fraction disagreement");
        Check(data, 47, 1, 0, .01, matched: true);
        Check(RandomBatch(49, 2), 49, 15, 1, .01, matched: true);
        CheckFrozenCoefficient();
        CheckPenaltyStep();
        using var doc = JsonDocument.Parse(File.ReadAllBytes("src/RankOrbitSeeds.json"));
        var exact = doc.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!.Select(v => v / 16d).ToArray();
        Close(0, Loss(exact), "exact seed");
        if (!exact.SequenceEqual(Check(exact, 48, 4, 1, 0)))
            throw new Exception("Changed exact solution");
        if (!exact.SequenceEqual(Check(exact, 48, 4, 1, .01, matched: true)))
            throw new Exception("Matched exact solution");
        if (Loss(Check(exact, 48, 1, 1, .001)) <= 0)
            throw new Exception("Penalty must move exact seed");
        var batch = Check(RandomBatch(47, 256), 47, 128, 1, .01, matched: true);
        Check(batch, 47, 128, 1, .001, matched: true);
        foreach (string label in new[] { "SkewS3-47", "Split-46" })
        {
            int r = int.Parse(label[^2..]);
            var t = LiveTemplate.Read(label, r);
            Check(t.Seed, r, 1, 1, 1e-4, t);
            double[] mixed = [.. t.Seed, .. t.Seed.Select(v => v * .125), .. t.Seed.Select(v => v * 1.5)];
            Check(mixed, r, 1, 1, .01, t, matched: true);
            Check(mixed, r, 40, 1, .001, t, matched: true);
            var old = Check(t.Seed, r, 16, 1, 0, t, true);
            if (!old.SequenceEqual(Check(t.Seed, r, 16, 1, 0, t)))
                throw new Exception("Legacy projection disagreement");
            if (!old.SequenceEqual(Check(t.Seed, r, 16, 1, 0, t, matched: true)))
                throw new Exception("Zero projected fraction");
            var result = t.Search(t.Seed, 123);
            double before = Loss(t.Seed), after = Loss(result.Best);
            if (!(result.Ms > 0 && after <= before + 1e-9 && NormRatio(result.Best) <= 4096))
                throw new Exception(label);
            Console.WriteLine($"{label} 256 lanes SSE={before:G10}->{after:G10} norm={NormRatio(result.Best):F4} {result.Ms:F3} ms");
        }
        Console.WriteLine($"Maximum |GPU-CPU|/(1+|CPU|) for SSE={maxSseError:G4}, squared gradient={maxGradientError:G4}");
        Console.WriteLine("Polish controls passed.");
    }
}
