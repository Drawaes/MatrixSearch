using System.Text.Json;
using static RankGpu;

internal static unsafe partial class PolishChecks
{
    private static void ReplayOrbits(string path)
    {
        using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var json = JsonDocument.Parse(stream);
        var root = json.RootElement;
        var leaders = root.GetProperty("Live").GetProperty("OrbitLeaders");
        int wins = 0, count = 0;
        double ms = 0;
        Console.WriteLine($"Orbit replay round {root.GetProperty("Rounds")}");
        foreach (var item in leaders.EnumerateObject())
        {
            int rank = int.Parse(item.Name[^2..]);
            var t = LiveTemplate.Read(item.Name, rank);
            var parent = item.Value.Deserialize<double[]>()!;
            if (NormRatio(parent) > 4096)
                parent = t.Seed;
            var result = t.Search(parent, 705);
            double before = Loss(parent), after = Loss(result.Best), norm = NormRatio(result.Best);
            if (!(after <= before + 1e-10 && norm <= 4096 && result.Ms > 0))
                throw new Exception(item.Name);
            var projected = Project(result.Best, t);
            for (int i = 0; i < projected.Length; i++)
                Close(projected[i], result.Best[i], "orbit membership");
            Console.WriteLine($"{item.Name} dim={t.Dim} initial={before:G11} best={after:G11} norm={norm:F4} ms={result.Ms:F2}");
            if (after < before)
                wins++;
            count++;
            ms += result.Ms;
        }
        if (count == 0)
            throw new InvalidDataException("No orbit leaders");
        Console.WriteLine($"Improved {wins}/{count} templates in {ms:F2} CUDA ms");
    }

    // Pass a checkpoint snapshot with --replay. The same 16 starts and cap
    // filter are used for every schedule, including the parent-scaled control.
    private static void Replay(string path)
    {
        using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var json = JsonDocument.Parse(stream);
        var root = json.RootElement;
        var leaders = root.GetProperty("Live").GetProperty("Leaders");
        Console.WriteLine($"Round {root.GetProperty("Rounds")}");
        const int count = 16;
        double total = 0;
        foreach (var (id, cap) in new[] { (4, 768), (5, 1024), (6, 1536), (14, 768) })
        {
            var parent = leaders[id].GetProperty("Factors").Deserialize<double[]>()!;
            int n = parent.Length, rank = n / 48;
            double loss = Loss(parent), squares = 0;
            Close(loss, leaders[id].GetProperty("Loss").GetDouble(), "checkpoint SSE");
            for (int i = 0; i < n; i += 48)
                squares += Square(parent.AsSpan(i, 16)) * Square(parent.AsSpan(i + 16, 16)) * Square(parent.AsSpan(i + 32, 16));
            double scale = loss / squares;
            Console.WriteLine($"rank={rank} cap={cap} parent={loss:G12} norm={NormRatio(parent):F6} fixedPenalty/SSE={1e-5 / scale:F1}");
            var start = new double[count * n];
            var rng = new Random(705);
            double[] noise = [.0001, .001, .01, .05];
            for (int i = 0; i < count; i++)
            {
                double amp = i == 0 ? 0 : noise[(i - 1) % 4];
                var lane = start.AsSpan(i * n, n);
                for (int j = 0; j < n; j++)
                    lane[j] = parent[j] + amp * (rng.NextDouble() - .5);
                if (NormRatio(lane) > 4096)
                    parent.CopyTo(lane);
            }
            (string Name, int Steps, double First, double Last)[] schedules = [
                ("fixed",64,1e-5,1e-6),("fixed",64,1e-5,1e-8),("fixed",64,1e-5,1e-10),
                ("parent",64,.01*scale,.001*scale),("free",64,0,0),
                ("matched",64,.01,.001),("matched",128,.01,.001),("matched",256,.01,.001),("free",128,0,0)];
            foreach (var (name, steps, first, last) in schedules)
            {
                var data = (double[])start.Clone();
                var stats = new double[5 * count];
                double mid = 0, ms = 0, firstBest = double.PositiveInfinity;
                for (int stage = 0; stage < 2; stage++)
                {
                    double value = stage == 0 ? first : last;
                    var input = (double[])data.Clone();
                    fixed (double* a = data, b = stats)
                    {
                        float elapsed;
                        int rc = name == "matched" ? Matched(a, b, rank, count, steps, 1, out elapsed, value)
                                              : Regular(a, b, rank, count, steps, 1, out elapsed, value);
                        if (rc != 0 || !(elapsed > 0))
                            throw new Exception($"Replay CUDA error {rc}");
                        ms += elapsed;
                    }
                    for (int i = 0; i < count; i++)
                    {
                        var f = input.AsSpan(i * n, n);
                        double coefficient = name == "matched" ? Coefficient(f, value) : value;
                        var before = Reference(f, coefficient, null);
                        var output = data.AsSpan(i * n, n);
                        var after = Reference(output, coefficient, null);
                        Close(before.Sse, stats[5 * i], "initial SSE");
                        Close(after.Sse, stats[5 * i + 1], "final SSE");
                        if (!(after.Objective <= before.Objective + 1e-9 * (1 + before.Objective)))
                            throw new InvalidDataException($"Replay objective increased in lane {i}");
                        if (stage == 0 && NormRatio(output) <= cap)
                            firstBest = Math.Min(firstBest, after.Sse);
                    }
                    if (stage == 0)
                        mid = stats[1];
                }
                double best = double.PositiveInfinity;
                int wins = 0;
                for (int i = 0; i < count; i++)
                {
                    if (NormRatio(data.AsSpan(i * n, n)) > cap)
                        continue;
                    best = Math.Min(best, stats[5 * i + 1]);
                    if (stats[5 * i + 1] < loss)
                        wins++;
                }
                total += ms;
                Console.WriteLine($" {name} {steps}x2 {first:G3}/{last:G3} mid={mid:G9} end={stats[1]:G10} norm={NormRatio(data.AsSpan(0, n)):F6} firstBest={firstBest:G12} best={best:G12} wins={wins} ms={ms:F2}");
            }
        }
        Console.WriteLine($"Replay passed, max scaled SSE error={maxSseError:G4}, CUDA ms={total:F1}");
    }
}
