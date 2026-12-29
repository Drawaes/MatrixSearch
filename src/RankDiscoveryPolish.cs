using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class RankGpu
{
    [LibraryImport("matrix_discovery", EntryPoint = "polish")]
    private static unsafe partial int PolishDiscovery(double* x, double* results, int rank, int count, int steps, int memory, out float ms);

    internal static unsafe void DiscoveryPolish(string[] args)
    {
        string dir = args.Length > 1 ? args[1] : "results/discovery-audit/Gpu/polish";
        int count = args.Length > 2 ? int.Parse(args[2]) : 128, steps = args.Length > 3 ? int.Parse(args[3]) : 80;
        if (count is < 4 or > 2048 || steps is < 1 or > 512)
            throw new ArgumentException();
        Directory.CreateDirectory(dir);
        using var log = new StreamWriter(Path.Combine(dir, "run.jsonl")) { AutoFlush = true };
        var rng = new Random(5150);
        using var stream = SolverTables.Embedded("RankOrbitSeeds.json");
        using var doc = JsonDocument.Parse(stream);
        var seed = doc.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!.Select(v => v / 16d).ToArray();
        if (Loss(seed) > 1e-20)
            throw new InvalidDataException();
        foreach (int r in new[] { 48, 47, 46 })
        {
            double[] basis = seed;
            if (r < 48)
            {
                using var rec = JsonDocument.Parse(File.ReadAllText($"results/rank-5d-20261213-1410/search/records/r{r}.json"));
                using var payload = JsonDocument.Parse(rec.RootElement.GetProperty("Payload").GetBytesFromBase64());
                basis = payload.RootElement.GetProperty("Top")[0].GetProperty("Factors").Deserialize<double[]>()!;
            }
            int n = 48 * r;
            double[] x = new double[n * count];
            for (int i = 0; i < count; i++)
            {
                var v = x.AsSpan(i * n, n);
                if (i % 4 == 0)
                    basis.CopyTo(v);
                if (i % 4 is 1 or 3)
                {
                    int dest = 0;
                    foreach (int t in Enumerable.Range(0, 48).OrderBy(_ => rng.Next()).Take(r))
                    {
                        seed.AsSpan(t * 48, 48).CopyTo(v.Slice(dest, 48));
                        dest += 48;
                    }
                }
                if (i != 0)
                    for (int j = 0; j < n; j++)
                        v[j] += (rng.NextDouble() - .5) * ((i % 4) switch { 0 => .00001, 1 => .02, 2 => .55, _ => .1 });
            }
            if (args.Length > 4 && r < 48)
            {
                if (count != 4)
                    throw new ArgumentException("Cross-method comparison requires four lanes");
                using var curve = JsonDocument.Parse(File.ReadAllText($"{args[4]}/Border/r{r}-curve.json"));
                var c = curve.RootElement.GetProperty("Coeff").Deserialize<double[][]>()!;
                double eps = (r == 47 ? 41 : 88) / 256d;
                for (int j = 0; j < n; j++)
                    x[n + j] = (c[0][j] + eps * c[1][j]) / (j % 48 < 16 ? eps : 1);
                string qrFolder = args.Length > 5 ? args[5] : "Complex/deep";
                using var qr = JsonDocument.Parse(File.ReadAllText($"{args[4]}/{qrFolder}/elite-{r}-qr-R.json"));
                qr.RootElement.GetProperty("real").Deserialize<double[]>()!.CopyTo(x, 2 * n);
                using var complex = JsonDocument.Parse(File.ReadAllText($"{args[4]}/{qrFolder}/elite-{r}-qr-C.json"));
                complex.RootElement.GetProperty("real").Deserialize<double[]>()!.CopyTo(x, 3 * n);
            }
            var initial = new double[count];
            for (int i = 0; i < count; i++)
                initial[i] = Loss(x.AsSpan(i * n, n));
            foreach (int memory in new[] { 0, 1 })
            {
                var data = (double[])x.Clone();
                var stats = new double[count * 5];
                var timer = Stopwatch.StartNew();
                float ms;
                fixed (double* a = data, b = stats)
                {
                    int rc = PolishDiscovery(a, b, r, count, steps, memory, out ms);
                    if (rc != 0)
                        throw new Exception($"polish CUDA error {rc}");
                }
                double wall = timer.Elapsed.TotalMilliseconds;
                double[] final = new double[count];
                for (int i = 0; i < count; i++)
                {
                    var f = data.AsSpan(i * n, n);
                    double loss = final[i] = Loss(f);
                    if (!double.IsFinite(loss) || Math.Abs(loss - stats[5 * i + 1]) > 1e-9 * (1 + loss) ||
                        Math.Abs(initial[i] - stats[5 * i]) > 1e-9 * (1 + initial[i]) || loss > initial[i] + 1e-9 * (1 + loss))
                        throw new Exception($"Loss mismatch {r} {i} {initial[i]} {stats[5 * i]} {loss} {stats[5 * i + 1]}");
                    if (i < 4)
                    {
                        var v = x.AsSpan(i * n, n);
                        var e = new double[4096];
                        Loss(v, e);
                        var grad = new double[n];
                        for (int t = 0; t < n; t += 48)
                            for (int h = 0; h < 4096; h++)
                            {
                                int a = t + h / 256, b = t + 16 + h / 16 % 16, c = t + 32 + h % 16;
                                grad[a] += e[h] * v[b] * v[c];
                                grad[b] += e[h] * v[c] * v[a];
                                grad[c] += e[h] * v[a] * v[b];
                            }
                        double sq = grad.Sum(u => u * u);
                        if (Math.Abs(sq - stats[5 * i + 2]) > 1e-7 * (1 + sq))
                            throw new Exception("Gradient mismatch");
                    }
                    if (r < 48 && loss < 1e-4 && Reconstruct(f.ToArray()) is { } exact && Exact(exact))
                    {
                        var dst = Path.Combine(dir, $"exact-{r}-{memory}-{i}");
                        Directory.CreateDirectory(dst);
                        File.Copy(DefaultSource, Path.Combine(dst, "best.json"));
                        SaveSolution(dst, new Candidate(r, 0, i, 0, 0, "polish", loss, f.ToArray()), exact);
                    }
                }
                for (int g = 0; g < 4; g++)
                {
                    var ids = Enumerable.Range(0, count).Where(i => i % 4 == g).ToArray();
                    int best = ids.MinBy(i => final[i]);
                    var line = JsonSerializer.Serialize(new
                    {
                        r,
                        memory,
                        steps,
                        count,
                        group = g,
                        ms,
                        wall,
                        initial = ids.Select(i => initial[i]).Order().ElementAt(ids.Length / 2),
                        median = ids.Select(i => final[i]).Order().ElementAt(ids.Length / 2),
                        min = final[best],
                        first = final[g],
                        moves = ids.Average(i => stats[5 * i + 3]),
                        calls = ids.Average(i => stats[5 * i + 4])
                    });
                    log.WriteLine(line);
                    Console.WriteLine(line);
                    Program.Save(Path.Combine(dir, $"best-{r}-{memory}-{g}.json"), new { r, memory, g, loss = final[best], factors = data.AsSpan(n * best, n).ToArray() });
                }
            }
        }
    }
}
