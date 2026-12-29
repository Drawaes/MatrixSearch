using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class Program
{
    [LibraryImport("matrix_discovery", EntryPoint = "polish_projected")]
    private static partial int Optimize(double* data, double* stats, int rank, int count, int steps, int history, out float ms,
        int dim, int* offset, int* index, double* weights);

    private static void Alternate(Group group, int r, int[] original, string dst)
    {
        var layouts = group.Layouts[r];
        // Prefer a different partition with substantial free dimension.
        var fit = Enumerable.Range(0, 64)
            .Select(i => group.Create(r, (int)((long)i * layouts.Count / 64), r * 1000 + i))
            .Where(f => !f.Ids.Order().SequenceEqual(original.Order()))
            .MaxBy(f => f.Count);
        if (fit == null)
            throw new InvalidDataException("No alternate " + group.Name);
        int[] ids = fit.Ids;
        var seed = fit.Expand(fit.Start(new Random(r)));
        group.VerifyFit(ids, seed);
        var (dim, offsets, index, weights) = Projection(group, r, fit);
        using var file = File.Create($"{dst}/{group.Name}Alt-{r}.br");
        using var br = new System.IO.Compression.BrotliStream(file, System.IO.Compression.CompressionLevel.Optimal);
        JsonSerializer.Serialize(br, new { Rank = r, Dim = dim, Seed = seed, Offsets = offsets, Index = index, Weights = weights });
    }

    private static (int, int[], int[], double[]) Projection(Group group, int r, Fit fit)
    {
        var ids = fit.Ids;
        int n = r * 48, dim = fit.Count;
        var rows = Enumerable.Range(0, n + dim).Select(_ => new List<(int, double)>()).ToArray();
        int shift = 0, k = 0;
        foreach (int id in ids)
        {
            foreach (var col in group.Bases[id])
            {
                foreach (var (j, w) in col)
                {
                    rows[k].Add((shift + j, w));
                    rows[dim + shift + j].Add((k, w));
                }
                k++;
            }
            shift += group.Types[id].Size * 48;
        }
        if (shift != n || k != dim)
            throw new Exception("Catalog layout");
        int[] offsets = new int[rows.Length + 1];
        for (int i = 0; i < rows.Length; i++)
            offsets[i + 1] = offsets[i] + rows[i].Count;
        var index = rows.SelectMany(row => row.Select(entry => entry.Item1)).ToArray();
        var weights = rows.SelectMany(row => row.Select(entry => entry.Item2)).ToArray();
        return (dim, offsets, index, weights);
    }

    private static void Main(string[] args)
    {
        bool export = args is ["--export"];
        if (export)
            args = ["tmp/catalog-export"];
        const string source = "results/discovery-audit/Catalog";
        string dir = args.Length == 0 ? "results/discovery-audit/GpuCatalog" : args[0];
        int count = args.Length > 1 ? int.Parse(args[1]) : 128, steps = args.Length > 2 ? int.Parse(args[2]) : 256;
        if (count is < 4 or > 2048 || steps is < 1 or > 512)
            throw new ArgumentException();
        Directory.CreateDirectory(dir);
        using var log = new StreamWriter(Path.Combine(dir, "run.jsonl")) { AutoFlush = true };
        var rng = new Random(2601);
        foreach (var group in Group.All())
        {
            group.Catalog(dir);
            group.Prepare();
            foreach (int r in new[] { 47, 46 })
            {
                string label = $"{group.Name}-{r}";
                using var start = JsonDocument.Parse(File.ReadAllText($"{source}/best-{label}.json"));
                var ids = start.RootElement.GetProperty("Ids").Deserialize<int[]>()!;
                var best = start.RootElement.GetProperty("Factors").Deserialize<double[]>()!;
                var fit = new Fit(group, ids, group.Bases);
                int n = r * 48;
                var (dim, offsets, index, weights) = Projection(group, r, fit);
                if (export)
                {
                    if (group.Name != "Free")
                    {
                        const string dst = "tools/Discovery/GpuCatalog/templates";
                        Directory.CreateDirectory(dst);
                        Alternate(group, r, ids, dst);
                        using var input = JsonDocument.Parse(File.ReadAllBytes($"results/discovery-audit/GpuCatalog/{label}.json"));
                        var seed = input.RootElement.GetProperty("factors").Deserialize<double[]>()!;
                        group.VerifyFit(ids, seed);
                        if (!ids.SequenceEqual(input.RootElement.GetProperty("ids").Deserialize<int[]>()!))
                            throw new Exception("Layout mismatch");
                        using var file = File.Create($"{dst}/{label}.br");
                        using var br = new System.IO.Compression.BrotliStream(file, System.IO.Compression.CompressionLevel.Optimal);
                        JsonSerializer.Serialize(br, new { Rank = r, Dim = dim, Seed = seed, Offsets = offsets, Index = index, Weights = weights });
                    }
                    continue;
                }
                var x = new double[count * n];
                var stats = new double[count * 5];
                for (int i = 0; i < count; i++)
                {
                    var f = fit.Expand(fit.Start(rng));
                    if (i < count / 2)
                        for (int j = 0; j < n; j++)
                            f[j] = best[j] + (i == 0 ? 0 : i % 2 == 0 ? .01 : .1) * f[j];
                    group.VerifyFit(ids, f);
                    f.CopyTo(x, i * n);
                }
                var timer = Stopwatch.StartNew();
                float ms;
                fixed (double* data = x, rep = stats, w = weights)
                fixed (int* o = offsets, ix = index)
                {
                    int rc = Optimize(data, rep, r, count, steps, 1, out ms, dim, o, ix, w);
                    if (rc != 0)
                        throw new Exception($"CUDA error {rc}");
                }
                double wall = timer.Elapsed.TotalMilliseconds;
                var loss = new double[count];
                for (int i = 0; i < count; i++)
                {
                    var f = x.AsSpan(i * n, n).ToArray();
                    group.VerifyFit(ids, f);
                    loss[i] = Fit.Verify(f);
                    if (!double.IsFinite(loss[i]) || Math.Abs(loss[i] - Math.Sqrt(stats[5 * i + 1]) / 8) > 1e-8 ||
                       loss[i] > Math.Sqrt(stats[5 * i]) / 8 + 1e-9)
                        throw new Exception("Loss mismatch");
                }
                int leader = Array.IndexOf(loss, loss.Min());
                File.WriteAllText($"{dir}/{label}.json", JsonSerializer.Serialize(new { ids, leader, relative = loss[leader], factors = x.AsSpan(n * leader, n).ToArray() }));
                string line = JsonSerializer.Serialize(new
                {
                    label,
                    r,
                    dim,
                    count,
                    steps,
                    ms,
                    wall,
                    original = Fit.Verify(best),
                    refined = loss[0],
                    best = loss[leader],
                    random = loss.Skip(count / 2).Min(),
                    leader
                });
                log.WriteLine(line);
                Console.WriteLine(line);
            }
        }
    }
}
