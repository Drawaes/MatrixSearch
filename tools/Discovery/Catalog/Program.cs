using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length == 2 && args[0] == "verify")
{
    Replay.Check(args[1]);
    return;
}
if (args.Length is not (1 or 4))
    throw new ArgumentException("Expected output-directory [pilot-steps deep-steps repetitions] or verify output-directory");
string dir = args[0];
Directory.CreateDirectory(dir);
Console.WriteLine("Group      G  eqs  H ids            sizes    46    47");
var groups = Group.All().ToArray();
foreach (var group in groups) group.Catalog(dir);

if (args.Length == 1) return;
int pilot = int.Parse(args[1]), deep = int.Parse(args[2]), repeats = int.Parse(args[3]);
if (pilot <= 0 || deep <= 0 || repeats <= 0) throw new ArgumentOutOfRangeException(nameof(args));
var threads = new ParallelOptions { MaxDegreeOfParallelism = 2 };
foreach (var group in groups) group.Prepare();
var jobs = (from gi in Enumerable.Range(0, groups.Length)
            from rank in new[] { 46, 47 }
            select (gi, rank)).ToArray();

using (var controls = File.CreateText(Path.Combine(dir, "controls.csv")))
{
    controls.WriteLine("group,rank,gradientRelative,initial,final,steps");
    foreach (var (gi, rank) in jobs)
    {
        var group = groups[gi];
        var fit = group.Create(rank, 0, 173);
        var rng = new Random(9000 + gi + rank);
        var x = fit.Start(rng);
        double derivative = fit.CheckDerivative(x, rng);
        var f = fit.Expand(x);
        group.VerifyFit(fit.Ids, f);
        Array.Clear(fit.Target);
        for (int t = 0; t < f.Length; t += 48)
            for (int i = 0; i < 4096; i++)
                fit.Target[i] += f[t + i / 256] * f[t + 16 + i / 16 % 16] * f[t + 32 + i % 16];
        Fit.Add(x, fit.Start(rng), .03);
        var (initial, final, steps) = fit.Optimize(x, 250);
        double check = Fit.Verify(fit.Expand(x), fit.Target);
        if (!(check < .01 * initial && Math.Abs(check - final) < 1e-10))
            throw new Exception($"Plant {group.Name} {initial} {check}");
        controls.WriteLine($"{group.Name},{rank},{derivative:G8},{initial:G8},{check:G8},{steps}");
    }
    var school = new Fit(groups[^1], new int[64], groups[^1].Bases);
    var coeff = new double[64 * 48];
    for (int n = 0; n < 64; n++)
    {
        int i = n / 16, j = n / 4 % 4, k = n % 4;
        coeff[48 * n + 4 * i + j] = coeff[48 * n + 16 + 4 * j + k] = coeff[48 * n + 32 + 4 * k + i] = 1;
    }
    if (Fit.Verify(coeff) != 0)
        throw new Exception("Schoolbook");
    coeff[0] = 0;
    if (Fit.Verify(coeff) != .125)
        throw new Exception("Corruption");
    coeff[0] = 1;
    Fit.Add(coeff, school.Start(new Random(1234)), .03);
    var recovery = school.Optimize(coeff, 300);
    if (!(Fit.Verify(coeff) < 1e-5 && Fit.Verify(coeff.Select(q => Math.Round(q)).ToArray()) == 0))
        throw new Exception($"Recovery {recovery} {Fit.Verify(coeff)}");
    controls.WriteLine($"School,64,,{recovery.Initial:G8},{Fit.Verify(coeff):G8},{recovery.Steps}");
}
Console.WriteLine("Controls passed.");
Result Run(int gi, int rank, int layout, int seed, int limit, Fit? prepared = null, double[]? start = null)
{
    var sw = System.Diagnostics.Stopwatch.StartNew();
    var group = groups[gi];
    var fit = prepared ?? group.Create(rank, layout, seed);
    var x = start ?? fit.Start(new Random(seed + 999));
    var (initial, final, steps) = fit.Optimize(x, limit);
    var f = fit.Expand(x);
    double check = Fit.Verify(f);
    if (!(Math.Abs(check - final) < 1e-9 && final <= initial))
        throw new Exception("Objective");
    group.VerifyFit(fit.Ids, f);
    double norm = 0, peak = 0;
    for (int t = 0; t < f.Length; t += 48)
    {
        double product = 1;
        for (int l = 0; l < 3; l++)
        {
            double sq = 0;
            for (int i = t + l * 16; i < t + l * 16 + 16; i++)
                sq += f[i] * f[i];
            product *= sq;
        }
        norm += Math.Sqrt(product);
        peak = Math.Max(peak, Math.Sqrt(product));
    }
    if (check < 1e-8)
        Console.WriteLine($"Inspect {group.Name} {rank} {layout} {seed} {check:G8}");
    return new(group.Name, rank, layout, seed, fit.Count, steps, fit.Calls, initial, check, norm / 8, peak,
        sw.Elapsed.TotalMilliseconds, fit.Ids, f);
}
const string header = "group,rank,layout,seed,parameters,steps,evaluations,initial,relative,normRatio,peakTerm,ms,types";
var watch = System.Diagnostics.Stopwatch.StartNew();
var rows = new List<Result>();
using (var csv = File.CreateText(Path.Combine(dir, "pilot.csv")))
{
    csv.WriteLine(header);
    foreach (var (gi, rank) in jobs)
    {
        int n = groups[gi].Layouts[rank].Count;
        var results = new Result[n];
        Parallel.For(0, n, threads, i =>
        {
            var r = Run(gi, rank, i, gi * 1000000 + rank * 10000 + i, pilot);
            if (r.Relative < 1e-8)
                r.Save(dir, "hit");
            results[i] = r with { Factors = [] };
        });
        rows.AddRange(results);
        foreach (var r in results)
            csv.WriteLine(r.Line());
        csv.Flush();
        Console.WriteLine($"{groups[gi].Name} {rank} {n} pilot best {results.Min(r => r.Relative):F6} elapsed {watch.Elapsed.TotalSeconds:F1}s");
    }
}
double pilotTime = watch.Elapsed.TotalSeconds;
watch.Restart();
using (var csv = File.CreateText(Path.Combine(dir, "deep.csv")))
{
    csv.WriteLine(header);
    foreach (var (gi, rank) in jobs)
    {
        var group = groups[gi];
        var sorted = rows.Where(r => r.Group == group.Name && r.Rank == rank).OrderBy(r => r.Relative).ToArray();
        var results = new Result[repeats];
        Parallel.For(0, repeats, threads, i =>
        {
            int layout = i % 2 == 0 ? 0 : sorted[i / 2 % sorted.Length].Layout;
            int seed = i % 2 == 0 ? 30000000 + gi * 1000000 + rank * 10000 + i : sorted[i / 2 % sorted.Length].Seed;
            if (i % 2 == 1 && i / 2 >= sorted.Length)
                seed += 60000000 + i;
            results[i] = Run(gi, rank, layout, seed, deep);
        });
        foreach (var r in results)
        {
            csv.WriteLine(r.Line());
            if (r.Relative < 1e-8)
                r.Save(dir, "hit");
        }
        csv.Flush();
        var best = results.MinBy(r => r.Relative)!;
        best.Save(dir, "best");
        Console.WriteLine($"{group.Name} {rank} best {best.Relative:F8} norm {best.Norm:F2} elapsed {watch.Elapsed.TotalSeconds:F1}s");
    }
}
double deepTime = watch.Elapsed.TotalSeconds;
watch.Restart();
using (var csv = File.CreateText(Path.Combine(dir, "deletions.csv")))
using (var test = File.CreateText(Path.Combine(dir, "anchors.csv")))
{
    csv.WriteLine("anchor,deleted," + header);
    test.WriteLine("group,orbits,types,initial,relative,steps,roundedResidual");
    for (int gi = 0; gi < groups.Length; gi++)
    {
        var group = groups[gi];
        if (group.Name is not ("Split" or "Skew" or "SplitS3" or "SkewS3" or "Cycle"))
            continue;
        var anchor = group.Anchor();
        (Fit fit, double[] x) Assemble(int[] removed)
        {
            var keep = anchor.Where((_, i) => !removed.Contains(i)).ToArray();
            return (new Fit(group, keep.Select(z => z.Type.Id).ToArray(), group.Bases),
                keep.SelectMany(z => z.X).ToArray());
        }
        var (pos, u) = Assemble([]);
        var exact = pos.Expand(u).Select(x => Math.Round(x)).ToArray();
        group.VerifyFit(pos.Ids, exact);
        if (Fit.Verify(exact) != 0)
            throw new Exception("Anchor");
        File.WriteAllText(Path.Combine(dir, $"anchor-{group.Name}.json"),
            System.Text.Json.JsonSerializer.Serialize(new { pos.Ids, Factors = exact.Select(q => (int)q) }));
        Fit.Add(u, pos.Start(new Random(184)), .03);
        var recovered = pos.Optimize(u, 1200);
        var rounded = pos.Expand(u).Select(q => Math.Round(q)).ToArray();
        if (Fit.Verify(rounded) != 0 || !(Fit.Verify(pos.Expand(u)) < 1e-5))
            throw new Exception($"Anchor recovery {group.Name} {recovered}");
        test.WriteLine($"{group.Name},{string.Join('/', anchor.Select(z => z.Type.Size))},{string.Join('/', pos.Ids)},{recovered.Initial:G10},{recovered.Relative:G10},{recovered.Steps},{Fit.Verify(rounded)}");
        foreach (int rank in new[] { 46, 47 })
        {
            var cuts = new List<int[]>();
            void Choose(int first, int left, int[] selected)
            {
                if (left == 0)
                { cuts.Add(selected); return; }
                for (int i = first; i < anchor.Count; i++)
                    if (anchor[i].Type.Size <= left)
                        Choose(i + 1, left - anchor[i].Type.Size, [.. selected, i]);
            }
            Choose(0, 49 - rank, []);
            if (cuts.Count == 0)
                continue;
            var results = new Result[2 * cuts.Count];
            Parallel.For(0, cuts.Count, threads, i =>
            {
                var (fit, x) = Assemble(cuts[i]);
                int seed = 100000000 + gi * 1000000 + rank * 10000 + i;
                var start = fit.Expand(x).ToArray();
                var restricted = fit.Start(new Random(seed));
                var rng = new Random(seed + 1);
                var noise = start.Select(_ => rng.NextDouble() - .5).ToArray();
                Fit.Add(start, noise, .03 * Math.Sqrt(Fit.Dot(restricted, restricted) / Fit.Dot(noise, noise)));
                Fit.Add(x, restricted, .03);
                int layout = group.Layouts[rank].FindIndex(counts =>
                    group.Sizes.Select(s => fit.Ids.Count(t => group.Types[t].Size == s)).SequenceEqual(counts));
                if (layout < 0)
                    throw new Exception("Deletion layout");
                int limit = Math.Min(deep, 1200);
                results[2 * i] = Run(gi, rank, layout, seed, limit, fit, x);
                results[2 * i + 1] = Run(groups.Length - 1, rank, 0, seed, limit, start: start);
            });
            foreach (int i in Enumerable.Range(0, results.Length))
            {
                csv.WriteLine($"{group.Name},{string.Join('/', cuts[i / 2])},{results[i].Line()}");
                if (results[i].Relative < 1e-8)
                    results[i].Save(dir, "hit");
            }
            csv.Flush();
            foreach (var arm in results.GroupBy(r => r.Group))
            {
                var best = arm.MinBy(r => r.Relative)!;
                best.Save(dir, $"cut-{group.Name}");
                Console.WriteLine($"{group.Name} {rank} x{cuts.Count} {arm.Key} best {best.Relative:F8}");
            }
        }
    }
}

File.WriteAllText(Path.Combine(dir, "timing.txt"), $"pilot={pilot} deep={deep} repeats={repeats} parallel=2 pilotSeconds={pilotTime:F3} deepSeconds={deepTime:F3} deletionSeconds={watch.Elapsed.TotalSeconds:F3} runtime={Environment.Version} vector512={System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated}");

internal record Result(string Group, int Rank, int Layout, int Seed, int Parameters, int Steps, int Calls,
    double Initial, double Relative, double Norm, double Peak, double Ms, int[] Ids, double[] Factors)
{
    internal string Line() => $"{Group},{Rank},{Layout},{Seed},{Parameters},{Steps},{Calls},{Initial:G10},{Relative:G12},{Norm:G10},{Peak:G10},{Ms:F3},{string.Join('/', Ids)}";
    internal void Save(string dir, string prefix)
    {
        string suffix = prefix == "hit" ? $"-{Seed}" : "";
        File.WriteAllText(Path.Combine(dir, $"{prefix}-{Group}-{Rank}{suffix}.json"), System.Text.Json.JsonSerializer.Serialize(this));
    }
}







