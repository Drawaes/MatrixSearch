using System.Diagnostics;
using System.Text.Json;

const string input = "results/rank-5d-20261213-1410/search/";
using var json = JsonDocument.Parse(File.ReadAllText(input + "source.json"));
var known = json.RootElement.GetProperty("Terms").EnumerateArray()
    .SelectMany(t => new[] { "U", "V", "W" }.SelectMany(s => t.GetProperty(s).EnumerateArray()))
    .Select(e =>
    {
        var p = e.GetString()!.Split('/');
        return new Z(double.Parse(p[0]) / (p.Length == 2 ? double.Parse(p[1]) : 1), 0);
    }).ToArray();
Verify.Tests(known);
var square = Starts.Square();
if (args.Length == 0) return;
if (args[0] == "summary")
{
    Summary.Write(args[1]);
    return;
}
if (args[0] == "verify")
{
    foreach (string path in args.Skip(1))
        Replay.DirectoryCheck(path);
    return;
}
string output = args[0];
Directory.CreateDirectory(output);
int pairs = int.Parse(args[1]), steps = int.Parse(args[2]), lmSteps = int.Parse(args[3]);
string[] methods = args[4].Split(','), starts = args[5].Split(',');
int offset = args.Length > 6 ? int.Parse(args[6]) : 0;
var elites = new Dictionary<int, Z[]>();
if (starts.Contains("elite") || starts.Contains("near"))
{
    using var stream = File.OpenRead(input + "checkpoint.json");
    using var data = JsonDocument.Parse(stream);
    foreach (var rank in new[] { 47, 46 })
    {
        var elite = data.RootElement.GetProperty("Elites")[47 - rank][0];
        Z[] x = elite.GetProperty("Factors").EnumerateArray().Select(e => new Z(e.GetDouble(), 0)).ToArray();
        double error = Verify.Error(x);
        if (x.Length != rank * 48 || Math.Abs(error * error * 64 - elite.GetProperty("Loss").GetDouble()) > 1e-10)
            throw new Exception("Checkpoint mismatch");
        Console.WriteLine($"R{rank} round {elite.GetProperty("Round")} root {elite.GetProperty("Trace").GetProperty("Root").GetProperty("Round")} input {error:G10}");
        elites.Add(rank, x);
    }
}

Z[] Start(int rank, int seed, string start, bool complex)
{
    var rng = new Random(seed);
    double Draw() => rng.NextDouble() * 2 - 1;
    Z Noise()
    {
        double real = Draw(), imag = Draw();
        return complex ? new Z(real, imag) / Math.Sqrt(2) : new Z(real, 0);
    }
    if (start == "random")
        return Enumerable.Range(0, rank * 48).Select(_ => 0.45 * Noise()).ToArray();
    Z[] x;
    if (start == "drop" || start == "square")
    {
        var source = start == "square" ? square : known;
        int[] indices = Enumerable.Range(0, source.Length / 48).ToArray();
        rng.Shuffle(indices);
        x = indices.Take(rank).SelectMany(i => source.AsSpan(i * 48, 48).ToArray()).ToArray();
    }
    else if (start == "control")
        x = complex ? Verify.Control(known, seed % 2 == 1) : known.ToArray();
    else
        x = elites[rank].ToArray();
    double scale = start switch
    {
        "control" => 0.0002,
        "drop" or "square" => 0.04,
        "near" => 0.0001,
        "elite" => 0,
        _ => throw new ArgumentException(start)
    };
    if (start == "elite")
    {
        // Matched scalar perturbation in one coordinate, avoiding exact
        // invariance of the real subspace while keeping the loss near the elite.
        x[48 * (seed % rank) + seed % 32] += (complex ? Z.ImaginaryOne : Z.One) * 1e-8;
    }
    for (int a = 0; a < x.Length; a += 16)
    {
        double mag = scale * Norm(x, a) / 4;
        for (int i = a; i < a + 16; i++)
            x[i] += Noise() * mag;
    }
    return x;
}

double Imag(Z[] x) => Math.Sqrt(x.Sum(z => z.Imaginary * z.Imaginary) / Dot(x, x));
var clock = Stopwatch.StartNew();
var jobs = from start in starts
           from index in Enumerable.Range(offset, pairs)
           from rank in (start == "control" ? new[] { 48 } : new[] { 47, 46 })
           from method in methods
           from complex in new[] { index % 2 != 0, index % 2 == 0 }
           select (start, index, rank, method, complex);
using var writer = new StreamWriter(Path.Combine(output, "runs.csv")) { AutoFlush = true };
writer.WriteLine("Start,Rank,Seed,Method,Field,Initial,Projected,Final,Imag0,Imag,TermFrob,Peak,Accepted,Evaluations,Products,Lambda,Ms,Hits");
var best = new Dictionary<string, double>();
Parallel.ForEach(jobs, new ParallelOptions { MaxDegreeOfParallelism = 2 }, job =>
{
    var (start, index, rank, method, complex) = job;
    int seed = 280000 + rank * 1000 + index;
    var x = Start(rank, seed, start, complex);
    double initial = Verify.Error(x), imag = Imag(x);
    var original = x.ToArray();
    var opt = new Optimization();
    var watch = Stopwatch.StartNew();
    switch (method)
    {
        case "qr":
            opt.Minimize(x, steps, 0);
            break;
        case "soft":
            opt.Minimize(x, steps, 1e-13);
            break;
        case "ridge":
            foreach (double ridge in new[] { 1e-2, 1e-4, 1e-6, 1e-8 })
                opt.Minimize(x, steps / 4, ridge);
            break;
        case "full":
            opt.Minimize(x, steps, null);
            break;
        case "lm":
            opt.LM(x, lmSteps);
            break;
        case "weighted":
            opt.Minimize(x, steps, 0, true);
            break;
        default:
            throw new ArgumentException(method);
    }
    watch.Stop();
    double final = Verify.Error(x), remaining = Imag(x);
    if (complex ? !(remaining > 0 && imag > 0) : remaining != 0)
        throw new Exception("Field");
    var terms = Enumerable.Range(0, rank).Select(i => Norm(x, 48 * i) * Norm(x, 48 * i + 16) * Norm(x, 48 * i + 32)).ToArray();
    double frob = Math.Sqrt(terms.Sum(m => m * m));
    string field = complex ? "C" : "R", id = $"{start}-{rank}-{method}-{field}";
    List<string> hits = [];
    // Also try the input leg lengths to undo solver scaling without changing any product.
    var scaled = Replay.Rescale(x, original);
    foreach (var omega in new[] { false, true })
        foreach (int denominator in new[] { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64 })
            if (Verify.Exact(x, omega, denominator) || Verify.Exact(scaled, omega, denominator))
                hits.Add($"{(omega ? "omega" : "i")}/{denominator}");
    foreach (var hit in hits)
        Replay.Check(x, scaled, hit);
    string line = $"{start},{rank},{seed},{method},{field},{initial:R},{opt.ProjectedStart:R},{final:R},{imag:R},{remaining:R},{frob:R},{terms.Max():R},{opt.Accepted},{opt.Evaluations},{opt.Products},{opt.Lambda:R},{watch.Elapsed.TotalMilliseconds:F3},{string.Join('|', hits)}";
    lock (best)
    {
        writer.WriteLine(line);
        if (hits.Count > 0)
            Console.WriteLine($"EXACT {line}");
        if (final < best.GetValueOrDefault(id, double.PositiveInfinity) || hits.Count > 0 || final < 1e-8)
        {
            bool improved = final < best.GetValueOrDefault(id, double.PositiveInfinity);
            if (improved)
                best[id] = final;
            string data = JsonSerializer.Serialize(new
            {
                seed,
                rank,
                method,
                start,
                field,
                initial,
                final,
                hits,
                inputReal = hits.Count == 0 ? null : original.Select(z => z.Real),
                inputImag = hits.Count == 0 ? null : original.Select(z => z.Imaginary),
                real = x.Select(z => z.Real),
                imaginary = x.Select(z => z.Imaginary)
            });
            if (improved)
                File.WriteAllText(Path.Combine(output, id + ".json"), data);
            if (hits.Count > 0 || final < 1e-8)
                File.WriteAllText(Path.Combine(output, id + "-" + seed + ".json"), data);
            Console.WriteLine($"{id} {seed} {initial:G6} -> {final:G8} imag {remaining:G4} peak {terms.Max():G4} {watch.Elapsed.TotalSeconds:F2}s");
        }
    }
});
Console.WriteLine($"Wall {clock.Elapsed.TotalSeconds:F3}s");
