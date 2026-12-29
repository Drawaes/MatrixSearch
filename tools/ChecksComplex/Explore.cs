using System.Diagnostics;
using System.Numerics;
using System.Text.Json;

internal static class Explore
{
    private static double Ratio(double[] re, double[] im)
    {
        double sum = 0;
        for (int t = 0; t < re.Length; t += 48)
        {
            double product = 1;
            for (int j = t; j < t + 48; j += 16)
            {
                double squared = 0;
                for (int k = j; k < j + 16; k++)
                    squared += re[k] * re[k] + im[k] * im[k];
                product *= squared;
            }
            sum += Math.Sqrt(product);
        }
        return sum / 8;
    }

    private static double Error(double[] re, double[]? im = null)
    {
        var x = re.Select((r, j) => new Complex(r, im?[j] ?? 0)).ToArray();
        double total = 0;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
                for (int c = 0; c < 16; c++)
                {
                    Complex sum = 0;
                    for (int t = 0; t < x.Length; t += 48)
                        sum += x[t + a] * x[t + 16 + b] * x[t + 32 + c];
                    if (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4)
                        sum -= 1;
                    total += sum.Real * sum.Real + sum.Imaginary * sum.Imaginary;
                }
        return Math.Sqrt(total) / 8;
    }

    internal static void Controls(double[] source)
    {
        var original = (double[])source.Clone();
        var rng = new Random(313);
        var imaginary = source.Select(_ => rng.NextDouble() * .002 - .001).ToArray();
        double[] saved = [.. imaginary];
        var prior = new List<double[]>();
        for (int v = 0; v < 6; v++)
        {
            var (re, im) = LiveComplexExplore.Start(source, null, 42, v, 768);
            var same = LiveComplexExplore.Start(source, null, 42, v, 768);
            if (!re.SequenceEqual(same.Real) || !im.SequenceEqual(same.Imaginary) ||
                !im.Any(x => x != 0) || prior.Any(x => x.SequenceEqual(im)) ||
                !(Ratio(re, im) <= 768))
                throw new Exception($"Invalid start {v}");
            prior.Add(im);
            var other = LiveComplexExplore.Start(source, imaginary, 42, v, 768);
            if (im.SequenceEqual(other.Imaginary))
                throw new Exception("Lost imaginary input");
            var small = LiveComplexExplore.Start(source, imaginary, -83, v, 2);
            if (!(Ratio(small.Real, small.Imaginary) <= 2))
                throw new Exception("Exceeded cap");
            var qr = LiveQR.Refine(other.Real, other.Imaginary, 3, 1e-8);
            var recovered = LiveComplexExplore.Recover(qr.Real, qr.Imaginary, 370 + v);
            if (!(Math.Abs(recovered.Relative - qr.Relative) < 2e-11 &&
                  Error(recovered.Real) <= Error(qr.Real) + 2e-11))
                throw new Exception("Complex or projected regression");
        }
        if (!source.SequenceEqual(original) || !imaginary.SequenceEqual(saved))
            throw new Exception("Mutated parent");
        var empty = LiveComplexExplore.Start(new double[48 * 47], null, int.MinValue, int.MinValue, 10);
        _ = LiveQR.Refine(empty.Real, empty.Imaginary, 0, 1e-7);
        Console.WriteLine("Six deterministic starts passed cap, restart and replay controls.");
    }

    private static JsonDocument Read(string file)
    {
        using var stream = File.Open(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        return JsonDocument.Parse(stream);
    }

    internal static int Benchmark(string folder, int steps, int trials, double ridge47, double ridge46)
    {
        using var status = Read(Path.Combine(folder, "status.json"));
        using var checkpoint = Read(Path.Combine(folder, "checkpoint.json"));
        var elites = checkpoint.RootElement.GetProperty("Elites").EnumerateArray()
            .SelectMany(e => e.EnumerateArray()).Where(e => e.ValueKind == JsonValueKind.Object).ToArray();
        foreach (int rank in new[] { 47, 46 })
        {
            double ridge = rank == 47 ? ridge47 : ridge46;
            var tier = status.RootElement.GetProperty("normCandidates").EnumerateArray().Single(t =>
                t.ValueKind == JsonValueKind.Object && t.GetProperty("Rank").GetInt32() == rank &&
                t.GetProperty("limit").GetInt32() == 768);
            int round = tier.GetProperty("Round").GetInt32();
            var root = tier.GetProperty("Trace").GetProperty("Root");
            var parent = elites.First(e => e.GetProperty("Rank").GetInt32() == rank &&
                e.GetProperty("Round").GetInt32() == round && e.GetProperty("Loss").GetDouble() == tier.GetProperty("Loss").GetDouble());
            double[] x = parent.GetProperty("Factors").Deserialize<double[]>()!;
            double initial = Error(x);
            if (Math.Abs(initial - tier.GetProperty("relativeError").GetDouble()) > 1e-10)
                throw new Exception("Tier replay mismatch");
            Console.WriteLine($"rank={rank} round={round} source={root.GetProperty("Operation")} {root.GetProperty("Id")} relative={initial:G10} ratio={Ratio(x, new double[x.Length]):F5} steps={steps} ridge={ridge:G}");
            Console.WriteLine("seed variant startErr startNorm complex norm rawReal projected projNorm startMs qrMs recoverMs");
            for (int n = 0; n < trials; n++)
                for (int v = -1; v < 6; v++)
                {
                    int seed = 22400 + rank + n * 83;
                    var clock = Stopwatch.StartNew();
                    var (re, im) = v < 0 ? (x, new double[x.Length]) : LiveComplexExplore.Start(x, null, seed, v, 768);
                    double start = clock.Elapsed.TotalMilliseconds, ratio = Ratio(re, im);
                    if (!(ratio <= 768))
                        throw new Exception("Start cap exceeded");
                    double err = Error(re, im);
                    clock.Restart();
                    var qr = LiveQR.Refine(re, im, steps, ridge);
                    double elapsed = clock.Elapsed.TotalMilliseconds;
                    clock.Restart();
                    var adjusted = LiveComplexExplore.Recover(qr.Real, qr.Imaginary, seed);
                    double recover = clock.Elapsed.TotalMilliseconds;
                    double raw = Error(qr.Real), projected = Error(adjusted.Real);
                    if (!(Math.Abs(Error(adjusted.Real, adjusted.Imaginary) - adjusted.Relative) <= 2e-11 &&
                        Math.Abs(qr.Relative - adjusted.Relative) <= 2e-11 && projected <= raw + 2e-11))
                        throw new Exception("Recovery replay mismatch");
                    double projectedNorm = Ratio(adjusted.Real, new double[re.Length]);
                    Console.WriteLine($"{seed} {v,2} {err:F8} {ratio:F3} {adjusted.Relative:F9} {Ratio(adjusted.Real, adjusted.Imaginary):F3} {raw:F9} {projected:F9} {projectedNorm:F3} {start:F2} {elapsed:F2} {recover:F2}");
                    if (adjusted.Proof != null)
                        Console.WriteLine("Exact certificate returned");
                }
        }
        return 0;
    }
}
