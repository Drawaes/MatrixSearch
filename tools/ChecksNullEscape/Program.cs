using System.Diagnostics;
using System.Text.Json;

static (double Ratio, double Loss) Measure(double[] x)
{
    var r = new double[4096];
    for (int i = 0; i < r.Length; i++)
        if (i / 1024 == i % 4 && i / 256 % 4 == i / 64 % 4 && i / 16 % 4 == i / 4 % 4)
            r[i] = -1;
    double sum = 0;
    for (int t = 0; t < x.Length; t += 48)
    {
        double product = 1;
        for (int l = t; l < t + 48; l += 16)
            product *= x[l..(l + 16)].Sum(v => v * v);
        sum += Math.Sqrt(product);
        for (int i = 0; i < r.Length; i++)
            r[i] += x[t + i / 256] * x[t + 16 + i / 16 % 16] * x[t + 32 + i % 16];
    }
    return (sum / 8, r.Sum(v => v * v));
}

static double[]? Check(double[] x, string label, bool? expect = null)
{
    var saved = (double[])x.Clone();
    var before = Measure(x);
    var watch = Stopwatch.StartNew();
    var result = LiveNullEscape.Search(x, 705);
    watch.Stop();
    if (!saved.AsSpan().SequenceEqual(x))
        throw new Exception("Input changed");
    var y = result.Improved;
    var after = Measure(y ?? x);
    Console.WriteLine($"{label} {watch.Elapsed.TotalMilliseconds:F1} ms {result.Trials} trials " +
        $"ratio {before.Ratio:G11} loss {before.Loss:G11} " +
        $"dRatio {after.Ratio - before.Ratio:G6} dLoss {after.Loss - before.Loss:G6}");
    if (y != null && !(y.Length == x.Length && after.Ratio < before.Ratio && after.Loss < before.Loss))
        throw new Exception("Failed joint decrease");
    if (y != null)
    {
        var balanced = (double[])y.Clone();
        for (int t = 0; t < y.Length; t += 48)
        {
            var norms = Enumerable.Range(0, 3).Select(l =>
                Math.Sqrt(y[(t + 16 * l)..(t + 16 * l + 16)].Sum(v => v * v))).ToArray();
            double size = Math.Cbrt(norms[0] * norms[1] * norms[2]);
            for (int i = 0; i < 48; i++)
                balanced[t + i] *= size / norms[i / 16];
        }
        var check = Measure(balanced);
        if (!(check.Ratio < before.Ratio && check.Loss < before.Loss))
            throw new Exception("Joint decrease lost after balancing");
    }
    if (expect.HasValue && expect.Value != (y != null))
        throw new Exception(label);
    return y;
}

foreach (int rank in new[] { 47, 46 })
{
    var x = new double[48 * rank];
    for (int t = 0; t < rank; t++)
    {
        int p = t * 48;
        x[p + t / 4] = x[p + 16 + t % 16] = x[p + 32 + 4 * (t % 4) + t / 16] = 1;
    }
    Check(x, "stationary", false);
    x[32] += .1;
    Check(x, "excess", true);
    for (int t = 0; t < rank; t++)
        x[48 * t + 32 + 4 * (t % 4) + t / 16] = .9;
    Check(x, "deficit", false);

    // Replace one product with an opposing pair. Its net coefficient
    // stays at .9 while the excess mass can fund all the missing weight.
    int last = x.Length - 48;
    Array.Clear(x, last, 48);
    x[last] = x[last + 16] = 1;
    x[32] = 8.9;
    x[last + 32] = -8;
    var y = Check(x, "cancellation", true)!;
    if (!(Math.Abs(y[32] * y[16] * y[0]) < 8.9 && Math.Abs(y[last] * y[last + 16] * y[last + 32]) < 8))
        throw new Exception("Opposing pair did not shrink");
    var repeat = Check(x, "repeat", true)!;
    if (!repeat.AsSpan().SequenceEqual(y))
        throw new Exception("Seed replay");
    x[0] = double.NaN;
    Check(x, "nonfinite", false);
    Check(new double[x.Length], "zero", false);
}

if (args.Length == 0) return;
using var file = File.Open(args[0], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
using var doc = JsonDocument.Parse(file);
int wins = 0, tested = 0;
foreach (var c in doc.RootElement.GetProperty("Live").GetProperty("Leaders").EnumerateArray())
{
    if (c.ValueKind != JsonValueKind.Object)
        continue;
    int rank = c.GetProperty("Rank").GetInt32();
    if (rank is not (46 or 47))
        continue;
    var x = c.GetProperty("Factors").Deserialize<double[]>()!;
    if (Math.Abs(Measure(x).Loss - c.GetProperty("Loss").GetDouble()) > 1e-10)
        throw new Exception("Checkpoint loss mismatch");
    tested++;
    if (Check(x, $"rank {rank}") != null)
        wins++;
}
Console.WriteLine($"{wins}/{tested} checkpoint leaders improved");
if (wins == 0) throw new Exception("No checkpoint wins");
