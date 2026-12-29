using System.Diagnostics;
using System.Text.Json;

static void Require(bool condition, string message)
{
    if (!condition)
        throw new InvalidDataException(message);
}

// Replay all coefficients independently of LiveBorder and LiveFamily.
static (double Norm, double Error) Measure(double[] x)
{
    double sum = 0;
    var residual = new double[4096];
    for (int t = 0; t < x.Length; t += 48)
    {
        double w = 1;
        for (int l = t; l < t + 48; l += 16)
        {
            double square = 0;
            for (int j = l; j < l + 16; j++)
                square += x[j] * x[j];
            Require(square > 0 && double.IsFinite(square), "Invalid leg");
            w *= square;
        }
        sum += Math.Sqrt(w);
        for (int h = 0; h < residual.Length; h++)
            residual[h] += x[t + h / 256] * x[t + 16 + h / 16 % 16] * x[t + 32 + h % 16];
    }
    for (int h = 0; h < residual.Length; h++)
        if (h / 1024 == h % 4 && h / 256 % 4 == h / 64 % 4 && h / 16 % 4 == h / 4 % 4)
            residual[h] -= 1;
    return (sum / 8, Math.Sqrt(residual.Sum(v => v * v)) / 8);
}

static double[] Reframe(double[] x)
{
    var y = new double[x.Length];
    for (int t = 0; t < x.Length; t += 48)
        for (int i = 0; i < 48; i++)
            y[x.Length - 48 - t + i] = x[t + i] * (i < 16 ? -4 : i < 32 ? .5 : -.5);
    return y;
}

static void Reject(double[] a, double[] b, double target)
{
    var x = a.ToArray();
    var y = b.ToArray();
    var r = LiveCrossing.Search(a, b, target, 705);
    Require(x.SequenceEqual(a) && y.SequenceEqual(b), "Rejected input changed");
    Require(r is { Improved: null, Trials: 0, Exchanges: 0 }, "Invalid pair or target accepted");
}

var times = new List<double>();
int exchangeWins = 0;
LiveCrossing.Result Check(double[] a, double[] b, double target, bool real)
{
    var x = a.ToArray();
    var y = b.ToArray();
    var watch = Stopwatch.StartNew();
    var r = LiveCrossing.Search(a, b, target, 705);
    watch.Stop();
    Require(x.SequenceEqual(a) && y.SequenceEqual(b), "Input changed");
    var z = r.Improved ?? throw new InvalidDataException("Missing candidate");
    Require(z != a && z != b && z.Length == a.Length, "Invalid output storage");
    var (norm, error) = Measure(z);
    var first = Measure(a);
    var second = Measure(b);
    Console.WriteLine($"r{a.Length / 48} {first.Norm:G6}/{second.Norm:G6} -> {norm:G12} " +
        $"match={r.Similarity:F6} cosine={r.TangentCosine:F6} null={r.NullRatioA:G4}/{r.NullRatioB:G4} " +
        $"trials={r.Trials} exchanges={r.Exchanges} winner={r.Winner} " +
        $"error={first.Error:G7}/{second.Error:G7} -> {error:G8} {watch.Elapsed.TotalMilliseconds:F1}ms");
    Require(norm is >= 1 and <= 4096 && Math.Abs(norm - target) < 2e-10, "Target missed");
    Require(Math.Abs(error - LiveBorder.FamilyError(z)) < 1e-11, "Tensor error mismatch");
    var balanced = z.ToArray();
    Require(RankGaugeFit.Balance(balanced, 0) && LiveFamily.Norm(balanced) is >= 1 and <= 4096,
        "Balance moved candidate outside bounds");
    Require(r.Similarity is >= .8 and <= 1 && r.TangentCosine is >= -1 and <= 1, "Invalid correlations");
    Require(r.Trials == 5 && r.Exchanges == 2 && r.Winner != null, "Incomplete crossing");
    if (real)
    {
        Require(r.NullRatioA < .5 && r.NullRatioB < .5, "Poor null direction");
        Require(error < 1.1 * Math.Max(first.Error, second.Error), "Poor correction");
        times.Add(watch.Elapsed.TotalMilliseconds);
        if (r.Winner!.StartsWith("exchange", StringComparison.Ordinal))
            exchangeWins++;
    }
    return r;
}

foreach (int rank in new[] { 46, 47 })
{
    var x = new double[48 * rank];
    for (int t = 0; t < rank; t++)
    {
        int p = 48 * t;
        x[p + t / 4] = x[p + 16 + t % 16] = x[p + 32 + 4 * (t % 4) + t / 16] = 1;
    }
    var y = x.ToArray();
    y[32] += .15;
    y[9] += .01;
    Reject(x, x, 6);
    Reject(x, Reframe(x), 6);
    Reject(x, new double[x.Length], 6);
    Reject(x, y[..^48], 6);
    Reject(x[..(45 * 48)], y[..(45 * 48)], 6);
    foreach (double bad in new[] { .999, 4096.000001, double.NaN, double.PositiveInfinity })
        Reject(x, y, bad);
    var broken = y.ToArray();
    broken[0] = double.NaN;
    Reject(broken, x, 6);
    Array.Clear(broken, 0, 16);
    Reject(x, broken, 6);
    var random = new Random(47);
    Reject(x, x.Select(_ => random.NextDouble() - .5).ToArray(), 6);

    Check(x, y, 1, false);
    Check(x, y, 1 - 1e-12, false);
    var first = Check(x, y, 6, false);
    var other = Check(x, Reframe(y), 6, false);
    Require(first.Improved!.SequenceEqual(other.Improved!), "Permutation or gauge changed replay");
}
Console.WriteLine("Controls passed.");

var previous = new Dictionary<int, double[]>();
foreach (string path in args)
{
    Console.WriteLine(path);
    using var input = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    using var checkpoint = JsonDocument.Parse(input);
    var leaders = checkpoint.RootElement.GetProperty("Live").GetProperty("Leaders");
    foreach (int rank in new[] { 46, 47 })
    {
        var points = leaders.EnumerateArray()
            .Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
            .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!)
            .OrderBy(LiveFamily.Norm).ToArray();
        Require(points.Length >= 10, "Expected ten cap leaders per rank");
        var low = Check(points[2], Reframe(points[1]), 192, true);
        Require(Measure(low.Improved!).Error > Measure(points[2]).Error, "Expected higher error at lower norm");
        if (rank == 46)
            Reject(points[4], points[5], 896);
        else
            Check(points[4], points[5], 896, true);
        Check(points[7], points[8], 2560, true);
        Check(points[9], points[8], 3584, true);
        Check(points[9], points[8], 4096, true);
        if (previous.TryGetValue(rank, out var peer) && !points[9].SequenceEqual(peer))
            Check(points[9], peer, 4096, true);
        previous[rank] = points[9];
    }
}
if (times.Count > 0)
    Console.WriteLine($"Passed {times.Count} checkpoint searches, {exchangeWins} exchange winners, " +
        $"mean {times.Average():F1}ms, max {times.Max():F1}ms.");
