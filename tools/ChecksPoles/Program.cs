using System.Diagnostics;
using System.Text.Json;

static void Check(bool condition, string message)
{
    if (!condition)
        throw new InvalidDataException(message);
}

static double Formal(LiveBorder.Fit fit) =>
    Math.Sqrt(LiveBorder.FamilyOrders(fit).Take(fit.Degree + 1).Sum(x => x * x));

static double[] Plant(int d, int carrier)
{
    int stride = 48 * (d + 1);
    double[] x = new double[64 * stride];
    for (int t = 0; t < 64; t++)
    {
        int i = t / 16, j = t / 4 % 4, k = t % 4;
        x[t * stride + 4 * i + j] = x[t * stride + 16 + 4 * j + k] = x[t * stride + 32 + 48 * d + 4 * k + i] = 1;
    }
    // Use disjoint pairs in rows 0..d-1, one pair per pole order.
    for (int p = 1; p <= d; p++)
    {
        int i = p - 1, at = 16 * i * stride;
        Array.Clear(x, at, 2 * stride);
        x[at + 4 * i] = x[at + 16] = x[at + 48 * p + 17] = 1;
        x[at + 48 * (d - p) + 36 + i] = x[at + 48 * d + 32 + i] = 1;
        x[at + stride + 4 * i] = x[at + stride + 16] = 1;
        x[at + stride + 48 * (d - p) + 36 + i] = -1;
        // Cancel a subleading coefficient of the second product with
        // the leading coefficient of a product of order p-1.
        if (p > 1)
        {
            x[at + stride + 48 + 18] = .5;
            x[at + 2 * stride + 48 * (d - p + 1) + 36 + i] = .5;
        }
    }
    var y = new double[x.Length];
    for (int i = 0; i < x.Length; i += 48)
        for (int j = 0; j < 48; j++)
            y[i + (j + 16 * (carrier + 1)) % 48] = x[i + j];
    return y;
}

for (int d = 1; d <= 3; d++)
    for (int carrier = 0; carrier < 3; carrier++)
    {
        int stride = 48 * (d + 1);
        int[] group = [16 * (d - 1), 16 * (d - 1) + 1];
        double[] x = Plant(d, carrier);
        var planted = LivePoles.Search(LiveBorder.Replay(x, d), group, carrier, 39);
        Check(planted.Certificate != null && Formal(planted.Fit) == 0, "planted certificate");
        using var certificate = JsonDocument.Parse(planted.Certificate!);
        Check(certificate.RootElement.GetProperty("Extraction").ValueKind == JsonValueKind.Null, "false finite");
        x[63 * stride + 16 * carrier] = 1e-13;
        var noisy = LivePoles.Search(LiveBorder.Replay(x, d), group, carrier, 39);
        Check(noisy.Certificate != null && noisy.Orders[63] == 0 && Formal(noisy.Fit) == 0, "roundoff");
        x[16 * carrier + 48 * (d - 1) + 4] += .125;
        x[63 * stride + 16 * carrier] = .001;
        var corrupted = new LiveBorder.Fit(x, 0, 0) { Degree = d };
        Check(LiveBorder.Certificate(corrupted) == null, "accepted corruption");
        double[] copy = x.ToArray();
        var repaired = LivePoles.Search(corrupted, group, carrier, 39);
        Check(x.SequenceEqual(copy) && !ReferenceEquals(repaired.Fit.Coefficients, x) &&
            group.SequenceEqual([16 * (d - 1), 16 * (d - 1) + 1]), "input mutation");
        Check(repaired.Certificate != null && Formal(repaired.Fit) < 1e-7, $"repair {d}/{carrier}: {Formal(repaired.Fit)}");
        for (int t = 0; t < 64; t++)
        {
            int p = t / 16 >= d ? 0 : (t % 16) switch { 0 or 1 => 1 + t / 16, 2 => t / 16, _ => 0 };
            Check(repaired.Orders[t] == p, "order");
            for (int h = 0; h < d - p; h++)
                for (int j = 0; j < 16; j++)
                    Check(repaired.Fit.Coefficients[t * stride + 48 * h + 16 * carrier + j] == 0, "carrier leak");
        }
    }
var truncated = LiveBorder.Replay(Plant(3, 2)[..384], 3);
Check(LivePoles.Search(truncated, [0, 1], 2, 11).Certificate == null, "false certificate for missing products");
Console.WriteLine("Mixed orders, damaged poles, roundoff, carrier masks and missing-product rejection passed.");

if (args.Length == 0) return;
using var stream = new FileStream(args[0], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
using var checkpoint = JsonDocument.Parse(stream);
foreach (int rank in new[] { 47, 46 })
{
    var leaders = checkpoint.RootElement.GetProperty("Live").GetProperty("Leaders").EnumerateArray()
        .Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
        .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!).ToArray();
    for (int d = 1; d <= 3; d++)
    {
        var model = LiveFamily.Search(leaders, 411, d, 0, 2);
        if (model == null)
            continue;
        int[] group = model.Diagnostics.Opposing.FirstOrDefault() ?? model.Diagnostics.Growing;
        var timer = Stopwatch.StartNew();
        var result = LivePoles.Search(model.Raw, group, 2, 411);
        timer.Stop();
        double error = Formal(result.Fit);
        Check(error <= Formal(model.Raw) && double.IsFinite(result.Fit.Loss), "formal regression");
        Console.WriteLine($"rank={rank} d={d} group={group.Length} orders={string.Join(',', result.Orders.GroupBy(p => p).Select(g => $"{g.Key}x{g.Count()}"))} raw={Formal(model.Raw):G5} family={Formal(model.Fit):G5} poles={error:G5} cert={result.Certificate != null} {timer.Elapsed.TotalMilliseconds:F1} ms");
    }
}
