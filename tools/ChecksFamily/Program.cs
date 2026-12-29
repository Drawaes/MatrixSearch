using System.Diagnostics;
using System.Text.Json;

static void Check(bool ok, string why)
{
    if (!ok)
        throw new InvalidDataException(why);
}

var rng = new Random(429);
foreach (int degree in new[] { 1, 2, 3 })
{
    int stride = 48 * (degree + 1);
    double[] x = new double[64 * stride];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
            {
                int t = (i * 16 + j * 4 + k) * stride;
                x[t + 4 * i + j] = x[t + 16 + 4 * j + k] = x[t + 48 * degree + 32 + 4 * k + i] = 1;
            }
    // Two opposite simple leading tensors, plus a nonzero higher tail.
    Array.Clear(x, 0, 2 * stride);
    x[0] = x[16] = x[48 * degree + 17] = x[36] = x[48 * degree + 32] = 1;
    x[stride] = -1;
    x[stride + 16] = x[stride + 36] = 1;
    var ts = Enumerable.Range(0, degree + 2).Select(j => .125 * (1 + j)).ToArray();
    var reference = LiveFamily.Evaluate(x, degree, ts[0], 2);
    var aligned = new List<double[]>();
    foreach (double t in ts)
    {
        var y = LiveFamily.Evaluate(x, degree, t, 2);
        int[] order = Enumerable.Range(0, 64).ToArray();
        rng.Shuffle(order.AsSpan());
        var shuffled = new double[y.Length];
        for (int k = 0; k < 64; k++)
            for (int j = 0; j < 48; j++)
                shuffled[k * 48 + j] = y[order[k] * 48 + j] * (j < 16 ? -2 : j < 32 ? .25 : -2);
        var restored = LiveFamily.Align(reference, shuffled, Math.Pow(t, degree), 2, out double similarity);
        Check(similarity > .95, "alignment");
        aligned.Add(restored);
    }
    var recovered = LiveFamily.Interpolate(aligned.ToArray(), ts, degree);
    var fit = LiveBorder.Replay(recovered, degree);
    var errors = LiveBorder.FamilyOrders(fit);
    Check(errors.Take(degree + 1).All(e => e < 1e-10) && errors[degree * 2] > .1, "order equations");
    Check(LiveBorder.Certificate(fit) != null, "failed exact rational recovery");
    Check(LiveBorder.FamilyError(LiveFamily.Evaluate(recovered, degree, .3, 2)) > 1e-6, "false finite solution");
    recovered[0] += .1;
    Check(LiveBorder.Certificate(LiveBorder.Replay(recovered, degree)) == null, "corruption");
    Check(LiveFamily.Search([reference, reference, reference], 1, degree, 0, 2) == null, "duplicate tier");
    Console.WriteLine($"Degree {degree} aligned, recovered and certified. Finite residual and corruption detected.");
}

if (args.Length == 0) return;
using var input = new FileStream(args[0], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
using var checkpoint = JsonDocument.Parse(input);
var reports = new List<object>();
foreach (int rank in new[] { 47, 46 })
{
    var leaders = checkpoint.RootElement.GetProperty("Live").GetProperty("Leaders").EnumerateArray()
        .Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
        .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!).ToArray();
    var timer = Stopwatch.StartNew();
    int attempts = 0;
    for (int degree = 1; degree <= 3; degree++)
    {
        var models = new List<LiveFamily.Report>();
        for (int window = 0; window < 7; window++)
        {
            var result = LiveFamily.Search(leaders, 411, degree, window, 2);
            if (result == null)
                continue;
            var m = result.Diagnostics;
            if (models.Any(prior => prior.NormHigh == m.NormHigh))
                break;
            attempts++;
            reports.Add(new { rank, window, formalCertificate = result.Certificate, diagnostics = m });
            Check(Math.Abs(LiveBorder.FamilyError(result.Finite) - m.FiniteError) < 1e-10, "replay");
            Check(m.FiniteNorm <= 4096 && double.IsFinite(m.ValidationError), "invalid finite seed");
            models.Add(m);
            if (result.Certificate != null)
                Console.WriteLine($"Exact formal certificate at {rank}/{degree}/{window}");
        }
        if (models.Count == 0)
            continue;
        var best = models.MinBy(m => m.ValidationError / m.ValidationBaseline)!;
        Console.WriteLine($"rank={rank} d={degree} best holdout {best.NormLow:F1}..{best.NormHigh:F1} match={best.Match:F5} growing={best.Growing.Length} pairs={best.Opposing.Length} held={best.ValidationError:P5} projected={best.ProjectedValidation:P5} actual={best.ValidationBaseline:P5} best refined formal={models.Min(m => m.RefinedError):P5} best bounded={models.Min(m => m.FiniteError):P5}");
    }
    if (attempts > 0)
        Console.WriteLine($"{attempts} trials, {timer.Elapsed.TotalMilliseconds / attempts:F2} ms/trial");
}
if (args.Length > 1) File.WriteAllText(args[1], JsonSerializer.Serialize(reports, new JsonSerializerOptions { WriteIndented = true }));
