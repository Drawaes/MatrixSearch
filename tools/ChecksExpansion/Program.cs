using System.Text.Json;

static void Require(bool ok, string message)
{
    if (!ok)
        throw new InvalidDataException(message);
}

// Two opposite simple poles reproduce the first two classical products
// plus t e0 x e1 x e0. The mass includes 62 fixed terms. Its reciprocal
// is not the affine parameter that recovers the rational identity.
static double[] Plant(double t)
{
    var x = new double[64 * 48];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
            {
                int at = 48 * (16 * i + 4 * j + k);
                x[at + 4 * i + j] = x[at + 16 + 4 * j + k] = x[at + 32 + 4 * k + i] = 1;
            }
    Array.Clear(x, 0, 96);
    x[0] = x[16] = x[32] = 1;
    x[17] = t;
    x[36] = 1 / t;
    x[48] = -1;
    x[64] = 1;
    x[84] = 1 / t;
    return x;
}
var samples = new[] { 16, 20, 24, 32, 40 }.Select(k => Plant(1.0 / k)).ToArray();
var rng = new Random(735);
foreach (var x in samples)
{
    int[] order = Enumerable.Range(0, 64).ToArray();
    rng.Shuffle(order.AsSpan());
    var original = x.ToArray();
    for (int t = 0; t < 64; t++)
        for (int j = 0; j < 48; j++)
            x[t * 48 + j] = original[order[t] * 48 + j] * (j < 16 ? -2 : j < 32 ? .25 : -2);
}
var planted = LiveExpansion.Search(samples, 2)!;
Require(planted.Certificate != null && planted.Report.Parameter.StartsWith("coordinate-") &&
    planted.Report.Pole == 1 && planted.Report.ValidationError < .01, "missed planted Laurent family");
Require(planted.Report.PeakIndex == 16 && planted.Report.PredictionCosine > .999999 &&
    planted.Report.LegEnergy.All(x => x >= 0 && x <= 1), "wrong leading tensor");
Require(planted.Finite != null && LiveBorder.FamilyError(planted.Finite) > 0, "false finite extraction");
var modified = planted.Fit.Coefficients.ToArray();
modified[0] += .125;
Require(LiveBorder.Certificate(LiveBorder.Replay(modified, planted.Fit.Degree)) == null, "accepted corruption");
Require(LiveExpansion.Search(Enumerable.Repeat(samples[0], 5).ToArray(), 2) == null, "duplicate scales");
var changed = samples.Select(x => x.ToArray()).ToArray();
changed[^1][32] += .01;
var held = LiveExpansion.Search(changed, 2)!;
Require(held.Leading.SequenceEqual(planted.Leading) && held.Report.PredictionMismatch != planted.Report.PredictionMismatch,
    "leading tensor leaked validation data");
Console.WriteLine("Planted simple pole, gauge, holdout, corruption and duplicate checks passed.");
if (args.Length == 0) return;
using var stream = File.OpenRead(args[0]);
using var doc = JsonDocument.Parse(stream);
foreach (var bank in doc.RootElement.GetProperty("Live").GetProperty("Portfolios").EnumerateArray())
{
    var points = bank.GetProperty("Champions").EnumerateArray().Where(c => c.ValueKind == JsonValueKind.Object).ToArray();
    Require(points.Length == 5 && points.Select(c => c.GetProperty("Trace").GetProperty("Root").GetProperty("Id").ToString()).Distinct().Count() == 1,
        "expected five same-origin cap samples");
    var data = points.Select(c => c.GetProperty("Factors").Deserialize<double[]>()!).ToArray();
    int rank = data[0].Length / 48;
    for (int axis = 0; axis < 3; axis++)
    {
        var result = LiveExpansion.Search(data, axis) ?? throw new InvalidDataException("missing cap fit");
        var r = result.Report;
        Require(Math.Abs(r.ValidationBaseline - LiveBorder.FamilyError(data[^1])) < 1e-10 &&
            r.Orders.SequenceEqual(LiveBorder.FamilyOrders(result.Fit)), "replay mismatch");
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            rank,
            report = r,
            certified = result.Certificate != null,
            finite = result.Finite == null ? null : (double?)LiveBorder.FamilyError(result.Finite)
        }));
        if (args.Length > 1)
        {
            Directory.CreateDirectory(args[1]);
            File.WriteAllText(Path.Combine(args[1], $"expansion-{rank}-{axis}.json"), JsonSerializer.Serialize(result));
        }
    }
}
