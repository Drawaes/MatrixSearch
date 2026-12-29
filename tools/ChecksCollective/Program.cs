using System.Diagnostics;
using System.Text.Json;

static void Require(bool ok, string reason)
{
    if (!ok)
        throw new InvalidOperationException(reason);
}

static double Norm(double[] x, int[]? group = null)
{
    var tensor = new double[4096];
    if (group == null)
    {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    tensor[((4 * i + j) * 16 + 4 * j + k) * 16 + 4 * k + i] = -1;
    }
    double mass = 0;
    foreach (int t in group ?? Enumerable.Range(0, x.Length / 48).ToArray())
        for (int h = 0; h < tensor.Length; h++)
        {
            double v = x[t * 48 + h / 256] * x[t * 48 + 16 + h / 16 % 16] * x[t * 48 + 32 + h % 16];
            tensor[h] += v;
            mass += v * v;
        }
    return Math.Sqrt(tensor.Sum(v => v * v) / (group == null ? 64 : mass));
}

static double Mass(double[] x)
{
    double total = 0;
    for (int t = 0; t < x.Length; t += 48)
    {
        double product = 1;
        for (int a = 0; a < 48; a += 16)
            product *= Math.Sqrt(x.AsSpan(t + a, 16).ToArray().Sum(v => v * v));
        total += product;
    }
    return total / 8;
}

static LiveCollective.Result Check(double[] x, int[]? planted = null)
{
    var copy = x.ToArray();
    var watch = Stopwatch.StartNew();
    var result = LiveCollective.Search(x, 711);
    watch.Stop();
    Require(copy.SequenceEqual(x), "Input changed");
    var g = result.Group;
    Require(g.Length is >= 8 and <= 32 && g.Distinct().Count() == g.Length, "Group size");
    Require(Math.Abs(Norm(x, g) - result.Ratio) < 1e-11, "Cancellation score");
    if (planted != null)
        Require(g.Order().SequenceEqual(planted.Order()), "Missed cycle");
    double before = Norm(x);
    if (result.Improved is { } y)
    {
        Require(y.Length == x.Length && y.All(double.IsFinite) && Norm(y) < before, "Full residual");
        Require(Mass(y) <= 4096, "Norm cap");
        int changes = 0;
        for (int t = 0; t < x.Length / 48; t++)
            if (!x.AsSpan(t * 48, 48).SequenceEqual(y.AsSpan(t * 48, 48)))
            {
                Require(g.Contains(t), "Changed complement");
                changes++;
            }
        if (planted != null)
            Require(changes >= 2, "Joint update");
    }
    else
        Require(planted == null, "No refinement");
    Console.WriteLine($"rank={x.Length / 48} group={g.Length} ratio={result.Ratio:G7} mass={Mass(x):F6} " +
        $"relative={before:G13}->{Norm(result.Improved ?? x):G13} ms={watch.Elapsed.TotalMilliseconds:F2}");
    return result;
}

// Each edge is a difference of adjacent basis tensors on a rectangular
// cycle. The entire cycle cancels, while no two edges are opposing terms.
foreach (int count in new[] { 8, 18, 32 })
{
    int rank = count == 18 ? 46 : 47;
    int[] order = Enumerable.Range(0, rank).ToArray();
    new Random(count).Shuffle(order);
    var x = new double[rank * 48];
    int half = count / 2;
    (int A, int B) Vertex(int i) => i < half ? (i, 0) : (count - 1 - i, 1);
    for (int i = 0; i < rank; i++)
    {
        int t = order[i] * 48;
        if (i >= count)
        {
            x[t + i % 16] = x[t + 16 + i / 16] = x[t + 33] = 1;
            continue;
        }
        var (a, b) = Vertex(i);
        var (c, d) = Vertex((i + 1) % count);
        x[t + a] = x[t + 16 + b] = x[t + 32] = 1;
        if (a != c)
            x[t + c] = -1;
        else
            x[t + 16 + d] = -1;
        if (i % 2 == 1)
        {
            for (int k = 0; k < 16; k++)
                x[t + k] *= -128;
            x[t + 32] /= -128;
        }
    }
    if (count != 8)
        x[48 * order[0] + 32] += .001;
    Check(x, order[..count]);
}

Require(LiveCollective.Search(new double[46 * 48], 1).Improved == null, "Zero terms");
// Eight distinct trace entries already match their targets. Every
// remaining target entry differs from each of these in at least two legs.
var stationary = new double[47 * 48];
for (int t = 0; t < 8; t++)
{
    int j = t / 4, k = t % 4;
    stationary[t * 48 + j] = stationary[t * 48 + 16 + 4 * j + k] = stationary[t * 48 + 32 + 4 * k] = 1;
}
var fixedPoint = Check(stationary);
Require(fixedPoint.Ratio == 1 && fixedPoint.Improved == null, "Orthogonal stationary point");
if (args.Length == 0) return;
using var file = File.Open(args[0], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
using var doc = JsonDocument.Parse(file);
var leaders = doc.RootElement.GetProperty("Live").GetProperty("Leaders").EnumerateArray();
foreach (int rank in new[] { 47, 46 })
{
    var samples = leaders.Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
        .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!).ToArray();
    Require(samples.Length > 0, "Missing rank");
    int improved = 0;
    foreach (var sample in samples)
        if (Check(sample).Improved != null)
            improved++;
    Require(improved > 0, "No improved leader");
    Console.WriteLine($"rank={rank} improved={improved}/{samples.Length}");
}
