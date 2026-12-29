using System.Diagnostics;
using System.Globalization;
using System.IO.Compression;
using System.Text.Json;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
MathNet.Numerics.Control.MaxDegreeOfParallelism = 1;
const string output = "results/discovery-audit/Gauge";
const string archive = output + "/verified.jsonl.gz";
if (args is ["--verify"])
{
    using var reader = new StreamReader(new GZipStream(File.OpenRead(archive), CompressionMode.Decompress));
    int checkedCount = 0;
    while (reader.ReadLine() is { } line)
    {
        using var doc = JsonDocument.Parse(line);
        var item = doc.RootElement;
        int rank = int.Parse(item.GetProperty("case").GetString()!.Split('-')[^2]);
        if (!Verify.Check(item.GetProperty("formula").GetRawText(), rank))
            throw new Exception("Invalid hit");
        checkedCount++;
    }
    Console.WriteLine($"Checked {checkedCount} serialized formulas on all 256 matrix-unit pairs.");
    return;
}

if (args is ["--recover", var path])
{
    using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
    var root = doc.RootElement;
    double[] x = (root.ValueKind == JsonValueKind.Array ? root : root.GetProperty("Factors")).Deserialize<double[]>()!;
    if (x.Length is 0 or > 3072 || x.Length % 48 != 0 || x.Any(v => !double.IsFinite(v))
        || x.Chunk(16).Any(leg => leg.All(v => v == 0)))
        throw new ArgumentException("Expected 1 to 64 products of three nonzero finite 4x4 factors");
    var hit = Search(x, 12).Hit ?? Search(x, 12, products: true).Hit;
    if (hit == null)
    {
        Console.Error.WriteLine("No verified formula recovered.");
        Environment.ExitCode = 1;
        return;
    }
    string json = hit.Serialize();
    if (!Verify.Check(json, x.Length / 48))
        throw new Exception("Independent verification failed");
    Console.WriteLine(json);
    return;
}

int count = args.Length == 0 ? 12 : int.Parse(args[0]);
int attempts = args.Length < 2 ? 12 : int.Parse(args[1]);
if (count < 1 || attempts < 1) throw new ArgumentException("Expected positive replicate and frame counts");
Directory.CreateDirectory(output);
if (Relations.Height([1, 1d / 17, -1d / 19, 2d / 23], 1e-10, out bool used) != 7429 || !used)
    throw new Exception("Simultaneous relation test");
var cases = Inputs.Controls(count).Concat(Inputs.Leads()).ToArray();
if (cases.Count(c => c.Loss.HasValue) != 24) throw new Exception("Missing lead");
var warm = cases.First(c => c.Group == "dense");
RankGpu.Priority(warm.X);
RankGpu.Escalation(warm.X);
Search(warm.X, 1);
var damaged = RankGpu.Priority(cases[0].X).Coefficients!;
damaged[0] += 720720;
if (Verify.Check(Certificate.FromGrid(damaged).Serialize(), 48)) throw new Exception("Verifier accepted damage");

using var csv = new StreamWriter($"{output}/runs.csv") { AutoFlush = true };
csv.WriteLine("group,rank,id,maxKappa,loss,baseline,baseMs,rawRelations,rawMs,lines,frames,gauge,epsilon,maxRecoveredLegs,lllLegs,gaugeMs,framedBase,framedMs,cfOnly,cfMs,productLines,productFrames,products,productMs,baseDist,rawDist,gaugeDist,framedDist,cfDist,productDist,priorityMs");
using var hits = new StreamWriter(new GZipStream(File.Create(archive), CompressionLevel.Fastest));
foreach (var input in cases)
{
    double[] x = input.X;
    double loss = input.SquaredError();
    if (input.Loss.HasValue && Math.Abs(input.Loss.Value - loss) > 1e-9)
        throw new Exception($"Loss mismatch {input.Key}");
    if (input.Group is "corrupt" or "delete" or "random" && loss < 1e-6)
        throw new Exception("Invalid negative control");

    double? Accept(string method, Certificate? hit, double[]? factors)
    {
        if (hit == null)
            return null;
        string json = hit.Serialize();
        if (!Verify.Check(json, input.Rank))
            throw new Exception("Independent verification failed");
        hits.WriteLine($"{{\"case\":\"{input.Key}\",\"method\":\"{method}\",\"formula\":{json}}}");
        if (input.Rank < 48)
        {
            File.WriteAllText($"{output}/{input.Key}-{method}.json", json);
            Console.WriteLine($"VERIFIED {input.Key} {method}");
        }
        return hit.Distance(factors!);
    }

    var timer = Stopwatch.StartNew();
    var baseline = RankGpu.Priority(x);
    double priorityMs = timer.Elapsed.TotalMilliseconds;
    if (baseline.Coefficients == null)
        baseline = RankGpu.Escalation(x);
    double baseMs = timer.Elapsed.TotalMilliseconds;
    var baseDist = Accept("baseline", baseline.Coefficients == null ? null : Certificate.FromGrid(baseline.Coefficients), x);
    timer.Restart();
    var raw = Search(x, 1, raw: true);
    double rawMs = timer.Elapsed.TotalMilliseconds;
    var rawDist = Accept("rawRelations", raw.Hit, x);
    timer.Restart();
    var gauge = Search(x, attempts);
    double gaugeMs = timer.Elapsed.TotalMilliseconds;
    var gaugeDist = Accept("gauge", gauge.Hit, gauge.Input);
    timer.Restart();
    var y = new Frames(x).Canonical(0);
    var framed = y == null ? ("miss", null) : RankGpu.Priority(y);
    if (y != null && framed.Item2 == null)
        framed = RankGpu.Escalation(y);
    double framedMs = timer.Elapsed.TotalMilliseconds;
    var framedDist = Accept("framedBase", framed.Item2 == null ? null : Certificate.FromGrid(framed.Item2), y);
    timer.Restart();
    var cf = Search(x, attempts, lattice: false);
    double cfMs = timer.Elapsed.TotalMilliseconds;
    var cfDist = Accept("cfOnly", cf.Hit, cf.Input);
    timer.Restart();
    var product = Search(x, attempts, products: true);
    double productMs = timer.Elapsed.TotalMilliseconds;
    var productDist = Accept("products", product.Hit, product.Input);

    string line = $"{input.Group},{input.Rank},{input.Id},{input.Condition:R},{loss:R},{baseline.Method},{baseMs:F3}," +
        $"{raw.Method},{rawMs:F3},{gauge.Lines},{gauge.Frames},{gauge.Method},{gauge.Epsilon},{gauge.Legs},{gauge.Lll}," +
        $"{gaugeMs:F3},{framed.Item1},{framedMs:F3},{cf.Method},{cfMs:F3},{product.Lines},{product.Frames}," +
        $"{product.Method},{productMs:F3},{baseDist:R},{rawDist:R},{gaugeDist:R},{framedDist:R},{cfDist:R},{productDist:R},{priorityMs:F3}";
    csv.WriteLine(line);
    Console.WriteLine(line);
}

static Outcome Search(double[] x, int attempts, bool raw = false, bool lattice = true, bool products = false)
{
    var frames = raw ? null : new Frames(x, products);
    int best = 0, count = 0, bestLll = 0;
    for (int trial = 0; trial < attempts; trial++)
    {
        if ((raw ? x : frames!.Canonical(trial)) is not { } y)
            continue;
        count++;
        foreach (double epsilon in new[] { 1e-10, 1e-7, 1e-5, .001, .01 })
        {
            var hit = Relations.Recover(y, epsilon, out int legs, out int lll, out string method, lattice);
            if (hit != null)
                return new(hit, frames?.Counts ?? "", count, epsilon, legs, lll, method, y);
            if (legs > best)
                (best, bestLll) = (legs, lll);
        }
    }
    return new(null, frames?.Counts ?? "", count, 0, best, bestLll, "miss", null);
}

internal record Outcome(Certificate? Hit, string Lines, int Frames, double Epsilon, int Legs, int Lll,
    string Method, double[]? Input);
