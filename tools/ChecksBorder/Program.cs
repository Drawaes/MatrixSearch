using System.Diagnostics;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Fit = LiveBorder.Fit;

static void Require(bool condition, string message)
{
    if (!condition)
        throw new InvalidDataException(message);
}

static bool Close(double a, double b) => Math.Abs(a - b) < 1e-9 * Math.Max(1, Math.Abs(b));

static double[] School(int d)
{
    double[] x = new double[64 * 48 * (d + 1)];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
            {
                int t = 48 * (d + 1) * (16 * i + 4 * j + k);
                x[t + 4 * i + j] = x[t + 16 + 4 * j + k] = x[t + 48 * d + 32 + 4 * k + i] = 1;
            }
    return x;
}

// Replace the first two products by A(B0+e^d B1)(C1+e^d C0) - A B0 C1.
// Both have a pole. The pair has an extra e^(2d) A B1 C0 coefficient.
static double[] Arc(int d)
{
    double[] x = School(d);
    int stride = 48 * (d + 1);
    Array.Clear(x, 0, 2 * stride);
    x[0] = x[16] = x[48 * d + 17] = x[36] = x[48 * d + 32] = 1;
    x[stride] = -1;
    x[stride + 16] = x[stride + 36] = 1;
    for (int k = 1; k < d; k++)
    {
        x[48 * k] = 1d / 17;
        x[stride + 48 * k] = -1d / 17;
    }
    return x;
}

static double[] Reparameterize(double[] x, int d, double scale)
{
    var y = (double[])x.Clone();
    for (int t = 0; t < y.Length; t += 48 * (d + 1))
        for (int k = 0; k <= d; k++)
            for (int j = 0; j < 48; j++)
            {
                double leg = j < 16 ? Math.PI : j < 32 ? 1e-4 : 1e4 / Math.PI;
                y[t + k * 48 + j] *= leg * Math.Pow(scale, j < 32 ? k : k - d);
            }
    return y;
}

static JsonElement Summary(Fit f) => JsonSerializer.SerializeToElement(LiveBorder.Summary(f));

static void Rank47Controls()
{
    foreach (string file in new[] { "ExactBorder/border47.json", "Geometry/exact.json", "Corrections/reduced.json" })
    {
        var blocks = JsonSerializer.Deserialize<Dictionary<string, int[][]>>(
            File.ReadAllBytes(Path.Combine("tools/Rank47", file)))!;
        var x = new double[47 * 48 * 3];
        int start = 0;
        foreach (string group in new[] { "XYW", "MD", "S" })
        {
            // Absorb t or t² into U for the middle and tail blocks.
            for (int k = 0; k < group.Length; k++)
            {
                var rows = blocks[group[k].ToString()];
                for (int r = 0; r < rows.Length; r++)
                {
                    int power = k + (r % 3 == 0 ? 3 - group.Length : 0);
                    int offset = (start + r / 3) * 144 + 48 * power + 16 * (r % 3);
                    for (int j = 0; j < 16; j++)
                        x[offset + j] = rows[r][j];
                }
            }
            start += blocks[group[0].ToString()].Length / 3;
        }
        var cert = JsonNode.Parse(LiveBorder.Certificate(LiveBorder.Replay(x, 2))!)!;
        Require(start == 47 && Replay.Check(cert, 2) && cert["Extraction"] == null, file);
        Console.WriteLine($"{file} verified through degree two with no nonzero rational specialization.");
    }
}

static void RationalRootControls()
{
    // (3x-1)^2 (5x-2) (x^2-2) includes a double root and two irrational roots.
    Require(LiveBorder.RationalRoots([4, -34, 94, -73, -48, 45]).SequenceEqual([(1, 3), (2, 5)]),
        "quintic roots");
    BigInteger n = (BigInteger.One << 160) + 3;
    Require(LiveBorder.RationalRoots([0, -n, -(n + 1), 0]).Single() == (-n, n + 1),
        "large signed root with zero padding");

    using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
    foreach ((int p, int q) in new[] { (1, 3), (2, 5), (-2, 7) })
    {
        // Replace one weight by (1+q*x)(1-q*x/(1+p)), equal to 1 at p/q.
        var f = new double[48 * 96];
        int r = 0;
        foreach (var term in doc.RootElement.GetProperty("Terms").EnumerateArray())
        {
            foreach (var (name, start) in new[] { ("U", 0), ("V", 16), ("W", 80) })
            {
                int j = r + start;
                foreach (var entry in term.GetProperty(name).EnumerateArray())
                {
                    var parts = entry.GetString()!.Split('/');
                    f[j++] = int.Parse(parts[0]) / (parts.Length == 1 ? 1d : int.Parse(parts[1]));
                }
            }
            r += 96;
        }
        for (int i = 0; i < 16; i++)
        {
            f[48 + i] = q * f[i];
            f[64 + i] = -q * f[16 + i] / (1 + p);
        }
        var cert = JsonNode.Parse(LiveBorder.Certificate(LiveBorder.Replay(f))!)!;
        var found = cert["Extraction"]!;
        Require(Replay.Check(cert, 1) && Replay.Check(found, 0) &&
            found["Origin"]!.GetValue<string>().EndsWith($"{p}/{q}", StringComparison.Ordinal),
            "planted rank-48 rational root");
        // An extra product vanishes only at that root. Omit it on extraction.
        Array.Resize(ref f, f.Length + 96);
        f[r + 48] = f[r + 64] = 1;
        f[r + 32] = -p;
        f[r + 80] = q;
        var drop = JsonNode.Parse(LiveBorder.Certificate(LiveBorder.Replay(f))!)!["Extraction"]!;
        Require(drop["Terms"]!.AsArray().Count == 48 && Replay.Check(drop, 0), "zero product at root");
        f[r + 32] -= 1;
        var conflict = JsonNode.Parse(LiveBorder.Certificate(LiveBorder.Replay(f))!)!;
        Require(conflict["Extraction"] == null, "inconsistent coordinate roots");
    }
    Console.WriteLine("Rational roots, vanishing products and incompatible coordinates passed.");
}

static void CheckBalanced(Fit fit)
{
    int d = fit.Degree, stride = 48 * (d + 1);
    double[] x = fit.Coefficients;
    var energies = new double[d + 1];
    for (int t = 0; t < x.Length; t += stride)
    {
        var legs = new double[3];
        for (int k = 0; k <= d; k++)
            for (int j = 0; j < 48; j++)
            {
                double v = x[t + 48 * k + j];
                legs[j / 16] += v * v;
                energies[k] += v * v;
            }
        Require(Close(legs.Min(), legs.Max()), "unbalanced legs");
    }
    Require(energies.All(e => e > 1e-10), "inactive powers");
}

static void ValidateGauges(Fit f)
{
    int d = f.Degree;
    var info = Summary(f);
    Require(info.GetProperty("degree").GetInt32() == d, "degree");
    var norms = info.GetProperty("coefficientRelative").Deserialize<double[]>()!;
    Require(norms.Length == 3 * d + 1, "missing orders");
    var extreme = (double[])f.Coefficients.Clone();
    for (int i = 0; i < extreme.Length; i += 48)
        for (int j = 0; j < 16; j++)
        {
            extreme[i + j] *= 1e200;
            extreme[i + 16 + j] *= 1e-200;
        }
    Require(Close(f.Loss, LiveBorder.Replay(extreme, d).Loss), "extreme leg scale");
    foreach (double scale in new[] { .0001, Math.PI, 1e4 })
    {
        var changed = LiveBorder.Replay(Reparameterize(f.Coefficients, d, scale), d);
        Require(Close(f.Loss, changed.Loss), $"scale-dependent score {f.Loss} {changed.Loss}");
        var other = Summary(changed);
        foreach (string key in new[] { "maxCoefficient", "formalRelative", "higherRelative", "productEnergy" })
            Require(Close(info.GetProperty(key).GetDouble(), other.GetProperty(key).GetDouble()), key);
        var a = info.GetProperty("evaluations");
        var b = other.GetProperty("evaluations");
        Require(a.GetArrayLength() >= 4, "epsilon samples");
        for (int j = 0; j < a.GetArrayLength(); j++)
            Require(Close(a[j].GetProperty("relative").GetDouble(), b[j].GetProperty("relative").GetDouble()), "epsilon drift");
    }
}

RationalRootControls();
Rank47Controls();
var old = JsonSerializer.Deserialize<Fit>(JsonSerializer.Serialize(new
{
    Coefficients = School(1),
    Constant = 50,
    Linear = 20,
    Loss = 70
}))!;
Require(old.Degree == 1 && old.Loss == 0 && LiveBorder.Certificate(old) != null, "old checkpoint");

for (int d = 1; d <= 3; d++)
{
    int stride = 48 * (d + 1);
    var school = School(d);
    var regular = LiveBorder.Replay(school, d);
    Require(regular.Loss == 0, "school");
    var exact = JsonNode.Parse(LiveBorder.Certificate(regular)!)!;
    Require(Replay.Check(exact, d) && Replay.Check(exact["Extraction"]!, 0), "regular extraction");
    school[48 * d + 32] += .1;
    var damaged = LiveBorder.Replay(school, d);
    var repaired = LiveBorder.Search(new double[64 * 48], damaged, 41, 2, degree: d);
    Require(damaged.Loss > .009 && repaired.Loss < 1e-9 &&
        LiveBorder.Replay(repaired.Coefficients, d).Loss == repaired.Loss, $"regular repair {d}");
    school[32] = 1;
    Require(LiveBorder.Replay(school, d).Constant == 1, "raw constant");
    ValidateGauges(LiveBorder.Replay(school, d));

    var arc = LiveBorder.Replay(Arc(d), d);
    // With the intermediate powers removed, E0=2 and E(2d)=1.
    // Balancing gives s^(4d)=2 and exactly one residual coordinate.
    var simple = Arc(d);
    for (int k = 1; k < d; k++)
        simple[48 * k] = simple[stride + 48 * k] = 0;
    foreach (var item in Summary(LiveBorder.Replay(simple, d)).GetProperty("evaluations").EnumerateArray())
    {
        double epsilon = item.GetProperty("epsilon").GetDouble();
        double expected = Math.Pow(2, .25) * Math.Pow(Math.Abs(epsilon), d) / 8;
        Require(Close(item.GetProperty("relative").GetDouble(), expected), $"direct error {epsilon}");
    }
    var summary = Summary(arc);
    Require(summary.GetProperty("formalRelative").GetDouble() < 1e-12 && arc.Loss > 0 &&
        summary.GetProperty("higherRelative").GetDouble() > .01, "pole or tail");
    ValidateGauges(arc);
    var formal = JsonNode.Parse(LiveBorder.Certificate(arc)!)!;
    Require(Replay.Check(formal, d) && formal["Extraction"] == null, "spurious extraction");
    formal["Terms"]![0]!["V"]![0]![0] = "2";
    Require(!Replay.Check(formal, d), "replay corruption");
    var rotated = LiveBorder.Replay(Reparameterize(arc.Coefficients, d, Math.PI), d);
    var recovered = JsonNode.Parse(LiveBorder.Certificate(rotated)!)!;
    Require(Replay.Check(recovered, d) && recovered["Extraction"] == null, "gauge recovery");
    for (int k = 0; k <= d; k++)
    {
        var x = Arc(d);
        x[48 * k + 1] += .125;
        var bad = new Fit(x, 0, 0) { Degree = d };
        Require(LiveBorder.Certificate(bad) == null, $"corruption order {k}");
        ValidateGauges(bad);
    }

    // A formula exact at e=1 can have an uncancelled pole.
    var finite = School(d);
    finite[32] = 1;
    finite[stride - 16] = 0;
    Require(LiveBorder.Certificate(LiveBorder.Replay(finite, d)) == null, "finite only");
    // The first product has weight (1-2e)(1+e), equal to 1 at -1/2.
    // Moving the denominator between the two legs also tests reduction.
    int denominator = d switch { 1 => 17, 2 => 25, _ => 32 };
    var root = School(d);
    root[0] = 1d / denominator;
    root[48] = -2d / denominator;
    root[16] = root[64] = denominator;
    ValidateGauges(LiveBorder.Replay(root, d));
    var cert = JsonNode.Parse(LiveBorder.Certificate(LiveBorder.Replay(root, d))!)!;
    Require(Replay.Check(cert, d) && Replay.Check(cert["Extraction"]!, 0) &&
        cert["Extraction"]!["Origin"]!.GetValue<string>().EndsWith("-1/2", StringComparison.Ordinal), "finite root");
    if (args.Contains("--export-controls"))
    {
        const string dir = "tmp/R6Orbits/extractions";
        Directory.CreateDirectory(dir);
        File.WriteAllText($"{dir}/improvement-{d}.json", cert["Extraction"]!.ToJsonString());
    }
    Console.WriteLine($"Degree {d} certificate, extraction, gauge and corruption controls passed.");
}

foreach (int rank in new[] { 46, 47 })
{
    string path = $"results/discovery-audit/Complex/core/drop-{rank}-full-R.json";
    using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
    var source = doc.RootElement.GetProperty("real").Deserialize<double[]>()!;
    for (int d = 1; d <= 3; d++)
    {
        int seed = 7200 + rank;
        var start = LiveBorder.Search(source, null, seed, 0, d);
        var watch = Stopwatch.StartNew();
        var result = LiveBorder.Search(source, null, seed, degree: d);
        double elapsed = watch.Elapsed.TotalMilliseconds;
        var status = Summary(result);
        Console.WriteLine($"rank {rank} degree {d} score {start.Loss:G6} -> {result.Loss:G6}, formal {status.GetProperty("formalRelative").GetDouble():G6}, 12 sweeps {elapsed:F1} ms");
        Require(double.IsFinite(result.Loss) && result.Loss < start.Loss && result.Degree == d, "optimizer");
        CheckBalanced(result);
        ValidateGauges(result);
        Require(LiveBorder.Certificate(result) == null, "numerical certificate");
        string json = JsonSerializer.Serialize(result);
        var copy = JsonSerializer.Deserialize<Fit>(json)!;
        Require(copy.Degree == d && Close(copy.Loss, result.Loss), "checkpoint score");
        var next = LiveBorder.Search(source, copy, 123, 2, d);
        Require(next.Loss <= copy.Loss + 1e-10 && json == JsonSerializer.Serialize(result), "resume or mutation");
    }
}
