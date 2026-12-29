using System.Diagnostics;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;

// Run from the repository root. The rational --emit directory can be
// passed directly to the repository's independent Fraction verifier.
bool emit = args.Contains("--emit");
const string samples = "tmp/TrialOrbits/samples";
int passed = 0, failed = 0;
var times = new List<double>();

string? Check(string name, Complex[] f, int? expected, int denominator = 1, bool realOnly = false)
{
    double[] real = Array.ConvertAll(f, z => z.Real);
    double[]? imaginary = realOnly ? null : Array.ConvertAll(f, z => z.Imaginary);
    long start = Stopwatch.GetTimestamp();
    string? json = LiveReconstruction.Recover(real, imaginary);
    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    times.Add(ms);
    bool ok = expected == null ? json == null : json != null && Replay.Check(json, f.Length / 48, expected.Value, denominator);
    string origin = json == null ? "null" : JsonNode.Parse(json)!["Origin"]!.GetValue<string>();
    Console.WriteLine($"{name,-32} {(ok ? "pass" : "FAIL")} {ms,8:F2} ms {origin}");
    if (ok)
    {
        passed++;
        if (emit && json != null)
        {
            string directory = Path.Combine(samples, expected == 0 ? "rational" : "quadratic");
            Directory.CreateDirectory(directory);
            File.WriteAllText(Path.Combine(directory, $"improvement-{name}.json"), json);
        }
    }
    else
        failed++;
    return json;
}

static Complex[] Family(Complex s)
{
    using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/laurent48.json"));
    int[] Read(string key) => doc.RootElement.GetProperty(key).Deserialize<int[]>()!;
    int[] minus = Read("Minus"), plus = Read("Plus");
    return Read("Constant").Select((c, i) => (minus[i] / s + c + s * plus[i]) / 4).ToArray();
}

static Complex[] School()
{
    var x = new Complex[64 * 48];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
            {
                int t = 48 * (16 * i + 4 * j + k);
                x[t + 4 * i + j] = x[t + 16 + 4 * j + k] = x[t + 32 + 4 * k + i] = 1;
            }
    return x;
}

// Left row shear at one vertex and its inverse on the preceding factor.
static void Shear(Complex[] x, int axis, int dst, int src, Complex factor)
{
    for (int t = 0; t < x.Length; t += 48)
        for (int j = 0; j < 4; j++)
        {
            int a = t + axis * 16 + j, b = t + (axis + 2) % 3 * 16 + 4 * j;
            x[a + 4 * dst] += factor * x[a + 4 * src];
            x[b + src] -= factor * x[b + dst];
        }
}

static Complex[] Blind(Complex[] x, int seed, bool dense)
{
    Complex[] y = [.. x];
    var rng = new Random(seed);
    double Draw() => rng.NextDouble() - .5;
    if (dense)
        for (int i = 0; i < 48; i++)
        {
            int a = rng.Next(4), b = (a + rng.Next(1, 4)) % 4;
            Shear(y, i % 3, a, b, new Complex(Draw(), Draw()));
        }
    for (int t = 0; t < x.Length; t += 48)
    {
        Complex a = Complex.FromPolarCoordinates(Math.Exp(4 * Draw()), 6 * Draw());
        Complex b = Complex.FromPolarCoordinates(Math.Exp(4 * Draw()), 6 * Draw());
        for (int j = 0; j < 16; j++)
        {
            y[t + j] *= a;
            y[t + 16 + j] *= b;
            y[t + 32 + j] /= a * b;
        }
    }
    return y;
}

static Complex[] Perturb(Complex[] x, double noise, int seed)
{
    var rng = new Random(seed);
    return x.Select(z => z + new Complex(rng.NextDouble() - .5, rng.NextDouble() - .5) * noise).ToArray();
}

var rational = Family(17d / 25);
var gaussian = Family(Complex.ImaginaryOne);
var omega = Family(new Complex(-.5, Math.Sqrt(3) / 2));
foreach (int den in new[] { 17, 25, 32, 225, 65537 })
{
    var x = School();
    Shear(x, 2, 1, 0, 1d / den);
    Check($"den-{den}", x, 0, den, true);
    x[0] += .5;
    Check($"corrupt-{den}", x, null);
    var family = Family(1);
    Shear(family, 1, 0, 2, 1d / den);
    Check($"rank48-den-{den}", family, 0, den, true);
    if (den <= 32)
        Check($"noisy-den-{den}", Perturb(family, 1e-5, den), 0, den);
}
// Independent term scales make the tensor LCM larger than Int128.
var wide = Family(1);
int[] primes = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097];
for (int i = 0; i < primes.Length; i++)
    for (int j = 0; j < 16; j++)
    {
        wide[48 * i + j] /= primes[i];
        wide[48 * i + 16 + j] *= primes[i];
    }
Check("wide-lcm", wide, 0, 1009);
Check("rational-family", rational, 0);
string? example = Check("gaussian-family", gaussian, -1);
Check("omega-family", omega, -3);
Check("sqrt-minus-two", Family(Complex.Sqrt(-2)), -2);
Check("sqrt-two", Family(Math.Sqrt(2)), 2);
Check("sqrt-five", Family((1 + Math.Sqrt(5)) / 2), 5);
foreach (string kind in new[] { "greedy", "dyadic" })
    foreach (string ring in new[] { "Gaussian", "Eisenstein" })
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes($"results/discovery-audit/Quadratic/{kind}/{ring}-school.json"));
        var root = doc.RootElement;
        int q = root.GetProperty("Denominator").GetInt32();
        int[] a = root.GetProperty("a").Deserialize<int[]>()!, b = root.GetProperty("b").Deserialize<int[]>()!;
        int d = root.GetProperty("E").GetInt32() == 0 ? -1 : -3;
        Complex z = d == -1 ? Complex.ImaginaryOne : new(-.5, Math.Sqrt(3) / 2);
        Check($"{kind}-{ring}", a.Select((v, i) => (v + b[i] * z) / q).ToArray(), d);
    }
Check("gaussian-real-only", gaussian, null, realOnly: true);
// The perturbation cancels on the exact dense probe but changes unit products.
var collision = School();
collision[0] += 1;
collision[1] -= .5;
Check("probe-collision", collision, null);
if (example != null)
{
    var node = JsonNode.Parse(example)!;
    node["Terms"]![0]!["U"]![0]![1] = "123";
    if (Replay.Check(node.ToJsonString(), 48, -1))
        throw new Exception("Undetected corruption");
}

foreach (var (name, f, d) in new[] { ("rational", rational, 0), ("gaussian", gaussian, -1), ("omega", omega, -3) })
{
    Check(name + "-phases", Blind(f, 31, false), d);
    Check(name + "-noisy", Perturb(f, 1e-5, 12), d);
    Check(name + "-noisy-frame", Perturb(Blind(f, 5, true), 1e-10, 43), d);
    for (int i = 1; i <= (args.Contains("--stress") ? 24 : 4); i++)
        Check($"{name}-rotated-{i}", Blind(f, i, true), d);
    Check(name + "-deleted", f[..^48], null);
    var bad = (Complex[])f.Clone();
    bad[0] += Complex.ImaginaryOne;
    Check(name + "-broken", bad, null);
    for (int leg = 0; leg < 3; leg++)
    {
        var noisy = (Complex[])f.Clone();
        for (int t = 0; t < f.Length; t += 48)
        {
            int start = t + 16 * leg;
            double peak = f.AsSpan(start, 16).ToArray().Max(z => z.Magnitude);
            noisy[start + (t / 48 % 16)] += .0031 * peak;
        }
        Check($"{name}-complete-{leg}", noisy, d);
    }
}

Check("short", rational[..^1], null);
Check("zero", new Complex[47 * 48], null);
var invalid = (Complex[])rational.Clone();
invalid[0] = double.NaN;
Check("nonfinite", invalid, null);
invalid[0] = new Complex(1, double.PositiveInfinity);
Check("invalid-imaginary", invalid, null);
invalid[0] = new Complex(double.MaxValue, double.MaxValue);
Check("overflow", invalid, null);
invalid = (Complex[])rational.Clone();
Array.Clear(invalid, 16, 16);
Check("zero-leg", invalid, null);
if (LiveReconstruction.Recover(new double[48 * 47], [0]) != null) throw new Exception("Malformed input");
foreach (int rank in new[] { 46, 47 })
    foreach (string kind in new[] { "C", "R" })
    {
        string path = $"results/discovery-audit/Complex/core/drop-{rank}-full-{kind}.json";
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var root = doc.RootElement;
        var real = root.GetProperty("real").Deserialize<double[]>()!;
        var im = root.TryGetProperty("imaginary", out var v) ? v.Deserialize<double[]>() : null;
        Check($"drop-{rank}-{kind}", real.Select((z, i) => new Complex(z, im?[i] ?? 0)).ToArray(), null);
    }
times.Sort();
Console.WriteLine($"Passed {passed}, failed {failed}, median {times[times.Count / 2]:F2} ms, p95 {times[(int)(.95 * times.Count)]:F2} ms, max {times[^1]:F2} ms");
return failed == 0 ? 0 : 1;
