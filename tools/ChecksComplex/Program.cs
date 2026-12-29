using System.Diagnostics;
using System.Numerics;
using System.Text.Json;
using Matrix = MathNet.Numerics.LinearAlgebra.Matrix<System.Numerics.Complex>;

if (args is ["--tier", var folder, var steps, var trials, var penalty47, var penalty46])
    return Explore.Benchmark(folder, int.Parse(steps), int.Parse(trials), double.Parse(penalty47), double.Parse(penalty46));
bool baseline = args is ["--baseline"];

const string Archive = "results/discovery-audit/Complex";
var times = new List<double>();
var counts = new Dictionary<string, (int Hits, int Count)>();
double maxDrift = 0, maxReplay = 0, maxImag = 0;
int failed = 0;
double[] source = Source(), family = Family(17d / 19).Real;
if (!baseline) Explore.Controls(source);
_ = LiveComplex.Recover(source, new double[source.Length]);
var legacy = JsonSerializer.Deserialize<Checkpoint>(JsonSerializer.Serialize(new { Real = source, Relative = 0d }))!;
Check("legacy", legacy.Real, legacy.Imaginary, true);
Check("zero", new double[48 * 46], new double[48 * 46], false);
var complex = Family(Complex.ImaginaryOne);
var retained = Check("family s=i", complex.Real, complex.Imaginary, null, stored: 0);
double projected = Math.Sqrt(Contract(retained.Real, new double[source.Length]).Sum(Square)) / 8;
Console.WriteLine($"s=i relative={retained.Relative:E4} real projection={projected:E4}");
if (projected < .01)
    throw new Exception("Expected an essential imaginary component in this representative");
for (int seed = 1; seed <= 12; seed++)
{
    foreach (var (name, input, condition, noise) in new[]
    {
        ("phase", source, -1, 0d), ("dense", source, 0, 0d), ("unitary", source, 1, 0d),
        ("cond10", source, 10, 0d), ("cond100", source, 100, 0d), ("family", family, 0, 0d),
        ("noise", source, 10, 1e-5), ("cond10000", source, 10000, 0d)
    })
    {
        var (re, im) = Blind(input, seed, condition, noise);
        Check(name, re, im, true, (condition is -1 or 0 or 1 or 10) && noise == 0);
        if (name == "dense")
        {
            Check("deleted", re[..^48], im[..^48], false);
            for (int j = 0; j < 16; j++)
            {
                re[j] *= 1.2;
                im[j] *= 1.2;
            }
            Check("damaged weight", re, im, true);
            for (int j = 0; j < 48; j += 16)
                im[j + seed] += 1;
            Check("corrupted triple", re, im, false);
        }
    }
}

foreach (string dir in new[] { "controls", "extraControls", "core" })
    foreach (var file in Directory.GetFiles(Path.Combine(Archive, dir), "*.json"))
    {
        string filename = Path.GetFileName(file);
        if (!filename.Contains("-C") || (dir != "core" && filename.EndsWith("-C.json") && !filename.Contains("ridge")))
            continue;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(file));
        double[] Read(string key) => doc.RootElement.GetProperty(key).Deserialize<double[]>()!;
        Check(dir, Read("real"), Read("imaginary"), dir != "core", stored: doc.RootElement.GetProperty("final").GetDouble());
    }

foreach (int rank in new[] { 46, 47 })
    foreach (double ridge in new[] { 1e-8, 1e-6 })
    {
        var random = new Random(rank);
        var re = source[..(48 * rank)].Select(x => x + .001 * (random.NextDouble() - .5)).ToArray();
        var im = re.Select(_ => .02 * (random.NextDouble() - .5)).ToArray();
        for (int restart = 0; restart < 2; restart++)
        {
            var qr = new LiveQR.Session(re, im, ridge).Advance(8);
            var recovered = Check($"QR rank {rank}", qr.Real, qr.Imaginary, false, stored: qr.Relative);
            var restored = JsonSerializer.Deserialize<Checkpoint>(JsonSerializer.Serialize(recovered))!;
            if (restored.Imaginary == null || !restored.Imaginary.Any(v => v != 0) ||
                !restored.Imaginary.SequenceEqual(recovered.Imaginary!) || !restored.Real.SequenceEqual(recovered.Real)
                || restored.Relative != recovered.Relative)
                throw new Exception("Complex restart lost data");
            re = restored.Real;
            im = restored.Imaginary;
        }
    }

double[] imaginary = new double[source.Length];
imaginary[0] = .001;
Check("imaginary perturbation", source, imaginary, true);
Check("pure imaginary term", new double[48], Enumerable.Repeat(1d, 48).ToArray(), false);
ExpectInvalid(() => LiveComplex.Recover(source, [1]));
ExpectInvalid(() => LiveComplex.Recover([], []));
imaginary[3] = double.NaN;
ExpectInvalid(() => LiveComplex.Recover(source, imaginary));

foreach (var (name, (hits, count)) in counts) Console.WriteLine($"{name,-25}{hits,3}/{count} proofs");
times.Sort();
Console.WriteLine($"n={times.Count} median={times[times.Count / 2]:F2} p95={times[(int)(.95 * times.Count)]:F2} max={times.Last():F2} ms");
Console.WriteLine($"max drift={maxDrift:E3} replay difference={maxReplay:E3} imag fraction (well-conditioned)={maxImag:E3} failures={failed}");
return failed == 0 ? 0 : 1;

Checkpoint Check(string name, double[] re, double[]? im, bool? expected, bool realFrame = false, double? stored = null)
{
    double[] r = [.. re], i = im ?? new double[re.Length];
    double[] saved = [.. i];
    bool large = name is "cond10000" or "cond100";
    var before = large ? ExactContract(r, i) : Contract(r, i);
    long start = Stopwatch.GetTimestamp();
    var result = baseline ? LiveComplex.Recover(re, im!) : LiveComplexExplore.Recover(re, im!, 64729 + times.Count);
    times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
    if (!re.SequenceEqual(r) || !saved.SequenceEqual(i))
        throw new Exception("Mutated input");
    var after = r.SequenceEqual(result.Real) && saved.SequenceEqual(result.Imaginary)
        ? before : large ? ExactContract(result.Real, result.Imaginary) : Contract(result.Real, result.Imaginary);
    double drift = Math.Sqrt(after.Zip(before, (a, b) => Square(a - b)).Sum()) / 8;
    double replay = Math.Sqrt(after.Sum(Square)) / 8;
    double tol = 2e-11 * Math.Max(1, replay);
    maxDrift = Math.Max(maxDrift, drift);
    maxReplay = Math.Max(maxReplay, Math.Abs(replay - result.Relative));
    if (!(drift <= tol && Math.Abs(result.Relative - replay) <= tol) ||
        (stored != null && Math.Abs(replay - stored.Value) > tol))
        throw new Exception($"Replay failed for {name}");
    bool aligned = true;
    if (realFrame)
    {
        double imag = result.Imaginary.Sum(x => x * x);
        double fraction = Math.Sqrt(imag / (imag + result.Real.Sum(x => x * x)));
        maxImag = Math.Max(maxImag, fraction);
        aligned = fraction <= 1e-8;
        if (!aligned)
            Console.WriteLine($"{name} residual imag fraction {fraction:E4}");
    }
    if (result.Proof is { } proof)
        Verify(proof, re.Length);
    var (hits, count) = counts.GetValueOrDefault(name);
    counts[name] = (hits + (result.Proof == null ? 0 : 1), count + 1);
    if ((expected.HasValue && (result.Proof != null) != expected) || !aligned)
    {
        Console.WriteLine($"Unexpected {name} case {count + 1} relative={replay:E3}");
        failed++;
    }
    return new(result.Real, result.Imaginary, result.Relative);
}

static void ExpectInvalid(Action run)
{
    try
    { run(); }
    catch (ArgumentException) { return; }
    throw new Exception("Invalid input accepted");
}

static double Square(Complex x) => x.Real * x.Real + x.Imaginary * x.Imaginary;

static Complex[] Contract(double[] re, double[] im)
{
    Complex[] x = re.Zip(im, (r, i) => new Complex(r, i)).ToArray();
    var result = new Complex[4096];
    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
            for (int c = 0; c < 16; c++)
            {
                Complex sum = 0;
                for (int t = x.Length - 48; t >= 0; t -= 48)
                    sum += x[t + a] * (x[t + 16 + b] * x[t + 32 + c]);
                if (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4)
                    sum -= 1;
                result[256 * a + 16 * b + c] = sum;
            }
    return result;
}

// Compute the full tensor as Gaussian integers for the high-cancellation controls.
static Complex[] ExactContract(double[] re, double[] im)
{
    const int bits = 160;
    static BigInteger Encode(double a)
    {
        BigInteger n = (BigInteger)Math.ScaleB(a, bits);
        if (Math.ScaleB((double)n, -bits) != a)
            throw new Exception("Lossy encoding");
        return n;
    }
    var r = re.Select(Encode).ToArray();
    var i = im.Select(Encode).ToArray();
    var real = new BigInteger[4096];
    var imag = new BigInteger[4096];
    for (int t = 0; t < r.Length; t += 48)
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                int u = t + a, v = t + 16 + b;
                BigInteger x = r[u] * r[v] - i[u] * i[v], y = i[u] * r[v] + r[u] * i[v];
                for (int c = 0; c < 16; c++)
                {
                    int w = t + 32 + c, k = 256 * a + 16 * b + c;
                    real[k] += x * r[w] - y * i[w];
                    imag[k] += x * i[w] + y * r[w];
                }
            }
    var result = new Complex[4096];
    for (int k = 0; k < result.Length; k++)
    {
        int a = k / 256, b = k / 16 % 16, c = k % 16;
        if (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4)
            real[k] -= BigInteger.One << (3 * bits);
        result[k] = new(Math.ScaleB((double)real[k], -3 * bits), Math.ScaleB((double)imag[k], -3 * bits));
    }
    return result;
}

static void Verify(int[] proof, int length)
{
    if (proof.Length != length)
        throw new Exception("Wrong proof length");
    BigInteger unit = BigInteger.Pow(720720, 3);
    var sums = new BigInteger[4096];
    for (int t = 0; t < length; t += 48)
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                long ab = (long)proof[t + a] * proof[t + 16 + b];
                if (ab == 0)
                    continue;
                for (int c = 0; c < 16; c++)
                    sums[256 * a + 16 * b + c] += (BigInteger)ab * proof[t + 32 + c];
            }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
                sums[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= unit;
    if (sums.Any(x => x != 0))
        throw new Exception("Invalid certificate");
}

static double[] Source()
{
    using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
    return doc.RootElement.GetProperty("Terms").EnumerateArray().SelectMany(t =>
        new[] { "U", "V", "W" }.SelectMany(k => t.GetProperty(k).EnumerateArray().Select(v =>
        {
            var parts = v.GetString()!.Split('/');
            return double.Parse(parts[0]) / (parts.Length == 1 ? 1 : int.Parse(parts[1]));
        }))).ToArray();
}

static (double[] Real, double[] Imaginary) Family(Complex parameter)
{
    using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/laurent48.json"));
    int[] Read(string key) => doc.RootElement.GetProperty(key).Deserialize<int[]>()!;
    int[] minus = Read("Minus"), plus = Read("Plus");
    var x = Read("Constant").Select((c, i) => (minus[i] / parameter + c + parameter * plus[i]) / 4).ToArray();
    return (x.Select(z => z.Real).ToArray(), x.Select(z => z.Imaginary).ToArray());
}

static (double[], double[]) Blind(double[] input, int seed, int condition, double noise)
{
    var random = new Random(40000 + seed);
    double Draw() => 2 * random.NextDouble() - 1;
    Complex Sample() => new(Draw(), Draw());
    Complex Factor() => Complex.FromPolarCoordinates(Math.Exp(2 * Draw()), Math.PI * Draw());
    Matrix Dense() => Matrix.Build.Dense(4, 4, (_, _) => Sample());
    Matrix Gauge() => condition switch
    {
        -1 => Matrix.Build.DenseIdentity(4),
        0 => Dense(),
        _ => Dense().QR().Q * Matrix.Build.DenseDiagonal(4, 4, i => Math.Pow(condition, i / 3d - .5)) * Dense().QR().Q
    };
    Matrix[] g = [Gauge(), Gauge(), Gauge()];
    var inverse = g.Select(a => a.Inverse()).ToArray();
    var terms = input.Chunk(48).ToArray();
    random.Shuffle(terms);
    var x = new List<Complex>();
    foreach (var term in terms)
    {
        Complex a = Factor(), b = Factor();
        Complex[] scales = [a, b, 1 / (a * b)];
        for (int i = 0; i < 3; i++)
        {
            var m = Matrix.Build.Dense(4, 4, (r, c) => term[16 * i + 4 * r + c]);
            var leg = (g[i] * m * inverse[(i + 1) % 3] * scales[i]).ToRowMajorArray();
            double amplitude = noise * leg.Max(v => v.Magnitude);
            x.AddRange(leg.Select(z => z + Sample() * amplitude));
        }
    }
    return (x.Select(z => z.Real).ToArray(), x.Select(z => z.Imaginary).ToArray());
}

internal sealed record Checkpoint(double[] Real, double[]? Imaginary, double Relative);
