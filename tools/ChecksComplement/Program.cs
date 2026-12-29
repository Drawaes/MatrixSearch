using System.Text.Json;

static void Require(bool ok, string message)
{
    if (!ok)
        throw new InvalidDataException(message);
}

static double[] Residual(double[] x)
{
    var r = new double[4096];
    for (int h = 0; h < r.Length; h++)
    {
        int a = h / 256, b = h / 16 % 16, c = h % 16;
        for (int t = 0; t < x.Length; t += 48)
            r[h] += x[t + a] * x[t + 16 + b] * x[t + 32 + c];
        if (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4)
            r[h]--;
    }
    return r;
}

static double Error(double[] r) => Math.Sqrt(r.Sum(v => v * v)) / 8;

static LiveComplement.Result? Check(double[][] samples)
{
    var saved = samples.Select(x => x.ToArray()).ToArray();
    var result = LiveComplement.Search(samples, 705);
    Require(saved.Zip(samples).All(p => p.First.SequenceEqual(p.Second)), "Input mutated");
    if (result == null)
        return null;
    var x = saved[result.First];
    var y = saved[result.Second];
    var z = result.Factors;
    Require(x.Length == y.Length && x.Length == z.Length && result.First != result.Second, "Pair");
    Require(result.Trials is > 0 and <= 76 && LiveFamily.Norm(z) is >= 1 and <= 4096, "Budget");
    for (int t = 0; t < z.Length; t += 48)
        Require(LiveFamily.Weight(z, t) > 0, "Dead term");
    var a = Residual(x);
    var b = Residual(y);
    double cosine = a.Zip(b, (u, v) => u * v).Sum() / (64 * Error(a) * Error(b));
    double after = Error(Residual(z)), before = Math.Min(Error(a), Error(b));
    Require(Math.Abs(cosine - result.Cosine) < 1e-9, "Residual cosine");
    Require(Math.Abs(after - result.Relative) < 1e-12 && after < before * (1 - 4e-9), "Actual gain");
    Console.WriteLine($"rank={z.Length / 48} pair={result.First},{result.Second} cosine={cosine:G8} trials={result.Trials} relative={before:G12}->{after:G12}");
    return result;
}

Require(LiveComplement.Search([], 1) == null, "Empty");
foreach (int rank in new[] { 46, 47 })
{
    // Opposing errors of different magnitudes on distinct target products.
    // A uniform blend cannot restore both coefficients.
    var x = new double[rank * 48];
    var y = new double[x.Length];
    for (int p = 0; p < rank; p++)
    {
        int i = p / 16, j = p / 4 % 4, k = p % 4;
        int t = p * 48, u = x.Length - 48 - t;
        x[t + 4 * i + j] = x[t + 16 + 4 * j + k] = 1;
        x[t + 32 + 4 * k + i] = p % 2 == 0 ? 3 : .25;
        y[u + 4 * i + j] = -4;
        y[u + 16 + 4 * j + k] = .5;
        y[u + 32 + 4 * k + i] = -.5 * (p % 2 == 0 ? .5 : 4);
    }
    var bad = x.ToArray();
    bad[0] = double.NaN;
    var other = new double[(93 - rank) * 48];
    x.AsSpan(0, Math.Min(x.Length, other.Length)).CopyTo(other);
    other[^48] = other[^32] = other[^16] = 1;
    Require(LiveComplement.Search([null!, bad, new double[48], new double[x.Length], x, other, x], 0) == null, "Invalid pair");
    var optimal = x.ToArray();
    for (int i = 32; i < optimal.Length; i += 48)
        for (int j = i; j < i + 16; j++)
            optimal[j] = Math.Sign(optimal[j]);
    Require(LiveComplement.Search([optimal, y], 705) == null, "Accepted a tie or regression");
    var random = new Random(rank);
    var unrelated = x.Select(_ => random.NextDouble() - .5).ToArray();
    Require(LiveComplement.Search([x, unrelated], 705) == null, "Unaligned pair");
    double[][] input = [bad, x, new double[48], y];
    var r = Check(input) ?? throw new Exception("Missing complementary fit");
    Require(r.First == 1 && r.Second == 3 && r.Cosine < 0, "Pair selection");
    Require(Math.Abs(r.Relative - Math.Sqrt(64 - rank) / 8) < 1e-10, "Independent coefficients");
    Require(r.Factors.SequenceEqual(LiveComplement.Search(input, 705)!.Factors), "Seed replay");
}

foreach (string path in args)
{
    using var file = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    using var doc = JsonDocument.Parse(file);
    if (!doc.RootElement.GetProperty("Live").TryGetProperty("Leaders", out var leaders))
    {
        Console.WriteLine($"Skipping {path} without Live.Leaders");
        continue;
    }
    foreach (int rank in new[] { 46, 47 })
    {
        var pool = leaders.EnumerateArray()
            .Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
            .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!).ToArray();
        if (Check(pool) == null)
            Console.WriteLine($"rank={rank} no gain among {pool.Length} leads");
    }
}
