using System.Text.Json;
using M = MathNet.Numerics.LinearAlgebra.Matrix<double>;

internal record Input(string Group, int Id, double[] X, double Condition = 1, double? Loss = null)
{
    public int Rank => X.Length / 48;
    public string Key => $"{Group}-{Rank}-{Id}";

    public double SquaredError()
    {
        var target = Formulas.Target(4);
        double total = 0;
        for (int i = 0; i < 4096; i++)
        {
            double error = -target[i];
            for (int j = 0; j < X.Length; j += 48)
                error += X[j + i / 256] * X[j + 16 + i / 16 % 16] * X[j + 32 + i % 16];
            total += error * error;
        }
        return total;
    }
}

internal static class Inputs
{
    public const string Campaign = "results/rank-5d-20261213-1410/search/";
    private static double[] Source()
    {
        string raw = File.ReadAllText("results/orbit-rank48/best.json");
        if (!Verify.Check(raw, 48))
            throw new Exception("Source verification failed");
        using var doc = JsonDocument.Parse(raw);
        return doc.RootElement.GetProperty("Terms").EnumerateArray()
            .SelectMany(t => new[] { "U", "V", "W" }.SelectMany(key =>
                t.GetProperty(key).EnumerateArray().Select(v =>
                {
                    var s = v.GetString()!.Split('/');
                    return double.Parse(s[0]) / (s.Length == 1 ? 1 : int.Parse(s[1]));
                }))).ToArray();
    }

    // Independent 49-term holdout from two levels of Strassen.
    private static double[] Strassen()
    {
        int[][] terms =
        [
            [1,0,0,1, 1,0,0,1, 1,0,0,1],
            [0,0,1,1, 1,0,0,0, 0,1,0,-1],
            [1,0,0,0, 0,1,0,-1, 0,0,1,1],
            [0,0,0,1, -1,0,1,0, 1,1,0,0],
            [1,1,0,0, 0,0,0,1, -1,0,1,0],
            [-1,0,1,0, 1,1,0,0, 0,0,0,1],
            [0,1,0,-1, 0,0,1,1, 1,0,0,0]
        ];
        var result = new List<double>();
        foreach (var a in terms)
            foreach (var b in terms)
                for (int leg = 0; leg < 12; leg += 4)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            result.Add(a[leg + 2 * (i / 2) + j / 2] * b[leg + 2 * (i % 2) + j % 2]);
        return result.ToArray();
    }

    private static double[] Family()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("results/upgrade-85/rational-48.json"));
        int[] Read(string key) => doc.RootElement.GetProperty(key).Deserialize<int[]>()!;
        int[] minus = Read("Minus"), zero = Read("Constant"), plus = Read("Plus");
        int[] numerators = zero.Select((z, i) => 19 * 19 * minus[i] + 17 * 19 * z + 17 * 17 * plus[i]).ToArray();
        const int denominator = 4 * 17 * 19;
        var exact = new Certificate(numerators.Chunk(48).Select(c =>
            new Product(c, 1, System.Numerics.BigInteger.Pow(denominator, 3))).ToArray());
        if (!Verify.Check(exact.Serialize(), 48))
            throw new Exception("Invalid rational family");
        return numerators.Select(n => (double)n / denominator).ToArray();
    }

    private static Input Blind(string group, int id, double[] original, double condition, double noise = 0)
    {
        var random = new Random(268401 + id);
        double Draw() => 2 * random.NextDouble() - 1;
        M Dense() => M.Build.Dense(4, 4, (_, _) => Draw());
        M Generate()
        {
            if (condition == 0)
                return Dense();
            M d = M.Build.DenseDiagonal(4, 4, i => Math.Pow(condition, i / 3.0 - 0.5));
            return Dense().QR().Q * d * Dense().QR().Q;
        }
        M[] g = [Generate(), Generate(), Generate()];
        var inv = g.Select(a => a.Inverse()).ToArray();
        var terms = original.Chunk(48).ToArray();
        random.Shuffle(terms);
        var result = new List<double>();
        double Scale() => Math.CopySign(Math.Exp(2 * Draw()), Draw());
        foreach (var term in terms)
        {
            double a = Scale(), b = Scale();
            double[] scales = [a, b, 1 / (a * b)];
            for (int i = 0; i < 3; i++)
            {
                M m = M.Build.DenseOfRowMajor(4, 4, term[(16 * i)..(16 * i + 16)]);
                double[] values = (g[i] * m * inv[(i + 1) % 3] * scales[i]).ToRowMajorArray();
                double amplitude = noise * values.Max(Math.Abs);
                result.AddRange(values.Select(v => v + Draw() * amplitude));
            }
        }
        return new(group, id, result.ToArray(), g.Max(a => a.ConditionNumber()));
    }

    public static IEnumerable<Input> Controls(int count)
    {
        double[] source = Source(), family = Family(), holdout = Strassen();
        yield return new("identity", 0, source);
        yield return new("family", 0, family);
        yield return new("strassen", 0, holdout);
        for (int i = 1; i <= count; i++)
        {
            yield return Blind("dense", i, source, 0);
            double[] wrongWeight = (double[])source.Clone();
            for (int j = 0; j < 16; j++)
                wrongWeight[j] *= 1.2;
            yield return Blind("repairWeight", i, wrongWeight, 10);
            yield return Blind("orthogonal", i, source, 1);
            yield return Blind("cond10", i, source, 10);
            yield return Blind("cond100", i, source, 100);
            yield return Blind("cond10000", i, source, 10000);
            yield return Blind("familyDense", i, family, 0);
            yield return Blind("strassenDense", i, holdout, 0);
            yield return Blind("noise1e-8", i, source, 10, 1e-8);
            yield return Blind("noise1e-5", i, source, 10, 1e-5);
            yield return Blind("noise1e-3", i, source, 10, 1e-3);
            var deletion = Blind("delete", i, source, 10);
            yield return deletion with { X = deletion.X[..^48] };
            double[] altered = (double[])source.Clone();
            for (int leg = 0; leg < 3; leg++)
                altered[48 * i % altered.Length + leg * 16 + i % 16] += 0.75;
            yield return Blind("corrupt", i, altered, 10);
            var rng = new Random(7729 + i);
            yield return new("random", i, source.Select(_ => rng.NextDouble() - .5).ToArray());
        }
    }

    public static IEnumerable<Input> Leads()
    {
        using var status = JsonDocument.Parse(File.ReadAllBytes(Campaign + "status.json"));
        using var file = File.OpenRead(Campaign + "checkpoint.json");
        using var cp = JsonDocument.Parse(file);
        if (cp.RootElement.GetProperty("Rounds").GetInt32() != status.RootElement.GetProperty("savedRounds").GetInt32())
            throw new Exception("Checkpoint and status disagree");
        var population = cp.RootElement.GetProperty("Elites").EnumerateArray()
            .SelectMany(a => a.EnumerateArray()).Where(e => e.GetProperty("Rank").GetInt32() >= 46).ToArray();
        foreach (string group in new[] { "bestNumerical", "boundedCandidates", "compactCandidates", "normCandidates" })
            foreach (var item in status.RootElement.GetProperty(group).EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.Null)
                    continue;
                int rank = item.GetProperty("Rank").GetInt32();
                if (rank is not (46 or 47))
                    continue;
                int round = item.GetProperty("Round").GetInt32();
                double loss = item.GetProperty(group == "bestNumerical" ? "squaredError" : "Loss").GetDouble();
                var candidate = population.First(e => e.GetProperty("Rank").GetInt32() == rank &&
                    e.GetProperty("Round").GetInt32() == round && e.GetProperty("Loss").GetDouble() == loss);
                string label = group == "normCandidates" ? "norm" + item.GetProperty("limit") : group;
                yield return new(label, round, candidate.GetProperty("Factors").Deserialize<double[]>()!, Loss: loss);
            }
    }
}
