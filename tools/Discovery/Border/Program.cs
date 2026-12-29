using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using static System.Math;

record Root(string Id, int Round);
record Trace(Root Root);
record Candidate(int Rank, int Round, double Loss, double[] Factors, Trace Trace);
record RecordSet(Candidate[] Top, Candidate[] Bounded);
record Envelope(string Run, int Seed, string Category, string Hash, byte[] Payload);
record Frame(string Name, Candidate C)
{
    public double[] F => C.Factors;
    public double[] Norms { get; } = C.Factors.Chunk(48)
        .Select(row => row.Chunk(16).Aggregate(1d, (v, x) => v * Sqrt(x.Sum(t => t * t)))).ToArray();
    public double Ratio => Norms.Sum() / 8;
}
static partial class Audit
{
    const string Search = "results/rank-5d-20261213-1410/search";
    const string Out = "results/discovery-audit/Border";
    static IEnumerable<int> Indices(int n) => Enumerable.Range(0, n);
    static readonly double[] Target = Indices(4096).Select(index =>
    {
        int a = index / 256, b = index / 16 % 16, c = index % 16;
        return (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4) ? 1d : 0d;
    }).ToArray();

    static double Norm(double[] x) => Sqrt(x.Sum(v => v * v));
    static double Error(double[] x, double[] y) => Sqrt(Indices(x.Length).Sum(i => Pow(x[i] - y[i], 2)));
    static double[] Evaluate(double[] f)
    {
        double[] t = new double[4096];
        for (int s = 0; s < f.Length; s += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        t[256 * i + 16 * j + k] += f[s + i] * f[s + 16 + j] * f[s + 32 + k];
        return t;
    }
    static void Check(bool ok, string message)
    {
        if (!ok)
            throw new InvalidDataException(message);
    }
    static RecordSet Read(string path, int rank)
    {
        var env = JsonSerializer.Deserialize<Envelope>(File.ReadAllBytes(path))!;
        Check(env.Run == "e8d86057e489481e9754f77daeb9a43c" && env.Seed == 20261224 &&
            env.Category == $"r{rank}" && Convert.ToHexString(SHA256.HashData(env.Payload)) == env.Hash, path);
        return JsonSerializer.Deserialize<RecordSet>(env.Payload)!;
    }

    static void VerifySaved()
    {
        var lines = File.ReadAllLines(Out + "/exact.csv");
        foreach (int rank in new[] { 46, 47 })
        {
            var arc = JsonSerializer.Deserialize<Arc>(File.ReadAllText($"{Out}/r{rank}-curve.json"))!;
            Check(arc.Pole == 1 && arc.Coeff.Length == 2 && arc.Coeff.All(x => x.Length == 48 * rank), "curve shape");
            var (series, _) = Expand(arc);
            Check(new Verifier(arc).Witness(0, series[0], null) == -1, "nonzero pole");
            var rows = lines.Where(l => l.StartsWith($"{rank},border-B,", StringComparison.Ordinal)).ToArray();
            Check(rows.Length == 3, "missing curve evaluations");
            foreach (var line in rows)
            {
                var cells = line.Split(',');
                int n = int.Parse(cells[2]);
                double loss = ExactLoss(arc, n, "border-B");
                var check = CrossChecks[^1].Split(',');
                Check(check[5] == cells[5] && check[6] == cells[6], "exact loss mismatch");
                Console.WriteLine($"r{rank} t={n}/256 loss {loss:G15}");
            }
        }
    }

    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args is ["--verify"])
        {
            VerifySaved();
            return;
        }
        Check(args.Length == 0, "Expected no arguments or --verify");
        var clock = Stopwatch.StartNew();
        Directory.CreateDirectory(Out);
        Controls();
        using var cp = JsonDocument.Parse(File.ReadAllBytes(Search + "/checkpoint.json"));
        foreach (int r in new[] { 46, 47 })
        {
            var end = Read($"{Search}/records/r{r}.json", r);
            var final = new Frame("final", end.Top[0]);
            var elites = cp.RootElement.GetProperty("Elites")[47 - r].Deserialize<Candidate[]>()!
                .Where(c => c != null).Select(c => new Frame("elite", c)).ToArray();
            Check(elites.Any(e => e.F.SequenceEqual(final.F)), "checkpoint mismatch");
            List<Frame> archive = [];
            for (int d = 77; d <= 116; d++)
            {
                string path = $"results/upgrade-{d}/restore/records/r{r}.json";
                if (d != 78)
                    archive.Add(new($"u{d}", Read(path, r).Top[0]));
            }
            var caps = new[] { 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072 }
                .Select(l => new Frame($"cap{l}", elites.Where(x => x.Ratio <= l).MinBy(x => x.C.Loss)!.C)).ToArray();
            var frames = archive.Concat(caps).Append(new("bounded", end.Bounded[0])).Append(final).ToArray();

            foreach (var x in frames)
                Record(x, final);
            var bounded = frames[^2];
            Run(archive.Append(final).ToArray(),
                caps.Where(x => x.C.Trace.Root.Id == bounded.C.Trace.Root.Id).Append(bounded).ToArray());
        }
        File.WriteAllLines(Out + "/snapshots.csv", Frames);
        File.WriteAllLines(Out + "/terms.csv", Terms);
        File.WriteAllLines(Out + "/fits.csv", Results);
        File.WriteAllLines(Out + "/coefficients.csv", Orders);
        File.WriteAllLines(Out + "/sweep.csv", Sweep);
        File.WriteAllLines(Out + "/exact.csv", CrossChecks);
        File.WriteAllLines(Out + "/group-path.csv", PathData);
        File.WriteAllLines(Out + "/predictions.csv", Predictions);
        File.WriteAllLines(Out + "/growth.csv", Growth);
        File.WriteAllLines(Out + "/products.csv", TensorFits);
        VerifySaved();
        Console.WriteLine(clock.Elapsed);
    }
}
