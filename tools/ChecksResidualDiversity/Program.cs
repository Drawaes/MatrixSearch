using System.Text.Json;
using static RankGpu;
using static RankGpu.LiveState;

internal static unsafe class ResidualDiversityChecks
{
    private static void Main(string[] args)
    {
        Synthetic();
        foreach (string file in args)
        {
            using var stream = File.OpenRead(file);
            using var doc = JsonDocument.Parse(stream);
            foreach (var element in doc.RootElement.GetProperty("Live").GetProperty("Portfolios").EnumerateArray())
                Replay(element.Deserialize<LiveState.Portfolio>()!);
        }
    }

    private static void Check(bool ok, string reason)
    {
        if (!ok)
            throw new InvalidDataException(reason);
    }

    private static Candidate Sample(int shift, double delta)
    {
        var support = Enumerable.Range(0, 4096).Where(i => NegativeTarget[i] != 0).ToArray();
        var f = new double[47 * Width];
        for (int i = 0; i < 47; i++)
        {
            int k = support[(i + shift) % 64];
            f[i * Width + k / 256] = 1;
            f[i * Width + 16 + k / 16 % 16] = 1;
            f[i * Width + 32 + k % 16] = i == 0 ? 1 + delta : 1;
        }
        return new(47, 0, 0, 0, 0, "random", Loss(f), f);
    }

    public static void Synthetic()
    {
        var anchor = Sample(0, 0);
        var different = Link(Sample(17, .2), anchor, "test");
        Check(Alignment([1, 0], [-1, 0]) == 1 && Alignment([], []) == 1, "sign or zero");
        Check(Alignment(Direction(anchor), Direction(different)) < .05, "different residuals");
        var p = new Portfolio();
        for (int i = 0; i < PoolSize; i++)
            p.Admit(Sample(0, i * .001), []);
        Check(p.Entries.Count == PoolSize, "fill");
        foreach (var e in p.Entries)
            e.Visits = 1;
        p.Selected = 30;
        var protectedKey = p.Entries[^1].Key;
        p.ActivePaths = [p.Entries[^2].Key, p.Entries[^3].Key];
        p.Admit(Sample(0, .03), []);
        Check(p.Evicted == 0, "near copy");
        p.Admit(different, [protectedKey]);
        Check(p.Diversity.Replacements == 1 && p.Entries.Count == PoolSize &&
            p.ActivePaths.Append(protectedKey).All(k => p.Entries.Any(e => e.Key == k)), "protected eviction");
        p.Entries[^1].Visits = 3;
        Check(p.Choose().Key == Id(anchor) && p.Choose().Key == Id(different) &&
            p.Diversity.SecondPaths == 1 && p.DiverseParent() == different, "second lane");
        for (int i = 0; i < 10; i++)
            p.Admit(Sample(0, .04 + i * .001), []);
        Check(p.Diversity.Probes == 6, "probe budget");
        Replay(p);
    }

    public static void Replay(Portfolio p)
    {
        Check(p.Entries.Count is >= 3 and <= PoolSize, "capacity");
        foreach (var e in p.Entries)
        {
            Check(Math.Abs(Loss(e.Parent.Factors) - e.Parent.Loss) < 1e-8 * (1 + e.Parent.Loss), "loss");
            Check(e.Residual.Length == 4096 && Alignment(e.Residual, e.Residual) > .999999, "unit residual");
        }
        p.Selected = 30;
        var anchor = p.Entries.MinBy(e => e.Parent.Loss)!.Parent;
        string[] keys = new string[15];
        for (int i = 0; i < 15; i++)
        {
            var f = anchor.Factors.Select(x => x * (1 - .00001 * (i + 1))).ToArray();
            var c = anchor with { Factors = f, Loss = Loss(f) };
            p.Admit(c, [Id(c)]);
            keys[i] = p.Choose().Key;
            if (i == 6)
            {
                string json = JsonSerializer.Serialize(p);
                Check(!json.Contains("\"Residual\":"), "cached vector persisted");
                p = JsonSerializer.Deserialize<Portfolio>(json)!;
            }
            if (i % 5 == 4)
                Check(keys[i] != keys[0] && keys[i] != keys[1], "exploration");
            else
                Check(keys[i] == keys[i % 5 % 2], "continuation");
        }
        Check(keys[0] != keys[1] && p.Entries.Count <= PoolSize, "paths");
        Console.WriteLine($"rank={anchor.Rank} paths={p.Entries.Count} {JsonSerializer.Serialize(p.Diversity)}");
    }
}
