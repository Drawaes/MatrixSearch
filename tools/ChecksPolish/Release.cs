using System.Text.Json;
using static RankGpu;

internal static unsafe partial class PolishChecks
{
    private static (ReleasePlan Plan, LiveTemplate Basis) Plan(this LiveTemplate template, double[] parent, int stage, ulong mask = 0)
    {
        var plan = template.SelectRelease(parent, stage, mask);
        return (plan, template.Relax(plan.Free));
    }

    private static void CheckPhase()
    {
        // (2i, -3, i/6) has unit product. Alignment must remove all
        // three rescalings, including the phase on the output leg.
        double[] parent = new double[48], re = new double[48], im = new double[48];
        parent[3] = 1;
        parent[18] = -2;
        parent[34] = 3;
        im[3] = 2;
        re[18] = 6;
        im[34] = .5;
        LiveTemplate.RealProposal(parent, re, im, 1);
        for (int i = 0; i < 48; i++)
            Close(parent[i], re[i], "phase alignment");
    }

    private static void CheckSeeds(this LiveTemplate template, double[] parent, bool[] free)
    {
        int n = template.Rank * 48;
        var re = new double[3 * n];
        var im = Enumerable.Repeat(double.NaN, n).ToArray();
        template.SeedRelease(parent, 42, free, re, im);
        for (int t = 0; t < template.Rank; t++)
        {
            double energy = Square(im.AsSpan(t * 48, 48));
            if (!double.IsFinite(energy) || (energy > 0) != free[t])
                throw new Exception("Complex seed support");
        }
    }

    // Recover the catalog's partition independently of the serialized basis.
    // Alternate exports choose the largest of 64 sampled feasible layouts.
    private static int[] CatalogSizes(string label, int rank)
    {
        const string root = "results/discovery-audit/GpuCatalog";
        bool alternate = label.Contains("Alt-");
        string primary = label.Replace("Alt-", "-");
        using var file = JsonDocument.Parse(File.ReadAllBytes($"{root}/{primary}.json"));
        using var catalog = JsonDocument.Parse(File.ReadAllBytes($"{root}/{primary[..^3]}.json"));
        var g = catalog.RootElement;
        var sizes = g.GetProperty("Sizes").Deserialize<int[]>()!;
        var types = g.GetProperty("types").EnumerateArray().Select(t =>
            (Size: t.GetProperty("Size").GetInt32(), Dim: t.GetProperty("Dim").GetInt32())).ToArray();
        int[] ids = file.RootElement.GetProperty("ids").Deserialize<int[]>()!;
        if (alternate)
        {
            var layouts = g.GetProperty("Layouts").GetProperty(rank.ToString()).Deserialize<int[][]>()!;
            int[] Sample(int i)
            {
                var rng = new Random(rank * 1000 + i);
                var layout = layouts[i * layouts.Length / 64];
                List<int> result = [];
                for (int j = 0; j < sizes.Length; j++)
                {
                    var choices = Enumerable.Range(0, types.Length).Where(t => types[t].Size == sizes[j]).ToArray();
                    for (int k = 0; k < layout[j]; k++)
                        result.Add(choices[rng.Next(choices.Length)]);
                }
                return result.ToArray();
            }
            ids = Enumerable.Range(0, 64).Select(Sample).Where(x => !x.Order().SequenceEqual(ids.Order()))
                .MaxBy(x => x.Sum(id => types[id].Dim))!;
        }
        return ids.Select(i => types[i].Size).ToArray();
    }

    private static void CheckRelease(string[] labels)
    {
        CheckPhase();
        // One residual entry couples exactly the factors matching its indices.
        double[] term = new double[48], e = new double[4096];
        term[3] = 2;
        term[16 + 4] = -7;
        term[32 + 5] = .5;
        e[3 * 256 + 4 * 16 + 5] = 2;
        Close(12, LiveTemplate.Sensitivity(term, e), "residual contraction");
        e[3 * 256 + 4 * 16 + 5] = 0;
        e[0] = 2;
        Close(0, LiveTemplate.Sensitivity(term, e), "orthogonal residual");
        var rng = new Random(52);
        int layouts = 0, minGroups = int.MaxValue, gradients = 0;
        foreach (string path in Directory.EnumerateFiles("tools/Discovery/GpuCatalog/templates", "*.br").Order())
        {
            string label = Path.GetFileNameWithoutExtension(path);
            int rank = int.Parse(label[^2..]);
            var template = LiveTemplate.Read(label, rank);
            var groups = template.ProductOrbits();
            minGroups = Math.Min(minGroups, groups.Length);
            if (!groups.Select(g => g.Length).SequenceEqual(CatalogSizes(label, rank)) ||
                !groups.SelectMany(g => g).SequenceEqual(Enumerable.Range(0, rank)))
                throw new Exception($"Wrong product orbits {label}");
            double[] probe = Enumerable.Range(0, rank * 48).Select(_ => rng.NextDouble() - .5).ToArray();
            var projected = Project(probe, template);
            bool[] previous = new bool[rank];
            ulong mask = 0;
            var current = (double[])template.Seed.Clone();
            int dim = template.Dim;
            for (int stage = 1; stage <= 3; stage++)
            {
                var (plan, basis) = template.Plan(current, stage, mask);
                if (stage > 1 && template.Plan(current, stage).Plan.Decision != plan.Decision)
                    throw new Exception("Legacy orbit inference disagrees with checkpoint");
                var restored = JsonSerializer.Deserialize<ReleaseDecision>(JsonSerializer.SerializeToUtf8Bytes(plan.Decision))!;
                if (restored != plan.Decision || (restored.FreeMask & mask) != mask)
                    throw new Exception("Release checkpoint");
                mask = restored.FreeMask;
                if (restored.CapturedShare.HasValue)
                    gradients++;
                CheckDirection(current, template, basis, previous, plan);
                var free = plan.Free;
                template.CheckSeeds(current, free);
                if (free.All(b => b) || basis.Dim <= dim || groups.Any(g => g.Any(t => free[t] != free[g[0]])))
                    throw new Exception($"Incomplete orbit release {label} stage {stage}");
                var actual = Project(probe, basis);
                for (int i = 0; i < current.Length; i++)
                {
                    if (previous[i / 48] && !free[i / 48])
                        throw new Exception("Re-constrained a released orbit");
                    Close(free[i / 48] ? probe[i] : projected[i], actual[i], "relaxed projector");
                    if (free[i / 48])
                        current[i] = probe[i];
                }
                dim = basis.Dim;
                previous = free;
            }
            layouts++;
        }
        Console.WriteLine($"Verified {layouts} catalog partitions and {3 * layouts} release bases, minimum {minGroups} orbits, {gradients} gradient selections.");
        if (layouts == 0)
            throw new Exception("No templates");
        CheckAdaptive();
        if (labels is ["--cpu"])
            return;
        if (labels.Length == 0)
            labels = ["SkewS3-47", "Cycle-47", "S4-46", "SplitS3Alt-46"];
        foreach (string label in labels)
        {
            int rank = int.Parse(label[^2..]);
            var template = LiveTemplate.Read(label, rank);
            var parent = template.Search(template.Seed, 123).Best;
            double initial = Loss(parent);
            int broken = 0;
            ulong mask = 0;
            for (int stage = 1; stage <= 3; stage++)
            {
                template = LiveTemplate.Read(label, rank);
                var (plan, basis) = template.Plan(parent, stage, mask);
                var free = plan.Free;
                var copy = (double[])parent.Clone();
                var (x, ms) = template.ReleaseTracked(parent, 705 + stage, stage, mask, out var decision);
                if (decision != plan.Decision || (decision.FreeMask & mask) != mask)
                    throw new Exception("Inconsistent release");
                mask = decision.FreeMask;
                double before = Loss(parent), after = Loss(x), norm = NormRatio(x);
                if (!copy.SequenceEqual(parent) || !(ms > 0 && double.IsFinite(ms) && after <= before + 1e-9 && norm <= 4096))
                    throw new Exception($"{label} failed at stage {stage}");
                var strict = Project(x, template);
                var relaxed = Project(x, basis);
                broken = 0;
                foreach (var group in template.ProductOrbits())
                {
                    bool drift = false;
                    foreach (int t in group)
                        for (int j = 48 * t; j < 48 * t + 48; j++)
                        {
                            Close(relaxed[j], x[j], "released membership");
                            if (!free[t])
                                Close(strict[j], x[j], "retained symmetry");
                            if (Math.Abs(strict[j] - x[j]) > 1e-7 * (1 + Math.Abs(x[j])))
                                drift = true;
                        }
                    if (drift)
                        broken++;
                }
                Console.WriteLine($"{label} stage={stage} dim={basis.Dim} free={free.Count(x => x)} broken={broken} added={decision.AddedOrbits} blocked={decision.BlockedNorm:G5} captured={decision.CapturedShare?.ToString("P2") ?? "curvature"} SSE={before:G10}->{after:G10} norm={norm:F4} ms={ms:F2}");
                parent = JsonSerializer.Deserialize<double[]>(JsonSerializer.SerializeToUtf8Bytes(x))!;
            }
            if (broken == 0 || Loss(parent) >= initial)
                throw new Exception($"{label} did not escape the template");
        }
    }
}
