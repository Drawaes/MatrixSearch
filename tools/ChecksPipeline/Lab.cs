using System.Text.Json;
using System.Text.Json.Nodes;
using static RankGpu;
using static RankGpu.LiveState;

internal static unsafe partial class PipelineChecks
{
    public static void LabControl(string? path = null)
    {
        using var state = new LiveState();
        Candidate[][] population = [[], []];
        if (path != null)
        {
            using var file = File.OpenRead(path);
            using var doc = JsonDocument.Parse(file);
            var live = doc.RootElement.GetProperty("Live");
            state.Seeded = live.GetProperty("Seeded").GetBoolean();
            state.Leaders = live.GetProperty("Leaders").Deserialize<Candidate?[]>()!;
            state.Portfolios = live.GetProperty("Portfolios").Deserialize<Portfolio[]>()!;
            population[0] = doc.RootElement.GetProperty("Elites")[0].Deserialize<Candidate[]>()!;
        }
        var old = state.Leaders.ToArray();
        var champions = state.Portfolios[0].Champions.ToArray();
        double priorBest = population[0].FirstOrDefault()?.Loss ?? double.PositiveInfinity;
        state.SeedLab(population, 123);
        CheckPipeline(state.LabSeeded && state.Imported == 3 && population[0].All(c => ValidCandidate(c, 47)),
            "invalid rank-47 import");
        foreach (int cap in new[] { 3300, 3900, 4096 })
        {
            var trial = JsonNode.Parse(File.ReadAllBytes($"tools/Rank47/Lab/curve/trial-{cap}.json"))!;
            int index = Array.IndexOf(CrossingCaps, cap);
            var point = cap == 4096 ? state.Leaders[Caps.Length - 1] : state.Portfolios[0].Champions[index];
            var prior = cap == 4096 ? old[Caps.Length - 1] : champions[index];
            double expected = trial["error"]!.GetValue<double>();
            CheckPipeline(point != null && NormRatio(point.Factors) <= cap &&
                Math.Abs(Math.Sqrt(point.Loss) / 8 - Math.Min(expected, Math.Sqrt(prior?.Loss ?? double.PositiveInfinity) / 8)) < 1e-12 &&
                state.Parents(0, population[0]).Any(c => Id(c) == Id(point)), "missing Lab leader");
            if (cap == 4096)
                CheckPipeline(population[0][0].Loss <= priorBest &&
                Math.Sqrt(population[0][0].Loss) / 8 <= expected + 1e-12, "Lab population selection");
            Console.WriteLine($"rank=47 cap={cap} relative={Math.Sqrt(point!.Loss) / 8:G12} origin={point.Trace?.Root.Operation}");
            trial["error"] = expected * 2;
            try
            {
                LabCandidate(JsonSerializer.SerializeToElement(trial), cap, 0);
                throw new Exception("corrupt Lab error accepted");
            }
            catch (InvalidDataException) { }
        }
        CheckPipeline(state.Leaders.Skip(Caps.Length).SequenceEqual(old.Skip(Caps.Length)) &&
            population[1].Length == 0, "rank-46 population changed");
        using var restored = state.Freeze();
        var before = population[0];
        restored.SeedLab(population, 456);
        CheckPipeline(restored.Imported == 3 && population[0] == before, "repeated Lab import");
    }
}
