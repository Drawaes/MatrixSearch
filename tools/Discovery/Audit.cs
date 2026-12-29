#:property PublishAot=false
using System.Security.Cryptography;
using System.Text.Json;

const string campaign = "results/rank-5d-20261213-1410/search/";
using var status = JsonDocument.Parse(File.ReadAllBytes(campaign + "status.json"));
using var run = JsonDocument.Parse(File.ReadAllBytes(campaign + "campaign.json"));
var s = status.RootElement;
JsonElement[] Rows(JsonElement e, string k) => e.GetProperty(k).EnumerateArray().ToArray();
long Sum(IEnumerable<JsonElement> xs, string k) => xs.Sum(x => x.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt64() : 0);
var history = Rows(s, "allocation").Select(a => a.GetProperty("history")).ToArray();
var research = history.Select(h => h.GetProperty("research")).ToArray();
var flips = research.Select(h => h.GetProperty("groups").GetProperty("feasibility")).ToArray();
var core = s.GetProperty("coreSearch");
var arms = Rows(core, "arms");
var budget = Rows(s, "gpuBudget");
var fits = history.SelectMany(v => Rows(v, "orbitFits")).ToArray();
var fields = history.SelectMany(v => Rows(v, "orbitFields")).ToArray();
var pivots = Rows(core.GetProperty("pivotIdentity"), "Fields");
IEnumerable<object> Roots(string name) => Rows(s, name).Where(x => x.GetProperty("Rank").GetInt32() >= 44).Select(x => new
{
    rank = x.GetProperty("Rank"),
    round = x.GetProperty("Round"),
    root = x.GetProperty("Trace").GetProperty("Root"),
    relativeError = x.GetProperty("relativeError"),
    limit = x.TryGetProperty("limit", out var l) ? l.GetInt32() : 0,
    norm = x.TryGetProperty("ratio", out var v) ? v : x.TryGetProperty("normRatio", out var w) ? w : (JsonElement?)null
});
var files = Enumerable.Range(69, 49).Select(i => $"results/upgrade-{i}").Where(Directory.Exists)
    .SelectMany(d => Directory.EnumerateFiles(d, "*", SearchOption.AllDirectories))
    .Where(f => Path.GetExtension(f) is ".cs" or ".cu" or ".md").ToArray();
var inventory = files.GroupBy(Path.GetExtension).Select(g =>
{
    var nonBuild = g.Where(f => !f.Replace('\\', '/').Split('/').Any(d => d == "obj" || d == "bin")).ToArray();
    return new
    {
        g.Key,
        count = g.Count(),
        nonBuild = nonBuild.Length,
        uniqueBytes = nonBuild.Select(f => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(f)))).Distinct().Count()
    };
}).ToArray();
var proofFiles = Directory.EnumerateFiles("proofs", "*.zip").ToArray();
var report = new
{
    run = run.RootElement,
    rounds = s.GetProperty("completedRounds"),
    starts = s.GetProperty("totalStarts"),
    numerical = Roots("bestNumerical"),
    bounded = Roots("boundedCandidates"),
    tiers = Roots("normCandidates"),
    escalations = Sum(history, "Escalations"),
    reconstructionTrials = Sum(history, "ReconstructionTrials"),
    alternativeStarts = Sum(research, "AlternativeStarts"),
    eligible = Sum(research, "EligibleStarts"),
    refinements = Sum(research, "AlternativeRefinements"),
    overtakes = Sum(research, "AlternativeOvertakes"),
    successfulRoots = research.Sum(x => Rows(x, "SuccessfulRoots").Length),
    exactFlips = Sum(flips, "ExactFlips"),
    distinct48 = Sum(flips, "Distinct48"),
    same48 = Sum(pivots, "Same48"),
    changed48 = Sum(pivots, "Changed48"),
    endpoints = core.GetProperty("endpoints"),
    orbitFitBatches = Sum(fits, "Batches"),
    orbitFieldFlips = Sum(fields, "Flips"),
    binary = history.SelectMany(h => Rows(h, "fields")).Where(f => f.GetProperty("prime").GetInt32() == 2).ToArray(),
    coreHours = arms.Sum(a => a.GetProperty("Ms").GetDouble()) / 36e5,
    arms = arms.Select(a => new { name = a.GetProperty("Name"), hours = a.GetProperty("Ms").GetDouble() / 36e5, finalPercent = a.GetProperty("targetPercent") }),
    budgetHours = budget.Sum(a => a.GetProperty("milliseconds").GetDouble()) / 36e5,
    budget,
    inventory,
    proofs = proofFiles.Length,
    bytes = proofFiles.Sum(p => new FileInfo(p).Length)
};
Directory.CreateDirectory("results/discovery-audit");
File.WriteAllText("results/discovery-audit/audit.json", JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
