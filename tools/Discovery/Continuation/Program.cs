using System.Diagnostics;
using System.Text.Json;
using static Tensor;

const string output = "results/discovery-audit/Continuation";
int stages = args.Length > 0 ? int.Parse(args[0]) : 8;
int steps = args.Length > 1 ? int.Parse(args[1]) : 8;
int cg = args.Length > 2 ? int.Parse(args[2]) : 32;
int settle = args.Length > 3 ? int.Parse(args[3]) : 0;
int moving = stages - settle;
bool tiers = args.Length == 5 && args[4] == "tiers";
if (args.Length > 4 && !tiers) throw new ArgumentException("Expected tiers");
int bits = tiers ? 32 : 20;
int[] grids = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64];
string folder = Path.Combine(output, $"s{stages}-i{steps}-cg{cg}" + (settle == 0 ? "" : $"-hold{settle}"));
if (tiers) folder += "-tiers";
if (moving < 2 || settle < 0 || steps < 2 || cg < 1) throw new ArgumentOutOfRangeException(nameof(args));
Directory.CreateDirectory(folder);
var cases = (tiers ? Inputs.Checkpoint(true) : Inputs.Cases()).ToArray();
var control = Inputs.Control();
Lm.Check(control);
var fixedPoint = new Admm(control, Array.ConvertAll(Inputs.Product(), v => v / 64.0));
if (Distance(fixedPoint.Step(0, false, false, false), control) > 1e-9)
    throw new ArithmeticException("Proximal fixed point");
foreach (var c in cases)
{
    var exact = Inputs.Nearby(c.Start, bits);
    double drift = Distance(Map(c.Start), exact);
    if (drift > 1e-8 || grids.Any(d => Inputs.Verify(Inputs.Quantize(c.Start, d), d, c.Goal)))
        throw new InvalidDataException();
    Console.WriteLine($"{c.Family} {c.Rank} {c.Seed} initial {Distance(exact, c.Target) / Norm(c.Target):G7} drift {drift:G4}");
}

string[] methods = ["prox", "l1", "box", "admm", "light-l1", "light-box", "light-admm", "direct", "ramp", "predict"];
var jobs = cases.SelectMany(c => methods.Select(m => (c, m))).ToArray();
var shuffle = new Random(101);
shuffle.Shuffle(jobs);
var rows = new Row[jobs.Length];
Parallel.For(0, jobs.Length, new ParallelOptions { MaxDegreeOfParallelism = 2 }, index =>
{
    var (c, m) = jobs[index];
    var row = Run(c, m);
    rows[index] = row;
    if (row.Hit != null && c.Family != "plant")
    {
        File.WriteAllText(Path.Combine(folder, $"hit-{c.Family}-{c.Rank}-{c.Seed}-{m}.json"), JsonSerializer.Serialize(row.Hit));
        Console.WriteLine($"Verified product! {c.Rank} {c.Family} {c.Seed} {m}");
    }
});
var sorted = rows.OrderBy(r => r.Case.Family).ThenBy(r => r.Case.Rank).ThenBy(r => r.Case.Seed).ThenBy(r => r.Method).ToArray();
File.WriteAllLines(Path.Combine(folder, "runs.csv"),
    new[] { "family,rank,seed,method,start,final,best,bestStage,initialNormRatio,normRatio,maxTerm,maxAbs,zeros,clipped,primal,dual,accepted,predicted,normalProducts,ms,exactDenominator" }.Concat(sorted.Select(r => r.Summary)));
File.WriteAllLines(Path.Combine(folder, "path.csv"),
    new[] { "family,rank,seed,method,stage,t,stageError,endError,normRatio,maxAbs,zeros,primal,dual" }.Concat(sorted.SelectMany(r => r.Trace)));
foreach (var g in sorted.Where(r => r.Hit != null).GroupBy(r => (r.Case.Family, r.Case.Rank)))
{
    var path = Path.Combine(folder, $"verified-{g.Key.Family}-{g.Key.Rank}.json");
    File.WriteAllText(path, JsonSerializer.Serialize(g.Select(r => r.Hit).DistinctBy(h => string.Join(',', h!.Numerators))));
    foreach (var hit in JsonSerializer.Deserialize<Hit[]>(File.ReadAllText(path))!)
        Independent.Check(hit, g.First().Case);
}
foreach (var g in sorted.Where(r => r.Case.Family != "plant").GroupBy(r => r.Case.Rank))
{
    var best = g.MinBy(r => r.Best)!;
    Independent.CheckError(best.Factors, best.Best);
    File.WriteAllText(Path.Combine(folder, $"best-{g.Key}.json"), JsonSerializer.Serialize(new
    {
        best.Case.Family,
        best.Case.Seed,
        best.Method,
        best.Best,
        best.BestStage,
        best.Factors
    }));
}
foreach (var g in sorted.GroupBy(r => (r.Case.Family, r.Method)))
{
    var values = g.Select(r => r.Final).Order().ToArray();
    double median = (values[values.Length / 2] + values[(values.Length - 1) / 2]) / 2;
    Console.WriteLine($"{g.Key} median {median:G5} mean ms {g.Average(r => r.Ms):F1} exact {g.Count(r => r.Hit != null)}/{g.Count()}");
}

Row Run(Trial c, string method)
{
    var start = Inputs.Nearby(c.Start, bits);
    var goal = c.Target;
    var x = c.Start;
    var denom = Norm(goal);
    double Ratio(double[] f) => Enumerable.Range(0, c.Rank).Sum(i => Weight(f, 48 * i)) / denom;
    double first = Distance(start, goal) / denom, best = first, final = first;
    int when = 0;
    double[] save = [.. x];
    List<string> trace = [];
    string key = $"{c.Family},{c.Rank},{c.Seed},{method}";
    bool path = method is "predict" or "ramp";
    var increment = goal.Zip(start, (a, b) => (a - b) / moving).ToArray();
    var timer = Stopwatch.StartNew();
    var kind = method.Replace("light-", "");
    var split = kind is "admm" or "l1" or "box" or "prox" ? new Admm(x, goal) : null;
    var lm = new Lm(c.Rank);
    for (int stage = 1; stage <= stages; stage++)
    {
        double t = path ? Math.Min(1, (double)stage / moving) : 1;
        var target = t == 1 ? goal : start.Zip(goal, (a, b) => a + t * (b - a)).ToArray();
        if (split != null)
        {
            for (int i = 0; i < steps * 2; i++)
                x = split.Step(Math.Min(1, ((stage - 1) * steps * 2 + i) / (double)(moving * steps * 2 - 1)),
                    kind is "l1" or "admm", kind is "box" or "admm", kind != method);
        }
        else
        {
            for (int i = 0; i < steps; i++)
                x = lm.Step(x, target, method == "predict" && stage <= moving && i == 0 ? increment : null, cg);
        }
        var value = Map(x);
        final = Distance(value, goal) / denom;
        if (!double.IsFinite(final) || split != null && x.Max(Math.Abs) > split.Bound)
            throw new ArithmeticException();
        if (final < best)
        {
            save = [.. x];
            best = final;
            when = stage;
        }
        trace.Add($"{key},{stage},{t:R},{Distance(value, target) / Norm(target):R},{final:R},{Ratio(x):R},{x.Max(Math.Abs):R},{x.Count(a => a == 0)},{split?.Primal:R},{split?.Dual:R}");
    }
    timer.Stop();
    Hit? hit = null;
    foreach (int d in grids)
    {
        var q = Inputs.Quantize(x, d);
        if (!Inputs.Verify(q, d, c.Goal))
            continue;
        hit = new(d, q);
        Independent.Check(hit, c);
        break;
    }
    double max = Enumerable.Range(0, c.Rank).Max(i => Weight(x, 48 * i));
    double ms = timer.Elapsed.TotalMilliseconds;
    string summary = $"{key},{first:R},{final:R},{best:R},{when},{Ratio(c.Start):R},{Ratio(x):R},{max:R},{x.Max(Math.Abs):R},{x.Count(a => a == 0)},{split?.Clipped},{split?.Primal:R},{split?.Dual:R},{lm.Accepted},{lm.Predicted},{lm.Products},{ms:F3},{hit?.Denominator}";
    return new(c, method, summary, trace, final, best, when, save, ms, hit);
}

internal record Hit(int Denominator, long[] Numerators);
internal record Row(Trial Case, string Method, string Summary, List<string> Trace, double Final, double Best, int BestStage, double[] Factors, double Ms, Hit? Hit);
