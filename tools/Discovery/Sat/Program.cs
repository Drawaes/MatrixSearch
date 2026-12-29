using System.Globalization;
using System.Text.Json;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
const string output = "results/discovery-audit/Sat/";
string[] methods = ["sat", "cp", "smt", "maxsat", "local"];
var templates = Instances.All().Concat(Instances.Residual("six", "F3Six.txt", 6))
    .Concat(Instances.Residual("two", "F3Two.txt", 2)).ToDictionary(t => t.Name);
if (args.Length < 2 || args[1].Length == 0 || args[1].Any(c => !char.IsAsciiLetterOrDigit(c) && c != '-'))
    throw new ArgumentException("run name [ms] [regex] [methods] [seed] or verify name");
string path = output + args[1];
if (args[0] == "inspect")
{
    var trial = File.ReadLines(path + ".jsonl").Select(s => JsonSerializer.Deserialize<Trial>(s)!)
        .Single(t => t.Name == args[2] && t.Method == args[3]);
    int[] x = trial.Factors!.Select(c => c == '-' ? -1 : c - '0').ToArray();
    if (Audit.Check(trial.Name, x, trial.P, true) != trial.Errors)
        throw new InvalidDataException();
    Console.WriteLine("Changed slots vs reference: " + x.Zip(templates[trial.Name].Start).Count(z => z.First != z.Second));
    return;
}
if (args[0] == "run")
{
    int budget = args.Length > 2 ? int.Parse(args[2]) : 800;
    string pattern = args.Length > 3 ? args[3] : "^(?!six-|two-)";
    var selected = args.Length > 4 ? args[4].Split(',') : methods;
    int seed = args.Length > 5 ? int.Parse(args[5]) : 47;
    if (budget <= 0 || selected.Distinct().Count() != selected.Length || selected.Except(methods.Append("repair").Append("pairs")).Any())
        throw new ArgumentException();
    var cases = templates.Values.Where(t => System.Text.RegularExpressions.Regex.IsMatch(t.Name, pattern)).ToArray();
    if (cases.Length == 0)
        throw new ArgumentException("No templates");
    Directory.CreateDirectory(output);
    using var writer = new StreamWriter(path + ".jsonl");
    var jobs = from t in cases from mode in selected select (t, mode);
    Parallel.ForEach(jobs, new ParallelOptions { MaxDegreeOfParallelism = 2 }, job =>
    {
        var (t, mode) = job;
        var answer = mode switch
        {
            "cp" => Solvers.Cp(t, budget),
            "local" => Local.Run(t, budget, seed),
            "repair" => Repair.Run(t, budget, seed),
            "pairs" => Repair.Run(t, budget, seed, true),
            _ => Solvers.Z3(t, budget, mode)
        };
        var x = answer.Values;
        int? errors = x == null ? null : t.Verify(x);
        if (answer.Status == "SAT" && errors != 0)
            throw new InvalidDataException($"False hit {t.Name} {mode}");
        string? witness = x == null ? null : new string(x.Select(v => v == -1 ? '-' : (char)('0' + v)).ToArray());
        var result = new Trial(t.Name, mode, t.P, t.Start.Length / 48, t.Mask.Count(v => v), t.Cells().Sum(r => r.Count),
            t.Verify(t.Start), budget, seed, answer.Status, errors, Math.Round(answer.Build, 3),
            Math.Round(answer.Solve, 3), answer.Sweeps, witness, answer.Attempts, answer.Solved);
        lock (writer)
        {
            writer.WriteLine(JsonSerializer.Serialize(result));
            writer.Flush();
            Console.WriteLine($"{t.Name} {mode} {answer.Status} {errors} {result.BuildMs}+{result.SolveMs}");
        }
    });
}
else if (args[0] != "verify")
    throw new ArgumentException();

var trials = File.ReadLines(path + ".jsonl").Select(line => JsonSerializer.Deserialize<Trial>(line)!).ToArray();
foreach (var g in trials.GroupBy(r => r.Name))
{
    var t = templates[g.Key];
    if (g.Select(r => r.Method).Distinct().Count() != g.Count())
        throw new InvalidDataException("Duplicate row");
    if (t.Verify(t.Start) == 0 && g.Any(r => r.Status == "UNSAT"))
        throw new InvalidDataException("False negative");
    if (g.Any(r => r.Status == "UNSAT") && g.Any(r => r.Errors == 0))
        throw new InvalidDataException("Contradiction");
    foreach (var r in g)
    {
        if (r.Rank * 48 != t.Start.Length || r.P != t.P || r.Slots != t.Mask.Count(v => v) ||
            r.Products != t.Cells().Sum(row => row.Count) || r.StartErrors != t.Verify(t.Start))
            throw new InvalidDataException("Template metadata mismatch");
        if (r.Status is "UNKNOWN" or "UNSAT")
        {
            if (r.Factors != null || r.Errors != null)
                throw new InvalidDataException();
            continue;
        }
        int[] factors = r.Factors!.Select(c => c == '-' ? -1 : c - '0').ToArray();
        int errors = t.Verify(factors);
        if (Audit.Check(r.Name, factors, t.P) != errors || errors != r.Errors || r.Status == "SAT" && errors != 0 ||
            r.Status == "OPT" && g.Any(q => q.Errors < errors || q.StartErrors < errors))
            throw new InvalidDataException(r.Name);
    }
}
using var summary = new StreamWriter(path + ".csv");
summary.WriteLine("Name,Method,P,Rank,Slots,Products,StartErrors,BudgetMs,LocalSeed,Status,Errors,BuildMs,SolveMs,Sweeps,Attempts,Solved");
foreach (var v in trials.OrderBy(r => r.Name).ThenBy(r => r.Method))
    summary.WriteLine($"{v.Name},{v.Method},{v.P},{v.Rank},{v.Slots},{v.Products},{v.StartErrors},{v.BudgetMs},{v.LocalSeed},{v.Status},{v.Errors},{v.BuildMs},{v.SolveMs},{v.Sweeps},{v.Attempts},{v.Solved}");
Console.WriteLine($"Verified {trials.Count(t => t.Factors != null)} candidate assignments, including {trials.Count(t => t.Errors == 0)} exact, across {trials.Length} trials.");

record Trial(string Name, string Method, int P, int Rank, int Slots, int Products, int StartErrors,
    int BudgetMs, int LocalSeed, string Status, int? Errors, double BuildMs, double SolveMs, long Sweeps, string? Factors, int Attempts = 0, int Solved = 0);





