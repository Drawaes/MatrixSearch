using System.Diagnostics;
using System.Text.Json;

Verify.Controls();
if (args is ["control"]) return;
if (args is ["cycle", var input, var output])
{
    Replay.Cycle(input, output);
    return;
}
if (args is ["replay", var held, var seed, var directory])
{
    Replay.Run(held, int.Parse(seed), directory);
    return;
}
if (args.Length is < 1 or > 2) throw new ArgumentException("Specify a new output directory and optional fold count");
string folder = args[0];
int folds = args.Length == 2 ? int.Parse(args[1]) : 5;
if (folds < 1 || folds > 99) throw new ArgumentOutOfRangeException(nameof(folds));
if (Directory.Exists(folder) && Directory.EnumerateFileSystemEntries(folder).Any())
    throw new IOException("Choose an empty output directory");
Directory.CreateDirectory(folder);
var stopwatch = Stopwatch.StartNew();
foreach (bool penalty in new[] { false, true })
{
    string mode = penalty ? "penalty" : "residual";
    Console.WriteLine($"Objective {mode}");
    var jobs = from fold in Enumerable.Range(0, folds) from rank in new[] { 47, 46 } select (rank, fold);
    var parts = new List<Experiment.Row>[folds * 2];
    var training = new List<string>[folds * 2];
    Parallel.ForEach(jobs, new ParallelOptions { MaxDegreeOfParallelism = 2 }, job =>
    {
        int index = 2 * job.fold + 47 - job.rank;
        var experiment = new Experiment(job.rank, job.fold, folder, penalty);
        parts[index] = experiment.Execute();
        training[index] = experiment.Training;
    });
    var rows = parts.SelectMany(p => p).ToArray();
    var trials = training.SelectMany(t => t).ToArray();
    File.WriteAllLines(Path.Combine(folder, $"{mode}-training.jsonl"), trials);
    File.WriteAllLines(Path.Combine(folder, $"{mode}-held.jsonl"), rows.Select(r => JsonSerializer.Serialize(r)));
    Summary.Write(folder, mode, penalty, rows, trials);
}
Console.WriteLine($"Total {stopwatch.Elapsed.TotalSeconds:F2}s");
