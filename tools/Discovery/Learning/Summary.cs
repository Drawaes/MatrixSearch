using System.Text.Json;
using Row = Experiment.Row;

internal static class Summary
{
    static void Require(bool ok)
    {
        if (!ok)
            throw new InvalidDataException("Experiment consistency check failed");
    }

    internal static void Write(string folder, string mode, bool penalty, Row[] rows, string[] trials)
    {
        var times = new Dictionary<(int, string), double>();
        int hits = rows.Sum(r => r.Hits);
        foreach (string line in trials)
        {
            using var doc = JsonDocument.Parse(line);
            var data = doc.RootElement;
            string method = data.GetProperty("method").GetString()!;
            int rank = data.GetProperty("rank").GetInt32();
            var key = (rank, method);
            times[key] = times.GetValueOrDefault(key) + data.GetProperty("trainSeconds").GetDouble();
            var history = data.GetProperty("history").EnumerateArray().ToArray();
            Require(history.Length == Experiment.Budget);
            hits += history.Sum(t => t.GetProperty("Hits").GetInt32());
            if (method == "uct")
            {
                var tree = data.GetProperty("tree");
                Require(tree.GetProperty("deepest").GetInt32() >= 2);
                Require(tree.GetProperty("visits").EnumerateArray().Sum(n => n.GetInt32()) == Experiment.Budget);
            }
            if (method == "q")
            {
                int transitions = data.GetProperty("q").EnumerateObject().Sum(state =>
                    state.Value.GetProperty("Visits").EnumerateArray().Sum(n => n.GetInt32()));
                Require(transitions == Experiment.Budget * Experiment.Train * Experiment.Phases);
            }
            else
                Require(history.MinBy(h => h.GetProperty("Score").GetDouble()).GetProperty("Plan").GetString()
                == data.GetProperty("selected").GetString());
        }
        Require(rows.Length == trials.Length * Experiment.Test);
        foreach (var paired in rows.GroupBy(r => r.Seed))
        {
            Require(paired.Select(r => r.Method).Distinct().Count() == 5 && paired.Count() == 5);
            Require(paired.Select(r => r.Initial).Distinct().Count() == 1);
            Require(paired.Key % 1000 >= 500);
        }

        Console.WriteLine($"{mode} verified hits {hits}, training episodes {trials.Length * Experiment.Train * Experiment.Budget}, held {rows.Length}");
        using var output = File.CreateText(Path.Combine(folder, $"{mode}-summary.csv"));
        output.WriteLine("rank,family,sweeps,method,n,gmError,meanError,minError,meanNormRatio,normAtMost24,gmScore,vsStaticError,vsRandomError,vsStaticScore,vsRandomScore,foldWinsStaticError,foldWinsRandomError,trainSecondsAllFamilies");
        foreach (int rank in new[] { 47, 46 })
            foreach (string family in new[] { "all", "dense", "square", "rational" })
                foreach (int sweeps in new[] { Experiment.Sweeps * Experiment.Phases, Experiment.Sweeps * Experiment.Phases + Experiment.Polish })
                {
                    var subset = rows.Where(r => r.Rank == rank && (family == "all" || r.Family == family)).ToArray();
                    Metrics End(Row r) => sweeps == Experiment.Sweeps * Experiment.Phases ? r.End : r.Polished;
                    var index = subset.ToDictionary(r => (r.Seed, r.Method));
                    foreach (var group in subset.GroupBy(r => r.Method).OrderBy(g => g.Key))
                    {
                        double Diff(Row r, string other, bool score) =>
                            Experiment.Log(End(r), score) - Experiment.Log(End(index[(r.Seed, other)]), score);
                        double Vs(string other, bool score) => Math.Exp(group.Average(r => Diff(r, other, score)));
                        int Wins(string other) => group.GroupBy(r => r.Fold).Count(g => g.Average(r => Diff(r, other, false)) < 0);
                        var values = group.Select(End).ToArray();
                        double Gm(bool score) => Math.Exp(values.Average(m => Experiment.Log(m, score)));
                        output.WriteLine(string.Join(",", rank, family, sweeps, group.Key, group.Count(),
                            Gm(false), values.Average(m => m.Error), values.Min(m => m.Error), values.Average(m => m.Ratio),
                            values.Count(m => m.Ratio <= 24), Gm(penalty), Vs("static", false), Vs("random", false),
                            Vs("static", penalty), Vs("random", penalty), Wins("static"), Wins("random"), times[(rank, group.Key)]));
                    }
                }
    }
}
