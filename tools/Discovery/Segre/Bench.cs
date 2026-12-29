using System.Diagnostics;
using System.Text.Json;

partial class Search
{
    static readonly List<object> Results = [];
    void Log(string name, object result)
    {
        var row = new { p, name, result };
        Console.WriteLine(JsonSerializer.Serialize(row));
        Results.Add(row);
    }
    void PilotRun()
    {
        var x = Pilot(p);
        var other = Pilot(p == 5 ? 101 : 5);
        Require(x.Zip(other).All(t => Pair(t.First).SequenceEqual(Pair(t.Second))));
        var target = Target();
        var (m, c) = Project(x, target);
        Require(m.Length == 48);
        var timer = Stopwatch.StartNew();
        var completed = Classify(x);
        double matchMs = timer.Elapsed.TotalMilliseconds;
        var d = new List<int>();
        var boxes = new List<string>();
        timer.Restart();
        var y = x;
        for (int i = 0; i < 3; i++, y = Turn(y))
        {
            d.Add(Project(y, target).span.Length - 47);
            boxes.Add(Histogram(Boxes(y).ToArray()));
        }
        var boxMs = timer.Elapsed.TotalMilliseconds;
        timer.Restart();
        var circ = Circuits(c).ToArray();
        double circuitMs = timer.Elapsed.TotalMilliseconds;
        var catalog = completed.Select(Pair).ToArray();
        timer.Restart();
        var all = circ.Select(k => End(x, target, k, 0, catalog).result).ToArray();
        double fullMs = timer.Elapsed.TotalMilliseconds;
        timer.Restart();
        var sparse = circ.Select(k => End(x, target, k, 4).result).ToArray();
        Require(all.All(v => !v.Hit) && sparse.Zip(all).All(t => t.First.Gained <= t.Second.Gained));
        Log("pilot", new { errors = Diff(Evaluate(x), target), d, boxes, matchMs, boxMs, circuitMs, all, fullMs, sparse, sparseMs = timer.Elapsed.TotalMilliseconds });
    }
    static void Main(string[] args)
    {
        if (args.Contains("--binary"))
        { new Search(2).Corpus(); return; }
        if (!args.Contains("--pilot"))
            foreach (int p in new[] { 5, 101 })
            { var f = new Search(p); f.CircuitControls(); f.CycleControl(); foreach (int k in new[] { 3, 4, 5, 6 }) f.BoxControl(k); }
        if (args.Contains("--controls"))
            return;
        foreach (int p in new[] { 5, 101 })
            new Search(p).PilotRun();
        if (args.Contains("--pilot"))
            return;
        new Search(3).CycleControl();
        foreach (int p in new[] { 2, 3, 5, 101 })
        { var f = new Search(p); f.Corpus(); if (p > 2) f.ReferenceRun(); }
        Save("runs", Results);
    }
}
