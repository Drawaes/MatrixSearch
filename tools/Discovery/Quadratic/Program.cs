using System.Diagnostics;

var dir = args[1];
Directory.CreateDirectory(dir);
if (args[0] == "screen") { Screen.Run(dir); return; }
int count = args.Length > 2 ? int.Parse(args[2]) : 64;
int steps = args.Length > 3 ? int.Parse(args[3]) : 256;
bool dyadic = args[0] == "dyadic";
bool explore = args[0] == "explore" || dyadic;
if (args[0] != "walk" && !explore) throw new ArgumentException();
using var log = new StreamWriter(Path.Combine(dir, "walk.csv")) { AutoFlush = true };
void Row(string s) { log.WriteLine(s); Console.WriteLine(s); }
Row("ring,start,seed,trials,steps,cap,flips,nonRealFlips,raises,merges,peakNonRealTerms,minTerms,changedAtOrBelowSeedHashes,seedRevisits,finishedAtOrBelowSeed,ms,aimedEdgeRaises,scaledFlips");
foreach (string ring in new[] { "Gaussian", "Eisenstein", "real" })
{
    Q.E = ring == "Eisenstein" ? 1 : 0;
    bool real = ring == "real";
    var basis = Tensor.Family(real ? Q.One : Q.Z);
    Tensor.Require(basis);
    if (!real)
    {
        Q.E ^= 1;
        if (Tensor.Check(basis))
            throw new Exception("field negative");
        Q.E ^= 1;
    }
    var broken = Tensor.Family(real ? Q.One : Q.Z);
    broken[0][0].V[0] += Q.Z;
    if (Tensor.Check(broken))
        throw new Exception("mutation negative");
    foreach (string name in new[] { "planted", "family", "square", "school" })
    {
        Leg[][] seed = name switch { "square" => Tensor.Square(), "school" => Tensor.School(), _ => basis };
        Tensor.Require(seed);
        int cap = name == "planted" ? 49 : name == "school" ? 64 : 54;
        int trials = name == "planted" ? 32 : count;
        int budget = name == "planted" ? 12 : steps;
        int id = 87130 + Array.IndexOf(new[] { "planted", "family", "square", "school" }, name);
        var w = new Walk(new Random(id), real, explore, dyadic);
        int recovered = 0;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < trials; i++)
        {
            var t = w.Run(seed, budget, cap, name == "planted");
            if (t.Length <= seed.Length)
                recovered++;
            if (t.Length <= 47)
            {
                Tensor.Save(Path.Combine(dir, $"{ring}-{name}-hit-{i}.json"), t);
                Console.WriteLine($"HIT {ring} {name} {t.Length} {i}");
            }
        }
        sw.Stop();
        if (name == "planted" && recovered == 0)
            throw new Exception("failed recovery");
        if (w.Sample != null)
            Tensor.Save(Path.Combine(dir, $"{ring}-{name}.json"), w.Sample);
        Row($"{ring},{name},{id},{trials},{budget},{cap},{w.Flips},{w.NonRealSteps},{w.Raises},{w.Merges},{w.PeakNonReal},{w.Low},{w.Fingerprints.Count},{w.Returns},{recovered},{sw.Elapsed.TotalMilliseconds:F2},{w.ExtraEdges},{w.Scaled}");
    }
}
