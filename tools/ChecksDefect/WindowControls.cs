using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void WindowControls()
        {
            foreach (int p in new[] { 3, 5 })
            {
                var reference = new byte[64 * Width];
                int term = 0;
                foreach (int item in Sparse(Formulas.Target(4)))
                {
                    for (int axis = 0; axis < 3; axis++)
                        reference[term + axis * 16 + ((item >> (16 - 4 * axis)) & 15)] = 1;
                    term += Width;
                }
                var rng = new Random(133 + p);
                var output = new byte[reference.Length];
                for (int axis = 0; axis < 3; axis++)
                {
                    int[] legs = Enumerable.Range(0, WindowSize).Select(h => h * Width + 16 * axis).ToArray();
                    var damaged = (byte[])reference.Clone();
                    foreach (int leg in legs)
                    {
                        int start = damaged.AsSpan(leg, 16).IndexOf((byte)1);
                        damaged[leg + (start + 1) % 16] = 1;
                        damaged[leg + (start + 2) % 16] = (byte)(p - 1);
                    }
                    var parent = Inspect(damaged, 2 * WindowSize, [], p);
                    Require(SolveWindow(damaged, parent.Support, parent.Support.AsSpan(0, 2), legs, p, output, rng,
                        out var rest) && rest.Length == 0 && output.SequenceEqual(reference), "full window planted repair");
                    Require(FieldResidual(Expand(output), p).All(x => x == 0), "planted window identity");
                    // No selected product sees (15,15,15) in the fixed legs.
                    int[] inconsistent = [.. parent.Support, (4095 << 8) | 1];
                    Require(SolveWindow(damaged, inconsistent, parent.Support.AsSpan(0, 2), legs, p, output, rng,
                        out rest) && rest.Length == 1 && rest[0] == inconsistent[^1], "window falsely closed");
                    Require(!SolveWindow(damaged, inconsistent, inconsistent.AsSpan(inconsistent.Length - 2),
                        legs, p, output, rng, out _), "invisible mandatory row accepted");
                }
                // A redundant product can be removed by the exact solve.
                // The submitted identity must still have all requested slots.
                byte[] extra = [.. reference, .. new byte[Width]];
                extra[^Width] = extra[^47] = extra[^31] = extra[^15] = 1;
                var redundant = Inspect(extra, 2, [], p);
                var filled = new byte[extra.Length];
                Require(SolveWindow(extra, redundant.Support, redundant.Support, [reference.Length], p, filled,
                    rng, out var remaining) && remaining.Length == 0 && HasProducts(Expand(filled)) &&
                    FieldResidual(Expand(filled), p).All(x => x == 0), "empty closure product");
                var hidden = (byte[])reference.Clone();
                hidden[0] = hidden[16] = 0;
                hidden[1] = hidden[17] = 1;
                var source = Inspect(hidden, 2, [], p);
                int found = 0;
                for (int i = 0; i < 16; i++)
                {
                    if (!RepairWindow(source, p, output, rng, out var residual, out bool bridged)) continue;
                    var actual = FieldResidual(Expand(output), p);
                    Require(bridged && HasProducts(Expand(output)) && source.Support.All(x => actual[x >> 8] == 0) &&
                        residual.SequenceEqual(Sparse(actual)), "invisible window prediction");
                    found++;
                }
                Require(found > 0, "no invisible pivot opened");
            }
            Console.WriteLine("Six 32-equation window closures, inconsistent rows and nonlinear pivot checks passed.");
        }

        private static void WindowBenchmark(string file)
        {
            var d = JsonSerializer.Deserialize<LiveDefect>(File.ReadAllBytes(file))!;
            foreach (var s in d.Pools.Where(s => s.Rank == 47 && s.P is 3 or 5))
            {
                s.Pending.Clear();
                var parents = s.Archive.Where(e => !e.Trap && e.Errors == 2).ToArray();
                Require(parents.Length > 0, "two-error fixture needed");
                var dst = new byte[s.Rank * Width];
                var rng = new Random(1009 + s.P);
                var costs = new List<double>();
                var losses = new List<int>();
                var nontrivial = new List<int>();
                int opened = 0;
                for (int i = 0; i < 128; i++)
                {
                    var parent = parents[i % parents.Length];
                    long start = Stopwatch.GetTimestamp();
                    bool ok = RepairWindow(parent, s.P, dst, rng, out var residual, out bool bridge);
                    costs.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                    if (bridge) opened++;
                    if (!ok) continue;
                    int[] f = Expand(dst);
                    int[] actual = FieldResidual(f, s.P);
                    Require(HasProducts(f) && f.All(v => v < s.P) && residual.SequenceEqual(Sparse(actual)) &&
                        parent.Support.All(x => actual[x >> 8] == 0), "window mismatch on saved parent");
                    losses.Add(residual.Length);
                    var check = Inspect(dst, residual.Length, [], s.P);
                    if (!check.Trap) nontrivial.Add(residual.Length);
                }
                Require(nontrivial.Count > 0, "no usable windows");
                // Include the standard generation mixture and four workers.
                var times = new List<double>();
                for (int i = -1; i < 9; i++)
                {
                    long start = Stopwatch.GetTimestamp();
                    d.Prepare(s, 8192, new Random(71 + i));
                    if (i >= 0) times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                }
                var oracle = Clone(d);
                d.Prefetch(s.P, 47, 2026, 128);
                d.DrainProducer();
                SameState(oracle, d, "speculative window credit");
                try
                {
                    d.RunStep(s.P, 47, 2027, 128, (bank, count) =>
                    {
                        d.ScoreCpu(bank, count, false);
                        d.scores[3 * count - 1] += 32;
                        return 1;
                    });
                    d.FinishSelection();
                    throw new InvalidDataException("failed window committed");
                }
                catch (InvalidDataException ex) when (ex.Message.Contains("Inconsistent")) { }
                SameState(oracle, d, "window rollback");
                for (int i = 0; i < 4; i++)
                {
                    d.Prefetch(s.P, 47, 142 + i, 128);
                    d.CpuStep(s.P, 47, 1000 + i, 128);
                    oracle.ReferenceStep(s.P, 47, 142 + i, 128);
                    SameState(oracle, d, "window resume");
                }
                Require(s.WindowTrials > 0 && s.WindowScored > 0 && BestNontrivial(s) <= 2, "inactive window selection");
                Console.WriteLine($"F{s.P}/47 {parents.Length} parents, bridges {opened}/128, simultaneous {losses.Count}, " +
                    $"nontrivial {nontrivial.Count}, best/median nontrivial errors {nontrivial.Min()}/{nontrivial.Order().ElementAt(nontrivial.Count / 2)}, " +
                    $"median window {costs.Order().ElementAt(64):F3} ms, 8192 prepare {times.Order().ElementAt(4):F3} ms, " +
                    $"pipeline trials {s.WindowTrials}, unique {s.WindowScored}, kept {s.WindowKept}, exact {s.WindowExact}");
            }
        }
    }
}
