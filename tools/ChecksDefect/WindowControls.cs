using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void WindowControls()
        {
            foreach (int p in new[] { 3, 5, 7 })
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
                ConflictControls(reference, p);
                if (p == 7)
                {
                    var coupled = (byte[])reference.Clone();
                    coupled[15] = coupled[16+10] = 1;
                    var start = Inspect(coupled, 3, [], p);
                    var repair = Nonlinear(new Population(7,64), start, new Random(111));
                    Require(repair is { Errors: 0 } && FieldResidual(Expand(repair.Factors),7).All(x => x == 0),
                        "nonlinear planted repair");
                }
                // Coordinate 15, delta 6 used to overrun the F5 vote table.
                var trial = (byte[])reference.Clone();
                trial[15] = 1;
                var spill = new int[SupportLimit+256];
                var errors = Inspect(trial, 1, [], p);
                errors.Support.CopyTo(spill, 0);
                Require(Tighten(trial, spill, 1, [], p) == 0 && trial.SequenceEqual(reference),
                    "last-fibre tightening");
                foreach(int width in Widths)
                for (int axis = 0; axis < 3; axis++)
                {
                    var windowRandom = width==16 ? rng : new Random(73*width+axis);
                    int[] legs = Enumerable.Range(0, width).Select(h => h * Width + 16 * axis).ToArray();
                    var damaged = (byte[])reference.Clone();
                    foreach (int leg in legs)
                    {
                        int start = damaged.AsSpan(leg, 16).IndexOf((byte)1);
                        damaged[leg + (start + 1) % 16] = 1;
                        damaged[leg + (start + 2) % 16] = (byte)(p - 1);
                    }
                    var parent = Inspect(damaged, 2 * width, [], p);
                    Require(!Screen(parent,p,(1UL<<width)-1,out _), "cut discarded planted repair");
                    Require(SolveWindow(damaged, parent.Support, parent.Support.AsSpan(0, 2), legs, p, output, windowRandom,
                        out var rest) && rest.Length == 0 && output.SequenceEqual(reference), "full window planted repair");
                    Require(FieldResidual(Expand(output), p).All(x => x == 0), "planted window identity");
                    // No selected product sees (15,15,15) in the fixed legs.
                    int[] inconsistent = [.. parent.Support, (4095 << 8) | 1];
                    Require(SolveWindow(damaged, inconsistent, parent.Support.AsSpan(0, 2), legs, p, output, windowRandom,
                        out rest) && rest.Length == 1 && rest[0] == inconsistent[^1], "window falsely closed");
                    Require(!SolveWindow(damaged, inconsistent, inconsistent.AsSpan(inconsistent.Length - 2),
                        legs, p, output, windowRandom, out _), "invisible mandatory row accepted");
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
                    if (!RepairWindow(source, p, output, rng, out var residual, out var repair)) continue;
                    var actual = FieldResidual(Expand(output), p);
                    Require(repair.Bridged && HasProducts(Expand(output)) && source.Support.All(x => actual[x >> 8] == 0) &&
                        residual.SequenceEqual(Sparse(actual)), "invisible window prediction");
                    found++;
                }
                Require(found > 0, "no invisible pivot opened");
            }
            Console.WriteLine("Window closures, conflict witnesses, adaptive exchanges and nonlinear pivot checks passed.");
        }

        private static void ConflictControls(byte[] reference, int p)
        {
            // Split the first contribution across two products sharing C.
            // Dropping the second A correction leaves a mandatory edit
            // coupled to an initially correct row with opposite RHS.
            int other = Enumerable.Range(1, 63).First(i => reference[i * Width + 32] != 0) * Width;
            int b = reference.AsSpan(other + 16, 16).IndexOf((byte)1);
            byte[] f = [.. reference];
            f[16 + b] = f[15] = 1;
            f[other] = f[other + 15] = (byte)(p - 1);
            var parent = Inspect(f, 1, [], p);
            var legs = Enumerable.Range(0, 17).Select(i => i * Width).Where(i => i != other).Take(16).ToArray();
            var dst = new byte[f.Length];
            var rng = new Random(231);
            Require(SolveWindow(f, parent.Support, parent.Support, legs, p, dst, rng, out var spill, true)
                && spill.Length == 1 && spill.SequenceEqual(Sparse(FieldResidual(Expand(dst), p))), "collateral row lost");
            var w = windowWorkspace!;
            Require(w.Conflicts == 1 && w.Sizes[0] == 2 && w.Breaks(f.AsSpan(other, Width), 0, p) == 1 &&
                legs.All(i => w.Breaks(f.AsSpan(i, Width), 0, p) == 0), "invalid conflict projection");
            var stats = new WindowStats();
            Require(RefineWindow(f, parent.Support, parent.Support, legs, p, dst, rng, 3, ref stats, out var rest)
                && stats.Passes == 2 && stats.Exchanges > 0 && legs.Contains(other) && rest.Length == 0
                && HasProducts(Expand(dst)) && FieldResidual(Expand(dst), p).All(x => x == 0), "exchange failed to close");

            // Mixed axes, dependent pivots and non-unit coefficients.
            // Independently check y A = 0 and y b != 0 on each learned row.
            var dense = new byte[16 * Width];
            for (int i = 0; i < dense.Length; i++) dense[i] = (byte)(rng.Next(4) == 0 ? rng.Next(1, p) : 0);
            for (int i = 0; i < legs.Length; i++) legs[i] = i * Width + 16 * (i % 3);
            int[] rhs = Enumerable.Range(0, 40).Select(i => ((i * 67) << 8) | rng.Next(1, p)).ToArray();
            SolveWindow(dense, rhs, [], legs, p, dst.AsSpan(0, dense.Length), rng, out _, true);
            Require(w.Conflicts > 0, "no mixed conflicts");
            for (int k = 0; k < w.Conflicts; k++)
            {
                int value = 0;
                foreach (int item in w.Witness.AsSpan((MaxVars+1) * k, w.Sizes[k]))
                    value += (item & 255) * w.Rhs[item >> 8];
                Require(value % p != 0, "consistent witness");
                foreach (int leg in legs)
                for (int x = 0; x < 16; x++)
                {
                    int sum = 0, axis = leg % Width / 16;
                    foreach (int item in w.Witness.AsSpan((MaxVars+1) * k, w.Sizes[k]))
                    {
                        int id = item >> 8, v = item & 255;
                        for (int a = 0; a < 3; a++)
                        {
                            int j = (id >> (8 - 4 * a)) & 15;
                            v *= a == axis ? (j == x ? 1 : 0) : dense[leg / Width * Width + 16 * a + j];
                        }
                        sum += v;
                    }
                    Require(sum % p == 0, "witness has nonzero column");
                }
            }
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
                var baseline = new List<int>();
                var singleCosts = new List<double>();
                int improved = 0, recovered = 0;
                int opened = 0, passes = 0, conflicts = 0, exchanges = 0, gains = 0;
                for (int i = 0; i < 128; i++)
                {
                    var parent = parents[i % parents.Length];
                    int seed = rng.Next();
                    long start = Stopwatch.GetTimestamp();
                    bool single = RepairWindow(parent, s.P, dst, new Random(seed), out var before, out _, passes: 1);
                    singleCosts.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                    if (single) baseline.Add(before.Length);
                    start = Stopwatch.GetTimestamp();
                    bool ok = RepairWindow(parent, s.P, dst, new Random(seed), out var residual, out var repair);
                    costs.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                    Require(!single || ok && residual.Length <= before.Length, "lost single-pass solution");
                    if (ok && !single) recovered++;
                    if (single && residual.Length < before.Length) improved++;
                    if (repair.Bridged) opened++;
                    passes += repair.Passes;
                    conflicts += repair.Conflicts;
                    exchanges += repair.Exchanges;
                    gains += repair.Gains;
                    if (!ok) continue;
                    int[] f = Expand(dst);
                    int[] actual = FieldResidual(f, s.P);
                    Require(HasProducts(f) && f.All(v => v < s.P) && residual.SequenceEqual(Sparse(actual)) &&
                        parent.Support.All(x => actual[x >> 8] == 0), "window mismatch on saved parent");
                    losses.Add(residual.Length);
                    var check = Inspect(dst, residual.Length, [], s.P);
                    if (!check.Trap) nontrivial.Add(residual.Length);
                }
                Require(nontrivial.Count > 0 && baseline.Count > 0, "no usable windows for comparison");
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
                long resumes = s.WindowResumes;
                for (int i = 0; i < 6; i++)
                {
                    d.Prefetch(s.P, 47, 142 + i, 128);
                    d.CpuStep(s.P, 47, 1000 + i, 128);
                    oracle.ReferenceStep(s.P, 47, 142 + i, 128);
                    SameState(oracle, d, "window resume");
                    if (s.Partial is { } saved)
                    {
                        Validate(saved.State, s.P);
                        Require(!saved.State.Trap && saved.Locked.All(x => saved.State.Support.All(y =>
                            x >> 8 != y >> 8)), "invalid retained partial");
                    }
                }
                Require(s.WindowTrials > 0 && s.WindowScored > 0 && BestNontrivial(s) <= 2 &&
                    s.WindowResumes > resumes && s.WindowExchanges > 0, "inactive window selection");
                Console.WriteLine($"F{s.P}/47 {parents.Length} parents, bridges {opened}/128, simultaneous {losses.Count}, " +
                    $"single pass {baseline.Count}, median {baseline.Order().ElementAt(baseline.Count / 2)} errors, " +
                    $"{singleCosts.Order().ElementAt(64):F3} ms, improved {improved}, recovered {recovered}, " +
                    $"nontrivial {nontrivial.Count}, best/median nontrivial errors {nontrivial.Min()}/{nontrivial.Order().ElementAt(nontrivial.Count / 2)}, " +
                    $"median window {costs.Order().ElementAt(64):F3} ms, 8192 prepare {times.Order().ElementAt(4):F3} ms, " +
                    $"passes {passes}, conflicts {conflicts}, exchanges {exchanges}, gains {gains}, " +
                    $"pipeline trials {s.WindowTrials}, resumes {s.WindowResumes - resumes}, unique {s.WindowScored}, kept {s.WindowKept}, exact {s.WindowExact}");
            }
        }
    }
}
