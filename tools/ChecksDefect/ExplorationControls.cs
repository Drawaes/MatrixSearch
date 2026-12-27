using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private sealed partial class Exploration
        {
            internal void Verify(int i, int[] residual)
            {
                var pick = choices[Slot(i)]!;
                Require(pick.Support.SequenceEqual(Sparse(residual)), "predicted exploration residual");
                int fixedCount = 0, reversed = 0;
                foreach (int x in pick.Parent.Support)
                {
                    int value = residual[x >> 8];
                    if (value == 0) fixedCount++;
                    if (value == prime - (x & 255)) reversed++;
                }
                if (pick.Route == Route.Solve) Require(fixedCount >= pick.Equations, "unmet constraints");
                if (pick.Route == Route.Window) Require(fixedCount >= 2 && pick.Locked.All(h => residual[h >> 8] == 0), "uncleared window anchors");
                if (pick.Route == Route.Reverse) Require(reversed >= pick.Equations, "unmet complementary constraints");
                if (pick.Route is Route.Cross or Route.Mix)
                    Require(fixedCount == pick.Equations, "cancellation count");
                if (pick.Route == Route.Climb)
                    Require(pick.Support.Length > pick.Parent.Errors && pick.Support.Length <= ceiling &&
                        pick.Support.Length <= pick.Parent.Errors + 8, "uphill budget");
            }
        }

        private static void PlantedCancellation(int p, int width)
        {
            // The schoolbook tensor gives independent, one-cell edit columns.
            var reference = new byte[64 * Width];
            int term = 0;
            foreach (int cell in Sparse(Formulas.Target(4)))
            {
                for (int a = 0; a < 3; a++) reference[term + 16 * a + ((cell >> (16 - 4 * a)) & 15)] = 1;
                term += Width;
            }
            var left = (byte[])reference.Clone();
            int[] edits = new int[width];
            for (int h = 0; h < width; h++)
            {
                edits[h] = Width * (5 * h) + 12 + h;
                left[edits[h]] = (byte)(1 + h % (p - 1));
            }
            var source = Inspect(left, width, [], p);
            int[] ids = source.Support.Select(x => x >> 8).ToArray();
            var right = new byte[left.Length];
            var rng = new Random(37);
            Require(SolveEdits(source, right, edits, ids[0], p, rng, out int errors, ids) &&
                errors == 0 && right.SequenceEqual(reference), "missed mandatory equations");
            Require(!SolveEdits(source, right, edits, ids[0], p, rng, out _, [ids[0], ids[0]]),
                "dependent constraint counted twice");
            Require(SolveEdits(source, right, edits, ids[0], p, rng, out errors, ids, true) &&
                errors == width, "opposite solve");
            var partner = Inspect(right, width, [], p);
            var output = new byte[left.Length];
            Require(Combine(source, partner, output, p, out int canceled, out int[] residual) &&
                canceled == width && residual.Length == 0 && output.SequenceEqual(reference) &&
                FieldResidual(Expand(output), p).All(x => x == 0), "incorrect affine cancellation");
            var incompatible = (byte[])right.Clone();
            incompatible[17] = 1;
            Require(!Combine(source, partner with { Factors = incompatible }, output, p, out _, out _),
                "nonlinear crossover accepted");
            Require(Exploration.Distance(source.Support, partner.Support) == 1024 &&
                Exploration.Distance(source.Support, source.Support) == 0, "signed novelty");
        }

        // Evaluate the added lanes only, using independent CPU scores. Keep
        // the starting archive fixed except for strict improvements.
        private static int ExploreOnly(LiveDefect d, Population s, int seed, int count)
        {
            var rng = new Random(seed);
            var buffer = d.foreground;
            buffer.EnsureCapacity(count);
            buffer.Comparer.Bank = s;
            buffer.Seen.Clear();
            for (int i = 0; i < s.Archive.Length; i++) buffer.Seen.Add(~i);
            var plan = Exploration.Create(s, 0, count)!;
            int size = s.Rank * Width, unique = 0;
            for (int i = 0; i < count; i++)
            {
                var dst = buffer.Input.Slice(i * size, size);
                if (!plan.Generate(i, dst, rng)) continue;
                buffer.Hashes[i] = FactorComparer.Hash(dst);
                if (!buffer.Seen.Add(i)) continue;
                unique++;
                var f = Expand(dst.ToArray());
                Require(HasProducts(f) && f.All(v => v >= 0 && v < s.P), "invalid exploration output");
                int[] residual = FieldResidual(f, s.P);
                plan.Verify(i, residual);
                int errors = residual.Count(v => v != 0);
                plan.Observe(new(i, errors, RankSpanProjection.Axis(f, s.P, 0), RankSpanProjection.Axis(f, s.P, 1),
                    RankSpanProjection.Axis(f, s.P, 2), rng.Next()));
            }
            var next = s.Archive.ToList();
            plan.Finish(s, buffer.Comparer, next);
            s.Archive = Survivors(s, next);
            s.Steps++;
            Require(s.Scouts.Length <= Exploration.ScoutLimit && s.Complements.Length <= Exploration.PairLimit, "pool overflow");
            foreach (var x in s.Scouts)
                Require(x.Depth is > 0 and <= 3 && !x.State.Trap && s.Steps - x.Born < Exploration.Lifetime,
                    "unbounded uphill parent");
            return unique;
        }

        private static void ExplorationControls()
        {
            foreach (int p in new[] { 3, 5, 7, 101 })
                for (int n = 2; n <= 4; n++) PlantedCancellation(p, n);
            var d = new LiveDefect();
            d.Seed(File.ReadAllText("tools/Discovery/Sat/F3Two.txt").Trim().Select(c => c - '0').ToArray(), 3);
            d.CpuStep(3, 47, 115, 64);
            var s = d.Pool(3, 47);
            for (int j = 0; j < 5; j++) ExploreOnly(d, s, 33 + j, 4096);
            Require(s.UphillAdmissions > 0 && s.MultiRepairs > 0 && s.PairsStored > 0 && s.Recombined > 0 &&
                s.Canceled >= 2 * s.Recombined && s.EquationsFixed >= 2 * s.MultiRepairs, "inactive novelty routes");
            foreach (var scout in s.Scouts) Validate(scout.State, 3);
            foreach (var pair in s.Complements) { Validate(pair.Left, 3); Validate(pair.Right, 3); }
            var saved = Clone(d);
            SameState(saved, d, "exploration checkpoint changed");
            d.Prefetch(3, 47, 901, 256);
            d.DrainProducer();
            SameState(saved, d, "speculative uphill admission");
            try
            {
                d.RunStep(3, 47, 902, 256, (bank, count) =>
                {
                    d.ScoreCpu(bank, count, false);
                    d.scores[3 * count - 1] += 32;
                    return 1;
                });
                d.FinishSelection();
                throw new InvalidDataException("failed exploration committed");
            }
            catch (InvalidDataException ex) when (ex.Message.Contains("Inconsistent")) { }
            SameState(saved, d, "exploration rollback");
            d.Prefetch(3, 47, 903, 256);
            d.CpuStep(3, 47, 904, 256);
            saved.ReferenceStep(3, 47, 903, 256);
            SameState(saved, d, "exploration resume");
            Console.WriteLine($"Planted cancellations, novelty, checkpoint and rollback passed, F3/47 " +
                $"{s.UphillAdmissions} climbs, {s.MultiRepairs} repairs and {s.Recombined} recombinations.");
        }

        private static void ExplorationBenchmark(string path)
        {
            var d = JsonSerializer.Deserialize<LiveDefect>(File.ReadAllBytes(path))!;
            foreach (var s in d.Pools)
            {
                s.Pending.Clear();
                int start = BestNontrivial(s), unique = 0;
                for (int i = 0; i < 6; i++) unique += ExploreOnly(d, s, 127 + i, 8192);
                var times = new double[9];
                for (int i = -1; i < times.Length; i++)
                {
                    long stamp = Stopwatch.GetTimestamp();
                    d.Prepare(s, 8192, new Random(471 + i));
                    if (i >= 0) times[i] = Stopwatch.GetElapsedTime(stamp).TotalMilliseconds;
                }
                Console.WriteLine($"F{s.P}/{s.Rank} errors {start}->{BestNontrivial(s)}, unique {unique}, " +
                    $"climbs {s.UphillAdmissions}, returns {s.ScoutReturns}, repairs {s.MultiRepairs}, " +
                    $"equations {s.EquationsFixed}, pairs {s.PairsStored}, mixes {s.Recombined}, cross {s.CrossMixes}, canceled {s.Canceled}, " +
                    $"8192 prepare {times.Order().ElementAt(4):F3} ms");
            }
        }
    }
}
