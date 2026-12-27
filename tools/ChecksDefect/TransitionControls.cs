using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static Structure ShapeOf(int[] support, int p)
        {
            int[] ranks = new int[3];
            FlatteningRanks(support, p, ranks);
            return Classify(support, ranks);
        }

        private static void PlantedTransition(int p, int axis)
        {
            var rng = new Random(p + axis);
            var term = new byte[Width];
            for (int h = 0; h < 3; h++) term[h * 16] = 1;
            term[axis * 16 + 3] = 1;
            int[] residual = new int[SupportLimit];
            residual[0] = p - 1;
            int n = 1;
            Require(Repair(term, residual, ref n, p, axis, false, rng) &&
                n == 0 && term[axis * 16] == 0, "planted cancellation");
            Require(ShapeOf([], p) == new Structure(0, 0, 0, 0, 0), "zero shape");
            int shifted = 1 << (8 - axis * 4);
            var fiber = ShapeOf([1, (shifted << 8) | 1], p);
            Require(fiber.Trap && fiber.Fibers == 1 << axis, "oriented fiber");
            var fiberTerm = (byte[])term.Clone();
            residual[0] = 1;
            residual[1] = (shifted << 8) | (p - 1);
            n = 2;
            Require(Repair(fiberTerm, residual, ref n, p, axis, false, rng, true) && n == 0 &&
                fiberTerm[16 * axis] == 1 && fiberTerm[16 * axis + 1] == p - 1, "full fiber cancellation");
            int other = 1 << (8 - ((axis + 1) % 3) * 4);
            int[] box = [1, (shifted << 8) | 1, (other << 8) | 1, ((other + shifted) << 8) | 1];
            var trap = ShapeOf(box, p);
            box[3]++;
            var nontrivial = ShapeOf(box, p);
            Require(trap.Trap && !nontrivial.Trap && trap.Fibers == nontrivial.Fibers,
                "nonseparable box conflated with trap");

            // Missing pivot on two legs. Compare the incremental cross term
            // against two independent full tensor evaluations.
            term[16 * ((axis + 1) % 3)] = 0;
            term[16 * ((axis + 1) % 3) + 1] = 1;
            int[] before = FieldResidual(Expand(term), p);
            residual[0] = 1;
            n = 1;
            Require(!Repair(term, residual, ref n, p, axis, false, rng), "invisible linear pivot");
            bool repaired = false;
            for (int t = 0; t < 32 && !repaired; t++)
                repaired = Repair(term, residual, ref n, p, axis, true, rng);
            Require(repaired, "missing bridge");
            int[] after = FieldResidual(Expand(term), p);
            for (int i = 0; i < after.Length; i++)
                after[i] = Mod(after[i] - before[i] + (i == 0 ? 1 : 0), p);
            Require(after[0] == 0 && Sparse(after).SequenceEqual(residual.Take(n).Order()), "bridge cross term");
        }

        private static void PlantedGain(Entry source)
        {
            var probe = new LiveDefect();
            var bank = probe.Pool(3, 47);
            // Add a real coefficient fault to a short residual. Only the
            // damaged scheme is available to the search.
            for (int pos = 0; pos < source.Factors.Length; pos++)
            {
                if (source.Factors[pos] != 0) continue;
                var factors = Expand(source.Factors);
                factors[pos] = 1;
                int errors = RankSpanProjection.Wrong(factors, 3);
                if (errors < source.Errors + 4 || errors > source.Errors + 12) continue;
                var entry = Inspect(Pack(factors), errors,
                    Enumerable.Range(0, 3).Select(a => RankSpanProjection.Axis(factors, 3, a)).ToArray(), 3);
                if (entry.Trap) continue;
                bank.Archive = [entry];
                Probe(probe, bank, true, 411, 96);
                Require(bank.TransitionBests > 0 && BestNontrivial(bank) < errors, "directed repair lost");
                Console.WriteLine($"Planted F3/47 damage reduced from {errors} to {BestNontrivial(bank)} errors.");
                return;
            }
            throw new InvalidDataException("no planted damage");
        }

        private static void TransitionControls()
        {
            foreach (int p in new[] { 3, 5, 7, 101 })
                for (int axis = 0; axis < 3; axis++) PlantedTransition(p, axis);
            var d = new LiveDefect();
            int[] seed = File.ReadAllText("tools/Discovery/Sat/F3Two.txt").Trim().Select(c => c - '0').ToArray();
            d.Seed(seed, 3);
            var s = d.Pool(3, 47);
            Require(s.Pending.Single().Errors == 2, "missing two-error seed");
            d.CpuStep(3, 47, 115, 64);
            d.FinishSelection();
            Require(s.Archive.Any(e => !e.Trap && e.Errors <= SupportLimit), "no sparse parents");
            PlantedGain(s.Archive.First(e => !e.Trap));
            for (int i = 0; i < 4; i++) Probe(d, s, true, 100 + i, 48);
            Require(s.Novel > 0 && s.Directed >= s.Novel && s.Replayed > 0 &&
                s.Transitions.Length <= TransitionLimit && s.Transitions.Any(t => t.Wins > 0),
                $"untrained model {s.Directed}/{s.Novel}/{s.Replayed}");
            var oracle = Clone(d);
            SameState(oracle, d, "transition checkpoint");
            var legacy = Clone(d);
            var old = legacy.Pool(3, 47);
            old.Archive[0] = old.Archive[0] with { ResidualRanks = [] };
            SameState(d, Clone(legacy), "missing rank migration");
            d.Prefetch(3, 47, 802, 384);
            d.DrainProducer();
            SameState(oracle, d, "transition credits leaked from prefetch");
            d.CpuStep(3, 47, 803, 384);
            oracle.ReferenceStep(3, 47, 802, 384);
            SameState(oracle, d, "transition commit or resumed policy mismatch");
            // A late invalid score follows at least one guided proposal.
            // Joining the failed selector must roll back the entire update.
            try
            {
                d.RunStep(3, 47, 840, 256, (bank, count) =>
                {
                    d.ScoreCpu(bank, count, false);
                    Require(d.foreground.Trials.Take(count - 1).Any(t => t.Size != 0), "missing production trials");
                    d.scores[3 * count - 1] += 32;
                    return 1;
                });
                d.FinishSelection();
                throw new InvalidDataException("accepted corrupted batch");
            }
            catch (InvalidDataException ex) when (ex.Message.Contains("Inconsistent")) { }
            SameState(oracle, d, "rolled-back transition credit");
            var plan = TransitionPlan.Create(s)!;
            for (int i = 0; i < TransitionLimit + 1; i++)
            {
                var key = new Edge(new(8, 2, 2, 2, 7), i % 12, new(16, 1 + i / 96, 3, 4, i / 12 % 8));
                plan.Edges[key] = new(key, 4, 1, s.Steps);
            }
            Require(plan.Edges.Count > TransitionLimit && plan.Finish(s.Steps).Length == TransitionLimit, "unbounded history");
            Require(JsonSerializer.Serialize(d.Summary()).Contains("Learning"), "learning telemetry");
            Console.WriteLine($"Transition controls passed, {s.Directed} unique, {s.Novel} novel, {s.Replayed} replays.");
        }

        private static int BestNontrivial(Population s) =>
            s.Archive.Where(e => !e.Trap).Min(e => e.Errors);

        // Hold the scoring budget fixed and isolate the targeted lanes from
        // the regular mixture. Compare each predicted class to full inspection.
        private static int Probe(LiveDefect d, Population s, bool guided, int seed, int count)
        {
            var buffer = d.foreground;
            buffer.EnsureCapacity(count);
            var rng = new Random(seed);
            int size = s.Rank * Width, generated = 0;
            var parents = s.Archive.Where(e => !e.Trap).ToArray();
            buffer.Plan = guided ? TransitionPlan.Create(s) : null;
            buffer.Search = null;
            for (int i = 0; i < count; i++)
            {
                var dst = buffer.Input.Slice(i * size, size);
                buffer.Trials[i] = default;
                if (buffer.Plan != null && Direct(buffer.Plan, s, dst, rng, out var trial))
                {
                    buffer.Trials[i] = trial;
                    var candidate = Inspect(dst.ToArray(), trial.Size - 1, [], s.P);
                    Require(!candidate.Trap && Classify(candidate) == trial.Edge.To &&
                        trial.Edge.From == Classify(s.Archive[trial.Source]), "bad directed transition");
                    generated++;
                }
                else Evolve(s, parents, [], dst, i + 20, rng, ref buffer.Islands[i]);
                buffer.Hashes[i] = FactorComparer.Hash(dst);
            }
            d.ScoreCpu(s, count, false);
            int best = BestNontrivial(s);
            int[]? hit = d.Select(s, count, rng);
            if (hit != null) Require(FieldResidual(hit, s.P).All(x => x == 0), "false guided hit");
            Require(BestNontrivial(s) <= best, "lost best nontrivial parent");
            s.Steps++;
            return generated;
        }

        private static void TransitionBenchmark(string snapshot)
        {
            var d = JsonSerializer.Deserialize<LiveDefect>(File.ReadAllBytes(snapshot))!;
            foreach (var s in d.Pools) s.Pending.Clear();
            var baseline = Clone(d);
            foreach (var s in d.Pools)
            {
                var other = baseline.Pool(s.P, s.Rank);
                int best = BestNontrivial(s);
                int produced = 0;
                for (int i = 0; i < 6; i++)
                {
                    Probe(baseline, other, false, 510 + i, 64);
                    produced += Probe(d, s, true, 510 + i, 64);
                }
                var times = new double[13];
                for (int i = 0; i <= times.Length; i++)
                {
                    long start = Stopwatch.GetTimestamp();
                    d.Prepare(s, 8192, new Random(102 + i));
                    if (i > 0) times[i - 1] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                }
                Console.WriteLine($"F{s.P}/{s.Rank} start {best}, regular {BestNontrivial(other)}, guided {BestNontrivial(s)}, " +
                    $"produced {produced}/384 unique {s.Directed} new {s.Novel} replayed {s.Replayed} " +
                    $"gains {s.TransitionGains} escapes {s.TransitionEscapes} bests {s.TransitionBests}, " +
                    $"prepare 8192 {times.Order().ElementAt(6):F3} ms");
            }
        }
    }
}
