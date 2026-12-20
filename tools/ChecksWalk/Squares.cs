using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        private static void SquareControl()
        {
            var state = new LiveWalk();
            var plans = Enumerable.Range(0, 12).Select(i => SquarePlan.For(i)).ToArray();
            Require(plans.Distinct().Count() == 12, "square plan rotation");
            foreach (var plan in plans)
            {
                var seeds = state.PrepareSquares(8, new Random(17 + plan.Ceiling), plan, out var starts);
                for (int i = 0; i < starts.Length; i++)
                {
                    var start = starts[i];
                    Require(start.Moves.Length == plan.Exchanges && seeds[i].Length == (49 + plan.Exchanges) * Width,
                        "wrong prelaunch rank");
                    Verify(seeds[i], 2, 1);
                    Require(ReplaySquare(start).SequenceEqual(seeds[i]), "prelaunch replay");
                    // Check the third-factor equality in expanded coordinates
                    // independently of the packed selector.
                    int[] f = Array.ConvertAll(Square(new Random(start.Seed), start.Uniform), x => x & 1);
                    if (start.Warm != null || start.Before is { Length: > 0 })
                        f = RankBinary.Expand(ReplaySupportPath(start with { Moves = [], After = null }));
                    foreach (var move in start.Moves)
                    {
                        int n = f.Length;
                        int a = move.Axis * 16, b = move.Second * 16, c = 48 - a - b;
                        int u = move.I * Width, v = move.J * Width;
                        int[] g = [.. f, .. f.AsSpan(u, Width)];
                        for (int h = 0; h < 16; h++)
                        {
                            g[u + a + h] ^= f[v + a + h];
                            g[v + b + h] ^= f[u + b + h];
                            g[n + a + h] = f[v + a + h];
                            g[n + c + h] ^= f[v + c + h];
                        }
                        Require(g.AsSpan(u + a, 16).SequenceEqual(g.AsSpan(move.Witness * Width + a, 16)),
                            "lost external flip");
                        f = g;
                    }
                    foreach (var step in start.After ?? [])
                    {
                        var t = RankBinary.Pack(f);
                        Require(ExactSupports.One(t, step.Axis, step.Mask), "nonunit support");
                        f = RankBinary.Expand(ApplySupport(t, step));
                        Verify(f, 2, 1);
                    }
                    Require(f.SequenceEqual(seeds[i]), "expanded alignment replay");
                }
            }
            Require(state.Aligned == 144 && state.Exchanges == state.Aligned, "alignment accounting");
            Console.WriteLine($"verified aligned starts=96 exchanges={state.Aligned} plans={plans.Length}");

            const int count = 128;
            var run = new CaptureRun(count);
            int[] root = Binary48.Value[0];
            int[] over = Inflated(root);
            run.Run(over, 2, false, 1, 66, limit: 53, profile: true, delay: true);
            int drops = run.Stats.Count(s => s.Rank == 48);
            Require(drops > 0 && run.Events[^3] == drops && run.Events[^2] == 0, "exact 49 to 48 event count");
            var log = new Journal(state, 1, 3, -1, count, 1, 53, 512, false, [over]);
            log.Begin(66, null, DeviceKnown.Value);
            state.Capture48(2, count, [over], run.Early, run.Events, log);
            Require(log.Profile.Ineligible48 > 0 && state.Square48.Count == 0 && state.SquareCaptures == 0,
                "rank-47 ancestry leaked into square bank");

            run.Run(root, 2, false, 1, 66, limit: 53, profile: true, delay: true);
            Require(run.Events[^3] == 0 && run.Events[^2] == 0 && run.Events[2..34].All(x => x == 0),
                "rank-48 start counted as descent");
            var extra = Enumerable.Repeat(1, Width).ToArray();
            run.Run([.. root, .. extra, .. extra], 2, false, 1, 66, limit: 54, profile: true, delay: true);
            int jumps = run.Stats.Count(s => s.Rank == 48);
            Require(jumps > 0 && run.Events[^3] == 0 && run.Events[^2] == jumps && run.Events[^1] == count,
                "50 to 48 cancellation accounting");

            int[] split = Inflated(Baseline(2));
            run.Run(split, 2, false, 1, 66, limit: 55, profile: true);
            Require(run.Stats.Any(x => x.Rank == 49), "control has no eligible merge");
            run.Run(split, 2, false, 1, 66, limit: 55, profile: true, delay: true);
            Require(run.Events[^1] == count && run.Stats.All(x => x.Rank >= 50), "premature reduction");
            Console.WriteLine($"49->48={drops} 50->48={jumps} delayed={run.Events[^1]}");

            // Exercise the admission rules in a disposable bank. Neither
            // fixture is an independently discovered square result.
            static Parent Wrap(int[] f) => new(MemoryMarshal.AsBytes(Pack(f).AsSpan()).ToArray(), 0, null);
            var profile = new SourceStats();
            var fixtures = new LiveWalk();
            fixtures.KeepIndependentReturns([Wrap(Inflated(Binary.Value[0])), Wrap(root), Wrap(root)], profile, _ => { }, false);
            Require(profile.Accepted48 == 1 && profile.RejectedSimilar == 1 && profile.RejectedDependent == 1,
                "admission counters");

            var batch = new LiveWalk { Batches = Array.IndexOf(Schedule, 3), Binary49Starts = 1 };
            batch.Batch(713, 2);
            batch = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(batch))!;
            var path = batch.Transitions.First(x => x.Kind == "sample");
            Require(path is { Version: 2, Square.Moves.Length: 2, Delayed: true, Limit: 54, Offset: 0 } &&
                batch.Reinforced == 0 && batch.Sources[path.Origin!].DelayedSteps > 0, "missing launch ancestry");
            Require(Replay(path).Length == batch.LastSteps, "segmented square replay");
            File.WriteAllText("tmp/R9Walk/double.json", JsonSerializer.Serialize(path));
            var entry = batch.Transitions.First(x => x.Square?.After is { Length: > 0 } ||
                x.Square?.Before is { Length: > 0 });
            var square = entry.Square!;
            var corrupt = (square.After is { Length: > 0 } ? square.After : square.Before!).ToArray();
            corrupt[0] = corrupt[0] with { Mask = 0 };
            try
            {
                Replay(entry with { Square = square.After is { Length: > 0 }
                    ? square with { After = corrupt } : square with { Before = corrupt } });
                throw new Exception("accepted invalid support ancestry");
            }
            catch (InvalidDataException) { }
            var damaged = path.Square!.Moves.ToArray();
            damaged[0] = damaged[0] with { Witness = damaged[0].I };
            try
            {
                Replay(path with { Square = path.Square with { Moves = damaged } });
                throw new Exception("accepted invalid alignment witness");
            }
            catch (InvalidDataException) { }
        }

        public static void SquareBenchmark(int count)
        {
            if (count is < 1 or > 65536) throw new ArgumentOutOfRangeException(nameof(count));
            var test = new CaptureRun(count);
            var state = new LiveWalk();
            test.Run(Baseline(2), 2, false, 32, 317, limit: 53, profile: true);
            for (int pass = 0; pass < 12; pass++)
            {
                var plan = SquarePlan.For(pass);
                var seeds = state.PrepareSquares(count, new Random(149 + plan.Ceiling), plan, out _);
                int[] inputs = seeds.SelectMany(f => f).ToArray();
                var times = new float[3];
                long drops = 0, jumps = 0, held = 0, captures = 0;
                var ranks = new Dictionary<int, int>();
                for (int i = 0; i < times.Length; i++)
                {
                    times[i] = test.Run(inputs, 2, false, 1024, (uint)(7919 + i), limit: plan.Ceiling,
                        profile: true, delay: plan.Delay, seeds: seeds.Length);
                    drops += test.Events[^3];
                    jumps += test.Events[^2];
                    held += test.Events[^1];
                    captures += test.Events[2..34].Count(v => v != 0);
                    foreach (var s in test.Stats) ranks[s.Minimum] = ranks.GetValueOrDefault(s.Minimum) + 1;
                }
                Require(plan.Delay == (held > 0), "delay policy");
                Console.WriteLine($"{plan.Name} ceiling={plan.Ceiling} count={count} median={times.Order().ElementAt(1):F2} " +
                    $"max={times.Max():F2} drops={drops} jumps={jumps} captures={captures} minRanks={JsonSerializer.Serialize(ranks)}");
            }
        }
    }
}
