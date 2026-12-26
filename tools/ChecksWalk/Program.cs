using System.Diagnostics;
using System.Text.Json;

// Link alongside src in a scratch MatrixSearch build with StartupObject=RankGpu.
// Run from the repository root with the isolated matrix_discovery.dll beside the exe.
internal static unsafe partial class RankGpu
{
    private static void Main(string[] args)
    {
        if (args is ["--field", var input])
        {
            ReplayField(input);
            return;
        }
        if (args is ["--cadence"])
        {
            LiveWalk.Cadence();
            return;
        }
        if (args is ["--wide"])
        {
            LiveWalk.WideControl();
            return;
        }
        if (args is ["--coplanar", var trials])
        {
            LiveWalk.CoplanarControl(int.Parse(trials));
            return;
        }
        if (args is ["--shadow"])
        {
            LiveWalk.ShadowControl();
            return;
        }
        if (args is ["--blocks", ..])
        {
            LiveWalk.BlockControl(args[1..]);
            return;
        }
        if (args is ["--allocation"])
        {
            LiveWalk.AllocationControl();
            return;
        }
        if (args is ["--supports"])
        {
            LiveWalk.SupportControl();
            return;
        }
        if (args is ["--replay", var path])
        {
            LiveWalk.ExportReplay(path);
            return;
        }
        if (args is ["--squares", var lanes])
        {
            LiveWalk.SquareBenchmark(int.Parse(lanes));
            return;
        }
        if (args is ["--capture", var size])
        {
            LiveWalk.CaptureBenchmark(int.Parse(size));
            return;
        }
        if (args.Contains("--bench"))
        {
            LiveWalk.Benchmark(args.Length > 1 ? int.Parse(args[1]) : 16384);
            return;
        }
        if (args.Contains("--legacy"))
        {
            Discovery(["--walks", "16", "--steps", "128", "--rounds", "1", "--batch", "8",
                "--checkpoint", "tmp/R9Walk/absent.json", "--out", "tmp/R9Walk/legacy"]);
            return;
        }
        LiveWalk.Controls(args.Length == 0 ? 64 : int.Parse(args[0]), args.Length < 2 ? 12 : int.Parse(args[1]));
    }

    private sealed partial class LiveWalk
    {
        private static void Require(bool value, string what)
        {
            if (!value) throw new InvalidOperationException(what);
        }

        private static void MathControl(int p, bool merge, bool split)
        {
            const int count = 256;
            var f = new int[2 * Width];
            f[0] = p == 0 ? 2 : 1;
            f[5] = -f[0];
            f[16] = p == 0 ? 3 : 1;
            f[32] = p == 0 && merge ? 42 : 1;
            f[48] = p == 0 ? -3 : p - 1;
            f[53] = -f[48];
            f[64 + (merge ? 0 : 1)] = 2;
            f[81] = p == 0 && merge ? 37 : 1;
            if (p != 0) f = Array.ConvertAll(f, x => Mod(x, p));
            var x = Pack(f);
            var output = new sbyte[count * 64 * Width];
            var stats = new int[count * 5];
            fixed (sbyte* a = x, b = output)
            fixed (int* c = stats)
                Require(Discover(p, 2, split ? 3 : 2, 1, 0, count, 1, 338, a, b, c, out _) == 0, "math launch");
            int[] baseline = GridResidual(f, 1);
            var distinct = new HashSet<string>();
            for (int i = 0; i < count; i++)
            {
                int n = stats[i * 5];
                if (split && n != 3) continue;
                Require(n == (split ? 3 : merge ? 1 : 2) && stats[5 * i + 4] == 0, "move rank");
                var data = output.AsSpan(i * 64 * Width, n * Width);
                var g = Expand(data);
                Require(HasProducts(g), "nonzero product");
                int[] residual = GridResidual(g, 1);
                for (int h = 0; h < 4096; h++)
                {
                    int delta = residual[h] - baseline[h];
                    Require(p == 0 ? delta == 0 : delta % p == 0, "move tensor");
                }
                distinct.Add(Key(data, p));
            }
            // The shear has two orientations and p-1 scalars per orientation.
            Require(distinct.Count >= (merge ? 1 : Math.Max(2, 2 * (p - 1))), "move diversity");
            Console.WriteLine($"p={p} merge={merge} split={split} variants={distinct.Count}");
        }

        private static void CancellationControl()
        {
            foreach (int p in new[] { -1, 0, 2, 3, 5, 7 })
            {
                var x = new sbyte[2 * Width];
                x[0] = x[16] = x[32] = x[64] = x[80] = 1;
                x[48] = (sbyte)(p > 0 ? p - 1 : -1);
                var output = new sbyte[64 * Width];
                var stats = new int[5];
                fixed (sbyte* a = x, b = output)
                fixed (int* c = stats)
                    Require(Discover(p, 2, 2, 1, 0, 1, 1, 1, a, b, c, out _) == 0, "cancellation launch");
                Require(stats[0] == 0 && stats[3] == 2, "both terms must cancel");
            }
        }

        private static void LongControl()
        {
            const int count = 8;
            var x = Pack(Binary.Value[0]);
            var output = new sbyte[count * 64 * Width];
            var stats = new int[count * 5];
            fixed (sbyte* a = x, b = output)
            fixed (int* c = stats)
                Require(Discover(2, 47, 54, 4096, 0, count, 1, 338, a, b, c, out _) == 0, "long launch");
            for (int i = 0; i < count; i++)
            {
                int k = i * 5;
                Require(stats[k] == 47 + stats[k + 2] - stats[k + 3], "continued rank");
                Verify(Expand(output.AsSpan(i * 64 * Width, stats[k] * Width)), 2, 1);
                Require(stats[k + 1] + stats[k + 2] + stats[k + 4] > 3072 || stats[k] <= 47, "continued moves");
            }
        }

        private static void ReinforcementControl(int count)
        {
            var random = new Random(9);
            var state = new LiveWalk();
            int[] initial = Array.ConvertAll(Square(random, true), x => x & 1);
            int[] winner = initial;
            for (int i = 0; i < 3; i++) winner = state.Exchange(winner, 2, random);
            Verify(winner, 2, 1);
            var stats = new Stats[count];
            var index = new int[33 + count];
            var output = new sbyte[(count + 32) * 64 * Width];
            void Run(int mode, int[] f)
            {
                fixed (sbyte* x = Pack(f), y = output)
                fixed (Stats* z = stats)
                fixed (int* slots = index)
                fixed (ulong* known = DeviceKnown.Value)
                    Require(DiscoverWalk(2, f.Length / Width, 54, 1, mode, count, 1, 17, x, y, z, out _, slots, known) == 0, "branch launch");
            }
            Run(1, initial);
            var ranks = stats.Select(s => s.Rank).ToArray();
            Require(ranks.All(n => n is >= 48 and <= 50), "unexpected start rank");
            Run(3, winner);
            for (int i = 0; i < count; i++)
                Require(stats[i].Start == (i % 4 == 0 ? 52 : ranks[i]), "branch or continuation rank");
            Console.WriteLine($"count={count} branched={(count + 3) / 4} continued={count - (count + 3) / 4}");
        }

        private static void CompactControl()
        {
            var f = Sandwich(Binary.Value[0], 2, 4, 0, 1, 2);
            var key = Key(Pack(f), 2);
            Require(!Obstructed.Value.Contains(key), "control seed unexpectedly registered");
            var start = new int[48 * Width];
            f.CopyTo(start, 0);
            Array.Copy(f, 0, start, f.Length, 32);
            int h = Array.IndexOf(f, 0, 32, 16);
            start[h] = start[f.Length + h] = 1;
            Verify(start, 2, 1);
            const int count = 137;
            var stats = new Stats[count];
            var index = new int[33 + count];
            var output = new sbyte[(count + 32) * 64 * Width];
            var state = new LiveWalk();
            state.InitializeGraph();
            foreach (var input in new[] { start, f, Binary.Value[0] })
            {
                int rank = input.Length / Width;
                var catalogue = DeviceKnown.Value;
                if (input == f)
                {
                    // Force a checksum match against a different 47-term sum.
                    catalogue = (ulong[])catalogue.Clone();
                    uint hash = 0;
                    foreach (ulong t in RankBinary.Pack(f)) hash = unchecked(hash + (uint)t + (uint)(t >> 32));
                    catalogue[0] = hash;
                }
                fixed (sbyte* x = Pack(input), y = output)
                fixed (Stats* z = stats)
                fixed (int* slots = index)
                fixed (ulong* known = catalogue)
                    Require(DiscoverWalk(2, rank, 54, 64, 1, count, 1, 317, x, y, z, out _, slots, known) == 0, "compact launch");
                int hits = index[0];
                Require(hits == stats.Count(s => s.Hit == 1) && index.Skip(33).Take(hits).Distinct().Count() == hits, "hit count");
                if (rank == 48) Require(hits > 0, "no return through 47");
                else if (input == f) Require(hits == count, "loss at full capacity");
                else Require(hits < count && stats.Sum(s => s.Splits) > count, "early exit at known 47");
                for (int i = 0; i < hits; i++)
                {
                    int id = index[33 + i];
                    Require(stats[id].Hit == 1 && stats[id].Rank == 47, "hit identity");
                    state.Inspect(output.AsSpan((32 + i) * 64 * Width, 47 * Width), 2, 1, -1);
                }
                Console.WriteLine($"rank={rank} compact={hits}/{count} known={stats.Sum(s => s.Known)}");
            }
            Require(state.Hits.Contains($"2/1/{key}"), "missing raw binary key");
            // Exercise the pre-quotient pending queue independently of
            // whether the graph can prove obstruction of this transform.
            state.Pending = new Queue<Hit>([new Hit(2, 1, f)]);
            state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            Require(state.Step(0, count, out int p) is { } v && p == 2 && Key(Pack(v), p) == key, "queued hit");
        }

        private static void CatalogueControl()
        {
            const int count = 137;
            int[] transformed = Sandwich(Binary.Value[0], 2, 4, 0, 1, 2);
            var state = new LiveWalk();
            var stats = new Stats[count];
            var index = new int[34 + count];
            var output = new sbyte[(count + 32) * 64 * Width];
            int Run(int mode, int steps, int[] f, ulong[] catalogue)
            {
                fixed (sbyte* x = Pack(f), y = output)
                fixed (Stats* z = stats)
                fixed (int* slots = index)
                fixed (ulong* known = catalogue)
                    Require(DiscoverBinary(f.Length / Width, 54, steps, mode, count, 1, 317, x, y, z,
                        out _, slots, known, catalogue.Length / 48) == 0, "catalogue launch");
                return index[count + 33];
            }
            var extra = state.Catalogue(transformed);
            Require(extra.Length == 49 * 48, "transformed graph start");
            Require(Run(1, 1, transformed, extra) == -1 && index[0] == 0, "seed load counted as an edge");
            Require(Run(1, 256, transformed, extra) == 48 && stats.Sum(s => s.Flips) > count,
                "missing actual transformed return");
            Require(Run(1, 1, transformed, DeviceKnown.Value) == -1 && index[0] == count, "unseen raw keys");
            state.Hits.Add("2/1/" + Key(Pack(transformed), 2));
            state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            int[] alternate = Array.ConvertAll(Square(new Random(1), true), x => x & 1);
            Require(Run(2, 256, alternate, state.Catalogue(null)) == 48 && stats.All(s => s.Start == 47)
                && stats.Sum(s => s.Flips) > count, "resume at a classified rank-47 return");
            // Native compaction only. A truncated sum is not a tensor identity.
            Require(Run(1, 1, transformed[..(46 * Width)], extra) == -1 && index[0] == count &&
                stats.All(s => s.Rank == 46 && s.Hit == 1), "lower rank filtered");
            Console.WriteLine($"catalogue rows=49 resumed={count} rank46_compacted={index[0]}");

            // The two synthetic sums have the same support, with different
            // multiplicities. Force a matching checksum on the wrong row.
            var repeated = (int[])transformed.Clone();
            Array.Copy(repeated, 0, repeated, 2 * Width, Width);
            var other = (int[])repeated.Clone();
            Array.Copy(other, Width, other, 2 * Width, Width);
            ulong[] collision = state.Catalogue(repeated);
            collision[^48] = state.Catalogue(other)[^48];
            Require(Run(1, 1, other, collision) == -1 && index[0] == count, "multiplicity collision");
        }

        public static void Controls(int count, int batches)
        {
            var binaryCheck = new DependencySearch(2);
            Require(Binary48.Value.Length == 24 && Binary48.Value.All(f =>
                f.Length == 48 * Width && binaryCheck.Analyze(f, false).Relations.Count == 0), "binary seed bank");
            Console.WriteLine($"rank48={Binary48.Value.Length} minChanged={Binary48.Value.Min(f => Binary.Value.Min(root => Changed(root, f)))}");
            SupportControl();
            SquareControl();
            CaptureControl();
            CircuitControl();
            BridgeControl();
            ShadowControl();
            LongBatchControl();
            DependencyControl();
            foreach (int p in new[] { 0, 3, 5, 7 })
            {
                MathControl(p, true, false);
                MathControl(p, false, false);
                MathControl(p, false, true);
            }
            CancellationControl();
            LongControl();
            CompactControl();
            CatalogueControl();
            ReinforcementControl(count);
            var state = JsonSerializer.Deserialize<LiveWalk>("""{"Batches":0,"KernelMs":7}""")!;
            for (int i = 0; i < batches; i++)
            {
                long segments = state.Segments;
                double previous = state.KernelMs;
                long flips = state.Flips, known = state.Known, scored = state.Scored, reinforced = state.Reinforced;
                var watch = Stopwatch.StartNew();
                int[]? result = state.Step(7919 + i, count, out int prime);
                watch.Stop();
                Console.WriteLine($"batch={i} route={Schedule[i % Schedule.Length]} count={count} gpu={state.KernelMs - previous:F2} wall={watch.Elapsed.TotalMilliseconds:F2} steps={state.LastSteps} ceiling={state.LastLimit} descent={state.LastDescent} flips={state.Flips - flips} known={state.Known - known} scored={state.Scored - scored} reinforced={state.Reinforced - reinforced} novel={state.Hits.Count}");
                Require((state.Segments - segments) * 1024 == state.LastSteps && state.KernelMs > previous, "segment accounting");
                if (i == 0) Require(state.Scored > 2 && state.Reinforced > 0, "binary feedback");
                int id = 0;
                while (result != null)
                {
                    int? failures = prime == 2 ? RankBinary.Obstructions(result, 4, out _, out _) : null;
                    string path = $"tmp/R9Walk/return-{count}-{i}-{id++}.json";
                    File.WriteAllText(path, JsonSerializer.Serialize(new { p = prime, factors = result, failures }));
                    Console.WriteLine($"return={path} rank={result.Length / Width} p={prime} failures={failures}");
                    if (state.Pending.Count == 0) break;
                    result = state.Step(7919 + i, count, out prime);
                }
                state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
                foreach (var path in state.Transitions.Concat(state.Endpoints).Where(x => x.Batch == i))
                {
                    if (i % Schedule.Length == DiverseSlot)
                        Require(path is { Origin: "BinaryDiverse", Source: >= 0, Route: 0, P: 2 } &&
                            (path.GraphOrigin ?? path.Input).SequenceEqual(state.Graph.Nodes[path.Source].Factors),
                            "diverse batch source mismatch");
                    var moves = Replay(path);
                    File.WriteAllText($"tmp/R9Walk/trace-{i}-{path.Kind}-{path.Lane}.json", JsonSerializer.Serialize(path));
                    Console.WriteLine($"replayed {path.Kind} lane={path.Lane} offset={path.Offset} steps={moves.Length} band={path.Band}");
                }
            }
            if (batches >= Schedule.Length)
            {
                Require(state.Sources.Values.Sum(x => x.Walks) == state.Walks &&
                    state.Sources.Values.All(x => x.MinimumRanks.Values.Sum() == x.Walks &&
                    x.SnapshotSlots == x.VerifiedSnapshots + x.DuplicateSnapshots), "source accounting");
                Require(state.Sources["BinaryDiverse"].Walks == count * ((batches + 1) / Schedule.Length + state.DivertedSquares),
                    "missing diverse graph batch");
                Require(state.Binary48Starts > 0 && state.Binary49Starts > 0, "missing binary family");
                Require(state.CompletedLanes.Sum() + state.TerminalLanes == count * state.LongBatches.Sum(), "lane totals");
            }
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                state.SupportSearch, state.Reduction, state.DepthBatches, state.LongBatches, state.CompletedLanes, state.TerminalLanes,
                state.ChartStarts, state.LaurentStarts, state.DistinctReturns, state.Binary48Starts, state.Binary49Starts,
                state.Square48Starts, state.CircuitTests, state.Circuits, state.CircuitDrops, state.DefectSent, state.EarlyVerified, state.EarlyDefect, state.BasisMoves, state.SquareCaptures, state.SquareAccepted,
                state.BandBatches, state.BandBlocked, state.BandResident, state.BandBudget, state.Recorded,
                state.ShadowSamples, state.ShadowShears, state.ShadowSplits, state.ShadowResumes, state.ShadowDrops,
                state.ShadowRecovered, state.ShadowRejected, state.ShadowMs, state.PeakSegmentMs
            }));
            File.WriteAllText("tmp/R9Walk/sources.json", JsonSerializer.Serialize(state.Sources));
            Console.WriteLine(JsonSerializer.Serialize(state.Graph.Summary()));
        }
    }
}
