using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        private static void BlockJournal(LiveWalk state, int[][] seeds, BlockStart[] starts, int rank, int seed)
        {
            var journal = new Journal(state, seed, 3, -1, 16, 1, rank + 2, 1024, false,
                seeds, BlockName(starts[0]), blocks: starts);
            journal.Descent(rank);
            journal.Descent(rank - 1);
            Require(journal.Independent && journal.NovelDescents == 1 && journal.ReturnKind == "block48",
                "Block descent accounting");
            journal.Begin(100, null, DeviceKnown.Value);
            journal.Begin(101, null, DeviceKnown.Value);
            journal.Save("sample", 13, 1024, Array.ConvertAll(seeds[5], x => (byte)x));
            var entry = JsonSerializer.Deserialize<GpuTransition>(JsonSerializer.Serialize(state.Transitions.Last()))!;
            Require(entry.Block?.Seed == starts[5].Seed && entry.Square == null && entry.Frames.Length == 2 &&
                entry.Input.SequenceEqual(entry.Output), "Block journal round trip");
            CheckAncestry(entry, MemoryMarshal.Cast<byte, sbyte>(entry.Input));
            void Reject(GpuTransition damaged)
            {
                try { CheckAncestry(damaged, MemoryMarshal.Cast<byte, sbyte>(damaged.Input)); }
                catch (InvalidDataException) { return; }
                throw new InvalidOperationException("Accepted corrupt block ancestry");
            }
            Reject(entry with { Block = null });
            Reject(entry with { Block = starts[6] });
            Reject(entry with { Origin = BlockName(5 - starts[0].Rows) });
            Reject(entry with { Frames = [new(100, 3, null)] });
            Reject(entry with { Limit = seeds[0].Length / Width });
            if (entry.Block!.Mix is { } mix)
            {
                Reject(entry with { Block = entry.Block with { Mix = mix with { Splits = [99] } } });
                Reject(entry with { Block = entry.Block with { Mix = mix with { Reduction = mix.Reduction with { Mask = 0 } } } });
                Reject(entry with { Block = entry.Block with { Mix = mix with { Flips = [] } } });
            }
            else
            {
                var legacy = JsonSerializer.Deserialize<BlockStart>(JsonSerializer.Serialize(new { entry.Block.Rows, entry.Block.Seed }));
                CheckAncestry(entry with { Block = legacy, Origin = BlockName(entry.Block.Rows) },
                    MemoryMarshal.Cast<byte, sbyte>(entry.Input));
            }
        }

        private static void CheckBlockFlipScores(ulong[] terms, int rows)
        {
            var baseline = BlockSpread(terms, rows);
            int checkedPairs = 0;
            for (int x = 0; x < terms.Length; x++)
            for (int y = 0; y < terms.Length; y++)
            for (int shared = 0; shared < 3; shared++)
            {
                if (((terms[x] ^ terms[y]) & Leg(shared)) != 0 || PairMerge(terms[x], terms[y])) continue;
                var step = new SupportStep((shared + 1) % 3, (1UL << x) | (1UL << y), x);
                var trial = ApplySupport(terms, step);
                var (a, c) = BlockSpread(trial, rows);
                int expected = 10 * (a + c) + 3 * Math.Min(a, c) +
                    (BlockSpread([terms[x], terms[y]], rows) == (0, 0) ? 0 : 1);
                Require(ScoreBlockFlip(terms[x], terms[y], shared, rows, baseline) == (trial[x], trial[y], expected),
                    $"Block flip mismatch rows={rows} pair={x},{y} shared={shared}");
                checkedPairs++;
            }
            Require(checkedPairs > 0, "Missing block flip candidates");
        }

        public static void BlockControl(string[] checkpoints)
        {
            var state = new LiveWalk();
            Require(Enumerable.Range(0, 12).Select(i => BlockRows(i)).SequenceEqual(
                [0, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0, 0]), "Block rotation");
            foreach (int rows in new[] { 2, 3 })
            for (int pass = 0; pass < 4; pass++)
            {
                int rank = rows == 2 ? 52 : 54;
                int seed = 337 + pass, depth = 0, firstDepth = 0;
                int[] keys = [];
                HashSet<string> signatures = [], profiles = [];
                for (int arm = 0; arm < 2; arm++)
                {
                    bool control = (arm + pass) % 2 == 1;
                    Require(state.PrepareBlocks(rows, 16, ref seed, ref depth, out var seeds, out var paths), BlockName(rows));
                    var starts = paths!;
                    Require(seeds.Length == 8 && starts.All(t => t.Control == control && t.Rows == rows &&
                        (t.Mix == null) == control), "Block coverage");
                    if (arm == 0)
                    {
                        keys = starts.Select(s => s.Seed).ToArray();
                        firstDepth = depth;
                    }
                    Require(keys.SequenceEqual(starts.Select(s => s.Seed)) && seed == 337 + pass &&
                        depth == firstDepth, "Unmatched block pair");
                    var check = new DependencySearch(2);
                    for (int i = 0; i < seeds.Length; i++)
                    {
                        var f = seeds[i];
                        var terms = RankBinary.Pack(f);
                        Require(signatures.Add(new LiveEquivalence(f).Signature) && profiles.Add(LiveSpan.Profile(terms)),
                            "Block structural diversity");
                        Require(terms.Length == (control ? rank : 51 + rows) && RankBinary.Exact(f, 4) &&
                            check.Analyze(f, false).Relations.Count == 0, "Invalid binary composition");
                        Require(ReplayBlock(starts[i]).SequenceEqual(f), "Block replay");
                        var root = ComposeBlock(RootFor(rows)!, keys[i])!;
                        var (a, c) = BlockSpread(terms, rows);
                        if (control)
                        {
                            Require(root.SequenceEqual(f) && a == 1 && c == 1, "Modified block control");
                            continue;
                        }
                        Require(a >= 2 && c >= 2, "Missing cross-block mixing");
                        var mix = starts[i].Mix!;
                        var raised = RaiseBlock(RankBinary.Pack(root), mix.Anchor, mix.Splits);
                        Verify(RankBinary.Expand(raised), 2, 1);
                        Require(raised.Length == rank + 4 - rows && BitOperations.PopCount(mix.Reduction.Mask) == 6 - rows &&
                            check.Analyze(RankBinary.Expand(raised), false).Relations.Any(r => r.Axis == mix.Reduction.Axis &&
                                r.Weight >= 3), "Missing coordinated dependency");
                        var current = ApplySupport(raised, mix.Reduction);
                        Verify(RankBinary.Expand(current), 2, 1);
                        foreach (var flip in mix.Flips)
                        {
                            if (pass == 0 && i == 0) CheckBlockFlipScores(current, rows);
                            current = ApplySupport(current, flip);
                            Verify(RankBinary.Expand(current), 2, 1);
                        }
                        Require(current.SequenceEqual(terms), "Wrong block path");
                    }
                    BlockJournal(state, seeds, starts, rank, seed);
                    state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
                    seed = -1;
                    depth = 1 - firstDepth;
                }
            }
            int key = 123, plan = 0;
            Require(!state.PrepareBlocks(0, 1, ref key, ref plan, out var empty, out var missing) &&
                missing == null && empty.Length == 0, "Missing source fallback");
            Require(state is { BlockStarts: 16, BlockSeeds: 128, BlockFallbacks: 1 } && state.PendingBlocks.Count == 0 &&
                state.BlockVariants.Count == 4 && state.BlockVariants.Values.All(v => v.Seeds == 32), "Block counters");
            Console.WriteLine(JsonSerializer.Serialize(state.BlockVariants));
            var sample = new Parent(Array.ConvertAll(Binary48.Value[0], x => (byte)x), 0, null);
            var stats = new SourceStats();
            state.KeepIndependentReturns([sample, sample], stats, _ => { }, block: true);
            Require(state.Block48.Count == 1 && state.BlockAccepted == 1 && state.Square48.Count == 0 &&
                state.SquareAccepted == 0 && stats.RejectedSimilar == 1, "Block bank isolation");

            foreach (var path in checkpoints)
            {
                using var file = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var checkpoint = JsonDocument.Parse(file);
                var walk = checkpoint.RootElement.GetProperty("Live").GetProperty("Walk");
                foreach (string name in new[] { "Transitions", "Endpoints" })
                {
                    var queue = walk.GetProperty(name).Deserialize<Queue<GpuTransition>>()!;
                    foreach (var entry in queue)
                        CheckAncestry(entry, MemoryMarshal.Cast<byte, sbyte>(entry.Input));
                    Console.WriteLine($"{path} {name} CPU ancestry verified={queue.Count}");
                }
            }
        }
    }
}
