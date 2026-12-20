using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        public static void BlockControl()
        {
            var state = new LiveWalk();
            Require(Enumerable.Range(0, 12).Select(i => BlockRows(i)).SequenceEqual(
                [0, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0, 0]), "Block rotation");
            foreach (int rows in new[] { 2, 3 })
            {
                int rank = rows == 2 ? 52 : 54;
                Require(state.PrepareBlocks(rows, 16, 337, out var seeds, out var starts), BlockName(rows));
                Console.WriteLine($"{BlockName(rows)} seeds={seeds.Length} dependent={state.BlockDependent} duplicates={state.BlockDuplicates}");
                Require(seeds.Length == 8, "Block coverage");
                Require(seeds.Select(f => new LiveEquivalence(f).Signature).Distinct().Count() == seeds.Length &&
                    seeds.Select(f => LiveSpan.Profile(RankBinary.Pack(f))).Distinct().Count() == seeds.Length, "Structural diversity");
                for (int i = 0; i < seeds.Length; i++)
                {
                    var f = seeds[i];
                    Require(f.Length == rank * Width && RankBinary.Exact(f, 4) &&
                        new DependencySearch(2).Analyze(f, false).Relations.Count == 0, "Invalid binary composition");
                    Require(ComposeBlock(RootFor(rows)!, starts![i].Seed)!.SequenceEqual(f), "Block replay");
                    // Exactly one A and one C now use both row blocks.
                    var terms = RankBinary.Pack(f);
                    ulong a = (1UL << (4 * rows)) - 1, c = ((1UL << rows) - 1) * 0x1111UL << 32;
                    Require(terms.Count(t => (t & a) != 0 && (t & (Leg(0) ^ a)) != 0) == 1 &&
                        terms.Count(t => (t & c) != 0 && (t & (Leg(2) ^ c)) != 0) == 1, "Missing cross-block flip");
                }
                var journal = new Journal(state, 337, 3, -1, 16, 1, rank + 2, 1024, false,
                    seeds, BlockName(rows), blocks: starts);
                journal.Descent(rank);
                journal.Descent(rank - 1);
                Require(journal.Independent && journal.NovelDescents == 1 && journal.ReturnKind == "block48",
                    "Block descent accounting");
                journal.Begin(100, null, DeviceKnown.Value);
                journal.Begin(101, null, DeviceKnown.Value);
                journal.Save("sample", 13, 1024, Array.ConvertAll(seeds[5], x => (byte)x));
                var entry = JsonSerializer.Deserialize<GpuTransition>(JsonSerializer.Serialize(state.Transitions.Last()))!;
                Require(entry.Block == starts![5] && entry.Square == null && entry.Frames.Length == 2 &&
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
                Reject(entry with { Origin = BlockName(5 - rows) });
                Reject(entry with { Frames = [new(100, 3, null)] });
            }
            Require(!state.PrepareBlocks(0, 1, 123, out var empty, out var missing) &&
                missing == null && empty.Length == 0, "Missing source fallback");
            var copy = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            Require(copy is { BlockStarts: 2, BlockSeeds: 16, BlockFallbacks: 1 }, "Block counters");
            // Exercise the retention filters with a disposable 48-term fixture.
            var sample = new Parent(Array.ConvertAll(Binary48.Value[0], x => (byte)x), 0, null);
            var stats = new SourceStats();
            copy.KeepIndependentReturns([sample, sample], stats, _ => { }, block: true);
            Require(copy.Block48.Count == 1 && copy.BlockAccepted == 1 && copy.Square48.Count == 0 &&
                copy.SquareAccepted == 0 && stats.RejectedSimilar == 1, "Block bank isolation");
        }
    }
}
