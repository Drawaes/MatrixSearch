using System.Collections.Concurrent;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        // MATRIX_WALK_CAPTURE=<directory> records the first 400 launches with their inputs, in call
        // order per thread. tools/KernelReplay.cs replays every thread's sequence, because a
        // continuing segment starts from the device state of the call before it.
        private static readonly string? WalkCaptureDirectory = Environment.GetEnvironmentVariable("MATRIX_WALK_CAPTURE");
        private static int walkCaptured, walkThreads;
        private static readonly ConcurrentDictionary<int, int> WalkThreads = new();

        internal static unsafe int DiscoverCapture(int p, int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known,
            int rows, int offset, int descent, uint* metrics, int band, int logical, int* events, sbyte* early, uint* trace)
        {
            if (WalkCaptureDirectory != null && Volatile.Read(ref walkCaptured) < 400)
                CaptureWalk(WalkThreads.GetOrAdd(Environment.CurrentManagedThreadId, _ => Interlocked.Increment(ref walkThreads)),
                    p, rank, limit, steps, mode, count, seeds, random, input, rows, known, offset, descent, metrics, band,
                    logical, events, early, trace);
            return NativeCapture(p, rank, limit, steps, mode, count, seeds, random, input, output, stats, out ms, index,
                known, rows, offset, descent, metrics, band, logical, events, early, trace);
        }

        // Header: thread, p, rank, limit, steps, mode, count, seeds, logical, reserved; random;
        // rows, offset, descent, band, output flags (metrics, events, early, trace), reserved;
        // then the seed forms and the catalogue rows.
        private static unsafe void CaptureWalk(int thread, int p, int rank, int limit, int steps, int mode, int count, int seeds,
            uint random, sbyte* input, int rows, ulong* known, int offset, int descent, uint* metrics, int band, int logical,
            int* events, sbyte* early, uint* trace)
        {
            int slot = Interlocked.Increment(ref walkCaptured) - 1;
            if (slot >= 400)
                return;
            string target = WalkCaptureDirectory!;
            Directory.CreateDirectory(target);
            using var writer = new BinaryWriter(new FileStream(Path.Combine(target, $"walk-{slot:D4}.bin"), FileMode.Create));
            foreach (int value in new[] { thread, p, rank, limit, steps, mode, count, seeds, logical, 0 })
                writer.Write(value);
            writer.Write(random);
            foreach (int value in new[] { rows, offset, descent, band,
                (metrics != null ? 1 : 0) | (events != null ? 2 : 0) | (early != null ? 4 : 0) | (trace != null ? 8 : 0), 0 })
                writer.Write(value);
            writer.Write(new ReadOnlySpan<byte>(input, checked(seeds * rank * 3 * Width)));
            if (rows > 0)
                writer.Write(new ReadOnlySpan<byte>(known, checked(rows * 48 * sizeof(ulong))));
        }

        [LibraryImport("matrix_discovery", EntryPoint = "discover_walk_capture")]
        private static unsafe partial int NativeCapture(int p, int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known,
            int rows, int offset, int descent, uint* metrics, int band, int logical, int* events, sbyte* early, uint* trace);

        internal const int Wide128 = 8, Wide64 = 16, Wide256 = 24, SevenBasis = 32;

        public long BandBatches { get; set; }
        public long BandBlocked { get; set; }
        public long BandResident { get; set; }
        public long BandBudget { get; set; }
        public long BasisMoves { get; set; }
        public long EarlyVerified { get; set; }
        public long EarlyDefect { get; set; }
        public long SquareCaptures { get; set; }
        public long SquareAccepted { get; set; }
        public long Recorded { get; set; }

        // Replaying a reinforced lane starts with the exact injected sum.
        // Binary launch zero uses the fixed 48-row reference catalogue.
        // Save the remaining rows whenever they change, including removals.
        public sealed record LaunchFrame(uint Random, int Mode, byte[]? ExtraRows);
        public sealed record GpuTransition(int Version, string Kind, long Batch, int Seed, int Route, int Source,
            int Lane, int Count, int P, int Denominator, int Limit, int Descent, bool Band, int Offset,
            int LastSteps, byte[] Input, byte[] Output, LaunchFrame[] Frames, byte[]? GraphOrigin,
            string? Origin = null, SquareStart? Square = null, bool Delayed = false, byte[]? Reduced = null,
            BlockStart? Block = null, int OddFlags = 0);
        public Queue<GpuTransition> Transitions { get; set; } = [];
        public Queue<GpuTransition> Endpoints { get; set; } = [];

        internal sealed class Journal(LiveWalk owner, int seed, int route, int source, int count, int den,
            int limit, int descent, bool band, int[][] seeds, string? origin = null,
            SquareStart[]? starts = null, bool delayed = false, SourceStats? profile = null, BlockStart[]? blocks = null, int oddFlags = 0)
        {
            public bool IsBlock => blocks != null;
            public bool Independent => starts != null || IsBlock;
            public string ReturnKind => IsBlock ? "block48" : "square48";
            public long NovelDescents { get; private set; }

            // Undoing prelaunch alignments only restores the square root.
            public void Descent(int rank)
            {
                int root = starts != null ? 49 : blocks != null ? (blocks[0].Rows == 2 ? 52 : 54) : seeds[0].Length / Width;
                if (rank < root)
                    NovelDescents++;
            }

            public SourceStats Profile { get; } = profile ?? new();
            private sealed record Launch(uint Random, byte[]? Injection, ulong[]? Catalogue);
            private readonly List<Launch> launches = [];
            private readonly Dictionary<byte[], (int Lane, int Segment)> samples = [];
            private readonly Dictionary<byte[], Parent> reduced = [];
            private readonly Dictionary<int, int> restarts = [];
            public bool KnownRecorded;
            public bool DefectRecorded;

            public void Begin(uint random, Parent? winner, ulong[]? catalogue) =>
                launches.Add(new(random, winner?.Data, catalogue));

            public void Restart(int lane) => restarts[lane] = launches.Count;

            public void Track(Parent parent, int lane) => samples[parent.Data] = (lane, launches.Count - 1);

            public void TrackReduction(Parent child, Parent root) => reduced[child.Data] = root;

            public void ParentSample(Parent parent, string kind = "parent")
            {
                var root = reduced.GetValueOrDefault(parent.Data) ?? parent;
                if (samples.TryGetValue(root.Data, out var pos))
                    Save(kind, pos.Lane, 1024, root.Data, pos.Segment, root == parent ? null : parent.Data);
            }

            public void Save(string kind, int id, int steps, byte[] data, int segment = -1, byte[]? reduction = null)
            {
                if ((uint)id >= count || steps is < 1 or > 1024)
                    throw new InvalidDataException("Walk capture position");
                int last = segment < 0 ? launches.Count - 1 : segment;
                int start = 0;
                if (restarts.TryGetValue(id, out int reset) && reset <= last)
                    start = reset;
                if (id % 4 == 0)
                    for (int k = last; k > start; k--)
                        if (launches[k].Injection != null)
                        {
                            start = k;
                            break;
                        }
                byte[] input = launches[start].Injection ??
                    MemoryMarshal.AsBytes(Pack(seeds[id % seeds.Length]).AsSpan()).ToArray();
                var frames = new LaunchFrame[last - start + 1];
                ulong[]? previous = null;
                for (int k = start; k <= last; k++)
                {
                    var item = launches[k];
                    byte[]? rows = null;
                    if (item.Catalogue != null && previous != item.Catalogue)
                        rows = MemoryMarshal.AsBytes(item.Catalogue.AsSpan(DeviceKnown.Value.Length)).ToArray();
                    previous = item.Catalogue;
                    frames[k - start] = new(item.Random, k == 0 ? 1 : item.Injection == null ? 2 : 3, rows);
                }
                var queue = kind is "endpoint" or "square48" or "block48" ? owner.Endpoints : owner.Transitions;
                while (queue.Count >= 16)
                    queue.Dequeue();
                queue.Enqueue(new(2, kind, owner.Batches, seed, route, source, id, count, Routes[route].P, den,
                    limit, descent, band, start * 1024, steps, input, data, frames,
                    source >= 0 && start > 0 ? MemoryMarshal.AsBytes(Pack(seeds[0]).AsSpan()).ToArray() : null,
                    origin, starts?[id % seeds.Length], delayed, reduction, blocks?[id % seeds.Length], oddFlags));
                owner.Recorded++;
            }
        }

        internal static void CheckAncestry(GpuTransition item, ReadOnlySpan<sbyte> input)
        {
            if (item.Block is { } block)
            {
                if (item.Version != 2 || item.Route != 3 || item.Source != -1 || item.P != 2 || item.Band ||
                    item.Square != null || item.Delayed || item.Kind == "square48" || item.Origin != BlockName(block) ||
                    item.Limit <= input.Length / Width || item.Limit > 64 || item.Frames.Any(x => x.Mode == 3) ||
                    !input.SequenceEqual(Pack(ReplayBlock(block))))
                    throw new InvalidDataException("Invalid block ancestry");
            }
            else if (item.Kind == "block48" || item.Origin?.StartsWith("BinaryBlock", StringComparison.Ordinal) == true)
                throw new InvalidDataException("Missing block ancestry");
            else if (item.Square is { } square)
            {
                var plan = new SquarePlan(square.Moves.Length, item.Limit, item.Delayed);
                if (item.Version != 2 || item.Route != 3 || item.Source != -1 || item.P != 2 || item.Band ||
                    item.Limit is < 53 or > 55 || item.Origin != plan.Name ||
                    item.Frames.Any(x => x.Mode == 3) || !input.SequenceEqual(Pack(ReplaySquare(square))))
                    throw new InvalidDataException("Invalid Strassen ancestry");
            }
            else if (item.Delayed || item.Version == 2 &&
                (item.Kind == "square48" || item.Origin?.StartsWith("Strassen", StringComparison.Ordinal) == true))
                throw new InvalidDataException("Missing Strassen ancestry");
        }

        // Single-walk replay has private device buffers. It returns one word
        // per attempted move, including zero for no change. Circuit words
        // contain the cyclic start and grouping bit for the ten-column scan.
        public static unsafe uint[] Replay(GpuTransition item)
        {
            if ((item.OddFlags & ~56) != 0 || item.OddFlags != 0 && (item.Version != 2 || item.P != 7) ||
                item.Version is not (1 or 2) || item.Count is < 1 or > 65536 || (uint)item.Lane >= item.Count ||
                item.Offset < 0 || item.Offset % 1024 != 0 || item.Offset > 64512 ||
                item.LastSteps is < 1 or > 1024 || item.Frames.Length is < 1 or > 64 ||
                item.Offset + item.Frames.Length * 1024 > 65536 || item.P is not (0 or 2 or 3 or 5 or 7) ||
                item.Denominator != 1 && (item.P != 0 || item.Denominator != 16))
                throw new InvalidDataException("Invalid GPU transition");
            var input = MemoryMarshal.Cast<byte, sbyte>(item.Input);
            var expected = MemoryMarshal.Cast<byte, sbyte>(item.Output);
            Verify(Expand(input), item.P, item.Denominator);
            Verify(Expand(expected), item.P, item.Denominator);
            CheckAncestry(item, input);
            int flags = item.OddFlags | (item.Version == 2 ? ProfileFlag : 0) | (item.Delayed ? DelayFlag : 0) |
                (item.Band ? BandFlag : 0);
            int rank = input.Length / Width;
            var output = new sbyte[33 * 64 * Width];
            var moves = new uint[item.Frames.Length * 1024];
            ulong[]? catalogue = item.P == 2 ? DeviceKnown.Value : null;
            Stats stat = default;
            uint* metrics = stackalloc uint[6];
            for (int k = 0; k < item.Frames.Length; k++)
            {
                var frame = item.Frames[k];
                if (frame.ExtraRows is { } extra)
                {
                    if (item.P != 2 || extra.Length % (48 * sizeof(ulong)) != 0)
                        throw new InvalidDataException("Invalid replay catalogue");
                    catalogue = [.. DeviceKnown.Value, .. MemoryMarshal.Cast<byte, ulong>(extra)];
                }
                int rows = (catalogue?.Length ?? 0) / 48;
                int steps = k + 1 == item.Frames.Length ? item.LastSteps : 1024;
                fixed (sbyte* x = input, y = output)
                fixed (int* slots = new int[34 + (rows + 31) / 32], events = new int[35 + rows + ProfileWords])
                fixed (ulong* known = catalogue)
                fixed (uint* trace = &moves[k * 1024])
                {
                    int rc = DiscoverCapture(item.P, rank, item.Limit, steps, k == 0 ? 1 : 2, 1, 1, frame.Random,
                        x, y, &stat, out _, slots, known, rows, item.Offset + k * 1024, item.Descent, metrics,
                        flags, item.Lane, events, null, trace);
                    if (rc != 0)
                        throw new InvalidOperationException($"GPU replay error {rc}");
                }
            }
            var actual = output.AsSpan(0, stat.Rank * Width);
            // Known rows are stored in catalogue order rather than lane order.
            if (item.Kind == "known" ? Key(actual, 2) != Key(expected, 2) : !actual.SequenceEqual(expected))
                throw new InvalidDataException("GPU transition replay mismatch");
            if (item.Reduced is { } reduced)
            {
                var cpu = new Descent(item.P, item.Denominator);
                cpu.Run(Expand(actual));
                if (cpu.Best == null || !Pack(cpu.Best.Factors).AsSpan().SequenceEqual(MemoryMarshal.Cast<byte, sbyte>(reduced)))
                    throw new InvalidDataException("Host reduction replay mismatch");
            }
            return moves[..((item.Frames.Length - 1) * 1024 + item.LastSteps)];
        }
    }
}
