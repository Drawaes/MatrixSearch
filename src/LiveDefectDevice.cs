using System.Diagnostics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        [LibraryImport("matrix_discovery", EntryPoint = "discover_defect3")]
        private static unsafe partial int Native(int p, int rank, int count, byte* input,
            int* output, out float kernelMs, out float uploadMs);

        // MATRIX_DEFECT_CAPTURE=<directory> records the first 32 scored batches before
        // their upload. tools/KernelReplay.cs replays the files through the same entry point.
        private static readonly string? CaptureDirectory = Environment.GetEnvironmentVariable("MATRIX_DEFECT_CAPTURE");
        private static int captured;

        internal static unsafe int DiscoverDefect3(int p, int rank, int count, byte* input,
            int* output, out float kernelMs, out float uploadMs)
        {
            if (CaptureDirectory != null && Volatile.Read(ref captured) < 32)
                Capture(p, rank, count, input);
            return Native(p, rank, count, input, output, out kernelMs, out uploadMs);
        }

        private static unsafe void Capture(int p, int rank, int count, byte* input)
        {
            int index = Interlocked.Increment(ref captured) - 1;
            if (index >= 32)
                return;
            string target = CaptureDirectory!;
            Directory.CreateDirectory(target);
            using var writer = new BinaryWriter(new FileStream(Path.Combine(target, $"defect-{index:D3}.bin"), FileMode.Create));
            writer.Write(p);
            writer.Write(rank);
            writer.Write(count);
            writer.BaseStream.Write(new ReadOnlySpan<byte>(input, count * rank * Width));
        }

        [LibraryImport("matrix_discovery", EntryPoint = "defect_host_alloc")]
        private static partial int HostAlloc(out nint pointer, nuint bytes);

        [LibraryImport("matrix_discovery", EntryPoint = "defect_host_free")]
        private static partial int HostFree(nint pointer);

        private sealed class HostPages : SafeHandle
        {
            internal HostPages(nint address) : base(IntPtr.Zero, true) => SetHandle(address);
            public override bool IsInvalid => handle == IntPtr.Zero;
            protected override bool ReleaseHandle() => HostFree(handle) == 0;
        }

        // One buffer is being filled, one is being scored, and one can be
        // undergoing CPU selection. The scheduler transfers exclusive ownership.
        internal sealed class ProposalBuffer
        {
            private byte[] managed = [];
            private HostPages? pages;
            private int capacity;
            private bool attempted;
            internal int[] Hashes = [];
            internal int[] Islands = [];
            internal int[] Scores = [];
            internal Trial[] Trials = [];
            internal TransitionPlan? Plan;
            internal Exploration? Search;
            internal readonly FactorComparer Comparer;
            internal readonly HashSet<int> Seen;

            internal ProposalBuffer()
            {
                Comparer = new(this);
                Seen = new(Comparer);
            }

            internal unsafe Span<byte> Input => pages == null ? managed :
                new Span<byte>((void*)pages.DangerousGetHandle(), capacity);

            internal void EnsureCapacity(int count)
            {
                int bytes = count * 47 * Width;
                if (capacity >= bytes)
                    return;
                managed = GC.AllocateUninitializedArray<byte>(bytes);
                Hashes = new int[count];
                Islands = new int[count];
                Array.Fill(Islands, -1);
                Scores = new int[3 * count];
                Trials = new Trial[count];
                capacity = bytes;
                pages = null;
                attempted = false;
            }

            // CUDA allocation occurs on the scheduler thread. Only the first
            // batch after growth needs a copy. Subsequent producers write to
            // the pinned region directly and the selector reads those bytes.
            internal bool Pin(int used)
            {
                if (attempted)
                    return pages != null;
                attempted = true;
                int rc = HostAlloc(out nint address, (nuint)capacity);
                if (rc == 2)
                    return false; // cudaErrorMemoryAllocation
                if (rc != 0)
                    throw new InvalidOperationException($"Defect host allocation failed ({rc})");
                pages = new(address);
                managed.AsSpan(0, used).CopyTo(Input);
                managed = [];
                return true;
            }
        }

        internal long uploadBytes, pinnedBatches, pageableBatches;
        private double uploadMs, scoreWallMs, kernelMs;

        internal unsafe float ScoreDevice(Population s, int count)
        {
            long start = Stopwatch.GetTimestamp();
            int bytes = count * s.Rank * Width;
            bool pinned = foreground.Pin(bytes);
            fixed (byte* x = foreground.Input)
            fixed (int* z = foreground.Scores)
            {
                int rc = DiscoverDefect3(s.P, s.Rank, count, x, z, out float ms, out float transfer);
                GC.KeepAlive(foreground);
                if (rc != 0)
                    throw new InvalidOperationException($"Discovery GPU error {rc}");
                if (pinned)
                    pinnedBatches++;
                else
                    pageableBatches++;
                uploadBytes += bytes;
                uploadMs += transfer;
                kernelMs += ms;
                scoreWallMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                return ms;
            }
        }
    }
}
