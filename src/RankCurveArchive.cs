using System.IO.Compression;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed record CurveEntry(ulong Key, byte[] Data, long[] Next);
    internal sealed partial class Progress
    {
        public List<CurveEntry> CurveArchive { get; set; } = [];
        public long MergeChecks { get; set; }
        public long CurveMerges { get; set; }
        public long CurveCycles { get; set; }
        public long CurveRedirects { get; set; }
        public long CurveSlots { get; set; }
        public int CheckedSeeds { get; set; }
        internal HashSet<ulong> CurveKeys = [];
        internal PriorityQueue<int, (long Ordinal, int Index)>[] CurveQueues = NewCurveQueues();
        internal static PriorityQueue<int, (long Ordinal, int Index)>[] NewCurveQueues() =>
            Enumerable.Range(0, 4).Select(_ => new PriorityQueue<int, (long, int)>()).ToArray();
    }

    private static int[] UnpackCurve(CurveEntry entry)
    {
        var values = new int[48 * Width];
        var bytes = MemoryMarshal.AsBytes(values.AsSpan());
        if (!BrotliDecoder.TryDecompress(entry.Data, bytes, out int written) || written != bytes.Length)
            throw new InvalidDataException("Invalid rational seed data");
        return values;
    }

    private static void IndexCurve(Progress h, int index)
    {
        var e = h.CurveArchive[index];
        if (e.Next.Length != 4 || e.Next.Any(n => n < 0 || n == long.MaxValue) || !h.CurveKeys.Add(e.Key))
            throw new InvalidDataException("Invalid rational seed coverage");
        for (int i = 0; i < 4; i++)
            h.CurveQueues[i].Enqueue(index, (e.Next[i], index));
    }

    private static void StoreCurve(Progress h, int[] g)
    {
        ulong key = Fingerprint(Array.ConvertAll(g, x => x / (double)Scale));
        if (h.CurveKeys.Contains(key))
        {
            h.CurveDuplicateSeeds++;
            return;
        }
        var bytes = MemoryMarshal.AsBytes(g.AsSpan());
        byte[] buffer = new byte[BrotliEncoder.GetMaxCompressedLength(bytes.Length)];
        if (!BrotliEncoder.TryCompress(bytes, buffer, out int written, quality: 2, window: 14))
            throw new InvalidOperationException("Cannot compress rational seed");
        h.CurveArchive.Add(new(key, buffer[..written], new long[4]));
        IndexCurve(h, h.CurveArchive.Count - 1);
    }

    // A restored archive is untrusted. Bound every operand before using
    // Int128 (48 * (64 * Scale)^3 fits), then check all tensor entries.
    private static bool ValidArchivedCurve(int[] g)
    {
        if (g.Length != 48 * Width || g.Any(x => Math.Abs((long)x) > 64L * Scale) || !HasProducts(g))
            return false;
        var sums = new Int128[4096];
        for (int t = 0; t < g.Length; t += Width)
            for (int i = 0; i < 16; i++)
            {
                if (g[t + i] == 0)
                    continue;
                for (int j = 0; j < 16; j++)
                {
                    long p = (long)g[t + i] * g[t + 16 + j];
                    if (p == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        sums[256 * i + 16 * j + k] += (Int128)p * g[t + 32 + k];
                }
            }
        var target = Formulas.Target(4);
        for (int i = 0; i < 4096; i++)
            if (sums[i] != (Int128)Scale * Scale * Scale * target[i])
                return false;
        return true;
    }

    private static void RestoreCurves(Progress h)
    {
        if (h.CheckedSeeds < 0 || h.CheckedSeeds > h.CurveArchive.Count)
            throw new InvalidDataException("Invalid exact merge cursor");
        h.CurveKeys.Clear();
        foreach (var q in h.CurveQueues)
            q.Clear();
        for (int i = 0; i < h.CurveArchive.Count; i++)
        {
            var entry = h.CurveArchive[i];
            var g = UnpackCurve(entry);
            if (!ValidArchivedCurve(g) || entry.Key != Fingerprint(Array.ConvertAll(g, x => x / (double)Scale)))
                throw new InvalidDataException("Damaged rational seed");
            IndexCurve(h, i);
        }
        foreach (var seed in h.RationalSeeds)
            StoreCurve(h, seed);
        h.RationalSeeds = [];
    }

    private static int[]? CheckCurveMerges(Progress h)
    {
        while (h.CheckedSeeds < h.CurveArchive.Count)
        {
            var g = UnpackCurve(h.CurveArchive[h.CheckedSeeds]);
            h.MergeChecks++;
            if (RationalMerge(g) is { } answer)
            {
                h.CurveMerges++;
                return answer;
            }
            h.CheckedSeeds++;
        }
        return null;
    }

    private static (int[] Seed, long Ordinal) DrawCurve(Progress h, int route)
    {
        if (h.RationalSeeds.Length != 0)
            RestoreCurves(h);
        var q = h.CurveQueues[route];
        int index = q.Dequeue();
        var e = h.CurveArchive[index];
        long ordinal = e.Next[route]++;
        q.Enqueue(index, (ordinal + 1, index));
        return (UnpackCurve(e), ordinal);
    }
}
