using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using static RankGpu;

internal static partial class CircuitDeviceChecks
{
    private const ulong All = (1UL << 48) - 1;
    private static int cases;
    private static long tested;

    private static void Main(string[] args)
    {
        if (args is ["--cpu-fallback"])
        {
            // Keep this branch CPU-only even when the build includes CUDA binaries.
            NativeLibrary.SetDllImportResolver(typeof(RankGpu).Assembly, static (name, _, _) =>
                name == "matrix_circuits" ? throw new DllNotFoundException(name) : 0);
            ulong[][] roots = [Fixture().Terms];
            var actual = LiveCircuitDevice.Enumerate(roots);
            VerifySets(roots, CpuSets(roots), actual);
            if (LiveCircuitDevice.Fallbacks != 3 || actual.Ms != 0)
                throw new Exception("Expected a CPU fallback on each axis with zero device time.");
            Console.WriteLine("CPU-only fallback passed for all three axes.");
            return;
        }
        if (args is ["--exact", var db])
        {
            BenchmarkEnumeration(db);
            return;
        }
        EnumerationChecks();
        if (args is ["--benchmark"])
        {
            Benchmark();
            return;
        }
        Edges();
        Witness();
        if (args is not ["--smoke"])
        {
            Exhaustive();
            DenseHits();
            RandomTests();
            Boundaries();
            GeneratedSupports();
        }
        Console.WriteLine($"Passed {cases} batches, {tested:N0} masks against scalar GF(2) elimination.");
    }

    // Build rows from individual selected terms. Count pivots by Gaussian
    // elimination independently of the packed CUDA nonzero-row test.
    private static int Rank(ulong[] terms, int axis, ulong mask)
    {
        Span<uint> rows = stackalloc uint[16];
        rows.Clear();
        int left = (axis + 1) % 3 * 16, right = (axis + 2) % 3 * 16;
        for (; mask != 0; mask &= mask - 1)
        {
            ulong term = terms[BitOperations.TrailingZeroCount(mask)];
            uint u = (ushort)(term >> left), v = (ushort)(term >> right);
            for (int i = 0; i < 16; i++)
                if (((u >> i) & 1) != 0)
                    rows[i] ^= v;
        }
        int rank = 0;
        for (int bit = 0; bit < 16; bit++)
        {
            int pivot = rank;
            while (pivot < 16 && (rows[pivot] & (1u << bit)) == 0)
                pivot++;
            if (pivot == 16)
                continue;
            (rows[rank], rows[pivot]) = (rows[pivot], rows[rank]);
            for (int i = rank + 1; i < 16; i++)
                if ((rows[i] & (1u << bit)) != 0)
                    rows[i] ^= rows[rank];
            rank++;
        }
        return rank;
    }

    private static ulong[] Reference(ulong[] terms, int axis, ulong[] masks)
    {
        List<ulong> result = [];
        foreach (ulong mask in masks)
            if (Rank(terms, axis, mask) == 1)
                result.Add(mask);
        return result.ToArray();
    }

    private static ulong[] Check(ulong[] terms, int axis, ulong[] masks)
    {
        ulong[] original = [.. masks], products = [.. terms];
        var expected = Reference(terms, axis, masks);
        var (actual, ms) = LiveCircuitDevice.Search(terms, axis, masks);
        if (!masks.SequenceEqual(original) || !terms.SequenceEqual(products))
            throw new Exception("Modified input");
        if (!(ms >= 0 && float.IsFinite(ms)) || (masks.Length == 0 && ms != 0))
            throw new Exception($"Invalid CUDA time {ms}");
        if (!expected.SequenceEqual(actual))
            throw new Exception($"Axis {axis}, {masks.Length} masks: expected {expected.Length} hits, got {actual.Length} or order mismatch");
        cases++;
        tested += masks.Length;
        return actual;
    }

    private static void Invalid(ulong[] terms, int axis, ulong[] masks)
    {
        try
        { LiveCircuitDevice.Search(terms, axis, masks); }
        catch (ArgumentException) { return; }
        throw new Exception("Accepted invalid input");
    }

    private static ulong Pack(int axis, uint free, uint u, uint v) =>
        ((ulong)free << (16 * axis)) | ((ulong)u << (16 * ((axis + 1) % 3))) |
        ((ulong)v << (16 * ((axis + 2) % 3)));

    private static void Edges()
    {
        var zero = new ulong[48];
        Invalid(null!, 0, []);
        Invalid(zero, 0, null!);
        Invalid(new ulong[47], 0, [1]);
        Invalid(new ulong[49], 0, [1]);
        Invalid(zero, -1, []);
        Invalid(zero, 3, [1]);
        Invalid([.. zero[..47], 1UL << 48], 2, [1]);
        Invalid(zero, 0, [1UL << 48]);
        Invalid(zero, 2, [All, 1UL << 63]);
        Check(zero, 2, []);
        Check(zero, 1, [0, 1, All]);
        for (int axis = 0; axis < 3; axis++)
        {
            var terms = new ulong[48];
            terms[0] = Pack(axis, 0, 0x8001, 0x8080);
            terms[1] = Pack(axis, 1, 0x8001, 0x8080);
            terms[2] = Pack(axis, 1, 0x8001, 0xffff);
            terms[3] = Pack(axis, 1, 0x1234, 0);
            terms[4] = Pack(axis, 1, 0, 0xabcd);
            terms[47] = Pack(axis, 0xffff, 0x8000, 0x8000);
            const ulong last = 1UL << 47;
            ulong[] hits = Check(terms, axis, [0, last, 3, 5, 8, last | 1, 3, 7, 1, 2, 5, 16, last]);
            if (!hits.SequenceEqual([last, 5UL, 7UL, 1UL, 2UL, 5UL, last]))
                throw new Exception("Cancellation, zero factor or multiplicity");
            Check(terms, axis, [last, last, 1, 2, 1, last]);
        }
    }

    private static (ulong[] Terms, int Axis, ulong Mask) Fixture()
    {
        using var stream = typeof(CircuitDeviceChecks).Assembly.GetManifestResourceStream("witness.json")!;
        using var file = JsonDocument.Parse(stream);
        var exchange = file.RootElement.GetProperty("Proof").GetProperty("Exchange");
        return (file.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!,
            exchange.GetProperty("Axis").GetInt32(), exchange.GetProperty("Mask").GetUInt64());
    }

    private static void Witness()
    {
        var (terms, axis, mask) = Fixture();
        ulong[] masks = [mask, All, .. Enumerable.Range(0, 48).Select(i => All ^ (1UL << i)), mask];
        for (int a = 0; a < 3; a++)
        {
            var hits = Check(terms, a, masks);
            if (a == axis && hits.Count(m => m == mask) != 3)
                throw new Exception("Missing certified exchange");
        }
    }

    private static void GeneratedSupports()
    {
        var (terms, axis, witness) = Fixture();
        for (int a = 0; a < 3; a++)
        {
            var masks = CircuitSupports.Generate(terms, a, 96 + a);
            var hits = Check(terms, a, masks);
            if (a == axis && !hits.Contains(witness))
                throw new Exception("Lost known exchange in generated batch");
            Console.WriteLine($"Vertex 172 axis={a} generated={masks.Length} rankOne={hits.Length}");
        }
    }

    private static void Exhaustive()
    {
        // All 4x4 binary matrices embedded across both packed halves. Use
        // nonconsecutive products spanning every byte of the support.
        int[] rows = [0, 3, 8, 15], columns = [1, 7, 14, 15];
        var masks = new ulong[1 << 16];
        var terms = new ulong[48];
        for (int axis = 0; axis < 3; axis++)
        {
            for (int j = 0; j < 16; j++)
            {
                int bit = (47 + 7 * j) % 48;
                terms[bit] = Pack(axis, (uint)(j + 1), 1u << rows[j / 4], 1u << columns[j % 4]);
                for (int k = 0; k < (1 << j); k++)
                    masks[k + (1 << j)] = masks[k] | (1UL << bit);
            }
            if (Check(terms, axis, masks).Length != 15 * 15)
                throw new Exception("Incorrect 4x4 rank-one count");
        }
    }

    private static void RandomTests()
    {
        var rng = new Random(91472);
        ulong Word() => (ulong)rng.NextInt64(1L << 48);
        for (int axis = 0; axis < 3; axis++)
        {
            var terms = Enumerable.Range(0, 48).Select(_ => Word()).ToArray();
            for (int i = 0; i < 12; i++)
                terms[2 * i + 1] = terms[2 * i];
            for (int i = 24; i < 32; i++)
                terms[i] = Pack(axis, 1, (ushort)Word(), 0x8041);
            var masks = new ulong[32769];
            for (int i = 0; i < masks.Length; i++)
            {
                ulong cancel = Word() & 0x555555;
                masks[i] = (i % 4) switch
                {
                    0 => cancel * 3,
                    1 => cancel * 3 | (Word() & 255) << 24,
                    2 => 1UL << rng.Next(48),
                    _ => Word()
                };
            }
            Check(terms, axis, masks);
            Check(terms, (axis + 1) % 3, masks);
        }
    }

    private static void DenseHits()
    {
        // A common left factor makes every nonempty subset of these sixteen
        // independent right factors rank one. Sweep every 16-bit row pattern.
        var terms = new ulong[48];
        for (int bit = 0; bit < 16; bit++)
            terms[32 + bit] = Pack(1, 1, 0xf3cf, 1u << bit);
        var masks = Enumerable.Range(1, 65535).Select(i => (ulong)i << 32).ToArray();
        new Random(342).Shuffle(masks);
        var hits = Check(terms, 1, masks);
        if (!hits.SequenceEqual(masks) || ReferenceEquals(hits, masks))
            throw new Exception("All-hit ordering or alias");
        masks[32] = masks[256] = masks[32768] = 0;
        if (Check(terms, 1, masks).Length != masks.Length - 3)
            throw new Exception("Dense-hit compaction");
    }

    private static void Boundaries()
    {
        var (terms, axis, witness) = Fixture();
        foreach (int n in new[] { 1, 31, 32, 33, 255, 256, 257, 524288 + 35 })
        {
            var masks = new ulong[n];
            for (int i = 0; i < n; i++)
                masks[i] = i % 3 == 0 ? 0 : 1UL << (i % 48);
            masks[^1] = witness;
            Check(terms, axis, masks);
            if (n > 524288)
            {
                masks[^1] |= 1UL << 63;
                Invalid(terms, axis, masks);
                masks[^1] = 0;
                Check(terms, axis, masks[..33]);
            }
        }
    }

    private static void Benchmark()
    {
        var (terms, axis, witness) = Fixture();
        var random = new Random(813);
        LiveCircuitDevice.Search(terms, axis, [witness]);
        Measure(CircuitSupports.Generate(terms, axis, 96 + axis));
        foreach (int n in new[] { 32768, 131072, 300000 })
        {
            var masks = new ulong[n];
            for (int i = 0; i < n; i++)
            {
                ulong support = 0;
                while (BitOperations.PopCount(support) < 6)
                    support |= 1UL << random.Next(48);
                masks[i] = (i % 3) switch
                {
                    0 => support,
                    1 => All ^ support,
                    _ => (ulong)random.NextInt64(1L << 48)
                };
                if (i % 997 == 0)
                    masks[i] = witness;
            }
            Measure(masks);
        }

        void Measure(ulong[] masks)
        {
            long start = Stopwatch.GetTimestamp();
            var reference = Reference(terms, axis, masks);
            double cpu = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            double[] kernel = new double[15], wall = new double[15];
            for (int trial = 0; trial < wall.Length; trial++)
            {
                start = Stopwatch.GetTimestamp();
                var result = LiveCircuitDevice.Search(terms, axis, masks);
                wall[trial] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                kernel[trial] = result.Ms;
                if (!result.Masks.SequenceEqual(reference))
                    throw new Exception("Benchmark mismatch");
            }
            Array.Sort(kernel);
            Array.Sort(wall);
            Console.WriteLine($"masks={masks.Length} hits={reference.Length} median CUDA={kernel[kernel.Length / 2]:F4} ms wall={wall[wall.Length / 2]:F4} ms minWall={wall[0]:F4} ms scalar={cpu:F2} ms");
        }
    }
}
