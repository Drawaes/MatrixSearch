using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using Microsoft.Data.Sqlite;
using static RankGpu;

internal static partial class CircuitDeviceChecks
{
    private static ulong[][] CpuSets(ulong[][] roots)
    {
        var masks = new ulong[3 * roots.Length][];
        for (int i = 0; i < masks.Length; i++)
            masks[i] = ExactSupports.Find(roots[i / 3], i % 3);
        return masks;
    }

    private static void VerifySets(ulong[][] roots, ulong[][] expected, (ulong[][] Masks, float Ms) result)
    {
        if (result.Masks.Length != roots.Length * 3 || !float.IsFinite(result.Ms) || result.Ms < 0)
            throw new Exception("Invalid enumeration shape or time");
        for (int i = 0; i < result.Masks.Length; i++)
        {
            ulong[] actual = result.Masks[i];
            if (actual.Length != expected[i].Length || !expected[i].ToHashSet().SetEquals(actual))
                throw new Exception($"Set mismatch at root {i / 3}, axis {i % 3}: {actual.Length} vs {expected[i].Length}");
            foreach (ulong m in actual)
                if (m > All || BitOperations.PopCount(m) < 2 || Rank(roots[i / 3], i % 3, m) != 1)
                    throw new Exception($"Invalid support {m:X}");
        }
    }

    private static void EnumerationChecks()
    {
        var (fixture, axis, witness) = Fixture();
        var empty = LiveCircuitDevice.Enumerate([]);
        if (empty.Masks.Length != 0 || empty.Ms != 0)
            throw new Exception("Nonempty result");
        var zero = LiveCircuitDevice.Enumerate([new ulong[48]]);
        if (zero.Masks.Length != 3 || zero.Masks.Any(x => x.Length != 0))
            throw new Exception("Nonempty zero map");
        foreach (ulong[] bad in new ulong[][] { null!, new ulong[47], new ulong[49], [.. fixture[..47], 1UL << 48] })
        {
            try
            { LiveCircuitDevice.Enumerate([fixture, bad]); }
            catch (ArgumentException) { continue; }
            throw new Exception("Invalid root accepted");
        }

        var rng = new Random(1169);
        var root = Enumerable.Range(0, 48).Select(_ => (ulong)rng.NextInt64(1L << 48)).ToArray();
        for (int a = 0; a < 3; a++)
        {
            // Two equal left factors generate a genuine pair. A different
            // pair shares its right factor, so their projected rows can cancel.
            root[4 * a] = Pack(a, 1, 0x8081, 1);
            root[4 * a + 1] = Pack(a, 2, 0x8081, 2);
            root[4 * a + 2] = Pack(a, 1, 1, 0xffff);
            root[4 * a + 3] = Pack(a, 2, 2, 0xffff);
        }
        // Make a real nonzero row disappear in all eight projection bits.
        // Such a support is accepted exactly once by the zero-pattern warp.
        int[] projection = [0xa691, 0x378e, 0xf153, 0x7cc4, 0x256f, 0x89fa, 0xd4b1, 0x4b3d];
        int[] invisible = Enumerable.Range(1, 65535).Where(x =>
            projection.All(row => (BitOperations.PopCount((uint)(x & row)) & 1) == 0)).Take(8).ToArray();
        int hidden = invisible[0];
        root[46] = Pack(0, 1, (uint)hidden, 0x8000);
        root[47] = Pack(0, 2, (uint)hidden, 0x8001);
        // Keeping free legs 1 and 2 across all three axes creates hundreds
        // of additional solutions. Reserve that case for the overflow test.
        var dense = (ulong[])root.Clone();
        for (int j = 0; j < 12; j++)
        {
            int shift = (j / 4) * 16;
            root[j] = (root[j] & ~(65535UL << shift)) | ((ulong)rng.Next(1, 65536) << shift);
        }
        ulong[][] inputs = [fixture, root, fixture];
        ulong[][] expected = CpuSets(inputs);
        if (!expected[axis].Contains(witness) || !expected[3].Contains(3UL << 46))
            throw new Exception("Missing certified exchange or hidden support");
        long before = LiveCircuitDevice.Fallbacks;
        VerifySets(inputs, expected, LiveCircuitDevice.Enumerate(inputs));
        VerifySets(inputs, expected, LiveCircuitDevice.EnumerateBatch(inputs, 8, 2, 128));
        if (LiveCircuitDevice.Fallbacks != before)
            throw new Exception("Unexpected CPU fallback in device controls");
        before = LiveCircuitDevice.Fallbacks;
        VerifySets([dense], CpuSets([dense]), LiveCircuitDevice.Enumerate([dense]));
        if (LiveCircuitDevice.Fallbacks - before != 3)
            throw new Exception("Expected dense output overflow");
        before = LiveCircuitDevice.Fallbacks;
        VerifySets(inputs, expected, LiveCircuitDevice.EnumerateBatch(inputs, 8, 2, 1));
        if (LiveCircuitDevice.Fallbacks - before < 3)
            throw new Exception("Expected output overflow");
        // Eight projection-invisible products force eight free bits on
        // axis zero, while the true support count is well below capacity.
        var deficient = (ulong[])root.Clone();
        for (int i = 0; i < invisible.Length; i++)
            deficient[20 + i] = (deficient[20 + i] & ~(65535UL << 16)) | ((ulong)invisible[i] << 16);
        var few = CpuSets([deficient]);
        if (few.Any(set => set.Length > 128))
            throw new Exception("Invalid nullspace control");
        before = LiveCircuitDevice.Fallbacks;
        VerifySets([deficient], few, LiveCircuitDevice.Enumerate([deficient]));
        if (LiveCircuitDevice.Fallbacks - before != 1)
            throw new Exception("Missing nullspace fallback");
        Console.WriteLine("Full sets, hidden support, duplicate roots, certified exchange, partial tile and both overflow controls passed.");
    }

    private static ulong[][] LoadRoots(string path)
    {
        var sql = new SqliteConnectionStringBuilder { DataSource = path, Mode = SqliteOpenMode.ReadOnly, Pooling = false };
        using var db = new SqliteConnection(sql.ToString());
        db.Open();
        using var query = db.CreateCommand();
        query.CommandText = """
            SELECT v.f FROM wide_queue AS q JOIN vertices AS v ON v.id=q.id
            WHERE v.r=48 AND q.visits>0 AND q.depth=$depth ORDER BY q.id DESC LIMIT 16
            """;
        var depth = query.Parameters.Add("$depth", SqliteType.Integer);
        List<ulong[]> terms = [];
        for (int level = 1; level <= 8; level++)
        {
            depth.Value = level;
            using var reader = query.ExecuteReader();
            while (reader.Read())
            {
                var root = MemoryMarshal.Cast<byte, ulong>((byte[])reader[0]).ToArray();
                Array.Sort(root);
                terms.Add(root);
            }
        }
        if (terms.Count == 0)
            throw new Exception("No rank-48 vertices");
        return terms.ToArray();
    }

    private static void BenchmarkEnumeration(string path)
    {
        var roots = LoadRoots(path);
        var warm = roots[..Math.Min(4, roots.Length)];
        VerifySets(warm, CpuSets(warm), LiveCircuitDevice.Enumerate(warm));
        var expected = CpuSets(roots);
        double[] cpu = new double[3];
        long start;
        for (int i = 0; i < cpu.Length; i++)
        {
            start = Stopwatch.GetTimestamp();
            CpuSets(roots);
            cpu[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        Array.Sort(cpu);
        Console.WriteLine($"roots={roots.Length} supports={expected.Sum(x => x.Length)} max={expected.Max(x => x.Length)} cpu={cpu[1]:F3} ms");
        foreach (int bits in new[] { 6, 8 })
            foreach (int tile in new[] { 8, 16, 32, 64 })
            {
                double[] kernel = new double[5], wall = new double[5];
                long before = LiveCircuitDevice.Fallbacks;
                for (int j = 0; j < wall.Length; j++)
                {
                    start = Stopwatch.GetTimestamp();
                    var result = LiveCircuitDevice.EnumerateBatch(roots, bits, tile, 128);
                    wall[j] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    kernel[j] = result.Ms;
                    VerifySets(roots, expected, result);
                }
                Array.Sort(kernel);
                Array.Sort(wall);
                Console.WriteLine($"bits={bits} tile={tile} fallbacks={(LiveCircuitDevice.Fallbacks - before) / 5} " +
                    $"CUDA={kernel[2]:F3} ms wall={wall[2]:F3} ms roots/s={1000 * roots.Length / wall[2]:F0}");
            }
    }
}
