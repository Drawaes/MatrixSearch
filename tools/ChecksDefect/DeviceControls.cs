using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        // Preserve the previous expanded layout as an independent ABI oracle.
        private static void Rotate(ReadOnlySpan<byte> input, Span<byte> expanded, int rank, int count)
        {
            int size = rank * Width;
            for (int i = 0; i < count; i++)
            for (int a = 0; a < 3; a++)
            {
                var dst = expanded.Slice((3 * i + a) * size, size);
                for (int t = 0; t < size; t += Width)
                for (int leg = 0; leg < 3; leg++)
                    input.Slice(i * size + t + 16 * ((a + leg) % 3), 16).CopyTo(dst[(t + 16 * leg)..]);
            }
        }

        private static float LegacyScore(nint entry, int p, int rank, int count, byte[] expanded, int[] result)
        {
            fixed (byte* x = expanded)
            fixed (int* z = result)
            {
                float ms;
                int rc;
                if (entry == 0)
                    rc = Discover(p, rank, rank, 0, 0, 3 * count, 1, 0, (sbyte*)x, null, z, out ms);
                else
                {
                    var score = (delegate* unmanaged[Cdecl]<int,int,int,int,int,int,int,uint,byte*,byte*,int*,float*,int>)entry;
                    rc = score(p, rank, rank, 0, 0, 3 * count, 1, 0, x, null, z, &ms);
                }
                Require(rc == 0, $"legacy ABI {rc}");
                return ms;
            }
        }

        private static void CheckDeviceLayout()
        {
            const int count = 8192;
            var d = new LiveDefect();
            var expanded = new byte[3 * count * 47 * Width];
            var expected = new int[3 * count];
            var actual = new int[3 * count];
            string legacy = Path.Combine(AppContext.BaseDirectory, "legacy.dll");
            nint previous = File.Exists(legacy) ? NativeLibrary.GetExport(NativeLibrary.Load(legacy), "discover") : 0;
            var times = new[] { new List<double>(), new List<double>(), new List<double>() };
            var kernels = new[] { new List<double>(), new List<double>(), new List<double>() };
            using var file = JsonDocument.Parse(File.ReadAllText("src/RankOrbitSeeds.json"));
            int[] raw = file.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!;
            foreach (var s in d.pools)
            {
                d.Seed(SeedValues(s.P, s.Rank), s.P);
                if (s.Rank == 47)
                {
                    int inv = Reciprocal(16 % s.P, s.P);
                    d.FromWalk(s.P, raw.Select(v => Mod(v * inv, s.P)).ToArray());
                    Require(s.WalkDeletions == 3 && s.WalkEscapes == 3, "GPU walk inputs");
                }
                d.Prepare(s, count, new Random(s.P + s.Rank));
                int bytes = count * s.Rank * Width;
                var pageable = d.foreground.Input[..bytes].ToArray();
                Rotate(pageable, expanded, s.Rank, count);
                LegacyScore(s.P == 7 ? 0 : previous, s.P, s.Rank, count, expanded, expected);
                LegacyScore(0, s.P, s.Rank, count, expanded, actual);
                Require(expected.SequenceEqual(actual), "legacy ABI changed");
                d.ScoreDevice(s, count);
                Require(expected.SequenceEqual(d.scores), "cyclic layout differs");
                for (int i = 0; i < s.Pending.Count; i++)
                {
                    var e = s.Pending[i];
                    int[] x = Expand(e.Factors);
                    for (int a = 0; a < 3; a++)
                        Require(expected[3 * i + a] == 32 * e.Errors + RankSpanProjection.Axis(x, s.P, a),
                            "GPU pending seed score");
                }
                for (int i = 0; i < count; i += 509)
                {
                    var f = Expand(pageable.AsSpan(i * s.Rank * Width, s.Rank * Width).ToArray());
                    int errors = RankSpanProjection.Wrong(f, s.P);
                    for (int a = 0; a < 3; a++)
                        Require(expected[3 * i + a] == 32 * errors + RankSpanProjection.Axis(f, s.P, a),
                            "independent CPU score mismatch");
                }

                for (int k = 0; k < 5; k++)
                for (int mode = 0; mode < 3; mode++)
                {
                    int test = (mode + k) % 3;
                    long start = Stopwatch.GetTimestamp();
                    float ms;
                    if (test == 0) ms = LegacyScore(s.P == 7 ? 0 : previous, s.P, s.Rank, count, expanded, actual);
                    else if (test == 1)
                    {
                        fixed (byte* x = pageable)
                        fixed (int* z = actual)
                            Require(DiscoverDefect3(s.P, s.Rank, count, x, z, out ms, out _) == 0, "pageable");
                    }
                    else ms = d.ScoreDevice(s, count);
                    times[test].Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                    kernels[test].Add(ms);
                    Require(expected.SequenceEqual(test == 2 ? d.scores : actual), "reused workspace mismatch");
                }
            }
            Require(d.pinnedBatches == 6 * d.pools.Length && d.pageableBatches == 0, "pinned pages unavailable");
            Require(d.uploadBytes == (long)count * 48 * (46 + 47) * 3 * d.pools.Length, "upload accounting");
            Console.WriteLine($"CPU subset and all {d.pools.Length * 3 * count} native scores matched, prior DLL={previous != 0}.");
            static double Median(List<double> v) => (v.Order().ElementAt(v.Count/2 - 1) + v.Order().ElementAt(v.Count/2)) / 2;
            for (int i = 0; i < 3; i++)
                Console.WriteLine($"{new[] { "legacy expanded", "single pageable", "single pinned" }[i]} " +
                    $"median of {times[i].Count}, wall {Median(times[i]):F3} ms, kernel {Median(kernels[i]):F3} ms");
            CheckDeviceCompletions(previous, count);
        }

        private static void CheckDeviceCompletions(nint previous, int count)
        {
            using var file = JsonDocument.Parse(File.ReadAllText("src/RankOrbitSeeds.json"));
            var dyadic = file.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!;
            const int rank = 48, size = rank * Width;
            var raw = new byte[size * count];
            var expanded = new byte[3 * raw.Length];
            var expected = new int[3 * count];
            var actual = new int[3 * count];
            foreach (int p in new[] { 3, 5, 7, 101 })
            {
                int inv = Reciprocal(16 % p, p);
                var seed = dyadic.Select(v => (byte)Mod(v * inv, p)).ToArray();
                var random = new Random(p);
                for (int i = 0; i < count; i++)
                {
                    var f = raw.AsSpan(i * size, size);
                    seed.CopyTo(f);
                    if (i == 0) continue;
                    if (i < 4)
                    {
                        int j = (i - 1) * 16;
                        f[j] = (byte)((f[j] + 1) % p);
                    }
                    else if (i % 2 == 0) f[..Width].CopyTo(f[Width..]);
                    else
                    {
                        random.NextBytes(f);
                        for (int j = 0; j < size; j++) f[j] %= (byte)p;
                    }
                }
                Rotate(raw, expanded, rank, count);
                LegacyScore(p == 7 ? 0 : previous, p, rank, count, expanded, expected);
                fixed (byte* x = raw)
                fixed (int* z = actual)
                    Require(DiscoverDefect3(p, rank, count, x, z, out _, out _) == 0, "rank 48 launch");
                Require(expected.SequenceEqual(actual) && actual.AsSpan(0, 3).IndexOfAnyExcept(0) == -1,
                    "exact, dependent or dense native score");
                for (int a = 0; a < 3; a++)
                {
                    int score = actual[3 * (a + 1) + a];
                    Require((score >> 5) > 0 && (score & 31) == 0, "recoverable perturbation");
                }
            }
            Console.WriteLine("Rank 48 exact, recoverable, dependent and dense native controls passed.");
        }
    }
}
