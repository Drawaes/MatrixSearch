using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        private sealed class CaptureRun(int count)
        {
            public readonly sbyte[] Early = new sbyte[32 * 48 * Width];
            public readonly int[] Events = new int[34 + 48 + count + ProfileWords];
            public readonly Stats[] Stats = new Stats[count];
            private readonly sbyte[] output = new sbyte[(count + 32) * 64 * Width];
            public readonly uint[] Metrics = new uint[6];
            private readonly int[] index = new int[count + 35];

            public void CheckReplay(int[] f, uint random, int flags)
            {
                int slot = Array.FindIndex(index, 1, 32, id => id >= 0);
                Require(slot > 0, "no deterministic sample");
                int id = index[slot];
                byte[] data = MemoryMarshal.AsBytes(output.AsSpan((slot-1)*64*Width, Stats[id].Rank*Width)).ToArray();
                var trace = new GpuTransition(2, "sample", 0, 1, 6, -1, id, count, 7, 1, 51, 512, false, 0,
                    1024, MemoryMarshal.AsBytes(Pack(f).AsSpan()).ToArray(), data, [new(random, 1, null)], null,
                    OddFlags: flags);
                Require(Replay(JsonSerializer.Deserialize<GpuTransition>(JsonSerializer.Serialize(trace))!).Length == 1024,
                    "wrong replay length");
            }

            public float Run(int[] f, int p, bool band, int steps, uint random, bool verify = true,
                int limit = 51, bool profile = false, bool delay = false, int seeds = 1, int oddFlags = 0)
            {
                int flags = oddFlags | (band ? BandFlag : 0) | (profile ? ProfileFlag : 0) | (delay ? DelayFlag : 0);
                float ms;
                fixed (sbyte* x = Pack(f), y = output, early = Early)
                fixed (uint* metrics = Metrics)
                fixed (Stats* z = Stats)
                fixed (int* slots = index, events = Events)
                fixed (ulong* known = DeviceKnown.Value)
                    Require(DiscoverCapture(p, f.Length / Width / seeds, limit, steps, 1, count, seeds, random, x, y, z,
                        out ms, slots, known, p == 2 ? 48 : 0, 0, 512, metrics, flags, -1, events,
                        early, null) == 0, "capture launch");
                Require(index[0] == Stats.Count(x => x.Hit == 1), "capture hit count");
                Require(Stats.All(x => x.Start + x.Splits - x.Merges == x.Rank), "capture rank accounting");
                if (!verify) return ms;
                for (int i = 0; i < 32 + index[0]; i++)
                {
                    int id = index[i + 1];
                    if (id < 0) continue;
                    Verify(Expand(output.AsSpan(i * 64 * Width, Stats[id].Rank * Width)), p, 1);
                }
                for (int i = 0; i < 32; i++)
                    if (Events[2 + i] != 0) Verify(Expand(Early.AsSpan(i * 48 * Width, 48 * Width)), p, 1);
                return ms;
            }
        }

        private static int[] Inflated(int[] source)
        {
            int[] f = [.. source, .. source.AsSpan(0, Width)];
            int h = Array.IndexOf(f, 0, 32, 16);
            f[h] = 1;
            Array.Clear(f, source.Length + 32, 16);
            f[source.Length + h] = 1;
            return f;
        }

        private static void CaptureControl()
        {
            const int count = 128;
            var test = new CaptureRun(count);
            var seed = Binary.Value[0];
            var inflated = Inflated(seed);
            test.Run(inflated, 2, true, 1, 138);
            Require(test.Events[0] > 0 && test.Events[1] == count && test.Stats.All(x => x.Minimum == 48),
                "failed to roll back known reduction");
            int blocked = test.Events[0];
            // Change basis on the entire inflated identity. This preserves
            // every factor equality and therefore each lane's chosen pair.
            test.Run(Sandwich(inflated, 2, 4, 0, 1, 2), 2, true, 1, 138);
            int unknown = test.Stats.Count(x => x.Rank == 47 && x.Hit == 1);
            Require(unknown == blocked && test.Events[0] == 0, $"unseen reduction blocked: expected {blocked}, emitted {unknown}, rejected {test.Events[0]}");
            int[] lower = [.. seed.AsSpan(0, 46 * Width), .. seed.AsSpan(46 * Width), .. seed.AsSpan(46 * Width)];
            test.Run(lower, 2, true, 1, 138, false);
            Require(test.Stats.Any(x => x.Rank == 46 && x.Hit == 1), "lower cancellation blocked");

            // A controlled 49 -> 48 tests the transient capture plumbing.
            // Its known binary ancestry excludes it from the independent bank.
            int[] root = Binary48.Value[0];
            test.Run(Inflated(root), 2, true, 1, 143);
            int pos = Array.FindIndex(test.Events, 2, 16, x => x != 0);
            Require(pos >= 2, "missing early rank 48");
            var bytes = test.Early.AsSpan((pos - 2) * 48 * Width, 48 * Width);
            Require(Key(bytes, 2) == Key(Pack(root), 2), "early sample identity");
            var record = new GpuTransition(1, "control", 0, 1, 3, -1, test.Events[pos] & 65535, count,
                2, 1, 51, 512, true, 0, 1, MemoryMarshal.AsBytes(Pack(Inflated(root)).AsSpan()).ToArray(),
                MemoryMarshal.AsBytes(bytes).ToArray(), [new(143, 1, [])], null);
            Require((Replay(record).Single() & 7) == 3, "merge trace");
            var wrong = record with { Output = MemoryMarshal.AsBytes(Pack(Binary48.Value[1]).AsSpan()).ToArray() };
            try { Replay(wrong); throw new Exception("replay accepted different identity"); }
            catch (InvalidDataException) { }
            foreach (int p in new[] { 3, 5, 7 })
            {
                int[] f = FieldPoint(ExpansionControl.Value, 16, p, out _)!;
                int flags = p == 7 ? SevenBasis | Wide128 : 0;
                test.Run(f, p, false, 1, 23, oddFlags: flags);
                var state = new LiveWalk();
                var log = new Journal(state, 1, p == 3 ? 1 : p == 5 ? 4 : 6, -1, count, 1, 51, 512, false, [f], oddFlags: flags);
                log.Begin(23, null, null);
                state.Capture48(p, count, [f], test.Early, test.Events, log);
                Require(state.EarlyDefect > 0 && state.ToDefect.Count == state.EarlyDefect, "early bridge");
                var defect = state.Transitions.Single();
                uint move = Replay(defect).Single();
                Require((move & 7) == 7, "basis move trace");
                int dst = (int)(move >> 3 & 63), src = (int)(move >> 9 & 63);
                int[] cpu = f;
                for (int i = 1; i < (int)(move >> 17 & 7); i++)
                    cpu = Sandwich(cpu, p, 4, (int)(move >> 15 & 3), dst, src);
                Require(cpu.SequenceEqual(Expand(MemoryMarshal.Cast<byte, sbyte>(defect.Output))), "CPU basis replay");
                var solver = new LiveDefect();
                foreach (var hit in state.ToDefect) solver.FromWalk(hit.P, hit.Factors);
                var pool = solver.Pools.Single(x => x.P == p && x.Rank == 47);
                Require(pool.WalkInvalid == 0 && pool.WalkSamples == state.ToDefect.Count &&
                    pool.WalkDeletions > 0 && pool.WalkEscapes > 0, "defect solver rejected early samples");
            }
            Console.WriteLine($"band blocked={blocked} unknown={unknown} lower=accepted early=verified");
        }

        public static void CaptureBenchmark(int count)
        {
            var test = new CaptureRun(count);
            foreach (var (p, name, f) in new[] {
                (2, "catalogue", Binary.Value[0]), (2, "square", Baseline(2)),
                (3, "odd", FieldPoint(ExpansionControl.Value, 16, 3, out _)!) })
            foreach (bool band in p == 2 ? new[] { false, true } : new[] { false })
            {
                var times = new float[3];
                long blocked = 0, resident = 0, captured = 0, visits = 0;
                for (int i = 0; i < times.Length; i++)
                {
                    times[i] = test.Run(f, p, band, 1024, (uint)(93 + i));
                    if (band) blocked += test.Events[0];
                    resident += test.Events[1];
                    captured += test.Events.Skip(2).Take(32).Count(x => x != 0);
                    visits += test.Stats.Count(s => s.Minimum <= 48);
                }
                Console.WriteLine($"{name} p={p} band={band} count={count} median={times.Order().ElementAt(1):F2}ms " +
                    $"peak={times.Max():F2}ms blocked={blocked} resident={resident}/{3L * count * 1024} " +
                    $"min48={visits} samples={captured}");
            }
        }

        private static void MatchedControl()
        {
            var state = new LiveWalk();
            var start = FieldPoint(ExpansionControl.Value, 16, 7, out _)!;
            Require(state.Offer(7, start), "completion offer");
            var flags = new HashSet<int>();
            uint[]? draws = null;
            for (int i = 0; i < 3; i++)
            {
                state.Batches = Array.IndexOf(Schedule, 6);
                state.Visits[6] = 4*i + 1;
                state.Batch(712 + i, 32);
                Require(state.LastSource == "P7Fresh48" && state.Offers.Count > 0, "fresh F7 starved");
                var sample = state.Transitions.Last(x => x.Kind == "sample");
                var random = sample.Frames.Select(x => x.Random).ToArray();
                draws ??= random;
                Require(draws.SequenceEqual(random) && sample.Seed == 712, "unmatched F7 starts");
                flags.Add(sample.OddFlags);
                Replay(sample);
                state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            }
            Require(flags.SetEquals(new[] { SevenBasis|Wide64, SevenBasis|Wide128, SevenBasis|Wide256 }) &&
                state.ProbeRates.Values.All(r => r.Batches == 1 && r.KernelMs > 0), "F7 periods");
            state.Visits[6] = 12;
            state.Batches = Array.IndexOf(Schedule, 6);
            state.Batch(800, 32);
            Require(state.LastSource == "F7Completion" && state.ChartStarts > 0, "completion turn");
            state.Pools[9] = [new(new byte[55 * Width], 0, null)];
            state.Batches = Array.IndexOf(Schedule, 9);
            state.Visits[9] = 1;
            state.Batch(801, 32);
            Require(state.LastSource == "P7Fresh49" && state.Pools[9].All(p => p.Data.Length <= 49 * Width),
                "invalid restart rank");
            state.MatchedBatches = 9;
            state.ProbeRates[256].Endpoints++;
            state.ChooseProbe();
            Require(state.PreferredPeriod == 256, "verified endpoint priority");
            Console.WriteLine("Matched F7 probe restart, replay, offers and pool bounds passed.");
        }

        public static void Cadence()
        {
            CaptureControl();
            BridgeControl();
            MatchedControl();
            const int count = 4097;
            int[] f = FieldPoint(ExpansionControl.Value, 16, 7, out _)!;
            var run = new CaptureRun(count);
            run.Run(f, 7, false, 1024, 471, profile: true);
            Require(run.Events[0] == 0, "legacy F7 acquired basis moves");
            run.CheckReplay(f, 471, 0);
            foreach (var (period, flags) in new[] { (4096, 0), (256, Wide256), (128, Wide128), (64, Wide64) })
            {
                run.Run(f, 7, false, 256, 23, oddFlags: SevenBasis | flags);
                var times = new float[5];
                long tests = 0, drops = 0, visits = 0;
                for (int i = 0; i < times.Length; i++)
                {
                    times[i] = run.Run(f, 7, false, 1024, (uint)(470 + i), oddFlags: SevenBasis | flags);
                    tests += run.Metrics[0];
                    drops += run.Metrics[4];
                    visits += run.Stats.Count(s => s.Minimum < 48);
                    Require(run.Events[0] > 0, "missing F7 basis moves");
                    Require(run.Metrics[0] == count * (1024 / Math.Min(period, 512)), "probe cadence");
                }
                run.CheckReplay(f, 474, SevenBasis | flags);
                Console.WriteLine($"p=7 period={period} count={count} median={times.Order().ElementAt(2):F2}ms " +
                    $"tests={tests} drops={drops} drops/ms={drops/times.Sum():F3} below48={visits}");
            }
        }

        public static void ExportReplay(string path)
        {
            using var json = JsonDocument.Parse(File.ReadAllBytes(path));
            var item = json.RootElement.Deserialize<GpuTransition>()!;
            uint[] moves = Replay(item);
            string output = "tmp/R9Walk/moves.json";
            File.WriteAllText(output, JsonSerializer.Serialize(new { item, moves }));
            Console.WriteLine($"replayed {moves.Length} steps to {output}");
        }
    }
}
