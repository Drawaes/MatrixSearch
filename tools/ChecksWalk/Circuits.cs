using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        private sealed class Launch(int count)
        {
            private readonly sbyte[] output = new sbyte[(count + 32) * 64 * Width];
            public readonly Stats[] Results = new Stats[count];
            public readonly uint[] Metrics = new uint[6];
            private readonly int[] index = new int[count + 35];

            public double Run(int[] f, int p, int steps, int offset, uint seed, bool circuits = true)
            {
                int rows = p == 2 ? 48 : 0;
                int rc;
                float ms;
                fixed (sbyte* x = Pack(f), y = output)
                fixed (Stats* z = Results)
                fixed (int* slots = index)
                fixed (ulong* known = DeviceKnown.Value)
                fixed (uint* metrics = Metrics)
                    rc = circuits
                        ? DiscoverCircuits(p, f.Length / Width, Math.Max(57,f.Length / Width), steps, offset == 0 ? 1 : 2, count, 1,
                            seed, x, y, z, out ms, slots, known, rows, offset, 437, metrics)
                        : DiscoverPlan(p, f.Length / Width, Math.Max(57,f.Length / Width), steps, offset == 0 ? 1 : 2, count, 1,
                            seed, x, y, z, out ms, slots, known, rows, offset, 437);
                Require(rc == 0, $"planned circuit launch {rc}");
                return ms;
            }

            public void VerifySamples(int p)
            {
                for (int j = 0; j < 32 + index[0]; j++)
                {
                    int id = index[j + 1];
                    if (id < 0) continue;
                    Verify(Expand(output.AsSpan(j * 64 * Width, Results[id].Rank * Width)), p, 1);
                }
            }

            public int[] Sample()
            {
                int slot = Array.IndexOf(index, 0, 1, 32 + index[0]) - 1;
                Require(slot >= 0, "missing lane zero");
                return Expand(output.AsSpan(slot * 64 * Width, Results[0].Rank * Width));
            }
        }

        private static int[] Baseline(int p)
        {
            int[] f = Square(new Random(7), true);
            return p == 0 ? f : Array.ConvertAll(f, x => Mod(x, p));
        }

        private static void CircuitControl()
        {
            var launch = new Launch(1);
            foreach (int p in new[] { 0, 2, 3, 5, 7 })
            {
                int[] seed = Baseline(p);
                launch.Run(seed, p, 1024, 0, 345);
                int[] expected = launch.Sample();
                Verify(expected, p, 1);
                launch.Run(seed, p, 371, 0, 345);
                launch.Run(seed, p, 653, 371, 123);
                Require(launch.Sample().SequenceEqual(expected), "segmented RNG or global step mismatch");
                if (p == 0) continue;
                if (p > 2)
                {
                    // An artificial rank-46 sum exercises the terminal protocol.
                    // It is never presented to the production verifier.
                    int[] truncated = seed[..(46 * Width)];
                    launch.Run(truncated, p, 1, 0, 42);
                    Require(launch.Results[0].Hit == 1, "terminal emission");
                    launch.Run(truncated, p, 1, 1, 62);
                    Require(launch.Results[0].Hit == 2 && launch.Results[0].Flips == 0, "terminal restart");
                }
                launch.Run([.. seed.AsSpan(0, Width), .. seed], p, 1, 0, 0);
                Require(launch.Metrics[0] == 1 && launch.Metrics[4] == 0, "pair counted as a circuit");
                var search = new DependencySearch(p);
                for (int axis = 0; axis < 3; axis++)
                foreach (bool common in new[] { false, true })
                {
                    var cycle = Circuit(p, axis, 0, common);
                    if (p > 2 && !common)
                    {
                        int a = 16 * ((axis + 1) % 3);
                        for (int h = 0; h < 16; h++) cycle[a + h] = 2 * cycle[a + h] % p;
                    }
                    int[] f = [.. cycle, .. seed];
                    launch.Run(f, p, 1, 0, (uint)axis);
                    int[] g = launch.Sample();
                    int drops = common ? 6 : 1;
                    Require(launch.Metrics[0] == 1 && launch.Metrics[axis + 1] == 1 &&
                        launch.Metrics[4] == drops && launch.Metrics[5] == 6 &&
                        launch.Results[0].Merges == drops, "device Khatri-Rao counters");
                    EqualTensor(f, g, p);
                    if (common) Verify(g, p, 1);
                    var relation = search.Analyze(cycle, false).Relations.Single(r => r.Axis == axis);
                    int[] replay = [.. search.Collapse(cycle, relation, 5), .. seed];
                    Require(Key(Pack(g), p) == Key(Pack(replay), p), "device circuit replay");
                }
            }
            Console.WriteLine("GPU circuit replays=24, segmented launches=5");
        }

        public static void ShadowControl()
        {
            var f = Baseline(0);
            var wide = ProjectShadow(f, 1);
            var split = ShadowSplit(wide, new Random(149));
            Require(RecoverShadow(split) != null, "shadow split");
            Require(ShadowShear(split, new Random(149)) && RecoverShadow(split) != null, "shadow shear");
            for (int h = 0; h < 16; h++)
            {
                wide[h] = Residue(257L * wide[h]);
                wide[h + 16] = Residue(wide[h + 16] * (long)Invert(257));
            }
            Require(ShadowGrid(wide) == null && RecoverShadow(wide) != null, "reciprocal 257");
            var source = Reconstruct(Load(DefaultSource))!;
            foreach (int multiplier in new[] { 17, 65537 })
            {
                var g = ProjectShadow(source, Scale);
                for (int h = 0; h < 16; h++)
                {
                    g[h] = Residue((long)multiplier * g[h]);
                    g[h + 16] = Residue(g[h + 16] * (long)Invert(multiplier));
                }
                Require(ShadowGrid(g) == null && RecoverShadow(g) != null, $"reciprocal {multiplier}");
                if (multiplier == 17)
                {
                    string proof = ShadowCertificate(g)!;
                    Require(proof.Contains("/17") && LiveReconstruction.ReadIdentity(
                        System.Text.Encoding.UTF8.GetBytes(proof), 48).Length == source.Length, "off-grid shadow");
                }
                // U <- A U and W <- W A^-1 with a large elementary shear.
                for (int t = 0; t < g.Length; t += Width)
                for (int j = 0; j < 4; j++)
                {
                    g[t+j] = Residue(g[t+j] + 65537L * g[t+4+j]);
                    g[t+33+4*j] = Residue(g[t+33+4*j] - 65537L * g[t+32+4*j]);
                }
                Require(RecoverShadow(g, frame: false) == null && RecoverShadow(g) != null,
                    "prime frame after shear");
            }
            wide = ProjectShadow(f, 1);
            for (int h = 0; h < 16; h++)
            {
                wide[h] = Residue(143L * wide[h]);
                wide[h + 16] = Residue(wide[h + 16] * (long)Invert(143));
            }
            var exact = RecoverShadow(wide);
            Require(exact != null && exact.Max() >= Scale * 143, "wide rational recovery");
            var broken = (int[])wide.Clone();
            broken[0] = Residue(broken[0] + 1L);
            Require(RecoverShadow(broken) == null && ShadowCertificate(broken) == null, "corrupt shadow accepted");
            for (int axis = 0; axis < 3; axis++)
            {
                var cycle = Array.ConvertAll(Circuit(251, axis, 0, true), x => x == 250 ? -1 : x);
                int[] augmented = [.. ProjectShadow(cycle, 1), .. wide];
                var reduced = ShadowCollapse(augmented, axis, new int[64 * 320]);
                Require(reduced != null && reduced.SequenceEqual(wide), "wide shadow collapse");
            }
            var state = new LiveWalk();
            state.Pending.Enqueue(new Hit(0, Scale, exact!));
            try { state.Step(1, 1, out _); throw new Exception("overrank rational hit accepted"); }
            catch (InvalidDataException) { }
        }

        private static void LongBatchControl()
        {
            foreach (int route in new[] { 1, 2, 4, 6 })
            {
                var state = new LiveWalk { Batches = Array.IndexOf(Schedule, route) };
                int depth = route == 4 ? 1 : 2;
                state.Visits[route] = depth == 1 ? 3 : 7;
                state.Batch(1337 + route, 32);
                Require(state.LastSteps == (16384 << depth) && state.Reinforced == 0 &&
                    state.LongBatches[depth] == 1 && state.TerminalLanes + state.CompletedLanes[depth] == 32,
                    "uninterrupted lanes");
                Console.WriteLine($"p={Routes[route].P} steps={state.LastSteps} full={state.CompletedLanes[depth]} " +
                    $"gpu={state.KernelMs:F2} peak={state.PeakSegmentMs:F2}");
            }
        }

        private static void BridgeControl()
        {
            var state = new LiveWalk();
            foreach (int p in new[] { 3, 5, 7 })
            {
                var rng = new Random(p);
                var f = FieldPoint(ExpansionControl.Value, 16, p, out _)!;
                for (int i = 0; i < 15; i++)
                {
                    var sample = new Parent(System.Runtime.InteropServices.MemoryMarshal.AsBytes(Pack(f).AsSpan()).ToArray(), i, null);
                    state.Bridge(p, [sample, sample]);
                    f = Sandwich(f, p, 4, rng.Next(3), i % 4, (i + 1) % 4);
                }
            }
            state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            Require(state.ToDefect.Count == 24 && state.ToDefect.Count(h => h.P == 3) == 8, "bridge capacity");
            while (state.ToDefect.TryDequeue(out var hit))
            {
                Verify(hit.Factors, hit.P, hit.Denominator);
                Require(hit.Factors.Length == 48 * Width && state.ToDefect.All(h =>
                    h.P != hit.P || Changed(h.Factors, hit.Factors) >= 4), "bridge diversity");
            }
        }

        public static void Benchmark(int count)
        {
            var launch = new Launch(count);
            foreach (int p in new[] { 2, 3, 5, 7, 0 })
            {
                var f = Baseline(p);
                var times = new double[2, 5];
                long tests = 0, drops = 0;
                for (int trial = -1; trial < 5; trial++)
                for (int j = 0; j < 2; j++)
                {
                    int arm = (j + trial) & 1;
                    double ms = launch.Run(f, p, 1024, 0, (uint)(437 + trial), arm == 1);
                    if (trial < 0) continue;
                    times[arm, trial] = ms;
                    launch.VerifySamples(p);
                    if (arm == 1) { tests += launch.Metrics[0]; drops += launch.Metrics[4]; }
                }
                double Median(int arm) => Enumerable.Range(0, 5).Select(i => times[arm, i]).Order().ElementAt(2);
                Console.WriteLine($"p={p} count={count} steps=1024 planMs={Median(0):F3} circuitsMs={Median(1):F3} " +
                    $"maxMs={times.Cast<double>().Max():F3} tests={tests} drops={drops}");
            }
        }
    }
}
