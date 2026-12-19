using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static LiveDefect Clone(LiveDefect source) =>
            JsonSerializer.Deserialize<LiveDefect>(JsonSerializer.SerializeToUtf8Bytes(source))!;

        private void DrainProducer()
        {
            Task? running;
            lock (queueLock) running = producer;
            running?.WaitAsync(TimeSpan.FromSeconds(15)).GetAwaiter().GetResult();
        }

        private void CpuStep(int p, int rank, int seed, int count)
        {
            var caller = Environment.CurrentManagedThreadId;
            var result = RunStep(p, rank, seed, count, (bank, size) =>
            {
                Require(Environment.CurrentManagedThreadId == caller, "scoring left the calling thread");
                ScoreCpu(bank, size, true);
                return 1.25f;
            });
            Require(result == null, "unexpected CPU hit");
        }

        // Compare against the original in-place sequence. This bypasses the
        // pipeline snapshot and credit merge on the reference side.
        private void ReferenceStep(int p, int rank, int seed, int count)
        {
            var s = Pool(p, rank);
            if (s.Archive.Length == 0 && s.Pending.Count == 0) Seed(SeedValues(p, rank), p);
            var rng = new Random(seed);
            int pending = Prepare(s, count, rng);
            ScoreCpu(s, count, false);
            Require(Select(s, count, rng) == null, "unexpected reference hit");
            s.Pending.RemoveRange(0, pending);
            s.Steps++;
            s.Proposals += count;
            s.GpuMs += 1.25;
        }

        private static void SameState(LiveDefect expected, LiveDefect actual, string label)
        {
            Require(JsonSerializer.Serialize(expected) == JsonSerializer.Serialize(actual), label);
        }

        private static int[] Variant(int p, int rank, int position)
        {
            var x = SeedValues(p, rank);
            int index = Array.FindIndex(x, position, v => v == 0);
            x[index] = 1;
            return x;
        }

        private static void DeviceComparison()
        {
            string library = Path.Combine(AppContext.BaseDirectory, "matrix_discovery.dll");
            Require(File.Exists(library), "place the isolated matrix_discovery.dll beside ChecksDefect.dll");
            System.Runtime.InteropServices.NativeLibrary.SetDllImportResolver(typeof(RankGpu).Assembly,
                (name, _, _) => name == "matrix_discovery" ?
                    System.Runtime.InteropServices.NativeLibrary.Load(library) : IntPtr.Zero);

            const int count = 8192;
            var target = new[] { new LiveDefect(), new LiveDefect() };
            foreach (var d in target)
                foreach (var s in d.Pools) d.Seed(SeedValues(s.P, s.Rank), s.P);

            var bursts = new[] { new List<double>(), new List<double>() };
            const int rounds = 7;
            for (int round = 0; round < rounds; round++)
            {
                for (int j = 0; j < 2; j++)
                {
                    // Six consecutive steps, first prepared synchronously.
                    // Alternate mode order and discard the first warmup burst.
                    int mode = (j + round) % 2;
                    var d = target[mode];
                    long begin = Stopwatch.GetTimestamp();
                    for (int i = 0; i < d.Pools.Length; i++)
                    {
                        var s = d.Pools[i];
                        int seed = 1303 + 6 * round + i;
                        void Next()
                        {
                            if (i + 1 == d.Pools.Length) return;
                            var next = d.Pools[i + 1];
                            d.Prefetch(next.P, next.Rank, seed + 1, count);
                        }
                        if (mode == 1) d.BeforeScore = Next;
                        try { Require(d.Step(s.P, s.Rank, seed, count) == null, "unexpected GPU hit"); }
                        finally { d.BeforeScore = null; }
                        if (mode == 0) Next();
                    }
                    if (round > 0) bursts[mode].Add(Stopwatch.GetElapsedTime(begin).TotalMilliseconds);
                }
            }
            for (int mode = 0; mode < 2; mode++)
            {
                var d = target[mode];
                bursts[mode].Sort();
                int mid = bursts[mode].Count / 2;
                double median = (bursts[mode][mid - 1] + bursts[mode][mid]) / 2;
                Console.WriteLine($"GPU 8192 BeforeScore={mode} median six-step burst={median:F3} ms " +
                    $"mean={bursts[mode].Average():F3} ms total kernel with warmup={d.KernelMs:F3} ms");
                Console.WriteLine(JsonSerializer.Serialize(d.PipelineSummary()));
                Require(d.consumed == rounds * 5 && d.synchronous == rounds && d.failures == 0,
                    "GPU prefetch counts");
                foreach (var s in d.Pools)
                {
                    foreach (var e in s.Archive) Validate(e, s.P);
                    s.GpuMs = 0;
                }
            }
            SameState(target[0], target[1], "GPU pipeline diverged");
            Console.WriteLine("GPU matched all committed factors, scores, pending seeds and non-timing counters.");
        }

        private static void BufferHandoff(LiveDefect populated)
        {
            var d = Clone(populated);
            var oracle = Clone(d);
            const int count = 64;
            int caller = Environment.CurrentManagedThreadId;
            d.Prefetch(3, 47, 120, count);
            for (int i = 0; i < d.Pools.Length; i++)
            {
                var s = d.Pools[i];
                bool invoked = false;
                d.BeforeScore = () =>
                {
                    Require(!invoked && Environment.CurrentManagedThreadId == caller, "callback dispatch");
                    invoked = true;
                    var bytes = d.foreground.Input.ToArray();
                    var hashes = d.foreground.Hashes.ToArray();
                    if (i + 1 < d.Pools.Length)
                    {
                        var next = d.Pools[i + 1];
                        d.Prefetch(next.P, next.Rank, 121 + i, count);
                    }
                    d.Prefetch(s.P, s.Rank, -1, count);
                    d.DrainProducer();
                    Require(!ReferenceEquals(d.foreground, d.background) &&
                        d.foreground.Input.SequenceEqual(bytes) && d.foreground.Hashes.SequenceEqual(hashes),
                        "previous batch overwritten");
                    SameState(oracle, Clone(d), "callback or forecast in checkpoint");
                };
                try
                {
                    d.RunStep(s.P, s.Rank, 99, count, (bank, size) =>
                    {
                        Require(invoked, "late callback");
                        d.ScoreCpu(bank, size, true);
                        return 1.25f;
                    });
                }
                finally { d.BeforeScore = null; }
                oracle.ReferenceStep(s.P, s.Rank, 120 + i, count);
                SameState(oracle, d, "double buffer selection");
            }
            Require(d.samePoolSkips == 6 && d.scheduled == 6 && d.consumed == 6 && d.discarded == 0,
                "same pool should not displace a valid prediction");
            Console.WriteLine("BeforeScore protected factors and hashes through six buffer handoffs.");
        }
        private static void PipelineControls(LiveDefect populated)
        {
            BufferHandoff(populated);
            const int count = 48;
            var d = Clone(populated);
            var oracle = Clone(d);
            foreach (var s in d.Pools)
            {
                int seed = 2200 + s.P + s.Rank;
                d.Seed(Variant(s.P, s.Rank, 0), s.P);
                oracle.Seed(Variant(s.P, s.Rank, 0), s.P);
                var saved = JsonSerializer.Serialize(d);
                d.Prefetch(s.P, s.Rank, seed, count);
                d.Prefetch(s.P, s.Rank, seed + 50, count);
                Require(saved == JsonSerializer.Serialize(d), "speculation mutated checkpoint");
                var late = Variant(s.P, s.Rank, 64);
                d.Seed(late, s.P);
                var resumed = Clone(d);
                Require(resumed.forecast == null && resumed.scheduled == 0, "task in checkpoint");
                d.DrainProducer();
                Require(JsonSerializer.Serialize(d) == JsonSerializer.Serialize(resumed), "early credit");
                d.CpuStep(s.P, s.Rank, seed + 100, count);
                oracle.ReferenceStep(s.P, s.Rank, seed, count);
                oracle.Seed(late, s.P);
                SameState(oracle, d, "prefetch seed, credit or pending mismatch");
                Require(s.Pending.Count == 1 && Expand(s.Pending[0].Factors).SequenceEqual(late), "late seed lost");
                d.CpuStep(s.P, s.Rank, seed + 1, count);
                oracle.ReferenceStep(s.P, s.Rank, seed + 1, count);
                SameState(oracle, d, "second step or duplicate credit");
                Require(s.Pending.Count == 0, "late seed not consumed");
            }
            Require(d.scheduled == 6 && d.consumed == 6 && d.ready == 6 && d.synchronous == 6, "hit counters");
            Console.WriteLine("Six pools matched direct generation and selection including all counters and late seeds.");

            d = new LiveDefect();
            oracle = new LiveDefect();
            d.Prefetch(3, 47, 13, count);
            d.Offer(Variant(3, 47, 20));
            d.CpuStep(3, 47, 81, count);
            oracle.ReferenceStep(3, 47, 13, count);
            oracle.Offer(Variant(3, 47, 20));
            SameState(oracle, d, "cold start consumed later offer");
            foreach (var (p, rank, size) in new[] { (5,47,count), (3,46,count), (3,47,count+1) })
            {
                d.Prefetch(p, rank, 71, size);
                d.CpuStep(3, 47, 39, count);
                oracle.ReferenceStep(3, 47, 39, count);
                SameState(oracle, d, "mismatched forecast committed");
            }
            d.DrainProducer();
            Require(d.discarded == 3 && d.synchronous == 3 && d.consumed == 1, "mismatch counters");

            // Keep the worker outside its queue until several predictions and
            // an old-format checkpoint have been issued.
            lock (d.queueLock)
            {
                d.Prefetch(101, 47, 12, 8192);
                d.Prefetch(5, 46, 14, 8192);
                d.Prefetch(3, 47, 16, count);
                var resume = Clone(d);
                SameState(oracle, resume, "queued checkpoint");
                resume.CpuStep(3, 47, 16, count);
                oracle.ReferenceStep(3, 47, 16, count);
                SameState(oracle, resume, "resume with queued forecast");
            }
            d.CpuStep(3, 47, 88, count);
            SameState(oracle, d, "latest queued prediction");
            Require(d.discarded == 5 && d.consumed == 2, "superseded credit");

            // Force a scoring failure after preparation. No pool mutation or
            // credits are allowed, and retry must get its own random stream.
            d.Prefetch(3, 47, 45, count);
            try
            {
                d.RunStep(3, 47, 31, count, (_, _) => throw new IOException("injected"));
                throw new Exception("scoring fault lost");
            }
            catch (IOException ex) when (ex.Message == "injected") { }
            SameState(oracle, d, "failed step committed");
            Require(d.failedSteps == 1 && d.consumed == 2 && d.scheduled == d.discarded + d.consumed,
                "failure counters");
            d.CpuStep(3, 47, 99, count);
            oracle.ReferenceStep(3, 47, 99, count);
            SameState(oracle, d, "retry after failure");

            // Damage only the worker's private snapshot. The producer must
            // record the error, and the caller must use its own seed to retry.
            lock (d.queueLock)
            {
                d.Prefetch(3, 47, 114, count);
                d.forecast!.Bank.Archive[0] = new([], 1, [], [], []);
                d.forecast.Bank.Archive = [d.forecast.Bank.Archive[0]];
            }
            d.CpuStep(3, 47, 115, count);
            oracle.ReferenceStep(3, 47, 115, count);
            SameState(oracle, d, "failed preparation affected live state");
            Require(d.failures == 1 && d.lastFailure != null, "preparation failure was not reported");

            // Change forecasts while large parallel preparations can still
            // be writing. A synchronous miss must own independent storage.
            for (int i = 0; i < 8; i++)
            {
                d.Prefetch(3, 47, 210 + i, 8192);
                d.Prefetch(5, 46, 310 + i, 8192);
                if (i % 2 == 0) d.Prefetch(3, 47, 410 + i, count);
                d.CpuStep(3, 47, 510 + i, count);
                oracle.ReferenceStep(3, 47, (i % 2 == 0 ? 410 : 510) + i, count);
                SameState(oracle, d, "replacement or synchronous buffer alias");
            }
            d.DrainProducer();
            Require(d.scheduled == d.discarded + d.consumed && d.failures == 1,
                "replacement accounting");

            // Race submissions with a pending-only snapshot and a partial
            // drain. The committed prefix must be exactly the first two seeds.
            var queue = new LiveDefect();
            for (int i = 0; i < 4; i++) queue.Offer(Variant(3, 47, 48 * i));
            var original = queue.Pool(3, 47).Pending.ToArray();
            queue.Prefetch(3, 47, 72, 2);
            Parallel.For(0, 12, i =>
            {
                queue.Prefetch(3, 47, 100 + i, 2);
                queue.Offer(Variant(3, 47, 48 * (4 + i)));
                _ = queue.PipelineSummary();
            });
            queue.CpuStep(3, 47, 3, 2);
            var q = queue.Pool(3, 47);
            Require(queue.scheduled == 1 && queue.consumed == 1 && q.Pending.Count == 14 &&
                q.Pending[0] == original[2] && q.Pending[1] == original[3] &&
                q.Offers == 16 && q.Seeds == 16 && q.Proposals == 2, "concurrent offers");
            Console.WriteLine("Cold starts, misses, replacement, resume, fault rollback and concurrent offers passed.");
        }
    }
}
