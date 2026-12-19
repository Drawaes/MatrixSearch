using System.Diagnostics;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        // The scheduler owns committed state. The producer only sees copies of
        // the collections. Entries and their coefficient arrays are immutable
        // after publication, so snapshots share the entries themselves.
        private sealed class Batch(Population source, int seed, int count)
        {
            internal readonly Population Bank = new(source.P, source.Rank)
            {
                Steps = source.Steps,
                Archive = [.. source.Archive],
                Pending = [.. source.Pending]
            };
            internal readonly int Count = count;
            internal readonly int Pending = Math.Min(source.Pending.Count, count);
            internal readonly Random Random = new(seed);
            internal volatile bool Discarded;
            internal Exception? Failure;
            internal double PrepareMs;

            internal bool Matches(Population s, int size) =>
                Bank.P == s.P && Bank.Rank == s.Rank && Count == size && Bank.Steps == s.Steps;

            internal void Generate(ProposalBuffer buffer)
            {
                long start = Stopwatch.GetTimestamp();
                if (Bank.Archive.Length == 0 && Bank.Pending.Count == 0)
                {
                    // Keep a speculative cold start private. A real seed may
                    // arrive while this batch is being built.
                    byte[] seed = Array.ConvertAll(CutSeeds()[0].Terms[..(Bank.Rank * Width)],
                        v => (byte)(v == 2 ? Bank.P - 1 : v));
                    Bank.Pending.Add(Inspect(seed, null, [], Bank.P));
                    Bank.Seeds++;
                }
                Prepare(Bank, Count, Random, buffer, this);
                PrepareMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
        }

        // gate serializes callers, including consumption of the background
        // buffer. The producer takes only queueLock, never gate or a CUDA context.
        private readonly Lock gate = new();
        private readonly Lock queueLock = new();
        private Batch? forecast;
        private Batch? queued;
        private Task? producer;
        private Population? scoring;

        // Invoked synchronously on the Step caller after the buffer handoff.
        // The scheduler may reenter Prefetch for a different population here.
        internal Action? BeforeScore { get; set; }

        // Process-local telemetry. Neither tasks nor speculative credits belong
        // in the checkpoint. Committed search counters stay on the populations.
        private long scheduled, consumed, ready, discarded, synchronous, failures, failedSteps, samePoolSkips;
        private double waitMs, prefetchedMs, foregroundMs;
        private string? lastFailure;

        public object PipelineSummary()
        {
            lock (gate)
            lock (queueLock)
                return new
                {
                    Scheduled = scheduled, Consumed = consumed, ReadyHits = ready, Discarded = discarded,
                    SamePoolSkips = samePoolSkips,
                    Synchronous = synchronous, Failures = failures, FailedSteps = failedSteps, LastFailure = lastFailure,
                    WaitMs = waitMs, PrefetchedMs = prefetchedMs, ForegroundMs = foregroundMs,
                    P = forecast?.Bank.P, Rank = forecast?.Bank.Rank, Count = forecast?.Count,
                    Running = producer != null, Ready = forecast != null && producer == null && forecast.Failure == null
                };
        }

        internal void Prefetch(int p, int rank, int seed, int count)
        {
            lock (gate)
            {
                var s = Pool(p, rank);
                if (count is < 1 or > 65536) throw new ArgumentOutOfRangeException(nameof(count));
                if (ReferenceEquals(s, scoring))
                {
                    samePoolSkips++;
                    return;
                }
                if (forecast?.Matches(s, count) == true) return;
                Discard();
                forecast = new(s, seed, count);
                scheduled++;
                lock (queueLock)
                {
                    queued = forecast;
                    producer ??= Task.Run(Produce);
                }
            }
        }

        private void Discard()
        {
            if (forecast == null) return;
            forecast.Discarded = true;
            forecast = null;
            discarded++;
        }

        // At most one writer and one replacement. A burst of changing
        // predictions overwrites the queued request instead of spawning tasks.
        private void Produce()
        {
            while (true)
            {
                Batch job;
                lock (queueLock)
                {
                    if (queued == null)
                    {
                        producer = null;
                        return;
                    }
                    job = queued;
                    queued = null;
                }
                if (job.Discarded) continue;
                try { job.Generate(background); }
                catch (Exception ex)
                {
                    lock (queueLock)
                    {
                        job.Failure = ex;
                        failures++;
                        lastFailure = ex.GetBaseException().Message;
                    }
                }
            }
        }

        private Batch Acquire(Population s, int seed, int count, out bool prefetched, out bool wasReady)
        {
            prefetched = false;
            wasReady = false;
            if (forecast is { } job && job.Matches(s, count))
            {
                Task? running;
                lock (queueLock) running = producer;
                wasReady = running == null;
                if (running != null)
                {
                    long start = Stopwatch.GetTimestamp();
                    running.GetAwaiter().GetResult();
                    waitMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                }
                if (job.Failure == null)
                {
                    forecast = null;
                    // The producer has stopped. Swap both factors and hashes.
                    // Only the spare can be written during CUDA and Select.
                    (foreground, background) = (background, foreground);
                    prefetched = true;
                    return job;
                }
            }

            Discard();
            var batch = new Batch(s, seed, count);
            batch.Generate(foreground);
            return batch;
        }

        public int[]? Step(int p, int rank, int seed, int count) =>
            RunStep(p, rank, seed, count, ScoreDevice);

        private float ScoreDevice(Population s, int count)
        {
            fixed (byte* x = foreground.Input)
            fixed (int* z = scores)
            {
                int rc = Discover(s.P, s.Rank, s.Rank, 0, 0, 3 * count, 1, 0, (sbyte*)x, null, z, out float ms);
                if (rc != 0) throw new InvalidOperationException($"Discovery GPU error {rc}");
                return ms;
            }
        }

        private int[]? RunStep(int p, int rank, int seed, int count, Func<Population, int, float> score)
        {
            lock (gate)
            {
                var s = Pool(p, rank);
                if (count is < 1 or > 65536) throw new ArgumentOutOfRangeException(nameof(count));
                if (scoring != null) throw new InvalidOperationException("Recursive defect step");
                bool prefetched = false;
                try
                {
                    var job = Acquire(s, seed, count, out prefetched, out bool wasReady);
                    scoring = s;
                    BeforeScore?.Invoke();
                    if (scores.Length < 3 * count) scores = new int[3 * count];
                    float ms = score(job.Bank, count);
                    var hit = Select(job.Bank, count, job.Random);

                    // Publish only after scoring, validation and selection succeed.
                    // Seed/Offer may have appended entries since the snapshot.
                    s.Pending.RemoveRange(0, job.Pending);
                    s.Archive = job.Bank.Archive;
                    Credit(s, job.Bank);
                    s.Steps++;
                    s.Proposals += count;
                    s.GpuMs += ms;
                    if (hit != null) s.Exact++;
                    if (prefetched)
                    {
                        consumed++;
                        if (wasReady) ready++;
                        prefetchedMs += job.PrepareMs;
                    }
                    else
                    {
                        synchronous++;
                        foregroundMs += job.PrepareMs;
                    }
                    return hit;
                }
                catch
                {
                    // A consumed forecast whose scoring failed cannot be reused.
                    if (prefetched) discarded++;
                    failedSteps++;
                    throw;
                }
                finally
                {
                    scoring = null;
                }
            }
        }

        private static void Credit(Population s, Population delta)
        {
            s.Seeds += delta.Seeds;
            s.Checks += delta.Checks;
            s.Recodes += delta.Recodes;
            s.PairMoves += delta.PairMoves;
            s.SupportMoves += delta.SupportMoves;
            s.Crossovers += delta.Crossovers;
            s.BoxMoves += delta.BoxMoves;
            s.CrossoverBoxes += delta.CrossoverBoxes;
            s.TripleBoxes += delta.TripleBoxes;
            s.CircuitTrials += delta.CircuitTrials;
            s.CircuitClosures += delta.CircuitClosures;
            s.CircuitProjections += delta.CircuitProjections;
            s.RewriteChildren += delta.RewriteChildren;
            s.TrapBypasses += delta.TrapBypasses;
            s.Duplicates += delta.Duplicates;
            s.Admitted += delta.Admitted;
        }
    }
}
