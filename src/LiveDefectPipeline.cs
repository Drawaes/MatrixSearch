using System.Diagnostics;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        // The scheduler owns committed state. The producer only sees copies of
        // the collections. Entries and their coefficient arrays are immutable
        // after publication, so snapshots share the entries themselves.
        internal sealed class Batch(Population source, int seed, int count)
        {
            internal readonly Population Bank = new(source.P, source.Rank)
            {
                Steps = source.Steps,
                Starts = [.. source.Starts],
                Projection = source.Projection,
                Transitions = source.Transitions,
                Scouts = source.Scouts,
                Partial = source.Partial,
                Complements = source.Complements,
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
        internal readonly Lock queueLock = new();
        internal Batch? forecast;
        private Batch? queued;
        internal Task? producer;
        private Population? scoring;

        // Four independent forecasts, one for each rank and projection
        // parity. Slot zero uses the replaceable primary queue below.
        internal sealed class Stage
        {
            internal ProposalBuffer Buffer = new();
            internal Batch? Job;
            internal Task? Writer;
            internal long Hits;
        }

        internal readonly Stage[] ahead = [new(), new(), new()];
        internal long deferred, secondHits;

        internal void Prefetch46(int p, int seed, int count) => StageBatch(2, p, 46, seed, count);

        internal void StageBatch(int id, int p, int rank, int seed, int count)
        {
            lock (gate)
            {
                if (id is < 0 or > 3 || count is < 1 or > 65536)
                    throw new ArgumentOutOfRangeException();
                var s = pools.Single(v => v.P == p && v.Rank == rank);
                // A p=7 visit two positions ahead may still be scoring.
                if (s == scoring || s == selecting?.Pool && !selecting.Work.IsCompleted)
                    return;
                if (s == selecting?.Pool)
                    FinishSelection();
                if (id == 0)
                {
                    Prefetch(p, rank, seed, count);
                    return;
                }
                var stage = ahead[id - 1];
                if (stage.Job?.Matches(s, count) == true)
                    return;
                Cancel(stage);
                Batch job = stage.Job = new(s, seed, count);
                var buffer = stage.Buffer;
                scheduled++;
                stage.Writer = Task.Run(() =>
                {
                    try
                    { job.Generate(buffer); }
                    catch (Exception ex)
                    {
                        lock (queueLock)
                        {
                            job.Failure = ex;
                            failures++;
                            lastFailure = ex.GetBaseException().Message;
                        }
                    }
                });
            }
        }

        private void Cancel(Stage stage)
        {
            if (stage.Job == null)
                return;
            stage.Job.Discarded = true;
            if (stage.Writer is { IsCompleted: false })
                stage.Buffer = new();
            stage.Job = null;
            stage.Writer = null;
            discarded++;
        }

        internal bool Preparing(int p, int rank, int count, int stageId = -1, int seed = 0)
        {
            lock (gate)
            {
                var s = pools.Single(s => s.P == p && s.Rank == rank);
                if (s == scoring || s == selecting?.Pool && !selecting.Work.IsCompleted)
                {
                    deferred++;
                    return true;
                }
                if (s == selecting?.Pool)
                    FinishSelection();
                bool ready, inFlight;
                lock (queueLock)
                {
                    bool forecastMatch = forecast?.Matches(s, count) == true;
                    ready = forecastMatch && producer == null ||
                        ahead.Any(stage => stage.Job?.Matches(s, count) == true && stage.Writer is { IsCompleted: true });
                    inFlight = forecastMatch && producer != null ||
                        ahead.Any(stage => stage.Job?.Matches(s, count) == true && stage.Writer is { IsCompleted: false });
                }
                if (ready)
                    return false;
                if (!inFlight && stageId >= 0)
                    StageBatch(stageId, p, rank, seed, count);
                deferred++;
                return true;
            }
        }

        // Invoked synchronously on the Step caller after the buffer handoff.
        // The scheduler may reenter Prefetch for a different population here.
        internal Action? BeforeScore { get; set; }

        // Process-local telemetry. Neither tasks nor speculative credits belong
        // in the checkpoint. Committed search counters stay on the populations.
        internal long scheduled, consumed, ready, discarded, synchronous, failures, failedSteps, samePoolSkips;
        private double waitMs, prefetchedMs, foregroundMs;
        internal string? lastFailure;

        public object PipelineSummary()
        {
            lock (gate)
                lock (queueLock)
                    return new
                    {
                        SecondHits = secondHits,
                        Deferred = deferred,
                        SecondRunning = ahead.Skip(1).Any(x => x.Writer is { IsCompleted: false }),
                        StageHits = ahead.Select(x => x.Hits).ToArray(),
                        Writers = ahead.Count(x => x.Writer is { IsCompleted: false }) + (producer == null ? 0 : 1),
                        Scheduled = scheduled,
                        Consumed = consumed,
                        ReadyHits = ready,
                        Discarded = discarded,
                        SamePoolSkips = samePoolSkips,
                        Synchronous = synchronous,
                        Failures = failures,
                        FailedSteps = failedSteps,
                        LastFailure = lastFailure,
                        WaitMs = waitMs,
                        PrefetchedMs = prefetchedMs,
                        ForegroundMs = foregroundMs,
                        UploadBytes = uploadBytes,
                        UploadMs = uploadMs,
                        KernelMs = kernelMs,
                        ScoreWallMs = scoreWallMs,
                        PinnedBatches = pinnedBatches,
                        PageableBatches = pageableBatches,
                        UnsupportedWalks = unsupportedWalks,
                        AsyncSelections = asyncSelections,
                        FailedSelections = failedSelections,
                        SelectMs = selectMs,
                        SelectWaitMs = selectWaitMs,
                        OverlappedScores = overlappedScores,
                        SelectScoreOverlapMs = selectScoreOverlapMs,
                        Selecting = selecting != null,
                        SelectReady = selecting?.Work.IsCompletedSuccessfully == true,
                        P = forecast?.Bank.P,
                        Rank = forecast?.Bank.Rank,
                        Count = forecast?.Count,
                        Running = producer != null,
                        Ready = forecast != null && producer == null && forecast.Failure == null
                    };
        }

        internal void Prefetch(int p, int rank, int seed, int count)
        {
            lock (gate)
            {
                var s = Pool(p, rank);
                if (count is < 1 or > 65536)
                    throw new ArgumentOutOfRangeException(nameof(count));
                if (ReferenceEquals(s, scoring))
                {
                    samePoolSkips++;
                    return;
                }
                if (forecast?.Matches(s, count) == true)
                    return;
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
            if (forecast == null)
                return;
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
                if (job.Discarded)
                    continue;
                try
                { job.Generate(background); }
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
            foreach (var stage in ahead)
                if (stage.Job is { } other && other.Matches(s, count))
                {
                    wasReady = stage.Writer!.IsCompleted;
                    long start = Stopwatch.GetTimestamp();
                    stage.Writer.GetAwaiter().GetResult();
                    waitMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    stage.Job = null;
                    stage.Writer = null;
                    if (other.Failure == null)
                    {
                        (foreground, stage.Buffer) = (stage.Buffer, foreground);
                        prefetched = true;
                        stage.Hits++;
                        if (s.Rank == 46)
                            secondHits++;
                        return other;
                    }
                    discarded++;
                }
            if (forecast is { } job && job.Matches(s, count))
            {
                Task? running;
                lock (queueLock)
                    running = producer;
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
                    // A selector can still be reading the third buffer.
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

        internal readonly record struct Interval(long Start, long End);
        internal sealed record Selection(Population Pool, Batch Job, float GpuMs, Task<Interval> Work);
        internal Selection? selecting;
        private readonly HashSet<Population> completed = [];
        internal long asyncSelections, failedSelections, overlappedScores;
        private double selectMs, selectWaitMs, selectScoreOverlapMs;

        // Selection may finish one scheduler turn after scoring. Consume each
        // changed pool once without forcing the current batch to finish.
        internal double MeasureCompleted(Func<Population, double> measure)
        {
            lock (gate)
            {
                if (selecting?.Work.IsCompleted == true)
                    FinishSelection();
                double reward = 0;
                foreach (var s in completed)
                    reward += measure(s);
                completed.Clear();
                return reward;
            }
        }

        private void Commit(Population s, Batch job, float ms, bool exact)
        {
            // Remove only the snapshotted prefix. All later offers survive.
            s.Pending.RemoveRange(0, job.Pending);
            s.Archive = job.Bank.Archive;
            s.Projection = job.Bank.Projection;
            // SAT and orbit jobs can finish after prefetch. Merge improvements only.
            for (int k = 0; k < job.Bank.Starts.Length; k++)
                ImproveStart(s, k, job.Bank.Starts[k]);
            s.Transitions = job.Bank.Transitions;
            s.Scouts = job.Bank.Scouts;
            s.Partial = job.Bank.Partial;
            s.Complements = job.Bank.Complements;
            Credit(s, job.Bank);
            s.Steps++;
            s.Proposals += job.Count;
            s.GpuMs += ms;
            if (exact)
                s.Exact++;
            completed.Add(s);
        }

        internal void FinishSelection(long scoreStart = 0, long scoreEnd = 0)
        {
            if (selecting is not { } prior)
                return;
            long start = Stopwatch.GetTimestamp();
            try
            {
                var cpu = prior.Work.GetAwaiter().GetResult();
                selectMs += Stopwatch.GetElapsedTime(cpu.Start, cpu.End).TotalMilliseconds;
                // Intersect wall intervals, excluding time queued on the thread
                // pool. CUDA event times remain separate from host overlap.
                long first = Math.Max(cpu.Start, scoreStart), last = Math.Min(cpu.End, scoreEnd);
                if (last > first)
                {
                    overlappedScores++;
                    selectScoreOverlapMs += Stopwatch.GetElapsedTime(first, last).TotalMilliseconds;
                }
                Commit(prior.Pool, prior.Job, prior.GpuMs, false);
            }
            catch (Exception ex)
            {
                failedSelections++;
                lock (queueLock)
                    lastFailure = ex.GetBaseException().Message;
                throw;
            }
            finally
            {
                selectWaitMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                selecting = null;
            }
        }

        // No solver hit is ever deferred. Zero defects take the synchronous
        // path, including reconstruction and full tensor validation.
        internal static bool NeedsCompletion(ReadOnlySpan<int> result)
        {
            foreach (int score in result)
                if ((score & 31) == 0)
                    return true;
            return false;
        }

        private static Interval SelectNonzero(ProposalBuffer buffer, Batch job)
        {
            long start = Stopwatch.GetTimestamp();
            if (Select(buffer, job.Bank, job.Count, job.Random) != null)
                throw new InvalidDataException("Unexpected completion on a positive-defect batch");
            GC.KeepAlive(buffer);
            return new(start, Stopwatch.GetTimestamp());
        }

        internal int[]? RunStep(int p, int rank, int seed, int count, Func<Population, int, float> score,
            bool deferSelection = true)
        {
            lock (gate)
            {
                var s = Pool(p, rank);
                if (count is < 1 or > 65536)
                    throw new ArgumentOutOfRangeException(nameof(count));
                if (scoring != null)
                    throw new InvalidOperationException("Recursive defect step");
                bool prefetched = false;
                try
                {
                    long acquireStart = Phases.Mark();
                    var job = Acquire(s, seed, count, out prefetched, out bool wasReady);
                    Phases.Add(Phases.Stage, acquireStart);
                    scoring = s;
                    long planStart = Phases.Mark();
                    BeforeScore?.Invoke();
                    Phases.Add(Phases.Plan, planStart);
                    long scoreStart = Stopwatch.GetTimestamp();
                    long gpuStart = Phases.Mark();
                    float ms = score(job.Bank, count);
                    Phases.Add(Phases.Gpu, gpuStart);
                    long scoreEnd = Stopwatch.GetTimestamp();
                    int[]? hit = null;
                    long selectStart = Phases.Mark();
                    if (!deferSelection || NeedsCompletion(foreground.Scores.AsSpan(0, 3 * count)))
                    {
                        // A possible proof takes priority over a previous
                        // pool's selection. Its buffer does not need recycling.
                        long start = Stopwatch.GetTimestamp();
                        hit = Select(foreground, job.Bank, count, job.Random);
                        selectMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                        Commit(s, job, ms, hit != null);
                    }
                    else
                    {
                        // Another pool can use the GPU while the selector reads
                        // its predecessor. Join before recycling that buffer.
                        FinishSelection(scoreStart, scoreEnd);
                        var buffer = foreground;
                        (foreground, spare) = (spare, foreground);
                        selecting = new(s, job, ms, Task.Run(() => SelectNonzero(buffer, job)));
                        asyncSelections++;
                    }
                    Phases.Add(Phases.Select, selectStart);
                    if (prefetched)
                    {
                        consumed++;
                        if (wasReady)
                            ready++;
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
                    if (prefetched)
                        discarded++;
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
            s.GaugeDuplicates += delta.GaugeDuplicates;
            s.ClusterSkips += delta.ClusterSkips;
            s.CachedCuts += delta.CachedCuts;
            s.EscapeWindows += delta.EscapeWindows;
            s.SketchHits += delta.SketchHits;
            for (int i = 0; i < 4; i++)
            {
                s.WidthTrials[i] += delta.WidthTrials[i];
                s.WidthRejected[i] += delta.WidthRejected[i];
                s.BundleTrials[i] += delta.BundleTrials[i];
                s.BundleClears[i] += delta.BundleClears[i];
            }
            s.RepeatedSupports += delta.RepeatedSupports;
            s.IndependentTrials += delta.IndependentTrials;
            s.IndependentWindows += delta.IndependentWindows;
            s.Checks += delta.Checks;
            s.Recodes += delta.Recodes;
            s.JointTrials += delta.JointTrials;
            s.Joint4 += delta.Joint4;
            s.Joint5 += delta.Joint5;
            s.Joint6 += delta.Joint6;
            s.JointGains += delta.JointGains;
            s.Directed += delta.Directed;
            s.Replayed += delta.Replayed;
            s.Novel += delta.Novel;
            s.TransitionGains += delta.TransitionGains;
            s.TransitionEscapes += delta.TransitionEscapes;
            s.TransitionBests += delta.TransitionBests;
            s.UphillAdmissions += delta.UphillAdmissions;
            s.ScoutReturns += delta.ScoutReturns;
            s.MultiRepairs += delta.MultiRepairs;
            s.EquationsFixed += delta.EquationsFixed;
            s.PairsStored += delta.PairsStored;
            s.Recombined += delta.Recombined;
            s.CrossMixes += delta.CrossMixes;
            s.Canceled += delta.Canceled;
            s.Witnesses += delta.Witnesses;
            s.NonlinearTrials += delta.NonlinearTrials;
            s.WitnessCleared += delta.WitnessCleared;
            s.NonlinearGains += delta.NonlinearGains;
            s.NonlinearEscapes += delta.NonlinearEscapes;
            s.WindowTrials += delta.WindowTrials;
            s.WindowBridges += delta.WindowBridges;
            s.WindowPasses += delta.WindowPasses;
            s.WindowConflicts += delta.WindowConflicts;
            s.WindowExchanges += delta.WindowExchanges;
            s.WindowGains += delta.WindowGains;
            s.WindowResumes += delta.WindowResumes;
            s.WindowScored += delta.WindowScored;
            s.WindowKept += delta.WindowKept;
            s.WindowExact += delta.WindowExact;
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
