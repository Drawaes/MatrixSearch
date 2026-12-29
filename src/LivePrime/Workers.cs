using System.Collections.Concurrent;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        public long CleanCpuPolishQueued { get; set; }
        public long CleanCpuPolishRuns { get; set; }
        public long CleanCpuPolishGains { get; set; }
        public long PrimeStalePrefetchRebuilt { get; set; }
        public long PrimeStaleContinuations { get; set; }

        internal readonly Queue<(PrimeLane Lane, int[] SnapshotX, int[] BasisSnap, int Seed)> cleanPolishPending = new();
        private readonly ConcurrentQueue<(PrimeLane Lane, int[] ImprovedX, int ImprovedErr)> cleanPolishDone = new();
        private readonly object cleanPolishGate = new();
        internal Task? cleanPolishWorker;
        private int cleanPolishSeedCounter = 413;

        private static ulong HashFactors64(ReadOnlySpan<int> f)
        {
            ulong h = 14695981039346656037UL;
            for (int i = 0; i < f.Length; i++)
                h = unchecked((h ^ (uint)f[i]) * 1099511628211UL);
            return h == 0 ? 1UL : h;
        }

        internal void EnqueueCleanCpuPolish(PrimeLane lane, int[] snapshot, int errors)
        {
            if (directory.Length == 0 || snapshot.Length != lane.Rank * Width || errors <= 0)
                return;
            if (Skip47 && lane.Rank >= 47)
                return;
            ulong h = HashFactors64(snapshot);
            lock (cleanPolishGate)
            {
                if (lane.LastCleanPolishedHash == h || cleanPolishPending.Count >= 64)
                    return;
                lane.LastCleanPolishedHash = h;
                cleanPolishSeedCounter = unchecked(cleanPolishSeedCounter + 157);
                cleanPolishPending.Enqueue((lane, snapshot.ToArray(), lane.BasisInv.ToArray(), cleanPolishSeedCounter));
                CleanCpuPolishQueued++;
                cleanPolishWorker ??= Task.Run(RunCleanCpuPolishLoop);
            }
        }

        private void RunCleanCpuPolishLoop()
        {
            while (true)
            {
                (PrimeLane Lane, int[] SnapshotX, int[] BasisSnap, int Seed) item;
                lock (cleanPolishGate)
                {
                    // Retire under the producer lock so a concurrent enqueue always has a consumer.
                    if (!cleanPolishPending.TryDequeue(out item))
                    {
                        cleanPolishWorker = null;
                        return;
                    }
                }
                bool improved = PolishCleanRecordCpu(item.SnapshotX, item.Lane.P, item.BasisSnap, item.Seed,
                    out int[] impX, out int impErr, maxDescentSteps: 48, maxPlateauSteps: 36);
                cleanPolishDone.Enqueue((item.Lane, improved ? impX : [], improved ? impErr : -1));
            }
        }

        internal void CollectCleanCpuPolish(bool finish)
        {
            if (finish)
            {
                Task? worker;
                lock (cleanPolishGate)
                    worker = cleanPolishWorker;
                worker?.GetAwaiter().GetResult();
            }
            while (cleanPolishDone.TryDequeue(out var done))
            {
                CleanCpuPolishRuns++;
                if (done.ImprovedErr == 0)
                {
                    QueueWorkerHit(done.ImprovedX, done.Lane.P);
                    CleanCpuPolishGains++;
                }
                else if (done.ImprovedErr > 0 && done.ImprovedX.Length == done.Lane.Rank * Width)
                {
                    done.Lane.LastCleanPolishedHash = HashFactors64(done.ImprovedX);
                    AcceptJointFeasible(done.Lane, done.ImprovedX, done.ImprovedErr, out bool rec, precheckedFeasible: true);
                    if (rec)
                        CleanCpuPolishGains++;
                }
            }
        }

        internal Task<(PrimeLane Lane, int[] LoopY, int LoopErr, bool LoopImp)>? tightLoopWork;

        private void CollectTightLoopStep(bool finish)
        {
            if (tightLoopWork is not { } task || (!finish && !task.IsCompleted))
                return;
            tightLoopWork = null;
            var (tightLane, loopY, loopErr, loopImp) = task.GetAwaiter().GetResult();
            if (!loopImp)
                return;
            if (loopErr == 0)
                QueueWorkerHit(loopY, tightLane.P);
            else
                AcceptJointFeasible(tightLane, loopY, loopErr, out _, precheckedFeasible: true);
        }
    }
}
