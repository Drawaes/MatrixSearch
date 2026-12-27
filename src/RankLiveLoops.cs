internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        // CPU search is independent of the CUDA dispatch. Keep one bounded
        // work item and publish only complete batches on the scheduler thread.
        private sealed record LoopResult(int Index, LiveModularOrbit.LoopLane Lane, double Reward);
        private Task<LoopResult[]>? loopWork;
        public long LoopBatches { get; set; }
        public long LoopBusy { get; set; }

        internal void StartLoops(int[] seeds)
        {
            if (loopWork != null) { LoopBusy++; return; }
            int count = Math.Min(seeds.Length, Loops.Count);
            var ids = Enumerable.Range(0, count).Select(i => (int)((LoopVisits + i) % Loops.Count)).ToArray();
            var copies = ids.Select(i => Loops[i].Snapshot()).ToArray();
            loopWork = Task.Run(() =>
            {
                var results = new LoopResult[count];
                for (int j = 0; j < count; j++)
                {
                    results[j] = new(ids[j], copies[j], AdvanceLoop(copies[j], seeds[j]));
                }
                return results;
            });
        }

        internal int[]? CollectLoops(bool finish)
        {
            if (loopWork == null || (!finish && !loopWork.IsCompleted)) return null;
            var batch = loopWork.GetAwaiter().GetResult();
            loopWork = null;
            LoopBatches++;
            int[]? proof = null;
            foreach (var result in batch)
            {
                LoopVisits++;
                var lane = result.Lane;
                var prior = Loops[result.Index];
                Loops[result.Index] = lane;
                if (lane.CurrentErrors == 0)
                {
                    // A different exact endpoint still deserves a lift after an earlier obstruction.
                    var hit = Lift(lane.Plan!.Expand(lane.Current), lane.P, 48);
                    if (hit != null && (proof == null || hit.Length < proof.Length)) proof = hit;
                }
                else if (lane.MinTensor is > 0 and <= 64 && lane.MinTensor < prior.MinTensor)
                    OfferOrbit(lane.P, "loop/" + lane.Name, lane.TensorBest, lane.MinTensor);
                Allocation.Signal[8] += result.Reward;
                Allocation.LifetimeReward[8] += result.Reward;
            }
            return proof;
        }
    }
}
