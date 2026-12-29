internal static unsafe partial class RankGpu
{
    internal sealed partial class Progress
    {
        // Candidate coefficients, field leaders and pair orders are immutable once published.
        // Clone the objects whose counters, collections or references the next batch mutates.
        internal Progress Snapshot()
        {
            Progress copy = (Progress)MemberwiseClone();
            copy.CurveArchive=CurveArchive.Select(e=>e with {Next=(long[])e.Next.Clone()}).ToList();
            copy.CurveKeys=[];
            copy.CurveQueues=NewCurveQueues();
            copy.Sparse = Sparse with { };
            copy.Cyclic = Cyclic with { };
            copy.Dense = Dense with { };
            copy.Dyadic = Dyadic with { };
            copy.Blocks = Blocks with { };
            copy.Merged = Merged with { };
            copy.Jacobian = Jacobian with { };
            copy.Secondary = Secondary with { };
            copy.Fields = Fields.Select(f => f with { Repair = f.Repair with { } }).ToArray();
            copy.Tiers = Tiers.Select(t => t with { Jacobian = t.Jacobian with { } }).ToArray();
            copy.Arms = Arms.Select(a => a with { }).ToArray();
            copy.Parents = Parents.Select(p => p with { }).ToList();
            copy.Tested = new(Tested);
            copy.Index = null;
            return copy;
        }
    }

    private sealed class CheckpointWriter(string path, int initialRound) : IDisposable
    {
        private Task pending = Task.CompletedTask;
        private int queued = initialRound;
        private int saved = initialRound;
        private double lastTime;
        public int Saved => Volatile.Read(ref saved);

        public void Save(Checkpoint state, bool final = false)
        {
            if (pending.IsCompleted || final) pending.GetAwaiter().GetResult();
            if (!final && (!pending.IsCompleted ||
                (state.Live!=null ? lastTime>0 && state.Seconds-lastTime<45 :
                state.Seconds-lastTime<5 && (state.History?[0].Core!=null || state.Rounds-queued<8))))return;
            // The CPU audit can finish after the last GPU round was queued.
            // A final snapshot must include its cursor and newly proven sizes.
            pending.GetAwaiter().GetResult();
            state.History?[0].Index?.Commit();
            Budget? budget = state.Schedule;
            Checkpoint frozen = state with
            {
                Elites = state.Elites.ToArray(),
                Live = state.Live?.Freeze(),
                History = state.History!.Select(h => h.Snapshot()).ToArray(),
                Schedule = budget == null ? null : new Budget
                {
                    Milliseconds = budget.Milliseconds.ToArray(), Targets = budget.Targets.ToArray(),
                    Batches = budget.Batches.ToArray()
                }
            };
            queued = frozen.Rounds;
            lastTime = state.Seconds;
            pending = Task.Run(() =>
            {
                Program.Save(path, frozen, frozen.Options.Portfolio ? Previous(path) : null);
                Volatile.Write(ref saved, frozen.Rounds);
            });
            if (final) pending.GetAwaiter().GetResult();
        }

        public void Dispose() => pending.GetAwaiter().GetResult();
    }
}
