using System.Text.Json;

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

    internal sealed class CheckpointWriter(string path, int initialRound) : IDisposable
    {
        private static readonly JsonSerializerOptions Compact = new(Program.Json) { WriteIndented = false };
        private Task _pending = Task.CompletedTask;
        private MemoryStream? _liveSnapshot;
        private int _queued = initialRound;
        private int _saved = initialRound;
        private double _lastTime;

        public int Saved => Volatile.Read(ref _saved);

        public void Save(Checkpoint state, bool final = false)
        {
            if (!final && !_pending.IsCompleted)
                return;
            _pending.GetAwaiter().GetResult();

            // Always include the final CPU proof and cursor, even within a save interval.
            if (!final && !Due(state))
                return;
            // A pending insertion has already incremented Progress.Archived. Capture
            // the matching SQLite row count only once the transaction is durable.
            if (state.History is [{ Index: { } index }, ..])
            {
                index.Commit();
                state = state with { Archive = index.Mark };
            }
            _pending = QueueSnapshot(state);
            _queued = state.Rounds;
            _lastTime = state.Seconds;
            if (final)
                _pending.GetAwaiter().GetResult();
        }

        private bool Due(Checkpoint state)
        {
            double elapsed = state.Seconds - _lastTime;
            if (state.Live != null)
                return _lastTime <= 0 || elapsed >= 45;
            return elapsed >= 5 || (state.History?[0].Core == null && state.Rounds - _queued >= 8);
        }

        private Task QueueSnapshot(Checkpoint state)
        {
            string? backup = state.Options.Portfolio ? Previous(path) : null;
            int round = state.Rounds;
            if (state.Live is { } live)
            {
                // Serialize mutable state once on the dispatch thread. The writer owns
                // these bytes until _pending completes, including retries and rotation.
                live.CollectPrimeWorkers(finish: true);
                var buffer = _liveSnapshot ??= new MemoryStream();
                buffer.SetLength(0);
                JsonSerializer.Serialize(buffer, state, Compact);
                var bytes = buffer.GetBuffer().AsMemory(0, checked((int)buffer.Length));
                return Task.Run(() =>
                {
                    Program.SaveCheckpoint(path, bytes, backup);
                    Volatile.Write(ref _saved, round);
                });
            }

            // Non-live populations can share immutable factor arrays. Keep serialization
            // on the background thread and capture only the mutable search counters.
            var budget = state.Schedule;
            var frozen = state with
            {
                Elites = state.Elites.ToArray(),
                History = state.History?.Select(h => h.Snapshot()).ToArray(),
                Schedule = budget == null ? null : new Budget
                {
                    Milliseconds = budget.Milliseconds.ToArray(),
                    Targets = budget.Targets.ToArray(),
                    Batches = budget.Batches.ToArray()
                }
            };
            return Task.Run(() =>
            {
                Program.Save(path, frozen, backup);
                Volatile.Write(ref _saved, round);
            });
        }

        public void Dispose()
        {
            try
            {
                _pending.GetAwaiter().GetResult();
            }
            finally
            {
                _liveSnapshot?.Dispose();
            }
        }
    }
}
