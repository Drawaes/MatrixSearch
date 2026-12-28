internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        internal static void WorkerResultControls()
        {
            // Tensor-square Strassen supplies a known field endpoint and a rational lift.
            // Only the control consumes rank 49. Campaigns keep their rank-48 cutoff.
            const int p = 7, rank = 49;
            int[] factors = new int[rank * Width];
            for (int i = 0; i < 7; i++)
                for (int j = 0; j < 7; j++)
                    for (int a = 0; a < 3; a++)
                        for (int u = 0; u < 4; u++)
                            for (int v = 0; v < 4; v++)
                            {
                                int pos = (7 * i + j) * Width + a * 16 + (u / 2 * 2 + v / 2) * 4 + u % 2 * 2 + v % 2;
                                factors[pos] = Mod(Strassen2x2Base[i][4 * a + u] * Strassen2x2Base[j][4 * a + v], p);
                            }
            if (FieldResidual(factors, p).Any(v => v != 0)) throw new InvalidDataException("Bad control");
            string folder = Path.Combine("tmp", "worker-results-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            try
            {
                var lane = new PrimeLane { P = p, Rank = rank, Origin = "control" };
                using var state = new LiveState { directory = folder };
                state.tightLoopWork = Task.FromResult((lane, factors, 0, true));
                int[] damaged = factors.ToArray();
                damaged[0] = (damaged[0] + 1) % p;
                state.EnqueueCleanCpuPolish(lane, damaged, FieldResidual(damaged, p).Count(v => v != 0));
                using var frozen = state.Freeze();
                if (frozen.CleanCpuPolishRuns != 1 || frozen.CleanCpuPolishGains != 1 ||
                    frozen.PendingWorkerHits.Count != 2 || frozen.Attempted.Length != 0 || frozen.Lifts != 0)
                    throw new InvalidDataException("Freeze lost a worker result or attempted its lift early");
                frozen.directory = folder;
                int[] proof = frozen.TakeWorkerProof(rank + 1) ?? throw new InvalidDataException("Missing lift on resume");
                SaveLiveSolution(folder, 1, proof);
                if (frozen.TakeWorkerProof(rank + 1) != null || frozen.PendingWorkerHits.Count != 0 ||
                    frozen.ModularHits != 2 || frozen.Lifts != 1 || !File.Exists(Path.Combine(folder, "improvement-49.json")))
                    throw new InvalidDataException("Worker endpoint replay or delivery failed");

                // Exercise shutdown without a prior freeze, including an idle-worker restart.
                var second = new PrimeLane { P = p, Rank = rank, Origin = "control" };
                state.EnqueueCleanCpuPolish(second, damaged, FieldResidual(damaged, p).Count(v => v != 0));
                state.CollectPrimeWorkers(finish: true);
                if (state.CleanCpuPolishRuns != 2 || state.PendingWorkerHits.Count != 3 ||
                    state.cleanPolishWorker != null || state.cleanPolishPending.Count != 0)
                    throw new InvalidDataException("Shutdown left a CPU polish outstanding");
                Console.WriteLine("Worker delivery, checkpoint replay, exact verification and shutdown passed.");
            }
            finally
            {
                Directory.Delete(folder, recursive: true);
            }
        }
    }
}
