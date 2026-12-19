using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static void Main(string[] args)
    {
        LiveState.TestPromotion();
        if (args.Length == 1) LiveState.TestPipeline(args[0]);
    }

    private sealed partial class LiveState
    {
        internal static void TestPromotion()
        {
            var state = JsonSerializer.Deserialize<LiveState>("{}")!;
            if (state.GpuCapBest.Length != 2*Caps.Length || state.GpuCapBest.Any(s => s != null))
                throw new Exception("Legacy checkpoint initialization");
            using var doc = JsonDocument.Parse(File.ReadAllBytes("src/RankOrbitSeeds.json"));
            double[] formula = doc.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!.Select(v => v/16d).ToArray();
            var fit = new Stream(formula, new double[formula.Length], 1e-8, 0);
            var winner = new GpuWinner(fit, null, 42, 1, CombinedNorm(fit));
            // Lanes can cross their original thresholds. A lane winning two
            // caps needs a single replay at the tighter cap.
            var batch = new StartsBatch(new LiveGpuComplex.Batch(formula[..240],new double[240],1,5,1e-8),
                new Candidate?[5],[10,11,12,13,14],[768,1024,1536,4096],false,16);
            var chosen = SelectGpuWinners(batch,
                [new(2,900),new(3,768),new(4,1500),new(1,4097),new(1,4096)],out int rejected);
            if (rejected != 1 || !chosen.Select(x => (x.Seed,x.Cap)).SequenceEqual([(11,768),(10,1024),(14,4096)]))
                throw new Exception("Per-cap selection or deduplication");
            // Use a real rank-48 proof and an infeasible numerical cap. Proofs
            // must survive both the cap filter and a multi-winner completion.
            var pending = new TaskCompletionSource<GpuRecovery[]>();
            state.gpuRecoveries[0].Enqueue(pending.Task);
            List<Candidate> fresh = [];
            if (state.CollectGpu(0,1,fresh,false) != null || state.GpuReplayed[0] != 0)
                throw new Exception("Premature collection");
            pending.SetResult(RecoverGpu([winner, winner with { Seed=43 }]));
            for (int i = 0; i < 2; i++)
                if (state.Collect(0,2,fresh,true) is not { } proof || !Exact(proof))
                    throw new Exception("Missing verified proof");
            if (state.CollectGpu(0,2,fresh,true) != null || fresh.Count != 0 ||
                state.GpuReplayed[0] != 2 || state.GpuRejected[0] != 2)
                throw new Exception("Duplicate promotion or cap violation");
            foreach (var invalid in new[] {winner with {Norm=winner.Norm+1},winner with {Fit=fit with {Relative=.01}}})
            {
                try
                {
                    RecoverGpu([invalid]);
                    throw new Exception("Accepted incorrect GPU norm or loss");
                }
                catch (AggregateException e) when (e.GetBaseException() is InvalidDataException) { }
            }
            Console.WriteLine("Legacy state, nonblocking collection, multiple exact proofs and invalid score checks passed.");
        }

        internal static void TestPipeline(string path)
        {
            using var stream = File.Open(path,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete);
            using var doc = JsonDocument.Parse(stream);
            var data = doc.RootElement.GetProperty("Live");
            var state = new LiveState
            {
                Leaders = data.GetProperty("Leaders").Deserialize<Candidate?[]>()!,
                ComplexBest = data.GetProperty("ComplexBest").Deserialize<Stream?[]>()!,
                WideFits = data.GetProperty("WideFits").Deserialize<Stream?[]>()!
            };
            for (int slot = 0; slot < 2; slot++)
            {
                List<Candidate> fresh = [];
                double cuda = 0;
                var clock = Stopwatch.StartNew();
                for (int round = 0; round < 6; round++)
                {
                    if (state.CollectGpu(slot,round,fresh,false) != null) throw new Exception("Unexpected proof");
                    cuda += state.GpuExplore(slot,round,round*3001+slot,[],fresh,out var hit);
                    if (hit != null) throw new Exception("Unexpected proof");
                    state.Batches[10+slot]++;
                }
                if (state.CollectGpu(slot,7,fresh,true) != null) throw new Exception("Unexpected proof");
                if (state.gpuRecoveries[slot].Count != 0 || state.prepared[slot] != null ||
                    state.GpuFits[slot] != 6*ComplexCount || state.GpuReplayed[slot] is < 8 or > 19)
                    throw new Exception("Pipeline accounting");
                foreach (var c in fresh)
                    if (NormRatio(c.Factors)>4096 || c.Loss != Loss(c.Factors) || !ValidTrace(c))
                        throw new Exception("Projection loss, lineage or cap mismatch");
                Console.WriteLine($"r{47-slot} CUDA={cuda:F2} wall={clock.Elapsed.TotalMilliseconds:F2} ms lanes={state.GpuFits[slot]} replayed={state.GpuReplayed[slot]} promoted={fresh.Count}");
            }
            var restored = state.Freeze();
            for (int k = 0; k < restored.GpuCapBest.Length; k++)
            {
                int cap = Caps[k%Caps.Length], rank = 47-k/Caps.Length;
                var fit = restored.GpuCapBest[k] ?? throw new Exception($"Missing r{rank} cap {cap}");
                if (fit.Real.Length != rank*48 || fit.Imaginary == null || !(CombinedNorm(fit) <= cap) ||
                    !(Math.Abs(LiveQR.Replay(fit.Real,fit.Imaginary)-fit.Relative)<1e-10))
                    throw new Exception($"Checkpoint replay failed at {cap}");
                Console.WriteLine($"r{rank} cap={cap} norm={CombinedNorm(fit):F5} relative={fit.Relative:G9}");
            }
        }
    }
}
