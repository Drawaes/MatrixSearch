internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void LoopControls()
        {
            using var state = new LiveState();
            state.InitializePrimes();
            state.InitializeLoops();
            var rng = new Random(4416);
            foreach (int p in new[] { 7, 11, 13 })
            {
                foreach (string origin in new[] { "Split", "Skew", "Cycle", "H2" })
                    Require(state.PrimeLanes.Any(l => l.Rank == 46 && l.P == p && l.Origin == "orbit/" + origin), "rank-46 bridge");
                foreach (string g in new[] { "H8", "H16" })
                {
                    int[] ids = g == "H8" ? [0, 0, 0, 0, 1, 6, 1, 6] : [0, 0, 1, 6];
                    var plan = new LiveModularOrbit.LoopPlan(g, p, ids);
                    var z = plan.Draw(rng, out int warm);
                    int[] x = plan.Expand(z);
                    Console.WriteLine($"F{p} {g} origin, {warm}/{ids.Length} warm, loop {plan.Errors(z)} tensor {FieldResidual(x, p).Count(v => v != 0)}");
                    Require(warm == ids.Length && FieldResidual(x, p).All(v => v == 0) && plan.Errors(z) == 0, "rank48 saturation");
                }
            }
            for (int i = 0; i < state.Loops.Count * 78; i++) state.LoopStep(rng.Next(), 128);
            foreach (var l in state.Loops)
            {
                Require(l.Visits == 78 && l.Restarts is >= 1 and <= 3 && l.Ms > 0 && l.Best.Length == 48 * l.Rank &&
                    l.MinTensor <= l.TensorErrors && FieldResidual(l.TensorBest, l.P).Count(v => v != 0) == l.MinTensor &&
                    FieldResidual(l.Best, l.P).Count(v => v != 0) == l.TensorErrors, "loop replay");
                Console.WriteLine($"F{l.P} {l.Name} rank {l.Rank} warm {l.Warm}, escapes {l.Escapes}, loop {l.Errors}, tensor {l.TensorErrors}, min {l.MinTensor}");
            }
            Require(state.PrimeLanes.Any(l => l.Rank == 43 && l.P == 13 && l.Origin == "orbit/SkewS3" && l.Errors <= 20), "rank-43 bridge");
            for (int i = 0; i < state.TiedLanes.Count * 36; i++) state.TiedStep(rng.Next(), 128);
            foreach (var l in state.TiedLanes)
            {
                var plan = new LiveModularOrbit.TiedPlan(l.Origin, l.P);
                Require(l.Visits == 36 && l.KernelMs > 0 && l.Best.Length == 48 * l.Rank && plan.Eligible(l.Best) &&
                    FieldResidual(l.Best, l.P).Count(v => v != 0) == l.Errors, "tied replay");
                Console.WriteLine($"F{l.P} {l.Origin} rank {l.Rank} tensor {l.Errors}");
            }
            using var again = state.Freeze();
            Require(again.TiedVisits == 216 && again.TiedLanes.Count == 6, "tied checkpoint");
            Require(again.LoopVisits == 1170 && again.Loops.Count == 15, "loop checkpoint");
        }
    }
}
