internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void IndependentControls()
        {
            // The pencil spanned by I and a quarter turn splits exactly
            // over these fields in which -1 is a square.
            foreach (int p in new[] { 3, 5, 7, 11, 13 })
            {
                var pencil = new int[4096];
                pencil[0] = pencil[17] = pencil[256 + 16] = 1;
                pencil[256 + 1] = p - 1;
                Require(RankTwo(pencil, p) == (p % 4 == 1), "matrix pencil splitting");
                var diagonal = new int[4096];
                diagonal[0] = diagonal[273] = diagonal[546] = 1;
                Require(!Substitute(diagonal, p, 3) && Substitute(diagonal, p, 2), "substitution budget");
            }
            using var state = new LiveState();
            state.InitializePrimes();
            var rng = new Random(443);
            var walk = state.Walk;
            int regular = 0, singular = 0, movingRegular = 0, movingSingular = 0;
            foreach (var lane in state.PrimeLanes.Where(l => l.Origin == "trace"))
            {
                var traces = LiveState.TraceProfile(Array.ConvertAll(lane.Best, x => (double)x));
                Require(traces.Count(x => x == 1) == 2 * lane.Rank - 64 && traces.Count(x => x == 2) == 64 - lane.Rank, "trace counts");
            }
            foreach (int p in new[] { 3, 5, 7, 11, 13 })
            {
                Require(LiveWalk.PathCount == 16 && LiveWalk.MovingPathCount == 12, "missing rational paths");
                for (int i = 0; i < LiveWalk.PathCount; i++)
                    for (int v = 0; v <= p; v++)
                        if (LiveWalk.SpecializePath(i, v, p) is { } y)
                        {
                            regular++;
                            var reduced = LiveWalk.ReduceAffine(y, p);
                            Require(FieldResidual(reduced, p).All(z => z == 0), "rational path replay");
                            if (reduced.Length < 48 * Width) Console.WriteLine($"Drop F{p} path {i} at {v}");
                        }
                        else singular++;
                for (int i = 0; i < LiveWalk.MovingPathCount; i++)
                    for (int v = 0; v <= p; v++)
                        if (LiveWalk.SpecializeMovingPath(i, v, p) is { } my)
                        {
                            movingRegular++;
                            var reduced = LiveWalk.ReduceAffine(my, p);
                            Require(FieldResidual(reduced, p).All(z => z == 0), "moving-U rational path replay");
                            if (reduced.Length < 48 * Width) Console.WriteLine($"Drop F{p} moving-U path {i} at {v}");
                        }
                        else movingSingular++;
                var starts = walk.AffineStarts(p, 12, rng);
                Require(starts.Length == 12 && starts.All(x => FieldResidual(x, p).All(v => v == 0)), "affine replay");
                foreach (int a in new[] { 0, 1, 2 })
                {
                    int[] split = [.. starts[0], .. starts[0].Take(48)];
                    for (int j = a * 16; j < a * 16 + 16; j++)
                    {
                        split[j] = Mod(-split[j], p);
                        split[48 * 48 + j] = 2 * split[48 * 48 + j] % p;
                    }
                    var reduced = LiveWalk.ReduceAffine(split, p);
                    Require(reduced?.Length == 48 * 48 && FieldResidual(reduced, p).All(v => v == 0), "full-width reduction");
                }
            }
            for (int i = 0; i < 36; i++) Require(state.SignedStep(rng.Next(), 256).Ms > 0, "signed CUDA timing");
            foreach (var l in state.SignedLanes)
            {
                int[][] maps = LiveModularOrbit.SignedColumns(l.Origin, l.P);
                int width = maps[0].Length;
                Require(l.Visits == 6 && l.Errors <= (l.Rank == 46 ? 18 : 20) && FieldResidual(l.Best, l.P).Count(v => v != 0) == l.Errors, "signed replay");
                for (int t = 0; t < l.Best.Length; t += width)
                    for (int h = 0; h < width; h++)
                        Require(l.Best[t + h] == Enumerable.Range(0, 48).Sum(j => l.Best[t + j] * maps[j][h]) % l.P, "orbit tie");
                Console.WriteLine($"F{l.P} {l.Origin} rank {l.Rank}, {l.Errors} errors, {l.Gains} gains");
            }
            for (int i = 0; i < 12; i++)
            {
                var (p, x) = state.Modular.FractionalStep(i, rng.Next());
                var l = state.Modular.Fractional.Last();
                Require(FieldResidual(x, p).Count(v => v != 0) == l.LastErrors && x.Length == 48 * l.Rank, "fractional replay");
            }
            var d = new LiveDefect();
            var s = d.Pool(7, 46);
            var x46 = state.SignedLanes.Single(l => l.P == 7 && l.Rank == 46).Current;
            var parent = Inspect(Pack(x46), null, Enumerable.Range(0, 3).Select(a => RankSpanProjection.Axis(x46.ToArray(), 7, a, rng)).ToArray(), 7);
            s.Starts = [parent]; s.StartNames = ["control"];
            s.Archive = [parent];
            using var sat = new LiveSatClient();
            foreach (int p in new[] { 3, 5, 7 })
            {
                int[] start = walk.AffineStarts(p, 1, rng)[0][..(46 * 48)];
                var result = sat.Repair(start, p, 47, 300);
                Require(result.Length == 46 * 48 && FieldResidual(result, p).Count(v => v != 0) <=
                    FieldResidual(start, p).Count(v => v != 0), "rank 46 SAT");
            }
            foreach (var (p, lowerRank) in new[] { (7, 44), (11, 45), (13, 43) })
            {
                int[] start = walk.AffineStarts(p, 1, rng)[0][..(lowerRank * 48)];
                var result = sat.Repair(start, p, 51 + lowerRank, 250);
                Require(result.Length == lowerRank * 48 && FieldResidual(result, p).Count(v => v != 0) <=
                    FieldResidual(start, p).Count(v => v != 0), $"rank {lowerRank} F{p} SAT");
            }
            d.Prefetch(3, 47, 53, 256);
            d.Prefetch46(7, 54, 256);
            d.Step(3, 47, 53, 256);
            d.Step(7, 46, 54, 256);
            d.FinishSelection();
            Require(d.consumed == 2 && d.secondHits == 1 && s.WindowTrials > 0 && s.Steps == 1, "dual forecast");
            for (int i = 0; i < 8; i++) d.JointRepair(46, rng.Next(), 128);
            Require(d.JointSolves > 0 && d.JointMs > 0, $"joint CUDA replay tried {d.JointTried}, screened {d.JointScreened}");
            state.Defect.ImportPartial();
            for (int i = 0; i < 384; i++)
            {
                var next = state.Defect.JointRepair(47, rng.Next(), 256);
                Require(next.Hit == null || FieldResidual(next.Hit, next.P).All(v => v == 0), "partial hit");
            }
            Require(state.Defect.Targets.Length == 12 && state.Defect.Targets.All(t => t.Visits == 16 && t.Solves >= 12 &&
                FieldResidual(Expand(t.Leader.Factors), t.P).Count(v => v != 0) == t.Leader.Errors), "partial repairs");
            Console.WriteLine($"Partial targets, {state.Defect.Targets.Sum(t => t.Solves)} solves, " +
                $"errors {string.Join(",", state.Defect.Targets.Select(t => t.Leader.Errors))}");
            Require(regular == 574 && singular == 130 && movingRegular == 344 && movingSingular == 184,
                "rational specialization counts");
            var signed = state.SignedLanes[0];
            signed.Visits = 24;
            state.SignedStep(22, 64);
            Require(signed.Reseeds == 1 && signed.Visits == 25, "signed restart");
            var trace = state.PrimeLanes.First(l => l.Rank == 47 && l.Origin == "trace");
            foreach (var l in state.PrimeLanes.Where(l => l.Rank == 47 && l.Origin == "trace")) l.Visits = 48;
            state.PrimeStep(47, 24, 16);
            Require(trace.Reseeds == 1 && trace.Visits == 49, "stagnant trace restart");
            var resumed = state.Freeze();
            Require(resumed.SignedDispatches == 37 && resumed.SignedLanes[0].Reseeds == 1 && resumed.SignedLanes.Skip(1).All(l => l.Visits == 6), "signed checkpoint");
            resumed.Dispose();
            for (int i = 0; i < 3; i++) walk.Step(rng.Next(), 128, out _, true);
            Require(walk.AffineBatches == 3, "affine GPU route");
            Console.WriteLine($"Independent controls passed, {regular} rational specializations, {singular} poles, {movingRegular} moving-U specializations, {movingSingular} moving-U poles, {d.JointSolves} joint solves, {walk.AffineSamples} affine samples");
        }
    }
}
