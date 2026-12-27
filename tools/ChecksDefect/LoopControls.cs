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
            using var client = new LiveSatClient();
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
                    if (g == "H16")
                    {
                        // Erase the first row-layer vector of one orbit.
                        // A repair may choose any equivalent representative.
                        int pair = p == 7 ? 0 : p == 11 ? 4 : 8;
                        Array.Clear(z, 4 * (pair == 0 ? 1 : pair == 4 ? 4 : 5), 4);
                        Require(plan.Errors(z) > 0, "planted loop defect");
                        var hit = plan.Coupled(z, pair, client, p, 3000);
                        Require(hit != null && hit.LoopErrors == 0 && FieldResidual(hit.Expanded, p).All(v => v == 0), "coupled loop recovery");
                        if (p == 7)
                        {
                            // A warm rank-44 H8 draw satisfies every diagonal block while
                            // carrying off-diagonal errors on its replacement orbit; verify
                            // Stage-2 partial CP-SAT descent reduces loop violations.
                            var plan44 = new LiveModularOrbit.LoopPlan("H8", p, [0, 0, 0, 1, 6, 1, 6, 1]);
                            var start44 = plan44.Draw(new Random(744), out int warm44);
                            int partialBefore = plan44.Errors(start44);
                            var partialHit = plan44.Coupled(start44, 0, client, p, 3000);
                            Require(warm44 == 7 && partialHit != null && partialHit.LoopErrors > 0 &&
                                partialHit.LoopErrors < partialBefore, "partial coupled loop descent");
                        }
                    }
                }
            }
            // Regression controls for AB vs BA ranks and 2x2 principal minors:
            // (1) H8 R44 F7 seed 107 has a vanishing inter-orbit 2x2 principal minor
            //     [[1, 2], [4, 1]] (det = 0 mod 7) while rk(AB) = rk(BA) = 64.
            // (2) H4 R46 F7 seed 1 has rk(AB) = 58 != 56 = rk(BA) away from full rank.
            static int MatrixRank64(ReadOnlySpan<int> src, int mod)
            {
                int[] m = src.ToArray();
                int rk = 0;
                for (int j = 0; j < 64; j++)
                {
                    int h = rk;
                    while (h < 64 && m[64 * h + j] == 0) h++;
                    if (h == 64) continue;
                    if (h != rk)
                        for (int k = j; k < 64; k++) (m[64 * rk + k], m[64 * h + k]) = (m[64 * h + k], m[64 * rk + k]);
                    int piv = m[64 * rk + j];
                    for (int i = rk + 1; i < 64; i++)
                    {
                        int v = m[64 * i + j];
                        if (v == 0) continue;
                        for (int k = j; k < 64; k++)
                            m[64 * i + k] = (piv * m[64 * i + k] - v * m[64 * rk + k] + mod * mod) % mod;
                    }
                    rk++;
                }
                return rk;
            }
            foreach (var (groupName, r, seedVal, sIdx, tIdx, wantAB, wantBA) in new[]
            {
                ("H8", 44, 107, 8, 60, 64, 64),
                ("H4", 46, 1, 4, 47, 58, 56),
            })
            {
                var exRng = new Random(seedVal);
                int[] exIds = LiveModularOrbit.Layout(groupName, r, exRng, true, 0);
                var exPlan = new LiveModularOrbit.LoopPlan(groupName, 7, exIds);
                int[] exZ = exPlan.Draw(exRng, out _);
                int[] exX = exPlan.Expand(exZ);
                int[] ba = exPlan.Matrix(exZ);
                int[] ab = new int[4096];
                int colPos = 0;
                int[] matA = new int[4096], matB = new int[4096];
                for (int q = 0; q < r; q++)
                {
                    int d = exPlan.BlockSize(colPos);
                    for (int h = colPos; h < colPos + d; h++)
                    {
                        int[] left = exPlan.ColumnVector(exZ, 0, h), right = exPlan.ColumnVector(exZ, 1, h);
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                                for (int k = 0; k < 4; k++)
                                {
                                    int ix = 16 * i + 4 * j + k;
                                    matA[64 * ix + h] = left[i] * exX[48 * q + 16 + 4 * j + k] % 7;
                                    matB[64 * h + ix] = right[j] * exX[48 * q + 32 + 4 * k + i] % 7;
                                }
                    }
                    colPos += d;
                }
                for (int i = 0; i < 64; i++)
                    for (int j = 0; j < 64; j++)
                    {
                        int sum = 0;
                        for (int k = 0; k < 64; k++) sum += matA[64 * i + k] * matB[64 * k + j];
                        ab[64 * i + j] = sum % 7;
                    }
                int detMinor = (ba[64 * sIdx + sIdx] * ba[64 * tIdx + tIdx] + 49 - ba[64 * sIdx + tIdx] * ba[64 * tIdx + sIdx]) % 7;
                int rkAB = MatrixRank64(ab, 7), rkBA = MatrixRank64(ba, 7);
                Require(!exPlan.SameOwner(sIdx, tIdx) && detMinor == 0 && rkAB == wantAB && rkBA == wantBA &&
                    LiveState.CrossFlatteningRanks(exX, 7)[0] == wantAB, $"AB/BA counterexample {groupName} seed {seedVal}");
            }

            // (3) Isolated duplicate 2k x 2k block [[I_2, I_2], [I_2, I_2]] (k = 2) over F_7
            //     on 44 products (sum d_r = 64, invariant under k=0<->1 on V, W, all diagonal blocks I_d):
            //     rk(A) = rk(B) = 63, rk(BA) = 62 = 64 - k, and rk(AB) = 63 = 64 - ceil(k/2) > 64 - k.
            {
                var isoTerms = new List<(int[] U, int[] V, int[] W, int D)>(44);
                int[] isoA = new int[4096], isoB = new int[4096];
                int isoCol = 0;
                static int[] Unit16(int i, int j) { var v = new int[16]; v[4 * i + j] = 1; return v; }
                void AddIso(int i0, int j0, int d, int[] v, int[] w)
                {
                    var u = new int[16];
                    for (int s = 0; s < d; s++)
                    {
                        u[4 * (i0 + s) + j0 + s] = 1;
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                                for (int k = 0; k < 4; k++)
                                {
                                    int h = 16 * i + 4 * j + k;
                                    isoA[64 * h + isoCol] = i == i0 + s ? v[4 * j + k] : 0;
                                    isoB[64 * isoCol + h] = j == j0 + s ? w[4 * k + i] : 0;
                                }
                        isoCol++;
                    }
                    Require(LiveState.MatrixRank4x4(u, 7) == d &&
                        LiveState.MatrixRank4x4(v, 7) == d &&
                        LiveState.MatrixRank4x4(w, 7) == d, "isolated block factor rank");
                    isoTerms.Add((u, v, w, d));
                }
                for (int alt = 0; alt < 2; alt++)
                    for (int k = 0; k < 2; k++)
                    {
                        var v = Unit16(0, k);
                        var w = Unit16(k, 0);
                        v[2] = alt;
                        w[12] = alt;
                        AddIso(0, 0, 1, v, w);
                    }
                bool[] occupied = new bool[64];
                for (int k = 0; k < 4; k++) occupied[k] = true;
                foreach (var (bi, bj, bk) in new[] { (0, 2, 0), (0, 2, 2), (2, 2, 0), (2, 2, 2), (2, 0, 2) })
                {
                    for (int a = 0; a < 2; a++)
                        for (int b = 0; b < 2; b++)
                            for (int c = 0; c < 2; c++)
                                occupied[16 * (bi + a) + 4 * (bj + b) + bk + c] = true;
                    for (int flip = 0; flip < 2; flip++)
                        foreach (int sign in new[] { 1, 6 })
                        {
                            var v = Unit16(bj, bk + flip);
                            v[4 * (bj + 1) + bk + 1 - flip] = sign;
                            var w = Unit16(bk + flip, bi);
                            w[4 * (bk + 1 - flip) + bi + 1] = sign;
                            AddIso(bi, bj, 2, v, w);
                        }
                }
                for (int h = 0; h < 64; h++)
                    if (!occupied[h])
                        AddIso(h / 16, h / 4 % 4, 1, Unit16(h / 4 % 4, h % 4), Unit16(h % 4, h / 16));
                Require(isoCol == 64 && isoTerms.Count == 44, "isolated block count");
                static int[] SwapK01(int[] v) => Enumerable.Range(0, 16).Select(i => v[i % 4 < 2 ? i ^ 1 : i]).ToArray();
                static int[] Transpose4(int[] v) => Enumerable.Range(0, 16).Select(i => v[4 * (i % 4) + i / 4]).ToArray();
                for (int h = 0; h < isoTerms.Count; h++)
                {
                    var (u, v, w, _) = isoTerms[h];
                    var v1 = SwapK01(v);
                    var w1 = Transpose4(SwapK01(Transpose4(w)));
                    int dest = isoTerms.FindIndex(q => u.AsSpan().SequenceEqual(q.U) &&
                        ((Enumerable.Range(0, 16).All(t => (v1[t] + 7 - q.V[t]) % 7 == 0) &&
                          Enumerable.Range(0, 16).All(t => (w1[t] + 7 - q.W[t]) % 7 == 0)) ||
                         (Enumerable.Range(0, 16).All(t => (v1[t] + q.V[t]) % 7 == 0) &&
                          Enumerable.Range(0, 16).All(t => (w1[t] + q.W[t]) % 7 == 0))));
                    Require(dest >= 0 && (h >= 4 || dest == (h ^ 1)), "isolated block involution symmetry");
                }
                int[] isoAB = new int[4096], isoBA = new int[4096];
                for (int i = 0; i < 64; i++)
                    for (int j = 0; j < 64; j++)
                    {
                        int sab = 0, sba = 0;
                        for (int k = 0; k < 64; k++)
                        {
                            sab += isoA[64 * i + k] * isoB[64 * k + j];
                            sba += isoB[64 * i + k] * isoA[64 * k + j];
                        }
                        isoAB[64 * i + j] = sab % 7;
                        isoBA[64 * i + j] = sba % 7;
                        if (i < 4 || j < 4)
                            Require(isoBA[64 * i + j] == (i < 4 && j < 4 && i % 2 == j % 2 ? 1 : 0), "isolated [[I2,I2],[I2,I2]] block");
                        int uIdx = 4 * (i / 16) + j / 4 % 4, vIdx = i % 16, wIdx = 4 * (j % 4) + j / 16;
                        int contracted = 0;
                        foreach (var q in isoTerms) contracted += q.U[uIdx] * q.V[vIdx] * q.W[wIdx];
                        Require(contracted % 7 == isoAB[64 * i + j], "isolated block cross-flattening contraction");
                    }
                int diagPos = 0;
                foreach (var q in isoTerms)
                {
                    for (int r = 0; r < q.D; r++)
                        for (int c = 0; c < q.D; c++)
                            Require(isoBA[64 * (diagPos + r) + diagPos + c] == (r == c ? 1 : 0), "isolated block diagonal");
                    diagPos += q.D;
                }
                Require(MatrixRank64(isoA, 7) == 63 && MatrixRank64(isoB, 7) == 63 &&
                    MatrixRank64(isoBA, 7) == 62 && MatrixRank64(isoAB, 7) == 63, "Sylvester isolated block rank sharpness");
            }

            // Both pure signs, all involutions and all compatible masks.
            var eigenRng = new Random(312);
            foreach (int p in new[] { 7, 11, 13 })
            foreach (var (group, rank) in new[] { ("H4",46), ("H8",44), ("H16",40) })
            foreach (int flag in new[] {16,32})
            for (int id=1; id<=(group=="H4"?4:8); id++)
            {
                int[] layout=LiveModularOrbit.Layout(group,rank,eigenRng,false,2);
                layout[Array.FindIndex(layout,x=>x!=0)] = flag+id;
                var plan=new LiveModularOrbit.LoopPlan(group,p,layout);
                var z=plan.Draw(eigenRng,out _,false);
                int before=plan.Errors(z);
                var next=plan.Solve(z,id%6,eigenRng);
                Require(next.Errors<=before && HasProducts(plan.Expand(next.Z)),"pure sector descent");
            }
            for (int i = 0; i < 98; i++)
            {
                state.StartLoops(Enumerable.Range(0, i == 97 ? 6 : 12).Select(_=>rng.Next()).ToArray());
                if (i == 0)
                {
                    state.StartLoops([0]);
                    using var pending = state.Freeze();
                    Require(pending.LoopVisits == 0 && pending.Loops.All(l => l.Visits == 0), "speculative loop checkpoint");
                }
                state.CollectLoops(true);
            }
            Require(state.LoopBusy == 1 && state.LoopBatches == 98 && state.Device.All(x => x == 0), "CPU loop accounting");
            foreach (var l in state.Loops)
            {
                Require(l.Visits == 78 && l.Restarts is >= 1 and <= 3 && l.Ms > 0 && l.Best.Length == 48 * l.Rank &&
                    l.TensorBestZ.Length > 0 && l.TensorBestSectors.Length > 0 &&
                    l.MinTensor <= l.TensorErrors && FieldResidual(l.TensorBest, l.P).Count(v => v != 0) == l.MinTensor &&
                    FieldResidual(l.Best, l.P).Count(v => v != 0) == l.TensorErrors &&
                    (l.FeasibleTensorBest.Length == 0 || (LiveState.FullFeasible(l.FeasibleTensorBest, l.P) &&
                        FieldResidual(l.FeasibleTensorBest, l.P).Count(v => v != 0) == l.FeasibleMinTensor)), "loop replay");
                Console.WriteLine($"F{l.P} {l.Name} rank {l.Rank} warm {l.Warm}, escapes {l.Escapes}, loop {l.Errors}, tensor {l.TensorErrors}, min {l.MinTensor}");
            }
            var bridgedLoops = state.PrimeLanes.Where(l => l.Origin.StartsWith("loop/", StringComparison.Ordinal)).ToList();
            Require(bridgedLoops.Count >= 1 && bridgedLoops.All(l => LiveState.FullStructure(l.Best, l.P) && l.PendingBurst == 6), "loop prime bridge");
            Require(LiveState.LoopCandidateKey("H4", 46, 7, [0, 1], [1, 2, 3]) !=
                LiveState.LoopCandidateKey("H4", 46, 7, [0, 1], [1, 2, 4]), "loop candidate hash");
            Require(state.PrimeLanes.Any(l => l.Rank == 43 && l.P == 13 && l.Origin == "orbit/SkewS3" && l.Errors <= 20), "rank-43 bridge");
            for (int i = 0; i < state.TiedLanes.Count * 36; i++) state.TiedStep(rng.Next(), 128);
            foreach (var l in state.TiedLanes)
            {
                var plan = new LiveModularOrbit.TiedPlan(l.Origin, l.P);
                Require(l.Visits == 36 && l.KernelMs > 0 && l.Best.Length == 48 * l.Rank && plan.Eligible(l.Best) &&
                    FieldResidual(l.Best, l.P).Count(v => v != 0) == l.Errors, "tied replay");
                Console.WriteLine($"F{l.P} {l.Origin} rank {l.Rank} tensor {l.Errors}");
            }
            state.Defect.ImportPartial();
            var eligible=state.PrimeLanes.Where(l=>l.Errors is >0 and <=24).ToList();
            Require(eligible.Count>8,"SAT coverage too small");
            var partials=new HashSet<int>();
            for(int j=0;j<Math.Max(60,eligible.Count*2);j++)
            {
                var pick=state.NextExtra(false)!.Value;
                if(pick.Partial>=0)partials.Add(pick.Partial);
            }
            Require(eligible.All(l=>l.SatRequests>0) && partials.Count==12,"SAT starvation");
            for(int j=0;j<32;j++)Require(state.NextExtra(true)!.Value.X.Length<=46*48,"promoted SAT route");
            using var again = state.Freeze();
            Require(again.TiedVisits == 216 && again.TiedLanes.Count == 6, "tied checkpoint");
            Require(again.LoopVisits == 1170 && again.Loops.Count == 15, "loop checkpoint");
            var restored=again.Loops[0];
            restored.Restarts=3;
            restored.TrajectoryStart=0;
            again.StartLoops([941]);
            again.CollectLoops(true);
            Require(again.Loops[0].Revisits==1 && again.Loops[0].CurrentErrors<=restored.Errors,"factored revisit");
            Console.WriteLine($"Three planted CP-SAT loop repairs, 120 pure sector trials, {eligible.Count} SAT origins and 12 partials passed.");
        }
    }
}
