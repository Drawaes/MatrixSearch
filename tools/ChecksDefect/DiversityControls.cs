using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void RecentControls()
        {
            using var file = File.OpenRead("fixtures/checks/diverse-f7.json");
            using var doc = JsonDocument.Parse(file);
            using var state = new LiveState();
            state.Defect.ImportStarts();
            state.InitializePrimes();
            state.ImportOrbits();
            state.ImportOrbits();
            var imported = state.Defect.Pool(7, 47);
            Require(imported.Starts.Length == 8 && imported.Starts[4].Errors == 3 &&
                imported.Starts[5].Errors == 4 && imported.Starts[4].ResidualRanks is [2, 3, 3], "orbit import");
            var split = Cached(imported.Starts[4]).Value;
            Require(split.Rank == 2072 && split.Rows.Length == 32 &&
                Pairing(imported.Starts[4].Support, split.Rows[0], 7) != 0, "compressed Jacobian");
            var pool = new Population(7, 47);
            var entries = doc.RootElement.EnumerateArray().Select(row =>
                Inspect(row.GetProperty("Factors").GetBytesFromBase64(), row.GetProperty("Errors").GetInt32(), [1, 1, 1], 7)).ToArray();
            pool.Archive = Survivors(pool, entries);
            Require(pool.Archive.Count(e => e.ResidualRanks is [2, 2, 2]) == 1 &&
                pool.Archive.All(e => e.Errors > 2 || e.Demoted), "one-product neighbors awarded");
            var leader = pool.Archive[0];
            var parent = entries.First(e => e.ResidualRanks is [2, 2, 2]);
            Require(OneAway(parent,7) && Survivors(new Population(7,47), [parent]).Single().Demoted,
                "missing archive-independent deletion");
            var sketch = Cached(parent).Value;
            Require(sketch.Rows.Length == 32 && sketch.Rank == 2129, "sketch rank");
            foreach (var w in sketch.Rows)
                for (int t = 0; t < parent.Factors.Length; t += Width)
                    for (int a = 0; a < 3; a++)
                        for (int i = 0; i < 16; i++)
                        {
                            int v = 0;
                            for (int j = 0; j < 16; j++)
                                for (int k = 0; k < 16; k++)
                                    v += parent.Factors[t + 16 * ((a + 1) % 3) + j] * parent.Factors[t + 16 * ((a + 2) % 3) + k] * w[Index47(a, i, 16 * j + k)];
                            Require(v % 7 == 0, "sketch contraction");
                        }
            Nonlinear(pool, parent, new Random(77));
            Require(pool.SketchHits == 1 && pool.BundleTrials.All(n => n > 0), "bundle rotation");
            using var groups = File.OpenText("fixtures/checks/groups.csv");
            groups.ReadLine();
            int rejected = 0;
            while (groups.ReadLine() is string row)
            {
                ulong mask = row.Split(',').Skip(1).Aggregate(0UL, (m, i) => m | (1UL << int.Parse(i)));
                if (!Screen(leader, 7, mask, out _)) continue;
                Require(Screen(leader, 7, mask, out bool cached) && cached, "cut cache");
                rejected++;
            }
            Console.WriteLine($"One-hour archive 24 to {pool.Archive.Length}, cuts {rejected}/64, sketch clears {string.Join(',', pool.BundleClears)}");
            Require(rejected == 64, "no structural cuts");
        }

        internal static void PrimeControls()
        {
            using var state = new LiveState();
            state.Defect.ImportStarts();
            state.InitializePrimes();
            Require(state.PrimeLanes.Count >= 60 && state.SignedLanes.Count==6, "prime controls");
            state.ImportOrbits();
            foreach (int rank in new[] { 47, 46 })
                for (int i = 0; i < (rank == 47 ? 19 : 15) * 6; i++)
                {
                    var step = state.PrimeStep(rank, 471 + i, i < (rank == 47 ? 19 : 15) ? 512 : 32);
                    Require(step.Ms > 0, "missing prime timer");
                }
            foreach (var lane in state.PrimeLanes)
                Require(lane.Visits > 0 && lane.Errors == FieldResidual(lane.Best, lane.P).Count(v => v != 0), "prime replay");
            foreach (var lane in state.PrimeLanes.Where(l => l.Rank == 47))
                Console.WriteLine($"F{lane.P} {lane.Origin} errors {lane.Errors}");
            using var restored = state.Freeze();
            Require(restored.PrimeLanes.Count == state.PrimeLanes.Count && restored.PrimeLanes.Sum(l => l.Visits) == 204, "prime checkpoint");
            Require(state.PrimeLanes.All(l => LiveState.FullStructure(l.Best, l.P)), "prime structure lost");
            Require(state.PrimeLanes.All(l => l.FeasibleBest.Length == l.Rank * Width &&
                LiveState.FullFeasible(l.FeasibleBest, l.P) &&
                FieldResidual(l.FeasibleBest, l.P).Count(v => v != 0) == l.FeasibleErrors), "prime feasible matrix-rank sums lost");
            var batchTest = state.PrimeBatchStep(47, 1551, 8, 64);
            Require(batchTest.Ms > 0 && state.PrimeLanes.Sum(l => l.Visits) == 212, "batched prime dispatch");
            var split47 = state.PrimeLanes.Single(l => l.P == 7 && l.Rank == 47 && l.Origin == "orbit/Split");
            Require(LiveState.CrossFlatteningRanks(split47.Best, 7) is [61, 61, 61], "cross-flattening control");
            int[] qWin = LiveState.SelectQuotientWindow(split47.FeasibleBest, FieldResidual(split47.FeasibleBest, 7), 7, 16, new Random(19), out int cBound);
            Require(qWin.Length == 16 && qWin.Distinct().Count() == 16 && cBound >= 1, "quotient window selection");

            // Verify RepairBest and CrossBest update independently of FeasibleBest,
            // and ReplayJoint deduplicates repeated CUDA proposals before applying maxDistinct.
            var indLane = new LiveState.PrimeLane
            {
                P = 7,
                Rank = 47,
                Origin = "ind-control",
                Best = split47.Best,
                Errors = 3,
                FeasibleBest = split47.FeasibleBest,
                FeasibleErrors = 6,
                FeasibleCrossFloor = 3,
                FeasibleInherited = 3,
                MinRepairBound = 47,
                RepairErrors = 4097,
            };
            int candErr = FieldResidual(split47.FeasibleBest, 7).Count(v => v != 0);
            int candRep = LiveState.MinReplacementBound(split47.FeasibleBest, 7);
            LiveState.AcceptJointFeasible(indLane, split47.FeasibleBest, candErr, out bool indAccepted);
            Require(indAccepted && indLane.FeasibleErrors == 6 && indLane.MinRepairBound == candRep && indLane.RepairErrors == candErr,
                "RepairBest gated behind FeasibleBest");

            // Verify NextExtra rotates across all four distinct champions (FeasibleBest, CrossBest,
            // RepairBest, and Best) without phase collision when Errors <= 24 and FeasibleErrors <= 36.
            using (var rotState = new LiveState())
            {
                int[] vBest = split47.Best.ToArray();
                int[] vFeas = split47.FeasibleBest.ToArray();
                int[] vCross = split47.FeasibleBest.ToArray();
                vCross[0] = (vCross[0] + 1) % 7;
                int[] vRepair = split47.FeasibleBest.ToArray();
                vRepair[1] = (vRepair[1] + 1) % 7;
                rotState.PrimeLanes.Add(new LiveState.PrimeLane
                {
                    P = 7,
                    Rank = 47,
                    Origin = "sat-rotation-control",
                    Best = vBest,
                    Errors = 3,
                    FeasibleBest = vFeas,
                    FeasibleErrors = 11,
                    CrossBest = vCross,
                    CrossBestErrors = 14,
                    CrossBestMinRank = 61,
                    RepairBest = vRepair,
                    RepairErrors = 12,
                    MinRepairBound = 5,
                });
                var hitSet = new HashSet<string>();
                for (int k = 0; k < 5; k++)
                {
                    var pick = rotState.NextExtra(false)!.Value.X;
                    if (pick.AsSpan().SequenceEqual(vBest)) hitSet.Add("Best");
                    else if (pick.AsSpan().SequenceEqual(vFeas)) hitSet.Add("FeasibleBest");
                    else if (pick.AsSpan().SequenceEqual(vCross)) hitSet.Add("CrossBest");
                    else if (pick.AsSpan().SequenceEqual(vRepair)) hitSet.Add("RepairBest");
                }
                Require(hitSet.Count == 4, "NextExtra shadowed a champion slot");
            }

            // Verify 3-orientation matrix-rank flat exclusion + Screen subset screening proves >= 14 replacements
            // on F7 R47 SkewS3 and strengthens F7 R47 Split beyond the unscreened 4-product flat bound,
            // and verify atomic frozen baseline consistency across all prime lanes.
            var skewS3 = state.PrimeLanes.Single(l => l.P == 7 && l.Rank == 47 && l.Origin == "orbit/SkewS3");
            Require(LiveState.MinReplacementBound(skewS3.FeasibleBest, 7) >= 14, "three-mode SkewS3 replacement bound");
            Require(LiveState.MinReplacementBound(split47.FeasibleBest, 7) >= 5, "Screen-strengthened Split47 replacement bound");
            Require(state.PrimeLanes.All(l => l.BaselineErrors == l.BaselineSupport.Length &&
                l.BaselineErrors > 0 && l.BaselineTargetHoles <= l.BaselineErrors &&
                64 - l.BaselineMinCrossRank <= l.BaselineErrors), "inconsistent baseline measurements");

            // Verify width-24 quotient window diversification on R46 F11 allgpu (>= 24 distinct windows across 32 seeds)
            // and adaptive exact-closure width selection (>= 20 on Split/Skew, promoting >=87.5%-excluded buckets).
            var allgpu46 = state.PrimeLanes.Single(l => l.P == 11 && l.Rank == 46 && l.Origin == "allgpu");
            int[] allgpuRes = FieldResidual(allgpu46.FeasibleBest, 11);
            var distinct24 = new HashSet<ulong>();
            for (int s = 0; s < 32; s++)
            {
                var wRng = new Random(s ^ 0x5bd1e995);
                int[] win = LiveState.SelectQuotientWindow(allgpu46.FeasibleBest, allgpuRes, 11, 24, wRng, out _);
                distinct24.Add(win.Aggregate(0UL, (bits, t) => bits | (1UL << t)));
            }
            Require(distinct24.Count >= 24, $"insufficient width-24 window diversity ({distinct24.Count}/32)");
            Require(split47.SelectExactWidthIndex(0, 0) >= 2 && split47.SelectExactWidthIndex(1, 1) >= 2,
                "Split/Skew exact width priority");
            var promLane = new LiveState.PrimeLane { P = 7, Rank = 47, Origin = "prom-control", MinRepairBound = 10 };
            for (int k = 0; k < 4; k++) promLane.RecordWindowScreen(1, firstExcluded: true, foundViable: false);
            Require(promLane.SelectExactWidthIndex(1, 2) >= 2, "adaptive width promotion on excluded bucket");

            // Verify PrepareJoint zero-sort fast path matches general identity-image path across all three axes.
            int[][] idImages = Enumerable.Range(0, Width).Select(c =>
            {
                int[] row = new int[Width];
                row[c] = 1;
                return row;
            }).ToArray();
            var fastPrep = PrepareJoint(split47.FeasibleBest, 7, [0, Width, 2 * Width], [0, 1, 2], null, 19, 16);
            var slowPrep = PrepareJoint(split47.FeasibleBest, 7, [0, Width, 2 * Width], [0, 1, 2], idImages, 19, 16);
            Require(fastPrep.Offsets.AsSpan().SequenceEqual(slowPrep.Offsets) &&
                fastPrep.Terms.AsSpan().SequenceEqual(slowPrep.Terms) &&
                fastPrep.Rhs.AsSpan().SequenceEqual(slowPrep.Rhs), "PrepareJoint fast path mismatch");

            // Verify rank-47 JointRepairBatch reallocates live partial-identity share to 6.25% (1/16),
            // redirects 68.75% (11/16) to PrimeLanes (combining nonlinear 2x2x2 block recruitment,
            // screened exact-closure windows, and exploratory moves) and 25% (4/16) to Pool.
            state.Defect.ImportPartial();
            state.Defect.Seed(split47.FeasibleBest, 7);
            long beforePartials = state.Defect.Joint47;
            long beforePrimes = state.Defect.JointPrimeSelected;
            long beforePool = state.Defect.JointPoolSelected;
            long beforeExact = state.Defect.JointExactWindows;
            long beforeExpl = state.Defect.JointExploratoryWindows;
            long beforeBlockRecruit = state.Defect.JointBlockRecruitTried;
            for (int b = 0; b < 4; b++)
                state.Defect.JointRepairBatch(47, 7711 + 37 * b, batchSize: 4, trials: 32, feasibleLanes: state.PrimeLanes);
            Require(state.Defect.Joint47 == beforePartials + 1 &&
                state.Defect.JointPrimeSelected == beforePrimes + 11 &&
                state.Defect.JointPoolSelected == beforePool + 4, "rank-47 joint source reallocation");
            Require(state.Defect.JointBlockRecruitTried + state.Defect.JointExactWindows + state.Defect.JointExploratoryWindows ==
                    beforeBlockRecruit + beforeExact + beforeExpl + 11 &&
                state.Defect.JointBlockRecruitTried > beforeBlockRecruit &&
                state.Defect.JointExactWindows > beforeExact &&
                state.Defect.JointExploratoryWindows > beforeExpl,
                "prime joint block-recruit vs exact vs exploratory split");
            var latinWidths = Enumerable.Range(0, 24).Select(jv => (jv % 6, 12 + 4 * (((jv / 6) + jv) & 3))).Distinct().Count();
            Require(latinWidths == 24, "joint champion-width schedule not orthogonal");

            // Verify 216 <2, 2, 2> subproblem evaluator, dual-frame SparseOrbitWithFrame round-trip,
            // Theorem 4 partial-ancestor detector, nonlinear block-recruitment proposal builder,
            // and independent BlockBest + ParetoFrontier retention.
            var splitRaw216 = LiveState.Evaluate216SingleFrame(split47.Best, FieldResidual(split47.Best, 7));
            Require(splitRaw216.DeficientBlocks >= 1 && splitRaw216.MinActive == 5 &&
                System.Numerics.BitOperations.PopCount(splitRaw216.WorstTwoLegDonors) == 0 &&
                System.Numerics.BitOperations.PopCount(splitRaw216.WorstOneLegDonors) == 21 &&
                System.Numerics.BitOperations.PopCount(splitRaw216.WorstZeroLegDonors) == 21 &&
                LiveState.Violates216BlockCover(splitRaw216.DeficientActiveMasks, splitRaw216.WorstActiveMask),
                "216-subproblem Split47 profile");
            using (var orbitDoc = JsonDocument.Parse(File.ReadAllBytes("tools/Rank47/Corrections/orbit-starts.json")))
            {
                var firstRow = orbitDoc.RootElement.EnumerateArray().First();
                int[] rawStart = firstRow.GetProperty("factors").Deserialize<int[]>()!;
                int rawErr = firstRow.GetProperty("errors").GetInt32();
                var (sheared, _, frameInv) = LiveState.SparseOrbitWithFrame(rawStart, 7, rawErr);
                int[] unapplied = LiveState.UnapplyBasisFrame(sheared, frameInv, 7);
                int[] reapplied = LiveState.ApplyBasisFrame(unapplied, frameInv, 7);
                Require(unapplied.AsSpan().SequenceEqual(rawStart) && reapplied.AsSpan().SequenceEqual(sheared),
                    "SparseOrbitWithFrame dual-frame round-trip");
            }
            var (ancCore, ancNeed) = LiveState.DetectPartialAncestorConstraint(split47.Best, 7, split47.BasisInv);
            Require(ancNeed == 11 && System.Numerics.BitOperations.PopCount(ancCore) == 47,
                "Theorem 4 partial-ancestor detector");
            foreach (bool useStrassen in new[] { true, false })
            {
                Require(LiveState.TryCreateBlockRecruitProposal(split47.FeasibleBest, 7, split47.BasisInv,
                    useStrassen ? 9101 : 9102, useStrassen, out int[] recProp, out int recBlk, out _, out _, out int[] recWin) &&
                    LiveState.ActiveProductsOnBlock(recProp, recBlk) >= 7 &&
                    LiveState.MinMatrixRankSum(recProp, 7) >= 64 &&
                    recWin.Length == 24, $"nonlinear block-recruit proposal (strassen={useStrassen})");
            }
            {
                Require(LiveState.TryCreateBlockRecruitProposal(split47.FeasibleBest, 7, split47.BasisInv,
                    9103, true, out int[] zeroDefCand, out _, out bool wasUnapplied, out _, out _), "block-best control seed");
                if (wasUnapplied) zeroDefCand = LiveState.ApplyBasisFrame(zeroDefCand, split47.BasisInv, 7);
                // Ensure FullFeasible for BlockBest / ParetoFrontier test if paired rank collided.
                if (!LiveState.FullFeasible(zeroDefCand, 7))
                    (zeroDefCand, _, _) = LiveState.AbsorbAndRefill(zeroDefCand, 7);
                int zdErr = FieldResidual(zeroDefCand, 7).Count(v => v != 0);
                var pLane = new LiveState.PrimeLane
                {
                    P = 7,
                    Rank = 47,
                    Origin = "pareto-block-control",
                    BasisInv = split47.BasisInv,
                    Best = split47.Best,
                    Errors = 3,
                };
                LiveState.UpdateFeasibleChampions(pLane, split47.FeasibleBest,
                    FieldResidual(split47.FeasibleBest, 7).Count(v => v != 0), out _);
                int beforeDef = pLane.BlockBestDeficient;
                var zdSub = LiveState.Evaluate216(zeroDefCand, 7, pLane.BasisInv);
                if (LiveState.FullFeasible(zeroDefCand, 7) && zdErr <= 72 && zdSub.DeficientBlocks < beforeDef)
                {
                    LiveState.UpdateFeasibleChampions(pLane, zeroDefCand, zdErr, out bool blkRec);
                    Require(blkRec && pLane.BlockBestDeficient == zdSub.DeficientBlocks &&
                        pLane.FeasibleErrors < zdErr && pLane.ParetoFrontier.Count >= 2,
                        "BlockBest and ParetoFrontier retention");
                }
            }

            // Verify net target-monomial recovery reward distinguishes genuine target recovery
            // from swapping a missing target monomial for a replacement hole elsewhere.
            var holeLane = new LiveState.PrimeLane
            {
                P = 7,
                Rank = 47,
                Origin = "target-hole-control",
                Best = split47.Best,
                Errors = 3,
                BaselineSupport = [0, 1, 2, 3, 4],
                BaselineErrors = 5,
                BaselineTargetHoles = 5,
                BaselineMinCrossRank = 60,
                FeasibleBest = split47.FeasibleBest,
                FeasibleErrors = 6,
                CrossBest = split47.FeasibleBest,
                CrossBestMinRank = LiveState.CrossFlatteningRanks(split47.FeasibleBest, 7).Min(),
                CrossBestTargetHoles = 5,
                CrossBestInherited = 3,
                CrossBestErrors = 36,
            };
            double holeRew = LiveState.UpdateFeasibleChampions(holeLane, split47.FeasibleBest,
                Math.Min(35, candErr), out bool holeRec);
            Require(holeRec && holeLane.CrossBestTargetHoles == 3 && holeLane.TargetRecoveryGains == 2 && holeRew >= 1.49,
                "net target-monomial recovery reward");

            var dupPrep = PrepareJoint(split47.FeasibleBest, 7, [0], [0], null, 11, 64,
                accept: y => !y.AsSpan().SequenceEqual(split47.FeasibleBest) && LiveState.FullFeasible(y, 7));
            byte[] dupDelta = new byte[64 * 16];
            int[] dupScores = new int[64];
            Array.Fill(dupScores, 4096);
            // Put 56 identical zero-delta copies in front of a distinct feasible candidate at index 56.
            int[] shifted = split47.FeasibleBest.ToArray();
            for (int c = 0; c < 16; c++)
            {
                int old = shifted[c];
                shifted[c] = (old + 1) % 7;
                if (LiveState.FullFeasible(shifted, 7))
                {
                    dupDelta[56 * 16 + c] = 1;
                    dupScores[56] = FieldResidual(shifted, 7).Count(v => v != 0);
                    break;
                }
                shifted[c] = old;
            }
            for (int k = 0; k < 56; k++) dupScores[k] = 1;
            var (dedupOut, _) = ReplayJoint(dupPrep, dupDelta, dupScores);
            Require(!dedupOut.AsSpan().SequenceEqual(split47.FeasibleBest), "ReplayJoint failed to deduplicate shortlist");
            state.InitializeLoops();
            for (int i = 0; i < 150; i++)
            {
                state.StartLoops(Enumerable.Range(0, 15).Select(k => 900 + 15 * i + k).ToArray());
                state.CollectLoops(true);
            }
            var loopBridged = state.PrimeLanes.Where(l => l.Origin.StartsWith("loop/", StringComparison.Ordinal)).ToList();
            Require(loopBridged.Count >= 10, "no loop candidates bridged");
            for (int i = 0; i < 24; i++) state.PrimeStep(46, 1700 + i, 128);
            Require(loopBridged.All(l => LiveState.FullStructure(l.Best, l.P) &&
                l.FeasibleBest.Length == l.Rank * Width && LiveState.FullFeasible(l.FeasibleBest, l.P)) &&
                loopBridged.Any(l => l.Visits >= 6 && l.PendingBurst == 0), "loop GPU burst structure");
            Console.WriteLine($"{state.PrimeLanes.Count} prime lanes ({loopBridged.Count} loop-bridged, 100% FullFeasible >=64 rank sums), " +
                $"{state.PrimeLanes.Sum(l => l.FeasibleGains)} feasible gains, {state.PrimeLanes.Sum(l => l.Absorptions)} absorptions, {state.PrimeLanes.Sum(l => l.KernelMs):F2} ms CUDA");
        }
    }
}
