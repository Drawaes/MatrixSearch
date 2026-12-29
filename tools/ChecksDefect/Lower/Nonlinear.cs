using System.Numerics;
using System.Text.Json;
using static RankGpu;
using PrimeLane = RankGpu.LiveState.PrimeLane;

internal static partial class DefectChecks
{
    private static void CheckRank42Repair(LiveState saved)
    {
        var clean = CleanSeed(saved, 42);
        var basis = LiveState.GetMultiWitnessObstructionBasis(clean.CleanBest, clean.P, maxWitnesses: 20);
        bool cleanOk = LiveState.TryMultiProductNonlinearRepair(clean.CleanBest, clean.P, null, [],
            new Random(4207), out int[] repaired, out ulong cleanMask, out int[] cleanHelpers, out int cleanCleared, out _);
        Require(cleanOk && cleanMask != 0 && cleanHelpers.Length >= 16 &&
            cleanCleared >= Math.Min(2, basis.Witnesses.Length) && cleanCleared > 0,
            $"TryMultiProductNonlinearRepair failed witness clearance on R42 clean seed (ok={cleanOk}, m={basis.Witnesses.Length}, cleared={cleanCleared})");
        var summary = LiveState.Evaluate216(repaired, clean.P);
        Require(IsLowerClean(summary),
            "TryMultiProductNonlinearRepair regressed 0/0/0/0 invariants on R42 clean seed");

        var sparse = saved.PrimeLanes
            .Where(l => l.Rank == 42 && l.FeasibleBest.Length == 42 * Width)
            .Select(l => (Lane: l, Mw: LiveState.GetMultiWitnessObstructionBasis(l.FeasibleBest, l.P, maxWitnesses: 20)))
            .OrderByDescending(x => x.Mw.Witnesses.Length)
            .First();
        Require(sparse.Mw.Witnesses.Length >= 4, "expected >=4 independent witnesses on sparse R42 leader");
        bool sparseOk = LiveState.TryMultiProductNonlinearRepair(sparse.Lane.FeasibleBest, sparse.Lane.P, sparse.Lane.BasisInv, [],
            new Random(4219), out _, out ulong sparseMask, out int[] sparseHelpers, out int sparseCleared, out _);
        Require(sparseOk && BitOperations.PopCount(sparseMask) >= 3 && sparseHelpers.Length >= 16 && sparseCleared >= 4,
            $"TryMultiProductNonlinearRepair failed multi-witness clearance on sparse R42 leader (ok={sparseOk}, prods={BitOperations.PopCount(sparseMask)}, cleared={sparseCleared}/{sparse.Mw.Witnesses.Length})");
    }

    private static void CheckLinearClosure()
    {
        // Plant a one-leg perturbation with 20 editable products (320 columns).
        using var doc48 = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
        var terms48 = doc48.RootElement.GetProperty("Terms");
        int[] exact48 = Enumerable.Range(0, terms48.GetArrayLength()).SelectMany(t =>
        {
            var term = terms48[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseMod7(e.GetString()!))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseMod7(e.GetString()!)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseMod7(e.GetString()!)));
        }).ToArray();
        Require(FieldResidual(exact48, 7).All(v => v == 0), "rank48 mod 7 exactness check");
        int[] planted = exact48.ToArray();
        int[] win20 = Enumerable.Range(0, 20).ToArray();
        int[] starts20 = win20.Select(t => t * Width).ToArray();
        int[] axes20 = win20.Select(t => t % 3).ToArray();
        var pRng = new Random(20261228);
        for (int s = 0; s < 20; s++)
        {
            int off = starts20[s] + 16 * axes20[s];
            for (int c = 0; c < 4; c++)
                planted[off + pRng.Next(16)] = (planted[off + pRng.Next(16)] + 1 + pRng.Next(6)) % 7;
        }
        Require(FieldResidual(planted, 7).Any(v => v != 0), "planted 20-product perturbation must be nonzero");
        bool closed = LiveState.TrySolveExactWindowLinearClosure(planted, 7, starts20, axes20, null, null,
            out int[] recovered48, out int recErr);
        Require(closed && recErr == 0 && FieldResidual(recovered48, 7).All(v => v == 0),
            "TrySolveExactWindowLinearClosure failed 1-shot 320-column exact recovery");

        static int ParseMod7(string s)
        {
            string[] parts = s.Split('/');
            int num = Mod(int.Parse(parts[0]), 7);
            if (parts.Length == 1)
                return num;
            int den = Mod(int.Parse(parts[1]), 7);
            return num * Reciprocal(den, 7) % 7;
        }
    }

    private static void CheckNonlinearFixtures()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes("fixtures/checks/nonlinear-controls.json"));
        var controls = document.RootElement.GetProperty("Live").GetProperty("PrimeLanes")
            .EnumerateArray()
            .Select(j => j.Deserialize<LiveState.PrimeLane>()!)
            .ToArray();
        Require(controls.Length == 6, "expected 6 nonlinear counterexample control lanes");

        var tied42 = controls.Single(l => l.Rank == 42 && l.P == 7 && l.Origin == "tied/SkewS3");
        CheckDistinctCover(tied42.ExactBlockBest, 11, 4, 5);
        var skew43 = controls.Single(l => l.Rank == 43 && l.P == 7 && l.Origin == "orbit/Skew");
        CheckDistinctCover(skew43.FeasibleBest, 21, 5, 6);

        // The elimination remainder can weigh more than the original residual.
        var r46F11 = controls.Single(l => l.Rank == 46 && l.P == 11 && l.Origin == "orbit/Split");
        int[] r46Res = FieldResidual(r46F11.FeasibleBest, 11);
        Require(r46Res.Count(v => v != 0) == 8, "R46 F11 orbit/Split expected 8 errors");
        var r46Mw = LiveState.GetMultiWitnessObstructionBasis(r46F11.FeasibleBest, 11, maxWitnesses: 20, r46Res);
        Require(r46Mw.NormalWeight == 11 && r46Mw.Witnesses.Length == 11,
            $"R46 F11 orbit/Split expected h_elim=11 > ||R_0||_0=8, got {r46Mw.NormalWeight}");

        foreach (var lane in controls)
        {
            foreach (int[] candidate in new[] { lane.FeasibleBest, lane.ExactBlockBest, lane.CleanBest, lane.CleanAlt })
                if (candidate.Length == lane.Rank * Width)
                    CheckNonlinearCandidate(lane, candidate);
        }

        // Both saved alternatives differ from their best records in fewer than 24 coordinates.
        foreach (var closeLane in controls.Where(l => l.CleanBest.Length == l.Rank * Width && l.CleanAlt.Length == l.Rank * Width))
        {
            int distance = 0;
            for (int i = 0; i < closeLane.CleanBest.Length; i++)
                if (closeLane.CleanBest[i] != closeLane.CleanAlt[i])
                    distance++;
            Require(distance < 24, "expected < 24 distance counterexample fixture before revalidation");
            LiveState.RevalidateCleanAlt(closeLane);
            Require(closeLane.CleanAlt.Length == 0, "RevalidateCleanAlt failed to evict < 24 distance CleanAlt");
        }
    }

    private static void CheckDistinctCover(int[] factors, int invisible, int relaxed, int exact)
    {
        var cover = LiveState.ComputeNonlinearSupportCover(factors, 7, FieldResidual(factors, 7));
        Require(cover.InvisibleErrors == invisible && cover.IsExact &&
            cover.RelaxedLowerBound == relaxed && cover.TwoLegCoverSize == exact &&
            cover.SelectedCover.Length == exact && cover.SelectedCover.Select(c => c.Product).Distinct().Count() == exact,
            $"R{factors.Length / Width} distinct-product cover mismatch (relaxed={cover.RelaxedLowerBound}, strict={cover.TwoLegCoverSize})");
    }

    private static void CheckNonlinearCandidate(PrimeLane lane, int[] candidate)
    {
        int[] residual = FieldResidual(candidate, lane.P);
        var basis = LiveState.GetMultiWitnessObstructionBasis(candidate, lane.P, maxWitnesses: 20, residual);
        var cover = LiveState.ComputeNonlinearSupportCover(candidate, lane.P, residual);
        Require(cover.SelectedCover.Select(s => s.Product).Distinct().Count() == cover.SelectedCover.Length,
            "duplicate product in SelectedCover");
        foreach (int seed in new[] { 413, 450, 487, 524 })
        {
            foreach (bool strictMode in new[] { true, false })
            {
                bool ok = LiveState.TryMultiProductNonlinearRepair(candidate, lane.P, lane.BasisInv, [],
                    new Random(seed), out int[] repaired, out ulong nonlinearMask, out int[] helpers, out int[] helperAxes,
                    out int beforeCleared, out int afterCleared, out _, out _, strictSingleLegHelpers: strictMode);
                Require(ok, $"TryMultiProductNonlinearRepair failed on {lane.Origin} R{lane.Rank} F{lane.P} seed {seed}");
                int[] repairedResidual = FieldResidual(repaired, lane.P);
                int actualCleared = LiveState.CountAnnihilatedWitnesses(basis.Witnesses, repairedResidual, lane.P);
                Require(afterCleared == actualCleared,
                    $"witness count mismatch (reported={afterCleared}, actual={actualCleared}, strict={strictMode})");
                if (!strictMode)
                    continue;
                Require(afterCleared == beforeCleared,
                    $"strict single-leg helper altered witness count ({beforeCleared} -> {afterCleared})");
                CheckHelperLegs(lane, candidate, repaired, nonlinearMask, helpers, helperAxes, cover);
            }
        }
    }

    private static void CheckHelperLegs(PrimeLane lane, int[] candidate, int[] repaired, ulong nonlinearMask,
        int[] helpers, int[] helperAxes, LiveState.NonlinearCoverProfile cover)
    {
        UInt128 coveredAfter = UInt128.Zero;
        for (int t = 0; t < lane.Rank; t++)
        {
            int movedLegs = 0, lastMovedLeg = -1;
            for (int a = 0; a < 3; a++)
            {
                int ix = Width * t + 16 * a;
                if (!candidate.AsSpan(ix, 16).SequenceEqual(repaired.AsSpan(ix, 16)))
                {
                    movedLegs++;
                    lastMovedLeg = a;
                }
                else if (((nonlinearMask >> t) & 1UL) != 0 && cover.SlotSupportMasks != null)
                {
                    coveredAfter |= cover.SlotSupportMasks[3 * t + a];
                }
            }
            if (((nonlinearMask >> t) & 1UL) == 0)
            {
                Require(movedLegs <= 1, $"strict helper product {t} moved {movedLegs} > 1 legs");
                if (movedLegs == 1)
                {
                    int hi = Array.IndexOf(helpers, t);
                    Require(hi >= 0 && helperAxes[hi] == lastMovedLeg, "helperAxes mismatch with moved helper leg");
                }
            }
            else
            {
                Require(movedLegs == 2 && !helpers.Contains(t),
                    $"nonlinear product {t} violated 2-leg or disjoint-helper invariant (legs={movedLegs})");
            }
        }
        Require(coveredAfter == cover.AllInvisibleMask,
            $"active nonlinear mask left original invisible cells uncovered on R{lane.Rank} F{lane.P} {lane.Origin}");
        foreach (int cell in cover.InvisibleCells ?? [])
            Require(HasContributingProduct(repaired, lane.P, cell), $"originally invisible cell {cell} still has no contributing product");
    }

    private static bool HasContributingProduct(int[] factors, int p, int cell)
    {
        for (int t = 0; t < factors.Length; t += Width)
            if (Mod(factors[t + (cell >> 8)], p) != 0 &&
                Mod(factors[t + 16 + ((cell >> 4) & 15)], p) != 0 &&
                Mod(factors[t + 32 + (cell & 15)], p) != 0)
                return true;
        return false;
    }

    private static void CheckWideCover()
    {
        static int WideIndex(int a, int q)
        {
            int[][] tail = [[0, 6, 1, 4, 9], [0, 1, 6, 4, 9], [0, 1, 4, 6, 9]];
            int[] front = [2, 3, 5, 7, 8, 10, 11, 12, 13, 14, 15];
            q = q < 11 ? front[q] : tail[a][q - 11];
            int i = q / 4, j = q % 4, k = (i + j) % 4;
            return a == 0 ? 4 * i + j : a == 1 ? 4 * j + k : 4 * k + i;
        }

        int[] wide40 = new int[40 * Width];
        for (int t = 0; t < 40; t++)
            for (int a = 0; a < 3; a++)
            {
                if (t < 16)
                    wide40[Width * t + 16 * a + WideIndex(a, (t + 5 * a) % 16)] = 1;
                else
                {
                    int i = (t - 16) / 5, j = (t - 16) % 5;
                    int id = a == 0 ? i : a == 1 ? j : (i + j) % 5;
                    wide40[Width * t + 16 * a + WideIndex(a, 11 + id)] = 1;
                    wide40[Width * t + 16 * a + WideIndex(a, 11 + (id + (a == 2 ? 2 : 1)) % 5)] = a == 1 ? 5 : 2;
                }
            }
        Require(LiveState.FullFeasible(wide40, 7), "wide40 control must be FullFeasible");
        int[] wideRes = FieldResidual(wide40, 7);
        var wideCov = LiveState.ComputeNonlinearSupportCover(wide40, 7, wideRes);
        Require(wideCov.IsExact && wideCov.InvisibleErrors == 43 && wideCov.ColdErrors == 0 && wideCov.LowerBound == 13,
            $"unexpected wide40 cover profile (inv={wideCov.InvisibleErrors}, lb={wideCov.LowerBound})");
        for (int seed = 0; seed < 4; seed++)
        {
            bool okStrict = LiveState.TryMultiProductNonlinearRepair(wide40, 7, null, [], new Random(seed),
                out _, out ulong wideMask, out _, out _, out _, out _, out _, out _,
                out var wideOutcome, out var wideMetrics, strictSingleLegHelpers: true, allowPartialCover: false);
            Require(okStrict && wideOutcome == LiveState.NonlinearRepairOutcome.StrictFullCover &&
                BitOperations.PopCount(wideMask) >= 13 && wideMetrics.ActualContribCovered == 43,
                $"wide40 strict nonlinear cover truncated or missed invisible cells (seed={seed}, ok={okStrict}, moved={BitOperations.PopCount(wideMask)}, actual={wideMetrics.ActualContribCovered})");

            bool okPartial = LiveState.TryMultiProductNonlinearRepair(wide40, 7, null, [], new Random(seed),
                out _, out ulong partMask, out _, out _, out _, out _, out _, out _,
                out var partOutcome, out _, strictSingleLegHelpers: true, allowPartialCover: true);
            Require(okPartial && BitOperations.PopCount(partMask) <= 8 &&
                partOutcome == LiveState.NonlinearRepairOutcome.PartialExploratory,
                "under-width live nonlinear repair failed to classify as PartialExploratory");
        }
    }
}
