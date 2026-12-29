using static RankGpu;
using PrimeLane = RankGpu.LiveState.PrimeLane;

internal static partial class DefectChecks
{
    private static bool IsLowerClean(LiveState.SubproblemSummary summary) =>
        summary.DeficientBlocks == 0 && summary.SpanDeficientBlocks == 0 &&
        summary.PairedDeficientBlocks == 0 && summary.LocalRankSumDeficientBlocks == 0;

    private static void CheckRank41Descent(LiveState saved)
    {
        var r41Clean = CleanSeed(saved, 41);
        int[] pertClean = r41Clean.CleanBest.ToArray();
        int baseCleanErr = r41Clean.CleanBestErrors;
        int pertErr = baseCleanErr;
        for (int idx = 0; idx < pertClean.Length && pertErr <= baseCleanErr + 2; idx++)
        {
            int orig = pertClean[idx];
            if (orig == 0)
                continue;
            int candVal = orig == 1 ? 2 : 1;
            pertClean[idx] = candVal;
            if (LiveState.FullFeasible(pertClean, r41Clean.P))
            {
                int[] pRes = FieldResidual(pertClean, r41Clean.P);
                int pErr = pRes.Count(v => v != 0);
                var pSub = LiveState.Evaluate216(pertClean, r41Clean.P, r41Clean.BasisInv, pRes);
                if (pErr > pertErr && IsLowerClean(pSub))
                {
                    pertErr = pErr;
                    continue;
                }
            }
            pertClean[idx] = orig;
        }
        Require(pertErr > baseCleanErr, "expected legal uphill 0/0/0/0 perturbation on R41 clean seed");
        bool polOk = LiveState.PolishCleanRecordCpu(pertClean, r41Clean.P, r41Clean.BasisInv, 413,
            out int[] polX, out int polErr, maxDescentSteps: 32, maxPlateauSteps: 16);
        Require(polOk && polErr < pertErr && polErr <= baseCleanErr && LiveState.FullFeasible(polX, r41Clean.P),
            $"PolishCleanRecordCpu failed to recover R41 clean seed ({polErr} vs pert={pertErr}, base={baseCleanErr})");
        var polSub = LiveState.Evaluate216(polX, r41Clean.P, r41Clean.BasisInv);
        Require(IsLowerClean(polSub),
            "PolishCleanRecordCpu regressed 0/0/0/0 invariants");
    }

    private static void CheckDualFrameGuard(PrimeLane r46Clean)
    {
        int p46 = r46Clean.P;
        // Construct an exact within-pair elementary shear (0, 0 -> 1) on r46Clean so UnapplyBasisFrame recovers r46Clean
        // and both working and restored frames satisfy 0/0/0/0 with multi-coordinate off-diagonal frame coupling:
        int[] shearedX = r46Clean.CleanBest.ToArray();
        int[] shearedBasis = LiveState.IdentityFrame48();
        int shearScale = 2;
        for (int t = 0; t < shearedX.Length; t += Width)
            for (int k = 0; k < 4; k++)
            {
                int row = t + k, col = t + 32 + 4 * k;
                shearedX[row] = Mod(r46Clean.CleanBest[row] + shearScale * r46Clean.CleanBest[row + 4], p46);
                shearedX[col + 1] = Mod(r46Clean.CleanBest[col + 1] - shearScale * r46Clean.CleanBest[col], p46);
            }
        for (int r = 0; r < 4; r++)
            shearedBasis[4 * r + 1] = Mod(shearedBasis[4 * r + 1] - shearScale * shearedBasis[4 * r], p46);
        Require(!LiveState.IsIdentityFrame48(shearedBasis), "shearedBasis must be non-identity");
        Require(LiveState.UnapplyBasisFrame(shearedX, shearedBasis, p46).AsSpan().SequenceEqual(r46Clean.CleanBest),
            "UnapplyBasisFrame failed to invert exact elementary shear");
        var shearedSub = LiveState.Evaluate216(shearedX, p46, shearedBasis);
        Require(IsLowerClean(shearedSub),
            "within-pair shear failed dual-frame 0/0/0/0 invariant");

        var prepDual = LiveState.PrepareModeSystem(shearedX, p46, axis: 0, seed: 77, trials: 8,
            inputKnownFeasible: true, cleanGuard: true, evalBasis: shearedBasis);
        int keepDual = prepDual.Keep;
        byte[] topDeltaDual = new byte[16 * keepDual * 46];
        int[] topScoresDual = new int[16 * keepDual];
        int[] topCountsDual = new int[16];
        for (int f = 0; f < 16; f++)
        {
            topCountsDual[f] = 2;
            for (int q = 0; q < keepDual; q++)
                topScoresDual[f * keepDual + q] = prepDual.OrigFibreScore[f];
            // Proposal q=0 zeroes out the entire fibre column (must be rejected + rolled back cleanly);
            // proposal q=1 perturbs one product on fibre f to test incremental dual-frame evaluation.
            for (int t = 0; t < 46; t++)
                topDeltaDual[(f * keepDual + 0) * 46 + t] = (byte)((p46 - shearedX[Width * t + f]) % p46);
            topDeltaDual[(f * keepDual + 1) * 46 + (f % 46)] = 1;
        }
        var (postDual, _, _, postFeas) = LiveState.PostProcessModeSystemTop(
            prepDual, topDeltaDual, topScoresDual, topCountsDual, absorb: true);
        Require(postFeas && LiveState.FullFeasible(postDual, p46),
            "incremental dual-frame CleanGuard returned infeasible candidate");
        var postDualSub = LiveState.Evaluate216(postDual, p46, shearedBasis);
        Require(IsLowerClean(postDualSub),
            "incremental dual-frame CleanGuard violated 0/0/0/0 in working or restored frame");
    }

    private static void CheckProportionalShear(PrimeLane r46Clean)
    {
        int p46 = r46Clean.P;
        int[] gl2Base = r46Clean.CleanBest.ToArray();
        // Force product 1's mode-0 leg proportional to product 0's mode-0 leg (lam = 2) and test the exact GL_2 shear identity:
        int lamTest = 2, sShear = 3, sLam = lamTest * sShear % p46;
        int invLam = Reciprocal(lamTest, p46);
        for (int c = 0; c < 16; c++)
            gl2Base[Width + c] = gl2Base[c] * invLam % p46;
        int[] beforeShearRes = FieldResidual(gl2Base, p46);
        int[] afterShear = gl2Base.ToArray();
        for (int c = 0; c < 16; c++)
        {
            afterShear[16 + c] = (gl2Base[16 + c] + sShear * gl2Base[Width + 16 + c]) % p46;
            afterShear[Width + 32 + c] = Mod(gl2Base[Width + 32 + c] - sLam * gl2Base[32 + c], p46);
        }
        Require(FieldResidual(afterShear, p46).AsSpan().SequenceEqual(beforeShearRes),
            "proportional-leg GL_2 two-product shear altered tensor residual");
    }

    private static void CheckLowerPolish(LiveState saved)
    {
        foreach (var cleanL in saved.PrimeLanes.Where(l => l.Rank is >= 40 and <= 46 && l.CleanBest.Length == l.Rank * Width))
        {
            bool pol = LiveState.PolishCleanRecordCpu(cleanL.CleanBest, cleanL.P, cleanL.BasisInv, 20261229,
                out int[] polOut, out int polOutErr, maxDescentSteps: 24, maxPlateauSteps: 12);
            Require(FieldResidual(polOut, cleanL.P).Count(v => v != 0) == polOutErr &&
                (!pol || polOutErr < cleanL.CleanBestErrors),
                $"PolishCleanRecordCpu residual mismatch on R{cleanL.Rank} F{cleanL.P} {cleanL.Origin}");
        }
    }
}
