internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static int FactorHammingDistance(ReadOnlySpan<int> a, ReadOnlySpan<int> b)
        {
            int len = Math.Min(a.Length, b.Length);
            int diff = Math.Abs(a.Length - b.Length);
            for (int i = 0; i < len; i++)
                if (a[i] != b[i])
                    diff++;
            return diff;
        }

        // Protected structural archive for four-law complete (0/0/0/0) candidates up to CleanErrorCeiling(rank),
        // keeping the least-error clean record plus a structurally distinct alternative with a bounded exploration budget
        // that renews only on falling errors, improved nonlinear support cover, reduced normal weight, or additional exact blocks.
        internal static double UpdateProtectedCleanArchive(PrimeLane lane, int[] y, int errors, ReadOnlySpan<int> res,
            in SubproblemSummary sub216, bool isRefresh, out bool cleanRecord, bool allowCrossPrimeTransfer = true)
        {
            cleanRecord = false;
            int w = lane.Rank * Width;
            if (y.Length != w || errors <= 0 || errors > CleanErrorCeiling(lane.Rank))
                return 0;
            if (sub216.DeficientBlocks != 0 || sub216.SpanDeficientBlocks != 0 ||
                sub216.PairedDeficientBlocks != 0 || sub216.LocalRankSumDeficientBlocks != 0)
                return 0;

            int blockCeil = BlockErrorCeiling(lane.Rank);
            if (!isRefresh && errors > blockCeil)
                lane.CleanAboveCeilingOffers++;

            var cover = ComputeNonlinearSupportCover(y, lane.P, res);
            int nlCover = cover.TwoLegCoverSize + cover.ColdErrors;
            int targetHoles = CountTargetHoles(res);
            int exactBlocks = sub216.ExactBlocks;
            int shearFail = EvaluateShearPanel8(y, lane.P, out int firstFailIdx);
            bool hadAboveCeil = lane.CleanBest.Length == w && lane.CleanBestErrors > blockCeil;
            double reward = 0;

            bool primaryTied = lane.CleanBest.Length == w &&
                errors == lane.CleanBestErrors &&
                nlCover == lane.CleanBestNonlinearCover &&
                cover.InvisibleErrors == lane.CleanBestInvisibleErrors &&
                shearFail == lane.CleanBestShearFailures &&
                exactBlocks == lane.CleanBestExactBlocks &&
                targetHoles == lane.CleanBestTargetHoles;

            bool betterMain = lane.CleanBest.Length != w ||
                errors < lane.CleanBestErrors ||
                (errors == lane.CleanBestErrors && (nlCover < lane.CleanBestNonlinearCover ||
                    (nlCover == lane.CleanBestNonlinearCover && (cover.InvisibleErrors < lane.CleanBestInvisibleErrors ||
                        (cover.InvisibleErrors == lane.CleanBestInvisibleErrors && (shearFail < lane.CleanBestShearFailures ||
                            (shearFail == lane.CleanBestShearFailures && (exactBlocks > lane.CleanBestExactBlocks ||
                                (exactBlocks == lane.CleanBestExactBlocks && targetHoles < lane.CleanBestTargetHoles))))))))) ||
                (primaryTied && !lane.CleanBest.AsSpan().SequenceEqual(y) &&
                    ComputeBalancedFactorHeight(y, lane.P) < ComputeBalancedFactorHeight(lane.CleanBest, lane.P));

            if (betterMain)
            {
                int[] prevClean = lane.CleanBest;
                int[] prevStruct = lane.CleanStructBest;
                int[] prevAlt = lane.CleanAlt;
                int prevErr = lane.CleanBestErrors;
                int prevShear = lane.CleanBestShearFailures;

                bool renewBudget = lane.CleanBest.Length != w ||
                    errors < lane.CleanBestErrors ||
                    nlCover < lane.CleanBestNonlinearCover ||
                    shearFail < lane.CleanBestShearFailures ||
                    exactBlocks > lane.CleanBestExactBlocks;

                var wit = GetJacobianObstructionWitness(y, lane.P);
                if (wit.NormalWeight > 0 && wit.NormalWeight < lane.CleanBestNormalWeight)
                    renewBudget = true;

                lane.CleanBest = y;
                lane.CleanBestErrors = errors;
                lane.CleanBestTargetHoles = targetHoles;
                lane.CleanBestExactBlocks = exactBlocks;
                lane.CleanBestInvisibleErrors = cover.InvisibleErrors;
                lane.CleanBestNonlinearCover = nlCover;
                lane.CleanBestNormalWeight = wit.NormalWeight;
                lane.CleanBestShearFailures = shearFail;
                lane.CleanFirstFailingShear = firstFailIdx;

                if (!isRefresh)
                {
                    lane.CleanGains++;
                    if (hadAboveCeil && errors <= blockCeil)
                        lane.CleanBelowCeilingReturns++;
                    if (renewBudget)
                        lane.CleanExploreBudget = 16;
                    if (prevErr < 4097 && errors < prevErr)
                        reward = 0.35 * Math.Log((prevErr + 1.0) / (errors + 1));
                    else if (prevErr == 4097)
                        reward = 0.5;
                    if (prevShear <= 8 && shearFail < prevShear)
                        reward += 0.12 * (prevShear - shearFail);
                }

                RevalidateCleanStructBest(lane, prevClean, prevStruct);
                RevalidateCleanAlt(lane, prevClean, prevAlt);
                if (!isRefresh)
                {
                    lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);
                    if (allowCrossPrimeTransfer && (prevErr == 4097 || errors < prevErr))
                        lane.OwnerState?.TryTransferCleanRecordAcrossPrimes(lane, y, isRefresh: false);
                }

                cleanRecord = true;
                return reward;
            }

            if (!lane.CleanBest.AsSpan().SequenceEqual(y) &&
                TryConsiderCleanStructCandidate(lane, y, errors, targetHoles, exactBlocks, shearFail))
            {
                if (!isRefresh)
                {
                    lane.CleanGains++;
                    lane.CleanExploreBudget = Math.Max(lane.CleanExploreBudget, 8);
                    lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);
                }
                cleanRecord = true;
            }

            if (FactorHammingDistance(lane.CleanBest, y) >= 24)
            {
                bool betterAlt = lane.CleanAlt.Length != w ||
                    nlCover < lane.CleanAltNonlinearCover ||
                    (nlCover == lane.CleanAltNonlinearCover && (exactBlocks > lane.CleanAltExactBlocks ||
                        (exactBlocks == lane.CleanAltExactBlocks && errors < lane.CleanAltErrors)));
                if (betterAlt)
                {
                    bool renewAlt = lane.CleanAlt.Length != w ||
                        nlCover < lane.CleanAltNonlinearCover ||
                        errors < lane.CleanAltErrors;
                    lane.CleanAlt = y;
                    lane.CleanAltErrors = errors;
                    lane.CleanAltExactBlocks = exactBlocks;
                    lane.CleanAltNonlinearCover = nlCover;
                    if (!isRefresh)
                    {
                        lane.CleanGains++;
                        if (renewAlt)
                            lane.CleanExploreBudget = Math.Max(lane.CleanExploreBudget, 8);
                        lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);
                    }
                    cleanRecord = true;
                }
            }

            return reward;
        }

        // Ensure CleanAlt always satisfies FactorHammingDistance(CleanBest, CleanAlt) >= 24 after CleanBest
        // promotion or checkpoint restore, repopulating from old primary/alternative and retained lane champions.
        internal static void RevalidateCleanAlt(PrimeLane lane, int[]? extra1 = null, int[]? extra2 = null)
        {
            int w = lane.Rank * Width, p = lane.P;
            if (lane.CleanBest.Length != w)
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
                return;
            }

            int cleanCeil = CleanErrorCeiling(lane.Rank);
            int[]? bestAlt = null;
            int bestErr = 4097, bestEx = -1, bestCov = 99;

            void Consider(int[]? cand)
            {
                if (cand == null || cand.Length != w)
                    return;
                if (FactorHammingDistance(lane.CleanBest, cand) < 24)
                    return;
                Evaluate216FastGate(cand, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !FullFeasible(cand, p))
                    return;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Count(v => v != 0);
                if (cErr <= 0 || cErr > cleanCeil)
                    return;
                var cSub = Evaluate216(cand, p, lane.BasisInv, cRes);
                if (cSub.DeficientBlocks != 0 || cSub.SpanDeficientBlocks != 0 ||
                    cSub.PairedDeficientBlocks != 0 || cSub.LocalRankSumDeficientBlocks != 0)
                    return;
                var cov = ComputeNonlinearSupportCover(cand, p, cRes);
                int nlCov = cov.TwoLegCoverSize + cov.ColdErrors;
                bool better = bestAlt == null ||
                    nlCov < bestCov ||
                    (nlCov == bestCov && (cSub.ExactBlocks > bestEx ||
                        (cSub.ExactBlocks == bestEx && cErr < bestErr)));
                if (better)
                {
                    bestAlt = cand;
                    bestCov = nlCov;
                    bestEx = cSub.ExactBlocks;
                    bestErr = cErr;
                }
            }

            Consider(lane.CleanAlt);
            Consider(lane.CleanStructBest);
            Consider(extra1);
            Consider(extra2);
            Consider(lane.BlockBest);
            Consider(lane.ExactBlockBest);
            Consider(lane.FeasibleBest);
            Consider(lane.CrossBest);
            Consider(lane.RepairBest);
            for (int i = 0; i < lane.ParetoFrontier.Count; i++)
                Consider(lane.ParetoFrontier[i].Factors);

            if (bestAlt != null)
            {
                lane.CleanAlt = bestAlt;
                lane.CleanAltErrors = bestErr;
                lane.CleanAltExactBlocks = bestEx;
                lane.CleanAltNonlinearCover = bestCov;
            }
            else
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
            }
        }

        // Preserve a distinct four-law clean record regardless of Hamming distance whenever
        // it strictly improves wrong-target holes, exact <2, 2, 2> blocks, or 8-shear panel
        // invariance over CleanBest (preventing lower-error clean moves from discarding better structure).
        private static bool TryConsiderCleanStructCandidate(PrimeLane lane, int[] cand, int errors,
            int targetHoles, int exactBlocks, int shearFailures)
        {
            int w = lane.Rank * Width;
            if (lane.CleanBest.Length != w || cand.Length != w || errors <= 0 || errors > CleanErrorCeiling(lane.Rank))
                return false;
            bool beatsMainOnStructure = targetHoles < lane.CleanBestTargetHoles ||
                exactBlocks > lane.CleanBestExactBlocks ||
                shearFailures < lane.CleanBestShearFailures;
            if (!beatsMainOnStructure)
                return false;

            bool betterStruct = lane.CleanStructBest.Length != w ||
                targetHoles < lane.CleanStructTargetHoles ||
                (targetHoles == lane.CleanStructTargetHoles && (exactBlocks > lane.CleanStructExactBlocks ||
                    (exactBlocks == lane.CleanStructExactBlocks && (shearFailures < lane.CleanStructShearFailures ||
                        (shearFailures == lane.CleanStructShearFailures && errors < lane.CleanStructErrors)))));
            if (!betterStruct)
                return false;

            lane.CleanStructBest = cand;
            lane.CleanStructErrors = errors;
            lane.CleanStructTargetHoles = targetHoles;
            lane.CleanStructExactBlocks = exactBlocks;
            lane.CleanStructShearFailures = shearFailures;
            return true;
        }

        internal static void RevalidateCleanStructBest(PrimeLane lane, int[]? extra1 = null, int[]? extra2 = null)
        {
            int w = lane.Rank * Width, p = lane.P;
            int[] prevStruct = lane.CleanStructBest;
            lane.CleanStructBest = [];
            lane.CleanStructErrors = 4097;
            lane.CleanStructTargetHoles = 64;
            lane.CleanStructExactBlocks = 0;
            lane.CleanStructShearFailures = 9;
            if (lane.CleanBest.Length != w)
                return;

            int cleanCeil = CleanErrorCeiling(lane.Rank);
            void Consider(int[]? cand)
            {
                if (cand == null || cand.Length != w || cand.AsSpan().SequenceEqual(lane.CleanBest))
                    return;
                Evaluate216FastGate(cand, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !FullFeasible(cand, p))
                    return;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Count(v => v != 0);
                if (cErr <= 0 || cErr > cleanCeil)
                    return;
                var cSub = Evaluate216(cand, p, lane.BasisInv, cRes);
                if (cSub.DeficientBlocks != 0 || cSub.SpanDeficientBlocks != 0 ||
                    cSub.PairedDeficientBlocks != 0 || cSub.LocalRankSumDeficientBlocks != 0)
                    return;
                int holes = CountTargetHoles(cRes);
                int shear = EvaluateShearPanel8(cand, p, out _);
                TryConsiderCleanStructCandidate(lane, cand, cErr, holes, cSub.ExactBlocks, shear);
            }

            Consider(prevStruct);
            Consider(extra1);
            Consider(extra2);
            Consider(lane.CleanAlt);
            Consider(lane.ExactBlockBest);
            Consider(lane.BlockBest);
        }
    }
}
