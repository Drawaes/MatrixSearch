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
            in SubproblemSummary sub216, bool isRefresh, out bool cleanRecord)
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
            bool hadAboveCeil = lane.CleanBest.Length == w && lane.CleanBestErrors > blockCeil;
            double reward = 0;

            bool betterMain = lane.CleanBest.Length != w ||
                errors < lane.CleanBestErrors ||
                (errors == lane.CleanBestErrors && (nlCover < lane.CleanBestNonlinearCover ||
                    (nlCover == lane.CleanBestNonlinearCover && (cover.InvisibleErrors < lane.CleanBestInvisibleErrors ||
                        (cover.InvisibleErrors == lane.CleanBestInvisibleErrors && (exactBlocks > lane.CleanBestExactBlocks ||
                            (exactBlocks == lane.CleanBestExactBlocks && targetHoles < lane.CleanBestTargetHoles)))))));

            if (betterMain)
            {
                int[] prevClean = lane.CleanBest;
                int[] prevAlt = lane.CleanAlt;
                int prevErr = lane.CleanBestErrors;

                bool renewBudget = lane.CleanBest.Length != w ||
                    errors < lane.CleanBestErrors ||
                    nlCover < lane.CleanBestNonlinearCover ||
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
                }

                RevalidateCleanAlt(lane, prevClean, prevAlt);
                if (!isRefresh)
                    lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);

                cleanRecord = true;
                return reward;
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
    }
}
