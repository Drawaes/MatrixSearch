using System.Numerics;

internal static unsafe partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private sealed class PreparedJointBatch
        {
            internal required int Rank;
            internal required int RequestedCount;
            internal required PlannedJointJob[] Jobs;
            internal required (int JobIdx, int P, int ParentRank, Entry Parent, LiveState.PrimeLane? PrimeLane,
                int[] X, int[] Starts, int[] Axes, int[]?[][]? Blocks, Func<int[], bool>? Accept, Random Rng, int Best, int[]? Winner,
                int[]? StructWinner, int StructErrors)[] ActiveStates;
            internal required bool[] Alive;
            internal required bool[] Escaped;
            internal required bool[] Screened;
            internal required bool[] ExactMode;
            internal required bool[] ExactViable;
            internal required bool[] ExactFirstPassViable;
            internal required bool[] ExactRawFirstPassViable;
            internal required bool[] ExactSeededFirstPassViable;
            internal required bool[] ExactDispatchedFirstPassViable;
            internal required bool[] ExactExchanged;
            internal required bool[] ExactFallback;
            internal required bool[] ExploratoryMode;
            internal required bool[] BlockRecruitMode;
            internal required bool[] MultiBlockRecruitMode;
            internal required bool[] BlockRecruitUnapplied;
            internal required bool[] ParentFourLawClean;
            internal required bool[] OnePassBlocked;
            internal required bool[] WitnessEscaped;
            internal required bool[] MultiNonlinearTried;
            internal required bool[] MultiNonlinearApplied;
            internal required bool[] MultiNonlinearStrictCovered;
            internal required bool[] MultiNonlinearStillObstructed;
            internal required int[] MultiActualInvisibleCovered;
            internal required int[] MultiExactInvisibleCleared;
            internal required LiveState.NonlinearCoverageMetrics[] MultiCoverage;
            internal required int[] MultiWitnessesBeforeHelper;
            internal required int[] MultiWitnessesCleared;
            internal required (int Cell, int Weight)[][][] MultiBaseWitnesses;
            internal required int[][]? MultiBlockTargets;
            internal required int[][]? MultiBlockProtected;
            internal required int[] LiveMap;
            internal required JointPrepared[] Pass0Preps;
        }

        private static PreparedJointBatch BuildPreparedJointBatch(int rank, int requestedCount, PlannedJointJob[] jobs, int trials)
        {
            int m = jobs.Length;
            var activeStates = new (int JobIdx, int P, int ParentRank, Entry Parent, LiveState.PrimeLane? PrimeLane,
                int[] X, int[] Starts, int[] Axes, int[]?[][]? Blocks, Func<int[], bool>? Accept, Random Rng, int Best, int[]? Winner,
                int[]? StructWinner, int StructErrors)[m];
            bool[] alive = new bool[m];
            bool[] escaped = new bool[m];
            bool[] screened = new bool[m];
            bool[] exactMode = new bool[m];
            bool[] exactViable = new bool[m];
            bool[] exactFirstPassViable = new bool[m];
            bool[] exactRawFirstPassViable = new bool[m];
            bool[] exactSeededFirstPassViable = new bool[m];
            bool[] exactDispatchedFirstPassViable = new bool[m];
            bool[] exactExchanged = new bool[m];
            bool[] exactFallback = new bool[m];
            bool[] exploratoryMode = new bool[m];
            bool[] blockRecruitMode = new bool[m];
            bool[] multiBlockRecruitMode = new bool[m];
            bool[] blockRecruitUnapplied = new bool[m];
            bool[] parentFourLawCleanArr = new bool[m];
            bool[] onePassBlocked = new bool[m];
            bool[] witnessEscaped = new bool[m];
            bool[] multiNonlinearTried = new bool[m];
            bool[] multiNonlinearApplied = new bool[m];
            bool[] multiNonlinearStrictCovered = new bool[m];
            bool[] multiNonlinearStillObstructed = new bool[m];
            int[] multiActualInvisibleCovered = new int[m];
            int[] multiExactInvisibleCleared = new int[m];
            var multiCoverage = new LiveState.NonlinearCoverageMetrics[m];
            int[] multiWitnessesBeforeHelper = new int[m];
            int[] multiWitnessesCleared = new int[m];
            var multiBaseWitnesses = new (int Cell, int Weight)[m][][];
            int[][] multiBlockTargets = new int[m][];
            int[][] multiBlockProtected = new int[m][];

            static ulong ToMask(ReadOnlySpan<int> ids)
            {
                ulong bits = 0;
                for (int i = 0; i < ids.Length; i++) bits |= 1UL << ids[i];
                return bits;
            }

            static int[] FromMask(ulong mask)
            {
                int[] ids = new int[BitOperations.PopCount(mask)];
                int pos = 0;
                for (ulong b = mask; b != 0; b &= b - 1)
                    ids[pos++] = BitOperations.TrailingZeroCount(b);
                return ids;
            }

            static bool TryExchangeViable(Entry parent, int p, int n, ulong baseMask, LiveState.QuotientProfile prof,
                LiveState.PrimeLane lane, Random rng, int maxSwaps, out ulong viableMask)
            {
                viableMask = 0;
                ulong full = n == 64 ? ulong.MaxValue : (1UL << n) - 1;
                ulong outside = full & ~baseMask;
                if (baseMask == 0 || outside == 0 || maxSwaps <= 0) return false;
                Span<int> inBits = stackalloc int[BitOperations.PopCount(baseMask)];
                Span<int> outBits = stackalloc int[BitOperations.PopCount(outside)];
                int inCount = 0, outCount = 0;
                for (ulong b = baseMask; b != 0; b &= b - 1) inBits[inCount++] = BitOperations.TrailingZeroCount(b);
                for (ulong b = outside; b != 0; b &= b - 1) outBits[outCount++] = BitOperations.TrailingZeroCount(b);
                for (int i = 1; i < outCount; i++)
                {
                    int ot = outBits[i], ok = 8 * prof.ResidualRowTouch[ot] + prof.Touch[ot], j = i - 1;
                    while (j >= 0 && 8 * prof.ResidualRowTouch[outBits[j]] + prof.Touch[outBits[j]] < ok)
                    { outBits[j + 1] = outBits[j]; j--; }
                    outBits[j + 1] = ot;
                }
                int addPool = Math.Min(outCount, Math.Max(6, outCount / 2));
                for (int s = 0; s < maxSwaps; s++)
                {
                    int drop = inBits[rng.Next(inCount)];
                    int add = outBits[rng.Next(addPool)];
                    ulong cand = (baseMask & ~(1UL << drop)) | (1UL << add);
                    if (lane.SeenRecentWindow(cand)) continue;
                    if (!Screen(parent, p, cand, out _))
                    {
                        viableMask = cand;
                        return true;
                    }
                }
                return false;
            }

            void PrepareJob(int k)
            {
                var job = jobs[k];
                var rng = new Random(job.Seed ^ 0x5bd1e995);
                int p = job.P, parentRank = job.ParentRank;
                var parent = job.Parent;
                var primeLane = job.PrimeLane;
                int desiredWidth = 12 + 4 * job.WidthIdx;
                int cell = parent.Support[rng.Next(parent.Errors)] >> 8;
                int[] ids;
                ulong mask;
                if (primeLane != null)
                {
                    if (job.BlockRecruit)
                    {
                        int[] srcX = Array.ConvertAll(parent.Factors, v => (int)v);
                        if (job.MultiBlockRecruit &&
                            LiveState.TryCreateMultiBlockRecruitProposal(srcX, p, primeLane.BasisInv, rng.Next(),
                                out int[] mRecX, out int[] mTargets, out int[] mProtectedExact,
                                out bool mUnapplied, out ulong mMask, out int[] mWinIds))
                        {
                            if (!LiveState.FullFeasible(mRecX, p))
                            {
                                (mRecX, _, _) = LiveState.AbsorbAndRefill(mRecX, p);
                                if (mProtectedExact.Length > 0 && !LiveState.BlocksAreExact(mRecX, p, mProtectedExact))
                                    mProtectedExact = mProtectedExact.Where(eb => LiveState.BlocksAreExact(mRecX, p, [eb])).ToArray();
                            }
                            if (mTargets.Length >= 2 && mTargets.All(tb =>
                                LiveState.ActiveProductsOnBlock(mRecX, tb) >= 7 &&
                                LiveState.BlockHasFullLocalSpan(mRecX, p, tb)))
                            {
                                blockRecruitMode[k] = true;
                                multiBlockRecruitMode[k] = true;
                                blockRecruitUnapplied[k] = mUnapplied;
                                multiBlockTargets[k] = mTargets;
                                multiBlockProtected[k] = mProtectedExact;
                                int[] recStarts = mWinIds.Select(t => t * Width).ToArray();
                                var lockedTeamMap = mMask != 0
                                    ? (mProtectedExact.Length > 0
                                        ? LiveState.BuildLockedMultiBlockMask48([.. mTargets, .. mProtectedExact])
                                        : LiveState.BuildLockedMultiBlockMask48(mTargets))
                                    : null;
                                var recBlocks = new int[]?[mWinIds.Length][];
                                if (mProtectedExact.Length > 0)
                                {
                                    var lockedExactMap = LiveState.BuildLockedMultiBlockMask48(mProtectedExact);
                                    for (int w = 0; w < mWinIds.Length; w++)
                                        recBlocks[w] = mMask != 0 && ((mMask >> mWinIds[w]) & 1UL) != 0 ? lockedTeamMap! : lockedExactMap;
                                }
                                else if (lockedTeamMap != null)
                                {
                                    for (int w = 0; w < mWinIds.Length; w++)
                                        if (((mMask >> mWinIds[w]) & 1UL) != 0)
                                            recBlocks[w] = lockedTeamMap;
                                }
                                var recAxes = LiveState.SelectBlockAwareJointAxes(mRecX, p, mWinIds, recBlocks, rng);
                                bool[] targetHadFullSpan = mTargets.Select(tb => LiveState.BlockHasFullLocalSpan(mRecX, p, tb)).ToArray();
                                int[] keptProtected = mProtectedExact;
                                int[] targetSet = mTargets;
                                bool guardPairedAndRankSum = mMask == 0;
                                var laneBasisForRec = mUnapplied ? null : primeLane.BasisInv;
                                var initRecSub = guardPairedAndRankSum ? LiveState.Evaluate216(mRecX, p, laneBasisForRec) : default;
                                int capPaired = initRecSub.PairedDeficientBlocks;
                                int capRankSum = initRecSub.LocalRankSumDeficientBlocks;
                                if (guardPairedAndRankSum && initRecSub.DeficientBlocks == 0 && initRecSub.SpanDeficientBlocks == 0 &&
                                    capPaired == 0 && capRankSum == 0)
                                    parentFourLawCleanArr[k] = true;
                                Func<int[], bool> mAccept = cand =>
                                {
                                    for (int ti = 0; ti < targetSet.Length; ti++)
                                    {
                                        if (LiveState.ActiveProductsOnBlock(cand, targetSet[ti]) < 7) return false;
                                        if (targetHadFullSpan[ti] && !LiveState.BlockHasFullLocalSpan(cand, p, targetSet[ti])) return false;
                                    }
                                    if (keptProtected.Length > 0 && !LiveState.BlocksAreExact(cand, p, keptProtected))
                                        return false;
                                    if (!LiveState.FullFeasible(cand, p)) return false;
                                    if (guardPairedAndRankSum)
                                    {
                                        LiveState.Evaluate216FastGate(cand, p, laneBasisForRec, out int dOut, out int sOut);
                                        if (dOut > 0 || sOut > 0) return false;
                                        var cSub = LiveState.Evaluate216(cand, p, laneBasisForRec);
                                        if (cSub.PairedDeficientBlocks > capPaired || cSub.LocalRankSumDeficientBlocks > capRankSum)
                                            return false;
                                    }
                                    return true;
                                };
                                activeStates[k] = (k, p, parentRank, parent, primeLane, mRecX, recStarts, recAxes, recBlocks, mAccept, rng, -1, null, null, 4097);
                                alive[k] = true;
                                return;
                            }
                        }

                        bool strassenMode = (job.CutTurn & 3) != 3;
                        if (LiveState.TryCreateBlockRecruitProposal(srcX, p, primeLane.BasisInv, rng.Next(), strassenMode,
                            out int[] recX, out int recBlockId, out bool unappliedFrame, out ulong recMask, out int[] recWinIds))
                        {
                            if (!LiveState.FullFeasible(recX, p))
                                (recX, _, _) = LiveState.AbsorbAndRefill(recX, p);
                            if (LiveState.ActiveProductsOnBlock(recX, recBlockId) >= 7)
                            {
                                blockRecruitMode[k] = true;
                                blockRecruitUnapplied[k] = unappliedFrame;
                                int[] recStarts = recWinIds.Select(t => t * Width).ToArray();
                                int[]?[][]? recBlocks = null;
                                if (recMask != 0)
                                {
                                    var lockedMap = LiveState.BuildLockedBlockMask48(recBlockId);
                                    recBlocks = new int[]?[recWinIds.Length][];
                                    for (int w = 0; w < recWinIds.Length; w++)
                                        if (((recMask >> recWinIds[w]) & 1UL) != 0)
                                            recBlocks[w] = lockedMap;
                                }
                                var recAxes = LiveState.SelectBlockAwareJointAxes(recX, p, recWinIds, recBlocks, rng);
                                int lockedBlock = recBlockId;
                                bool recHadFullSpan = LiveState.BlockHasFullLocalSpan(recX, p, lockedBlock);
                                bool guardPairedSingle = recMask == 0;
                                var laneBasisSingle = unappliedFrame ? null : primeLane.BasisInv;
                                var initSingleSub = guardPairedSingle ? LiveState.Evaluate216(recX, p, laneBasisSingle) : default;
                                int capSinglePaired = initSingleSub.PairedDeficientBlocks;
                                int capSingleRankSum = initSingleSub.LocalRankSumDeficientBlocks;
                                if (guardPairedSingle && initSingleSub.DeficientBlocks == 0 && initSingleSub.SpanDeficientBlocks == 0 &&
                                    capSinglePaired == 0 && capSingleRankSum == 0)
                                    parentFourLawCleanArr[k] = true;
                                Func<int[], bool> recAccept = cand =>
                                {
                                    if (LiveState.ActiveProductsOnBlock(cand, lockedBlock) < 7) return false;
                                    if (recHadFullSpan && !LiveState.BlockHasFullLocalSpan(cand, p, lockedBlock)) return false;
                                    if (!LiveState.FullFeasible(cand, p)) return false;
                                    if (guardPairedSingle)
                                    {
                                        LiveState.Evaluate216FastGate(cand, p, laneBasisSingle, out int dOut, out int sOut);
                                        if (dOut > 0 || sOut > 0) return false;
                                        var cSub = LiveState.Evaluate216(cand, p, laneBasisSingle);
                                        if (cSub.PairedDeficientBlocks > capSinglePaired || cSub.LocalRankSumDeficientBlocks > capSingleRankSum)
                                            return false;
                                    }
                                    return true;
                                };
                                activeStates[k] = (k, p, parentRank, parent, primeLane, recX, recStarts, recAxes, recBlocks, recAccept, rng, -1, null, null, 4097);
                                alive[k] = true;
                                return;
                            }
                        }
                    }

                    var prof = LiveState.GetQuotientProfile(null, null, p, parent, primeLane.BasisInv);
                    int parentBound = Math.Max(prof.ThreeModeBound, prof.AncestorMinDrops);
                    bool parentFourLawClean = prof.Sub216.DeficientBlocks == 0 && prof.Sub216.SpanDeficientBlocks == 0 &&
                        prof.Sub216.PairedDeficientBlocks == 0 && prof.Sub216.LocalRankSumDeficientBlocks == 0;
                    parentFourLawCleanArr[k] = parentFourLawClean;
                    // Switch directly to exploratory descent when recruitment fell through on an already-covered
                    // parent above ceiling or when the parent's exact single-step bound exceeds max window width 24.
                    bool forceExploratory = (!parentFourLawClean && job.Exploratory) ||
                        (parentFourLawClean && ((job.CutTurn + k) & 3) == 3) ||
                        (job.BlockRecruit && parent.Errors > (parentFourLawClean ? LiveState.CleanErrorCeiling(parentRank) : 36)) ||
                        parentBound > Math.Min(parentRank, 24);
                    if (forceExploratory)
                    {
                        exploratoryMode[k] = true;
                        ids = LiveState.SelectQuotientWindowCore(prof, p, desiredWidth, rng, out int coverBound, diversify: false);
                        if (job.WidthIdx >= 2 && coverBound > ids.Length && coverBound <= Math.Min(24, parentRank))
                            ids = LiveState.SelectQuotientWindowCore(prof, p, Math.Min(24, coverBound), rng, out _, diversify: false);
                        mask = ToMask(ids);
                        for (int retry = 0; retry < 3 && primeLane.SeenRecentWindow(mask); retry++)
                        {
                            ids = LiveState.SelectQuotientWindowCore(prof, p, ids.Length, rng, out _, diversify: true);
                            mask = ToMask(ids);
                        }
                        primeLane.RememberWindow(mask);
                    }
                    else
                    {
                        exactMode[k] = true;
                        int wIdx = primeLane.SelectExactWidthIndex(job.WidthIdx, job.CutTurn, parentBound);
                        int wSize = Math.Min(parentRank, Math.Max(12 + 4 * wIdx, parentBound));
                        ids = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out int coverBound, diversify: false);
                        int reqWidth = Math.Max(parentBound, coverBound);
                        if (reqWidth > ids.Length && reqWidth <= Math.Min(24, parentRank))
                        {
                            wIdx = Math.Max(wIdx, Math.Clamp((reqWidth - 9) / 4, 0, 3));
                            wSize = Math.Min(parentRank, Math.Max(12 + 4 * wIdx, reqWidth));
                            ids = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: false);
                        }
                        mask = ToMask(ids);
                        bool belowKnownBound = parentBound >= 1 && wSize < parentBound;
                        bool firstExcluded = belowKnownBound || Screen(parent, p, mask, out _);
                        bool foundViable = !firstExcluded && !primeLane.SeenRecentWindow(mask);
                        if (!foundViable)
                        {
                            bool throttleMax = belowKnownBound || (wIdx == 3 && primeLane.HasKnownAllExcludedMaxWidth && (job.CutTurn & 7) != 0);
                            int maxRedraws = throttleMax ? 0 : (wIdx < 3 ? 1 : 2);
                            int maxSwaps = throttleMax ? 0 : (wIdx < 3 ? 2 : 4);
                            ulong fallbackMask = !primeLane.SeenRecentWindow(mask) ? mask : 0;
                            for (int r = 0; r < maxRedraws && !foundViable; r++)
                            {
                                var altIds = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                ulong altMask = ToMask(altIds);
                                if (primeLane.SeenRecentWindow(altMask)) continue;
                                if (fallbackMask == 0) fallbackMask = altMask;
                                if (!Screen(parent, p, altMask, out _))
                                {
                                    ids = altIds;
                                    mask = altMask;
                                    foundViable = true;
                                }
                            }
                            if (!foundViable && TryExchangeViable(parent, p, parentRank, fallbackMask != 0 ? fallbackMask : mask, prof, primeLane, rng, maxSwaps, out ulong swapped))
                            {
                                mask = swapped;
                                ids = FromMask(mask);
                                foundViable = true;
                                exactExchanged[k] = true;
                            }
                            primeLane.RecordWindowScreen(wIdx, firstExcluded, foundViable);

                            if (!foundViable && wIdx < 3)
                            {
                                wIdx = 3;
                                wSize = Math.Min(parentRank, 24);
                                var escIds = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: false);
                                ulong escMask = ToMask(escIds);
                                bool escBelowBound = parentBound >= 1 && wSize < parentBound;
                                bool escFirstExcl = escBelowBound || Screen(parent, p, escMask, out _);
                                if (!escFirstExcl && !primeLane.SeenRecentWindow(escMask))
                                {
                                    ids = escIds;
                                    mask = escMask;
                                    foundViable = true;
                                }
                                else
                                {
                                    bool throttle24 = escBelowBound || (primeLane.HasKnownAllExcludedMaxWidth && (job.CutTurn & 7) != 0);
                                    int r24 = throttle24 ? 0 : 2;
                                    int s24 = throttle24 ? 0 : 4;
                                    ulong fb24 = !primeLane.SeenRecentWindow(escMask) ? escMask : 0;
                                    for (int r = 0; r < r24 && !foundViable; r++)
                                    {
                                        var alt24 = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                        ulong m24 = ToMask(alt24);
                                        if (primeLane.SeenRecentWindow(m24)) continue;
                                        if (fb24 == 0) fb24 = m24;
                                        if (!Screen(parent, p, m24, out _))
                                        {
                                            ids = alt24;
                                            mask = m24;
                                            foundViable = true;
                                        }
                                    }
                                    if (!foundViable && TryExchangeViable(parent, p, parentRank, fb24 != 0 ? fb24 : escMask, prof, primeLane, rng, s24, out ulong sw24))
                                    {
                                        mask = sw24;
                                        ids = FromMask(mask);
                                        foundViable = true;
                                        exactExchanged[k] = true;
                                    }
                                    if (!foundViable)
                                    {
                                        if (fb24 == 0)
                                        {
                                            var div24 = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                            fb24 = ToMask(div24);
                                        }
                                        mask = fb24;
                                        ids = FromMask(mask);
                                    }
                                }
                                primeLane.RecordWindowScreen(3, escFirstExcl, foundViable);
                            }
                            else if (!foundViable)
                            {
                                if (fallbackMask == 0)
                                {
                                    var divIds = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                    fallbackMask = ToMask(divIds);
                                }
                                mask = fallbackMask;
                                ids = FromMask(mask);
                            }
                        }
                        else
                        {
                            primeLane.RecordWindowScreen(wIdx, firstExcluded, foundViable: true);
                        }
                        if (foundViable) exactViable[k] = true;
                        else exactFallback[k] = true;
                        primeLane.RememberWindow(mask);
                    }
                }
                else if (job.UseQuotient)
                {
                    var prof = LiveState.GetQuotientProfile(null, null, p, parent);
                    ids = LiveState.SelectQuotientWindowCore(prof, p, desiredWidth, rng, out _, diversify: false);
                    mask = ToMask(ids);
                    if ((job.CutTurn / 4 + job.CutTurn % 4) % 4 == 0) escaped[k] = true;
                    else if (Screen(parent, p, mask, out _)) { screened[k] = true; return; }
                }
                else
                {
                    int width = Math.Min(desiredWidth, parentRank);
                    int[] order = Enumerable.Range(0, parentRank).ToArray();
                    rng.Shuffle(order);
                    int Touch(int t) => Enumerable.Range(0, 3).Count(a =>
                        parent.Factors[Width * t + 16 * a + ((cell >> (8 - 4 * a)) & 15)] != 0);
                    ids = order.OrderByDescending(Touch).Take(width / 2).Concat(order).Distinct().Take(width).ToArray();
                    mask = ToMask(ids);
                    if ((job.CutTurn / 4 + job.CutTurn % 4) % 4 == 0) escaped[k] = true;
                    else if (Screen(parent, p, mask, out _)) { screened[k] = true; return; }
                }
                int[] x = Array.ConvertAll(parent.Factors, v => (int)v);
                int[] starts = ids.Select(t => t * Width).ToArray();
                var axes = primeLane != null
                    ? LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng)
                    : ids.Select(_ => rng.Next(3)).ToArray();
                bool perturbed = false;

                // Evaluate unperturbed exactRawFirstPassViable BEFORE job.Perturb, donor seeding, or witness escapes.
                if (primeLane != null && exactMode[k])
                {
                    bool okRaw0 = LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out int obs0);
                    for (int attempt = 0; !okRaw0 && attempt < 3; attempt++)
                    {
                        var altAxes = attempt < 2
                            ? LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng)
                            : axes.Select(a => (a + 1) % 3).ToArray();
                        bool okAlt = LiveState.CanCloseAll216InOnePass(x, p, starts, altAxes, null, out int obsAlt);
                        if (okAlt || obsAlt < obs0)
                        {
                            axes = altAxes;
                            obs0 = obsAlt;
                            okRaw0 = okAlt;
                        }
                    }
                    if (okRaw0 && exactViable[k])
                    {
                        exactRawFirstPassViable[k] = true;
                        exactFirstPassViable[k] = true;
                    }
                }

                if (job.Perturb && !(primeLane != null && parentFourLawCleanArr[k] && exactMode[k] && ((job.CutTurn + k) & 1) == 0))
                {
                    for (int i = 0; i < Math.Min(2, starts.Length); i++)
                        for (int a = 0; a < 3; a++) if (a != axes[i])
                        {
                            int pos = starts[i] + 16 * a + ((cell >> (8 - 4 * a)) & 15);
                            if (x[pos] == 0) { x[pos] = rng.Next(1, p); perturbed = true; }
                        }
                }

                if (primeLane != null && exactMode[k])
                {
                    bool okCur0 = LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out int obsCur);
                    if (!okCur0 && exactViable[k] && (job.CutTurn & 3) != 3 &&
                        LiveState.TrySeedExactWindowDonors(x, p, ids, axes, rng, out int[] seededExactX))
                    {
                        var seededAxes = LiveState.SelectBlockAwareJointAxes(seededExactX, p, ids, null, rng);
                        bool okSeeded = LiveState.CanCloseAll216InOnePass(seededExactX, p, starts, seededAxes, null, out int obsSeeded);
                        if (okSeeded || obsSeeded < obsCur)
                        {
                            x = seededExactX;
                            axes = seededAxes;
                            obsCur = obsSeeded;
                            okCur0 = okSeeded;
                            perturbed = true;
                            if (okSeeded)
                            {
                                exactSeededFirstPassViable[k] = true;
                                exactFirstPassViable[k] = true;
                            }
                        }
                    }
                    if (obsCur > 0) onePassBlocked[k] = true;
                }

                // Coordinated multi-product nonlinear two-leg repair across 2-8 distinct support-cover-selected products
                // against up to 20 independent left-null Jacobian witnesses simultaneously, followed by 12-24 disjoint linear helpers.
                // On 0/0/0/0 clean parents in exactMode, keep even turns unperturbed so multi-pass 24-product 0/0/0/0-guarded
                // CUDA linear descent can lower residual errors directly without pre-CUDA perturbation damage.
                bool holdCleanUnperturbed = parentFourLawCleanArr[k] && exactMode[k] && ((job.CutTurn + k) & 1) == 0;
                if (primeLane != null && !holdCleanUnperturbed && (exploratoryMode[k] || onePassBlocked[k]))
                {
                    if (((job.CutTurn + k) & 3) != 0)
                    {
                        multiNonlinearTried[k] = true;
                        bool strictHelpers = ((job.CutTurn + (k >> 1)) & 3) != 0;
                        if (LiveState.TryMultiProductNonlinearRepair(x, p, primeLane.BasisInv, [], rng,
                            out int[] multiNlX, out _, out int[] helperIds, out int[] helperAxes,
                            out int beforeHelperCleared, out int witCleared, out bool stillObs,
                            out var baseWits, out var nlOutcome, out var nlCov,
                            strictSingleLegHelpers: strictHelpers, allowPartialCover: true))
                        {
                            x = multiNlX;
                            perturbed = true;
                            witnessEscaped[k] = true;
                            multiNonlinearApplied[k] = true;
                            multiNonlinearStrictCovered[k] = nlOutcome == LiveState.NonlinearRepairOutcome.StrictFullCover;
                            multiNonlinearStillObstructed[k] = stillObs;
                            multiActualInvisibleCovered[k] = nlCov.ActualContribCovered;
                            multiExactInvisibleCleared[k] = nlCov.ExactCoeffCleared;
                            multiCoverage[k] = nlCov;
                            multiWitnessesBeforeHelper[k] = beforeHelperCleared;
                            multiWitnessesCleared[k] = witCleared;
                            multiBaseWitnesses[k] = baseWits;
                            if (helperIds.Length > 0)
                            {
                                ids = helperIds;
                                starts = ids.Select(t => t * Width).ToArray();
                                axes = helperAxes.Length == helperIds.Length
                                    ? helperAxes
                                    : LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                            }
                        }
                        else if (LiveState.TryApplyWitnessCoupledEscape(x, p, primeLane.BasisInv, [], rng, out int[] fbX, out int fbProd))
                        {
                            x = fbX;
                            perturbed = true;
                            witnessEscaped[k] = true;
                            if (!ids.Contains(fbProd) && ids.Length > 0)
                            {
                                ids[^1] = fbProd;
                                starts[^1] = fbProd * Width;
                                axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                            }
                        }
                    }
                    else if (LiveState.TryApplyWitnessCoupledEscape(x, p, primeLane.BasisInv, [], rng, out int[] escX, out int escProd))
                    {
                        x = escX;
                        perturbed = true;
                        witnessEscaped[k] = true;
                        if (!ids.Contains(escProd) && ids.Length > 0)
                        {
                            ids[^1] = escProd;
                            starts[^1] = escProd * Width;
                            axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                        }
                    }
                }
                else if (primeLane != null && exactMode[k] && ((job.CutTurn + k) & 1) == 1 &&
                    LiveState.TryApplyWitnessCoupledEscape(x, p, primeLane.BasisInv, [], rng, out int[] exEscX, out int exEscProd))
                {
                    x = exEscX;
                    perturbed = true;
                    witnessEscaped[k] = true;
                    if (!ids.Contains(exEscProd) && ids.Length > 0)
                    {
                        ids[^1] = exEscProd;
                        starts[^1] = exEscProd * Width;
                        axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                    }
                }

                // Recheck single-pass reachability immediately before dispatch (after all perturbations / escapes).
                if (primeLane != null && exactMode[k] && exactViable[k] &&
                    LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out _))
                {
                    exactDispatchedFirstPassViable[k] = true;
                }
                Func<int[], bool>? accept = null;
                if (primeLane != null)
                {
                    LiveState.Evaluate216FastGate(x, p, primeLane.BasisInv, out int parentDef, out int parentSpanDef);
                    if (parentDef == 0 && parentSpanDef == 0)
                    {
                        var laneBasis = primeLane.BasisInv;
                        var parentSub = LiveState.Evaluate216(x, p, laneBasis);
                        int capPaired = parentSub.PairedDeficientBlocks;
                        int capRankSum = parentSub.LocalRankSumDeficientBlocks;
                        if (capPaired <= 8)
                        {
                            accept = y =>
                            {
                                if (!LiveState.FullFeasible(y, p)) return false;
                                LiveState.Evaluate216FastGate(y, p, laneBasis, out int dOut, out int sOut);
                                if (dOut > 0 || sOut > 0) return false;
                                var cSub = LiveState.Evaluate216(y, p, laneBasis);
                                return cSub.PairedDeficientBlocks <= capPaired &&
                                    cSub.LocalRankSumDeficientBlocks <= capRankSum;
                            };
                        }
                        else
                        {
                            accept = y =>
                            {
                                if (!LiveState.FullFeasible(y, p)) return false;
                                LiveState.Evaluate216FastGate(y, p, laneBasis, out int dOut, out int sOut);
                                return dOut == 0 && sOut == 0;
                            };
                        }
                    }
                    else if (parentDef < primeLane.FeasibleDeficientBlocks)
                    {
                        var laneBasis = primeLane.BasisInv;
                        int capDef = parentDef;
                        accept = y =>
                        {
                            if (!LiveState.FullFeasible(y, p)) return false;
                            LiveState.Evaluate216FastGate(y, p, laneBasis, out int dOut, out _);
                            return dOut <= capDef;
                        };
                    }
                    else
                    {
                        accept = y => LiveState.FullFeasible(y, p);
                    }
                }
                activeStates[k] = (k, p, parentRank, parent, primeLane, x, starts, axes, null, accept, rng, perturbed ? -1 : parent.Errors, null, null, 4097);
                alive[k] = true;
            }

            if (m == 1) PrepareJob(0);
            else if (m > 1) Parallel.For(0, m, PrepareJob);

            int[] liveMap = Enumerable.Range(0, m).Where(k => alive[k]).ToArray();
            int liveCount = liveMap.Length;
            var pass0Preps = new JointPrepared[liveCount];
            if (liveCount > 0)
            {
                int[] passSeeds = new int[liveCount];
                for (int idx = 0; idx < liveCount; idx++)
                    passSeeds[idx] = activeStates[liveMap[idx]].Rng.Next();

                void BuildPass0(int idx)
                {
                    int k = liveMap[idx];
                    var st = activeStates[k];
                    bool unperturbed = st.Best >= 0;
                    // Track Best strictly against the unperturbed parent score st.Parent.Errors so partial recovery
                    // from a nonlinear perturbation never falsely registers as a parent error drop / JointGain.
                    if (!unperturbed)
                        activeStates[k].Best = st.Parent.Errors;
                    pass0Preps[idx] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[idx], trials,
                        blocks: st.Blocks, accept: st.Accept, knownSparseSupport: unperturbed ? st.Parent.Support : null);
                }
                if (liveCount == 1) BuildPass0(0);
                else Parallel.For(0, liveCount, BuildPass0);
            }

            return new PreparedJointBatch
            {
                Rank = rank,
                RequestedCount = requestedCount,
                Jobs = jobs,
                ActiveStates = activeStates,
                Alive = alive,
                Escaped = escaped,
                Screened = screened,
                ExactMode = exactMode,
                ExactViable = exactViable,
                ExactFirstPassViable = exactFirstPassViable,
                ExactRawFirstPassViable = exactRawFirstPassViable,
                ExactSeededFirstPassViable = exactSeededFirstPassViable,
                ExactDispatchedFirstPassViable = exactDispatchedFirstPassViable,
                ExactExchanged = exactExchanged,
                ExactFallback = exactFallback,
                ExploratoryMode = exploratoryMode,
                BlockRecruitMode = blockRecruitMode,
                MultiBlockRecruitMode = multiBlockRecruitMode,
                BlockRecruitUnapplied = blockRecruitUnapplied,
                ParentFourLawClean = parentFourLawCleanArr,
                OnePassBlocked = onePassBlocked,
                WitnessEscaped = witnessEscaped,
                MultiNonlinearTried = multiNonlinearTried,
                MultiNonlinearApplied = multiNonlinearApplied,
                MultiNonlinearStrictCovered = multiNonlinearStrictCovered,
                MultiNonlinearStillObstructed = multiNonlinearStillObstructed,
                MultiActualInvisibleCovered = multiActualInvisibleCovered,
                MultiExactInvisibleCleared = multiExactInvisibleCleared,
                MultiCoverage = multiCoverage,
                MultiWitnessesBeforeHelper = multiWitnessesBeforeHelper,
                MultiWitnessesCleared = multiWitnessesCleared,
                MultiBaseWitnesses = multiBaseWitnesses,
                MultiBlockTargets = multiBlockTargets,
                MultiBlockProtected = multiBlockProtected,
                LiveMap = liveMap,
                Pass0Preps = pass0Preps,
            };
        }
    }
}
