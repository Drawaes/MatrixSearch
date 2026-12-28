internal static unsafe partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private static void DecayRecentJointWindow(IReadOnlyList<LiveState.PrimeLane> lanes)
        {
            for (int i = 0; i < lanes.Count; i++)
            {
                lanes[i].RecentJointVisits >>= 1;
                lanes[i].RecentJointGains >>= 1;
            }
        }

        private (int[]? Hit, double Ms, int P) CommitAndExecuteJointBatch(PreparedJointBatch batch, int trials,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanesForDecay = null)
        {
            JointTried += batch.RequestedCount;
            var jobs = batch.Jobs;
            for (int k = 0; k < jobs.Length; k++)
            {
                var job = jobs[k];
                if (job.SourceKind == 0 && job.Target >= 0)
                {
                    Joint47++;
                    var tLane = Targets[job.Target];
                    Targets[job.Target] = tLane with { Visits = tLane.Visits + 1 };
                }
                else if (job.SourceKind == 1 && job.PrimeLane != null)
                {
                    JointPrimeSelected++;
                    job.PrimeLane.JointVisits++;
                    job.PrimeLane.RecentJointVisits++;
                    job.PrimeLane.StagnantJointStreak++;
                    if (job.BlockRecruit) job.PrimeLane.RecruitParentCursor++;
                    if ((JointPrimeSelected & 255) == 0 && feasibleLanesForDecay != null)
                        DecayRecentJointWindow(feasibleLanesForDecay);
                }
                else
                {
                    JointPoolSelected++;
                    JointPoolTurn++;
                }
                if (batch.Escaped[k]) JointEscapes++;
                if (batch.Screened[k]) JointScreened++;
                if (batch.ExactMode[k]) JointExactWindows++;
                if (batch.ExactViable[k]) JointExactViable++;
                if (batch.ExactFirstPassViable[k]) JointExactFirstPassViable++;
                if (batch.ExactRawFirstPassViable[k]) JointExactRawFirstPassViable++;
                if (batch.ExactSeededFirstPassViable[k]) JointExactSeededFirstPassViable++;
                if (batch.ExactDispatchedFirstPassViable[k]) JointExactDispatchedFirstPassViable++;
                if (batch.ExactExchanged[k]) JointExactExchanged++;
                if (batch.ExactFallback[k]) JointExactFallback++;
                if (batch.OnePassBlocked[k]) JointOnePassBlocked++;
                if (batch.WitnessEscaped[k]) JointWitnessEscapes++;
                if (batch.MultiNonlinearTried[k]) JointMultiNonlinearTried++;
                if (batch.MultiNonlinearApplied[k])
                {
                    JointMultiNonlinearApplied++;
                    if (batch.MultiNonlinearStrictCovered[k]) JointMultiNonlinearStrictCovered++;
                    else JointMultiNonlinearPartialExploratory++;
                    JointMultiActualInvisibleCovered += batch.MultiActualInvisibleCovered[k];
                    JointMultiExactInvisibleCleared += batch.MultiExactInvisibleCleared[k];
                    var coverage = batch.MultiCoverage[k];
                    JointMultiHomogeneousQuiet += coverage.HomogeneousQuiet;
                    JointMultiFullTested++;
                    if (coverage.FullCheck.Quiet) JointMultiFullQuiet++;
                    if (coverage.FullCheck.NewSpill > 0) JointMultiNewSpill++;
                    if (coverage.FullCheck.RatioMismatch > 0) JointMultiRatioMismatch++;
                    if (coverage.AdaptiveTried) JointMultiAdaptiveTried++;
                    if (coverage.AdaptiveKept) JointMultiAdaptiveKept++;
                    JointMultiWitnessesBeforeHelper += batch.MultiWitnessesBeforeHelper[k];
                    JointMultiWitnessesCleared += batch.MultiWitnessesCleared[k];
                    if (batch.MultiNonlinearStillObstructed[k]) JointMultiNonlinearStillObstructed++;
                }
                if (job.ParentRank is >= 40 and <= 47)
                    RankJointJobs[job.ParentRank - 40]++;
                if (batch.ExploratoryMode[k]) JointExploratoryWindows++;
                if (batch.BlockRecruitMode[k])
                {
                    JointBlockRecruitTried++;
                    if (batch.MultiBlockRecruitMode[k])
                    {
                        JointMultiBlockRecruitTried++;
                        if (job.PrimeLane != null) job.PrimeLane.MultiBlockRecruitVisits++;
                    }
                    if (job.PrimeLane != null) job.PrimeLane.BlockRecruitVisits++;
                }
            }
            if (jobs.Length == 0) return (null, 0, 7);
            var liveMap = batch.LiveMap;
            int liveCount = liveMap.Length;
            if (liveCount == 0) return (null, 0, jobs[0].P);

            var activeStates = batch.ActiveStates;
            bool[] recruitAccepted = new bool[jobs.Length];
            bool[] jobRetainedGain = new bool[jobs.Length];
            bool[] jobErrorGain = new bool[jobs.Length];
            bool[] jobParentErrorDrop = new bool[jobs.Length];
            bool[] jobConfirmedMulti = new bool[jobs.Length];
            bool[] jobPairedClearedMulti = new bool[jobs.Length];
            bool[] jobAll216Cleared = new bool[jobs.Length];
            int[][] preparedStartSnap = new int[jobs.Length][];
            int[] preCudaErrors = new int[jobs.Length];
            foreach (int k in liveMap)
            {
                preparedStartSnap[k] = activeStates[k].X;
                var st0 = activeStates[k];
                bool isPerturbedStart = batch.BlockRecruitMode[k] || batch.WitnessEscaped[k] ||
                    batch.ExactSeededFirstPassViable[k] || !st0.X.AsSpan().SequenceEqual(Array.ConvertAll(st0.Parent.Factors, b => (int)b));
                preCudaErrors[k] = isPerturbedStart ? FieldResidual(st0.X, st0.P).Count(v => v != 0) : st0.Parent.Errors;
                if (st0.PrimeLane != null && preCudaErrors[k] > LiveState.BlockErrorCeiling(st0.ParentRank))
                    JointAboveCeilingBeforeCuda++;
            }

            void TryOfferRecruitOrEscapedCandidate(int k, int[] rawCand, int rawErrors, bool fromGpuPass)
            {
                var st = activeStates[k];
                if (st.PrimeLane == null) return;
                if (batch.BlockRecruitMode[k] && !recruitAccepted[k])
                {
                    recruitAccepted[k] = true;
                    JointBlockRecruitAccepted++;
                }
                int[] laneCand = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k]
                    ? LiveState.ApplyBasisFrame(rawCand, st.PrimeLane.BasisInv, st.P)
                    : rawCand;
                int laneErr = ReferenceEquals(laneCand, rawCand) && rawErrors >= 0
                    ? rawErrors
                    : FieldResidual(laneCand, st.P).Count(v => v != 0);
                // Count any valid feasible candidate beating its parent in the lane's frame independently before archive retention.
                if (laneErr < st.Parent.Errors)
                    jobParentErrorDrop[k] = true;
                int prevFeasErr = st.PrimeLane.FeasibleErrors;
                int maxCeil = Math.Max(LiveState.CleanErrorCeiling(st.ParentRank),
                    Math.Max(LiveState.BlockErrorCeiling(st.ParentRank),
                        Math.Max(LiveState.CrossErrorCeiling(st.ParentRank), Math.Max(LiveState.RepairErrorCeiling(st.ParentRank), 48))));
                if (st.PrimeLane.FeasibleBest.Length != st.ParentRank * Width || laneErr <= prevFeasErr || laneErr <= maxCeil)
                {
                    LiveState.AcceptJointFeasible(st.PrimeLane, laneCand, laneErr, out bool anyRecord, precheckedFeasible: true);
                    if (anyRecord)
                    {
                        st.StructWinner = laneCand;
                        st.StructErrors = laneErr;
                        activeStates[k] = st;
                        jobRetainedGain[k] = true;
                        if (laneErr < prevFeasErr)
                            jobErrorGain[k] = true;
                        var candSub = LiveState.Evaluate216(laneCand, st.P, st.PrimeLane.BasisInv);
                        if (candSub.DeficientBlocks == 0 && candSub.SpanDeficientBlocks == 0 &&
                            candSub.PairedDeficientBlocks == 0 && candSub.LocalRankSumDeficientBlocks == 0)
                        {
                            jobAll216Cleared[k] = true;
                        }
                        if (batch.BlockRecruitMode[k])
                        {
                            if (fromGpuPass) JointBlockRecruitPassGains++;
                            if (batch.MultiBlockRecruitMode[k] && batch.MultiBlockTargets?[k] is { Length: >= 2 } tSet)
                            {
                                int[] evalCand = rawCand;
                                int[] keptSet = batch.MultiBlockProtected?[k] ?? [];
                                if (tSet.All(tb => LiveState.BlockHasFullLocalSpan(evalCand, st.P, tb)) &&
                                    LiveState.BlocksAreExact(evalCand, st.P, keptSet))
                                {
                                    jobConfirmedMulti[k] = true;
                                    if (candSub.PairedDeficientBlocks == 0)
                                        jobPairedClearedMulti[k] = true;
                                }
                            }
                        }
                    }
                }
            }

            // Offer nonlinearly prepared / polished recruitment or witness-escaped starts directly whenever they already
            // fall within archive retention ceilings, even before (or if untouched by) linear GPU sweeps.
            foreach (int k in liveMap)
            {
                if (!batch.BlockRecruitMode[k] && !batch.WitnessEscaped[k]) continue;
                var st = activeStates[k];
                if (st.PrimeLane == null) continue;
                int[] srcParent = Array.ConvertAll(st.Parent.Factors, b => (int)b);
                int[] cmpParent = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k]
                    ? LiveState.UnapplyBasisFrame(srcParent, st.PrimeLane.BasisInv, st.P)
                    : srcParent;
                if (!st.X.AsSpan().SequenceEqual(cmpParent) && (st.Accept == null || st.Accept(st.X)))
                    TryOfferRecruitOrEscapedCandidate(k, st.X, -1, fromGpuPass: false);
            }

            bool anyBlockRecruit = false;
            foreach (int k in liveMap) if (batch.BlockRecruitMode[k]) { anyBlockRecruit = true; break; }
            int totalPasses = anyBlockRecruit ? 4 : 3;
            double totalMs = 0;
            for (int pass = 0; pass < totalPasses; pass++)
            {
                int[] passSlots = pass < 3
                    ? liveMap
                    : liveMap.Where(k => batch.BlockRecruitMode[k]).ToArray();
                int pCount = passSlots.Length;
                if (pCount == 0) break;

                if (pass > 0)
                {
                    for (int idx = 0; idx < pCount; idx++)
                    {
                        int k = passSlots[idx];
                        if (batch.ExactMode[k] && batch.ExactViable[k])
                        {
                            var st = activeStates[k];
                            if (LiveState.CanCloseAll216InOnePass(st.X, st.P, st.Starts, st.Axes, st.Blocks, out _))
                                JointExactRotatedPassViable++;
                        }
                    }
                }

                JointPrepared[] preps;
                if (pass == 0)
                {
                    preps = batch.Pass0Preps;
                }
                else
                {
                    preps = new JointPrepared[pCount];
                    int[] passSeeds = new int[pCount];
                    for (int idx = 0; idx < pCount; idx++)
                        passSeeds[idx] = activeStates[passSlots[idx]].Rng.Next();

                    int ComputeScoreCeiling(int k)
                    {
                        bool isLastForSlot = batch.BlockRecruitMode[k] ? pass == 3 : pass == 2;
                        if (!isLastForSlot) return int.MaxValue;
                        var st = activeStates[k];
                        int blockCeil = LiveState.BlockErrorCeiling(st.ParentRank);
                        int cleanCap = Math.Max(blockCeil, Math.Min(LiveState.CleanErrorCeiling(st.ParentRank), Math.Max(blockCeil, st.Parent.Errors - 1)));
                        if (batch.BlockRecruitMode[k])
                            return st.PrimeLane != null && (batch.ParentFourLawClean[k] || st.Parent.Errors > blockCeil) ? cleanCap : blockCeil;
                        if (st.PrimeLane == null) return Math.Max(0, st.Best - 1);
                        if (batch.ParentFourLawClean[k]) return cleanCap;
                        int feasCap = st.PrimeLane.FeasibleBest.Length == 0 ? blockCeil : Math.Max(st.PrimeLane.FeasibleErrors, LiveState.CrossErrorCeiling(st.ParentRank));
                        return Math.Max(st.Best - 1, feasCap);
                    }

                    if (pCount == 1)
                    {
                        int k = passSlots[0];
                        var st = activeStates[k];
                        preps[0] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[0], trials,
                            blocks: st.Blocks, accept: st.Accept, scoreCeiling: ComputeScoreCeiling(k));
                    }
                    else
                    {
                        Parallel.For(0, pCount, idx =>
                        {
                            int k = passSlots[idx];
                            var st = activeStates[k];
                            preps[idx] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[idx], trials,
                                blocks: st.Blocks, accept: st.Accept, scoreCeiling: ComputeScoreCeiling(k));
                        });
                    }
                }

                var solved = JointBatchStep(preps);
                JointSolves += pCount;
                for (int idx = 0; idx < pCount; idx++)
                {
                    int k = passSlots[idx];
                    var st = activeStates[k];
                    var res = solved[idx];
                    JointMs += res.Ms;
                    totalMs += res.Ms;
                    if (LowerGpu is { } budget) budget.JointMs[st.ParentRank - 40] += res.Ms;
                    bool acceptedProposal = !res.X.AsSpan().SequenceEqual(st.X);
                    st.X = res.X;
                    activeStates[k] = st;
                    if (res.Errors == 0)
                    {
                        int[] hitX = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k] && st.PrimeLane != null
                            ? LiveState.ApplyBasisFrame(st.X, st.PrimeLane.BasisInv, st.P)
                            : st.X;
                        int[] hit = hitX.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
                        return (hit, totalMs, st.P);
                    }
                    if (!batch.BlockRecruitMode[k] && res.Errors < st.Best)
                    {
                        st.Best = res.Errors;
                        st.Winner = st.X;
                        activeStates[k] = st;
                    }
                    if (st.PrimeLane != null && acceptedProposal)
                        TryOfferRecruitOrEscapedCandidate(k, res.X, res.Errors, fromGpuPass: true);
                    st = activeStates[k];
                    for (int i = 0; i < st.Axes.Length; i++) st.Axes[i] = (st.Axes[i] + 1) % 3;
                    activeStates[k] = st;
                }
            }

            // Preserve post-GPU residuals separately from post-LU residuals so both stages are measured independently.
            var postGpuStates = new int[jobs.Length][];
            var postGpuResiduals = new int[jobs.Length][];
            var postGpuErrCounts = new int[jobs.Length];
            var postGpuObs = new (bool Tested, bool Unobstructed)[jobs.Length];
            var luResults = new (bool Tried, bool Consistent, bool Improved, int[]? X, int Err)[jobs.Length];
            void PostProcessJob(int idx)
            {
                int k = liveMap[idx];
                var st = activeStates[k];
                int[] gpuX = st.X;
                int[] pRes = FieldResidual(gpuX, st.P);
                int pErr = pRes.Count(v => v != 0);
                postGpuStates[k] = gpuX;
                postGpuResiduals[k] = pRes;
                postGpuErrCounts[k] = pErr;

                bool zeroInv = pErr > 0 && HasZeroInvisibleResidual(gpuX, st.P, pRes);
                if (batch.MultiNonlinearApplied[k] && zeroInv && pErr <= Math.Max(64, st.Parent.Errors))
                {
                    bool unobs = !LiveState.GetJacobianObstructionWitness(gpuX, st.P, pRes).Obstructed;
                    postGpuObs[k] = (true, unobs);
                }

                bool wantLu = (batch.ExactMode[k] && batch.ExactDispatchedFirstPassViable[k] && pErr <= 64) ||
                    ((batch.ExactMode[k] || batch.MultiNonlinearApplied[k]) && pErr <= 36);
                if (wantLu && zeroInv)
                {
                    bool okLu = LiveState.TrySolveExactWindowLinearClosure(gpuX, st.P, st.Starts, st.Axes, st.Blocks,
                        st.Accept, out int[] luX, out int luErr, out bool linCons);
                    luResults[k] = (true, linCons, okLu, okLu ? luX : null, luErr);
                }
            }
            if (liveCount == 1) PostProcessJob(0);
            else Parallel.For(0, liveCount, PostProcessJob);

            static bool HasZeroInvisibleResidual(int[] x, int prime, int[] res)
            {
                int nProd = x.Length / Width;
                for (int u = 0; u < 4096; u++)
                {
                    if (Mod(res[u], prime) == 0) continue;
                    int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
                    bool has2 = false;
                    for (int t = 0; t < nProd; t++)
                    {
                        int bt = Width * t;
                        int cnt = (Mod(x[bt + i0], prime) != 0 ? 1 : 0) +
                            (Mod(x[bt + 16 + i1], prime) != 0 ? 1 : 0) +
                            (Mod(x[bt + 32 + i2], prime) != 0 ? 1 : 0);
                        if (cnt >= 2) { has2 = true; break; }
                    }
                    if (!has2) return false;
                }
                return true;
            }

            foreach (int k in liveMap)
            {
                var st = activeStates[k];
                int postGpuErr = postGpuErrCounts[k];
                int finalErr = postGpuErr;
                var lu = luResults[k];
                if (lu.Tried)
                {
                    JointExactLuTried++;
                    if (lu.Consistent) JointExactLuConsistent++;
                    if (lu.Improved && lu.X != null)
                    {
                        if (lu.Err == 0)
                        {
                            JointExactLuClosures++;
                            int[] hitX = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k] && st.PrimeLane != null
                                ? LiveState.ApplyBasisFrame(lu.X, st.PrimeLane.BasisInv, st.P)
                                : lu.X;
                            int[] hit = hitX.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
                            return (hit, totalMs, st.P);
                        }
                        JointExactLuDrops++;
                        finalErr = lu.Err;
                        st.X = lu.X;
                        if (!batch.BlockRecruitMode[k] && lu.Err < st.Best)
                        {
                            st.Best = lu.Err;
                            st.Winner = lu.X;
                        }
                        activeStates[k] = st;
                        if (st.PrimeLane != null)
                            TryOfferRecruitOrEscapedCandidate(k, lu.X, lu.Err, fromGpuPass: true);
                        st = activeStates[k];
                    }
                }

                if (postGpuErr < preCudaErrors[k])
                    JointPrepRecoveries++;

                if (batch.MultiNonlinearApplied[k] && batch.MultiBaseWitnesses[k] is { Length: > 0 } baseW)
                {
                    JointMultiWitnessesAfterGpu += LiveState.CountAnnihilatedWitnesses(baseW, postGpuResiduals[k], st.P);
                    if (postGpuObs[k].Tested)
                    {
                        JointMultiPostGpuObstructionTested++;
                        if (postGpuObs[k].Unobstructed)
                            JointMultiPostGpuUnobstructed++;
                    }
                }

                if (st.PrimeLane != null)
                {
                    int blockCeil = LiveState.BlockErrorCeiling(st.ParentRank);
                    if (finalErr > blockCeil)
                        JointAboveCeilingAfterCuda++;
                    else if (preCudaErrors[k] > blockCeil)
                        JointReturnedBelowCeiling++;

                    if (!jobRetainedGain[k] && st.Parent.Errors > blockCeil && st.PrimeLane.CleanExploreBudget > 0)
                        st.PrimeLane.CleanExploreBudget--;
                }

                bool beatOriginalParent = jobParentErrorDrop[k] || (st.Winner != null && st.Best < st.Parent.Errors);
                if (beatOriginalParent)
                {
                    JointParentErrorDrops++;
                    if (st.ParentRank is >= 40 and <= 47)
                        RankJointParentDrops[st.ParentRank - 40]++;
                }
                if (jobRetainedGain[k])
                {
                    JointRetainedArchiveGains++;
                    if (st.ParentRank is >= 40 and <= 47)
                        RankJointRetainedGains[st.ParentRank - 40]++;
                }

                if (st.PrimeLane != null && jobRetainedGain[k])
                {
                    st.PrimeLane.RecentJointGains++;
                    st.PrimeLane.StagnantJointStreak = 0;
                    if (jobAll216Cleared[k]) JointAll216ClearedGains++;
                    if (batch.BlockRecruitMode[k])
                    {
                        JointBlockRecruitGains++;
                        st.PrimeLane.BlockRecruitGains++;
                        if (jobErrorGain[k]) JointBlockRecruitErrorGains++;
                        if (jobParentErrorDrop[k]) JointBlockRecruitParentErrorDrops++;
                        if (batch.MultiBlockRecruitMode[k])
                        {
                            JointMultiBlockRecruitGains++;
                            st.PrimeLane.MultiBlockRecruitGains++;
                            if (jobConfirmedMulti[k]) JointMultiBlockConfirmedGains++;
                            if (jobPairedClearedMulti[k]) JointMultiBlockPairedClearedGains++;
                        }
                    }
                }
                int target = jobs[k].Target;
                if (target >= 0)
                {
                    var lane = Targets[target];
                    Targets[target] = lane with
                    {
                        Solves = lane.Solves + 3,
                        Leader = st.Winner != null && st.Best < lane.Leader.Errors
                            ? Inspect(Pack(st.Winner), st.Best, [], st.P)
                            : lane.Leader
                    };
                }
                if (st.Winner != null)
                {
                    JointGains++;
                    if (st.P == 7 && st.ParentRank >= 46)
                    {
                        int island = Array.IndexOf(Pool(st.P, st.ParentRank).Starts, st.Parent);
                        if (island >= 0) ReturnStart(island, st.Winner, st.Best);
                        Seed(st.Winner, st.P);
                    }
                }
                else if (st.StructWinner != null)
                {
                    JointGains++;
                    JointStructGains++;
                    if (st.P == 7 && st.ParentRank >= 46 && st.StructErrors <= 36)
                        Seed(st.StructWinner, st.P);
                }
            }
            return (null, totalMs, jobs[liveMap[0]].P);
        }
    }
}
