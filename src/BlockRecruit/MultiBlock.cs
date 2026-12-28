using System.Numerics;

internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        // Simultaneous multi-block nonlinear reconstruction & exact-block-preserving intersecting repair:
        // recruits shared outside donors across 2-3 intersecting defective <2, 2, 2> blocks (and actively melts
        // frozen partial-identity cores when detected) while protecting already-exact <2, 2, 2> blocks.
        internal static bool TryCreateMultiBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed,
            out int[] workX, out int[] targetBlocks, out int[] protectedExactBlocks,
            out bool unappliedFrame, out ulong recruitedMask, out int[] windowIds)
        {
            var rng = new Random(seed);
            int[] res0 = FieldResidual(sourceX, p);
            var sub = Evaluate216(sourceX, p, basisInv48, res0);
            int n0 = sourceX.Length / Width;
            if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
            {
                bool cleanOrig = basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48) && (seed & 3) == 0;
                int[] cleanBase = cleanOrig ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
                int[]? cleanBasis = cleanOrig ? null : basisInv48;
                int initCleanErr = (cleanOrig ? FieldResidual(cleanBase, p) : res0).Count(v => v != 0);
                bool movedClean = TryCompensatedCleanSwapPolish(cleanBase, p, cleanBasis, maxSteps: 28, rng, out int[] swappedClean);
                int swappedErr = movedClean ? FieldResidual(swappedClean, p).Count(v => v != 0) : initCleanErr;
                int[] nlWin = [];
                // Preserve strict 0/0/0/0 error reductions from compensated polish immediately instead of overwriting
                // them with an uphill nonlinear step; when at a swap plateau, alternate 50/50 between unperturbed
                // 4-pass 24-product 0/0/0/0-guarded CUDA descent and low-collateral 2-4 product nonlinear witness repair.
                if (swappedErr >= initCleanErr && (seed & 1) == 1 &&
                    TryMultiProductNonlinearRepair(movedClean ? swappedClean : cleanBase, p, cleanBasis, [], rng,
                        out int[] nlClean, out _, out nlWin, out _, out _))
                {
                    swappedClean = nlClean;
                    movedClean = true;
                }
                int[] outClean = movedClean ? swappedClean : cleanBase;
                if (nlWin.Length == 0)
                {
                    int[] cRes = FieldResidual(outClean, p);
                    int wClean = Math.Min(24, n0);
                    nlWin = SelectQuotientWindow(outClean, cRes, p, wClean, rng, out _);
                }
                workX = outClean;
                targetBlocks = [0, 215];
                protectedExactBlocks = [];
                unappliedFrame = cleanOrig;
                recruitedMask = 0;
                windowIds = nlWin;
                return nlWin.Length > 0;
            }

            // Simultaneous 4-criterion lower-rank structural optimizer (activity + 4D span + 16D paired rank + >=8 local rank sums):
            // allows lower ranks (40..45) to improve all four local laws jointly in a private buffer with compensated 2-coordinate swaps.
            if (n0 <= 45 && (seed & 1) == 1 &&
                (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48)) &&
                TrySimultaneousFourLawGrowAndSwap(sourceX, p, basisInv48, maxGrowSteps: 28, maxSwapSteps: 24, rng,
                    out int[] jointFourX, out ulong jointEditMask))
            {
                int[] jfRes = FieldResidual(jointFourX, p);
                int jfWinW = Math.Min(24, n0);
                int[] jfQuot = SelectQuotientWindow(jointFourX, jfRes, p, jfWinW, rng, out _);
                var jfSet = new HashSet<int>(jfWinW);
                for (ulong b = jointEditMask; b != 0 && jfSet.Count < Math.Min(12, jfWinW); b &= b - 1)
                    jfSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in jfQuot)
                {
                    if (jfSet.Count >= jfWinW) break;
                    jfSet.Add(t);
                }
                for (int t = 0; t < n0 && jfSet.Count < jfWinW; t++) jfSet.Add(t);
                int pBlk = sub.DeficientBlocks > 0 ? Math.Max(0, sub.WorstBlock) : Math.Max(0, sub.WorstSpanBlock);
                int sBlk = (pBlk + 1) % 216;
                workX = jointFourX;
                targetBlocks = [pBlk, sBlk];
                protectedExactBlocks = [];
                unappliedFrame = false;
                recruitedMask = 0;
                windowIds = [.. jfSet];
                return true;
            }

            bool wantOrig = (sub.DeficientBlocks > 0 ? sub.WorstFromOriginalFrame : sub.WorstSpanFromOriginalFrame) &&
                basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48);
            unappliedFrame = wantOrig;
            int[] baseX = wantOrig ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
            int[] baseRes = wantOrig ? FieldResidual(baseX, p) : res0;
            if (wantOrig)
                sub = Evaluate216SingleFrame(baseX, baseRes, fromOriginalFrame: false, p: p);

            int n = baseX.Length / Width;
            int primaryBlock = sub.DeficientBlocks > 0 ? sub.WorstBlock : sub.WorstSpanBlock;
            if (primaryBlock < 0) primaryBlock = 0;
            var (pm0, pm1, pm2) = BlockMaskTriples216[primaryBlock];

            // Partition all 216 blocks into exact blocks and defective blocks, finding defective neighbors sharing >=1 leg submatrix
            // (or coordinate overlap / fallback defective blocks when >= 2 defective blocks exist).
            var exactList = new List<int>(64);
            var defectiveNeighbors = new List<(int BlockId, int SharedSubmatrices, int SharedCoords, int DeficitScore)>(64);
            var activeMasks216 = new ulong[216];
            Span<int> invLocal = stackalloc int[p];
            for (int v = 1; v < p; v++) invLocal[v] = Reciprocal(v, p);
            Span<int> actBuf = stackalloc int[64];
            Span<int> pairBuf = stackalloc int[16 * 64];

            for (int b = 0; b < 216; b++)
            {
                var bc = BlockCoords216[b];
                ulong act = 0;
                int ac = 0;
                for (int t = 0; t < n; t++)
                {
                    bool ok = true;
                    for (int a = 0; a < 3; a++)
                    {
                        int off = Width * t + 16 * a;
                        if (baseX[off + bc[a][0]] == 0 && baseX[off + bc[a][1]] == 0 &&
                            baseX[off + bc[a][2]] == 0 && baseX[off + bc[a][3]] == 0)
                        { ok = false; break; }
                    }
                    if (ok) { act |= 1UL << t; actBuf[ac++] = t; }
                }
                activeMasks216[b] = act;

                bool isExact = true;
                for (int i0 = 0; i0 < 4 && isExact; i0++)
                    for (int i1 = 0; i1 < 4 && isExact; i1++)
                        for (int i2 = 0; i2 < 4; i2++)
                            if (baseRes[(bc[0][i0] << 8) | (bc[1][i1] << 4) | bc[2][i2]] != 0) { isExact = false; break; }
                if (isExact)
                {
                    exactList.Add(b);
                    continue;
                }
                if (b == primaryBlock) continue;
                int cnt = ac;
                bool spanOk = cnt >= 7 && BlockHasFullLocalSpan(baseX, p, b);
                bool pairedOk = cnt >= 7;
                if (pairedOk)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                        var cb = bc[bAx];
                        var cc = bc[cAx];
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int offB = Width * actBuf[idx] + 16 * bAx;
                            int offC = Width * actBuf[idx] + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(baseX[offB + cb[j]], p);
                                int rBase = (4 * j) * ac + idx;
                                pairBuf[rBase] = bv * Mod(baseX[offC + cc[0]], p) % p;
                                pairBuf[rBase + ac] = bv * Mod(baseX[offC + cc[1]], p) % p;
                                pairBuf[rBase + 2 * ac] = bv * Mod(baseX[offC + cc[2]], p) % p;
                                pairBuf[rBase + 3 * ac] = bv * Mod(baseX[offC + cc[3]], p) % p;
                            }
                        }
                        if (PairedRankCap7WithCoLoops(pairBuf.Slice(0, 16 * ac), ac, p, invLocal, actBuf.Slice(0, ac), out _) < 7)
                        {
                            pairedOk = false;
                            break;
                        }
                    }
                }
                bool rankSumOk = cnt >= 7;
                if (rankSumOk)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = bc[a];
                        int sigma = 0;
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int off = Width * actBuf[idx] + 16 * a;
                            int det2 = (Mod(baseX[off + ca[0]], p) * Mod(baseX[off + ca[3]], p) -
                                Mod(baseX[off + ca[1]], p) * Mod(baseX[off + ca[2]], p)) % p;
                            sigma += det2 == 0 ? 1 : 2;
                        }
                        if (sigma < 8) { rankSumOk = false; break; }
                    }
                }
                if (cnt < 7 || !spanOk || !pairedOk || !rankSumOk)
                {
                    var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                    int sharedSub = (bm0 == pm0 ? 1 : 0) + (bm1 == pm1 ? 1 : 0) + (bm2 == pm2 ? 1 : 0);
                    int sharedCoord = BitOperations.PopCount((uint)(SubmatrixMasks36[bm0] & SubmatrixMasks36[pm0])) +
                        BitOperations.PopCount((uint)(SubmatrixMasks36[bm1] & SubmatrixMasks36[pm1])) +
                        BitOperations.PopCount((uint)(SubmatrixMasks36[bm2] & SubmatrixMasks36[pm2]));
                    int defScore = 16 * Math.Max(0, 7 - cnt) + (spanOk ? 0 : 6) + (pairedOk ? 0 : 3) + (rankSumOk ? 0 : 2);
                    defectiveNeighbors.Add((b, sharedSub, sharedCoord, defScore));
                }
            }

            // When only 1 block remains defective solely on paired-rank or local-rank-sum (all 216 blocks pass activity & span),
            // pair primaryBlock with an intersecting inexact neighbor so multi-block paired/rank-sum repair can still run.
            if (defectiveNeighbors.Count == 0 && sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0)
            {
                for (int b = 0; b < 216; b++)
                {
                    if (b == primaryBlock || exactList.Contains(b)) continue;
                    var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                    int sharedSub = (bm0 == pm0 ? 1 : 0) + (bm1 == pm1 ? 1 : 0) + (bm2 == pm2 ? 1 : 0);
                    if (sharedSub > 0)
                    {
                        defectiveNeighbors.Add((b, sharedSub, 4 * sharedSub, 1));
                        break;
                    }
                }
            }

            // Genuinely multi-block mode requires at least 2 defective blocks; single-defective-block candidates route to single-block recruitment.
            if (defectiveNeighbors.Count == 0)
            {
                workX = sourceX;
                targetBlocks = [];
                protectedExactBlocks = [];
                unappliedFrame = false;
                recruitedMask = 0;
                windowIds = [];
                return false;
            }

            var orderedNeighbors = defectiveNeighbors
                .OrderByDescending(x => x.SharedSubmatrices)
                .ThenByDescending(x => x.SharedCoords)
                .ThenByDescending(x => x.DeficitScore + rng.Next(5))
                .ToList();

            var keptExact = new List<int>(8);
            void CollectDisjointExact(List<int> targets)
            {
                keptExact.Clear();
                ushort m0 = 0, m1 = 0, m2 = 0;
                foreach (int tb in targets)
                {
                    var (tm0, tm1, tm2) = BlockMaskTriples216[tb];
                    m0 |= SubmatrixMasks36[tm0];
                    m1 |= SubmatrixMasks36[tm1];
                    m2 |= SubmatrixMasks36[tm2];
                }
                foreach (int eb in exactList)
                {
                    var (em0, em1, em2) = BlockMaskTriples216[eb];
                    if ((SubmatrixMasks36[em0] & m0) == 0 &&
                        (SubmatrixMasks36[em1] & m1) == 0 &&
                        (SubmatrixMasks36[em2] & m2) == 0)
                    {
                        keptExact.Add(eb);
                        if (keptExact.Count >= 4) break;
                    }
                }
            }

            // Pick 2 to 3 intersecting defective targets; when the parent already has exact <2,2,2> blocks,
            // avoid adding a 3rd target (or conflicting 2nd target) whose submatrix union leaves zero disjoint exact blocks.
            var chosenTargets = new List<int>(3) { primaryBlock };
            foreach (var nb in orderedNeighbors.Take(2))
                chosenTargets.Add(nb.BlockId);
            CollectDisjointExact(chosenTargets);
            if (exactList.Count > 0 && keptExact.Count == 0)
            {
                if (chosenTargets.Count == 3)
                {
                    chosenTargets.RemoveAt(2);
                    CollectDisjointExact(chosenTargets);
                }
                if (keptExact.Count == 0)
                {
                    foreach (var nb in orderedNeighbors)
                    {
                        chosenTargets.Clear();
                        chosenTargets.Add(primaryBlock);
                        chosenTargets.Add(nb.BlockId);
                        CollectDisjointExact(chosenTargets);
                        if (keptExact.Count > 0) break;
                    }
                    if (keptExact.Count == 0)
                    {
                        chosenTargets.Clear();
                        chosenTargets.Add(primaryBlock);
                        chosenTargets.Add(orderedNeighbors[0].BlockId);
                    }
                }
            }

            int[] exactTouch = new int[n];
            foreach (int eb in exactList)
                for (ulong bits = activeMasks216[eb]; bits != 0; bits &= bits - 1)
                    exactTouch[BitOperations.TrailingZeroCount(bits)]++;

            // Prioritize frozen-core products if stuck on a 42-product partial-identity core, while minimizing exact-block disruption.
            var (frozenCore, frozenNeed) = DetectPartialAncestorConstraint(baseX, p, null);
            int[] y = baseX.ToArray();
            ulong teamMask = 0;
            Span<int> missCoords = stackalloc int[4];

            foreach (int tb in chosenTargets)
            {
                var coords = BlockCoords216[tb];
                ulong curAct = 0;
                for (int t = 0; t < n; t++)
                {
                    bool ok = true;
                    for (int a = 0; a < 3; a++)
                    {
                        int off = Width * t + 16 * a;
                        if (y[off + coords[a][0]] == 0 && y[off + coords[a][1]] == 0 &&
                            y[off + coords[a][2]] == 0 && y[off + coords[a][3]] == 0)
                        { ok = false; break; }
                    }
                    if (ok) curAct |= 1UL << t;
                }

                int deficit = Math.Max(0, 7 - BitOperations.PopCount(curAct));
                int[] donorOrder = Enumerable.Range(0, n)
                    .Where(t => ((curAct >> t) & 1UL) == 0)
                    .OrderByDescending(t =>
                    {
                        int legsOnTb = 0;
                        for (int a = 0; a < 3; a++)
                        {
                            int off = Width * t + 16 * a;
                            if (y[off + coords[a][0]] != 0 || y[off + coords[a][1]] != 0 ||
                                y[off + coords[a][2]] != 0 || y[off + coords[a][3]] != 0)
                                legsOnTb++;
                        }
                        int coreBonus = frozenNeed > 0 && ((frozenCore >> t) & 1UL) != 0 ? 18 : 0;
                        int sharedTeamBonus = ((teamMask >> t) & 1UL) != 0 ? 14 : 0;
                        return 12 * legsOnTb + coreBonus + sharedTeamBonus - 6 * exactTouch[t] + rng.Next(9);
                    })
                    .ToArray();

                int recruited = 0;
                for (int di = 0; di < donorOrder.Length && recruited < deficit; di++)
                {
                    int t = donorOrder[di];
                    for (int a = 0; a < 3; a++)
                    {
                        int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                        int off = Width * t + 16 * a;
                        bool hasLeg = y[off + coords[a][0]] != 0 || y[off + coords[a][1]] != 0 ||
                            y[off + coords[a][2]] != 0 || y[off + coords[a][3]] != 0;
                        if (!hasLeg)
                        {
                            int cOpen = mCnt > 0 ? missCoords[0] : coords[a][rng.Next(4)];
                            y[off + cOpen] = rng.Next(1, p);
                            int cDiag = coords[a][(Array.IndexOf(coords[a], cOpen) ^ 3) & 3];
                            if (rng.Next(2) == 0) y[off + cDiag] = rng.Next(1, p);
                        }
                    }
                    curAct |= 1UL << t;
                    teamMask |= 1UL << t;
                    recruited++;
                }

                // Restore full 4D local span across all 3 legs of tb.
                for (int a = 0; a < 3; a++)
                {
                    int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                    for (int mi = 0; mi < mCnt; mi++)
                    {
                        int cMiss = missCoords[mi];
                        int chosen = donorOrder.FirstOrDefault(t => ((teamMask >> t) & 1UL) == 0, -1);
                        if (chosen < 0)
                        {
                            // Fall back to least-exact-touching active product on tb.
                            int bestAct = -1, bestEt = int.MaxValue;
                            for (ulong bits = curAct; bits != 0; bits &= bits - 1)
                            {
                                int candT = BitOperations.TrailingZeroCount(bits);
                                if (exactTouch[candT] < bestEt) { bestEt = exactTouch[candT]; bestAct = candT; }
                            }
                            chosen = bestAct;
                        }
                        if (chosen < 0) break;
                        y[Width * chosen + 16 * a + cMiss] = rng.Next(1, p);
                        for (int oa = 0; oa < 3; oa++)
                        {
                            if (oa == a) continue;
                            int off = Width * chosen + 16 * oa;
                            if (y[off + coords[oa][0]] == 0 && y[off + coords[oa][1]] == 0 &&
                                y[off + coords[oa][2]] == 0 && y[off + coords[oa][3]] == 0)
                            {
                                y[off + coords[oa][rng.Next(4)]] = rng.Next(1, p);
                            }
                        }
                        curAct |= 1UL << chosen;
                        teamMask |= 1UL << chosen;
                    }
                }
                teamMask |= curAct;
            }

            // Re-verify all chosenTargets simultaneously: if modifying a shared submatrix on a later target
            // collapsed an earlier target's 4D leg span, restore the missing basis vector on a product not needed
            // as a sole pivot on the other target blocks (never touching keptExact coordinates, which are disjoint).
            int[] targetArr = [.. chosenTargets];
            int[] keptArr = [.. keptExact];

            // Fast path for candidates already passing all 216 activity and 4D span checks (such as the R46 span-passing frontier):
            // directly open zero coordinates reducing deficient 16D paired-column ranks and >=8 local 2x2 matrix-rank sums
            // in a private working buffer (allowing temporary residual excursions above BlockErrorCeiling before constrained descent),
            // optionally followed by a coupled 2-leg Jacobian-witness escape, while keeping target blocks unlocked for GPU sweeps.
            if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0)
            {
                int[]? evalBasis = wantOrig ? null : basisInv48;
                bool enforceSums = (seed & 3) != 0 || sub.PairedDeficientBlocks == 0;
                bool openedAny = TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, keptArr, enforceSums,
                    maxOpenSteps: 20, maxPolishSteps: 36, rng, out int[] yPaired, out ulong editedProds);
                if (!openedAny && keptArr.Length > 0)
                {
                    // Retry without exact-block locks and filter keptArr afterward if disjoint locks blocked every opening.
                    openedAny = TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, [], enforceSums,
                        maxOpenSteps: 20, maxPolishSteps: 36, rng, out yPaired, out editedProds);
                    if (openedAny)
                        keptArr = keptArr.Where(eb => BlocksAreExact(yPaired, p, [eb])).ToArray();
                }
                if ((seed & 1) == 1 || !openedAny)
                {
                    if (TryMultiProductNonlinearRepair(openedAny ? yPaired : baseX, p, evalBasis, keptArr, rng,
                        out int[] yMultiNl, out ulong nlProds, out _, out _, out _))
                    {
                        yPaired = yMultiNl;
                        editedProds |= nlProds;
                        openedAny = true;
                    }
                    else if (TryApplyWitnessCoupledEscape(openedAny ? yPaired : baseX, p, evalBasis, keptArr, rng,
                        out int[] yEsc, out int escProd))
                    {
                        yPaired = yEsc;
                        editedProds |= 1UL << escProd;
                        openedAny = true;
                    }
                }
                if (openedAny)
                {
                    var postSub = Evaluate216(yPaired, p, evalBasis);
                    if (postSub.DeficientBlocks == 0 && postSub.SpanDeficientBlocks == 0 &&
                        postSub.PairedDeficientBlocks == 0 && postSub.LocalRankSumDeficientBlocks == 0 &&
                        TryCompensatedCleanSwapPolish(yPaired, p, evalBasis, maxSteps: 20, rng, out int[] ySwapped))
                    {
                        yPaired = ySwapped;
                    }
                }
                if (!openedAny || yPaired.AsSpan().SequenceEqual(baseX))
                {
                    workX = sourceX;
                    targetBlocks = [];
                    protectedExactBlocks = [];
                    unappliedFrame = false;
                    recruitedMask = 0;
                    windowIds = [];
                    return false;
                }
                if (keptArr.Length > 0 && !BlocksAreExact(yPaired, p, keptArr))
                    keptArr = keptArr.Where(eb => BlocksAreExact(yPaired, p, [eb])).ToArray();

                int[] pairSpillRes = FieldResidual(yPaired, p);
                int pairWinW = Math.Min(24, n);
                int[] pairQuotWin = SelectQuotientWindow(yPaired, pairSpillRes, p, pairWinW, rng, out _);
                var pairWinSet = new HashSet<int>(pairWinW);
                for (ulong b = editedProds; b != 0 && pairWinSet.Count < Math.Min(14, pairWinW); b &= b - 1)
                    pairWinSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in pairQuotWin)
                {
                    if (pairWinSet.Count >= pairWinW) break;
                    pairWinSet.Add(t);
                }
                for (int t = 0; t < n && pairWinSet.Count < pairWinW; t++) pairWinSet.Add(t);

                workX = yPaired;
                targetBlocks = targetArr;
                protectedExactBlocks = keptArr;
                recruitedMask = 0; // Lock only protectedExactBlocks so GPU linear sweeps can optimize target-block entries.
                windowIds = [.. pairWinSet];
                return true;
            }

            RestoreRankSumsOutsideBlocks(y, p, targetArr, keptArr, teamMask, rng);
            Span<int> tbActProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> oProds = stackalloc int[64];
            for (int pass = 0; pass < 3; pass++)
            {
                bool allTargetsFull = true;
                foreach (int tb in targetArr)
                {
                    if (BlockHasFullLocalSpan(y, p, tb)) continue;
                    allTargetsFull = false;
                    var coords = BlockCoords216[tb];
                    ulong curAct = 0;
                    int tbAc = 0;
                    for (int t = 0; t < n; t++)
                    {
                        bool ok = true;
                        for (int a = 0; a < 3; a++)
                        {
                            int off = Width * t + 16 * a;
                            if (y[off + coords[a][0]] == 0 && y[off + coords[a][1]] == 0 &&
                                y[off + coords[a][2]] == 0 && y[off + coords[a][3]] == 0)
                            { ok = false; break; }
                        }
                        if (ok) { curAct |= 1UL << t; tbActProds[tbAc++] = t; }
                    }
                    for (int a = 0; a < 3; a++)
                    {
                        int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                        if (mCnt == 0) continue;
                        ulong coLoopsUnion = 0;
                        foreach (int otherTb in targetArr)
                        {
                            var oca = BlockCoords216[otherTb][a];
                            int oAc = 0;
                            for (int t = 0; t < n; t++)
                            {
                                bool ok = true;
                                for (int oa = 0; oa < 3; oa++)
                                {
                                    int off = Width * t + 16 * oa;
                                    var ocb = BlockCoords216[otherTb][oa];
                                    if (y[off + ocb[0]] == 0 && y[off + ocb[1]] == 0 &&
                                        y[off + ocb[2]] == 0 && y[off + ocb[3]] == 0)
                                    { ok = false; break; }
                                }
                                if (ok) oProds[oAc++] = t;
                            }
                            if (oAc == 0) continue;
                            for (int idx = 0; idx < oAc; idx++)
                            {
                                int off = Width * oProds[idx] + 16 * a;
                                legMat[idx] = Mod(y[off + oca[0]], p);
                                legMat[oAc + idx] = Mod(y[off + oca[1]], p);
                                legMat[2 * oAc + idx] = Mod(y[off + oca[2]], p);
                                legMat[3 * oAc + idx] = Mod(y[off + oca[3]], p);
                            }
                            Rank4WithCoLoops(legMat.Slice(0, 4 * oAc), oAc, p, invLocal, oProds.Slice(0, oAc), out ulong cl);
                            coLoopsUnion |= cl;
                        }
                        for (int mi = 0; mi < mCnt; mi++)
                        {
                            int cMiss = missCoords[mi];
                            ulong safeAct = curAct & ~coLoopsUnion;
                            ulong safeOut = (~curAct & ((1UL << n) - 1)) & ~coLoopsUnion;
                            ulong pool = safeAct != 0 ? safeAct : safeOut != 0 ? safeOut : (~coLoopsUnion & ((1UL << n) - 1));
                            if (pool == 0) break;
                            int chosen = BitOperations.TrailingZeroCount(pool);
                            y[Width * chosen + 16 * a + cMiss] = (y[Width * chosen + 16 * a + cMiss] + 1) % p;
                            if (y[Width * chosen + 16 * a + cMiss] == 0) y[Width * chosen + 16 * a + cMiss] = 1;
                            for (int oa = 0; oa < 3; oa++)
                            {
                                if (oa == a) continue;
                                int off = Width * chosen + 16 * oa;
                                if (y[off + coords[oa][0]] == 0 && y[off + coords[oa][1]] == 0 &&
                                    y[off + coords[oa][2]] == 0 && y[off + coords[oa][3]] == 0)
                                    y[off + coords[oa][0]] = 1;
                            }
                            curAct |= 1UL << chosen;
                            teamMask |= 1UL << chosen;
                            coLoopsUnion |= 1UL << chosen;
                        }
                    }
                }
                if (allTargetsFull) break;
            }

            if (!FullFeasible(y, p))
                RestoreRankSumsOutsideBlocks(y, p, targetArr, keptArr, teamMask, rng);
            if (!targetArr.All(tb => ActiveProductsOnBlock(y, tb) >= 7 && BlockHasFullLocalSpan(y, p, tb)))
            {
                workX = sourceX;
                targetBlocks = [];
                protectedExactBlocks = [];
                unappliedFrame = false;
                recruitedMask = 0;
                windowIds = [];
                return false;
            }
            if (keptArr.Length > 0 && !BlocksAreExact(y, p, keptArr))
                keptArr = keptArr.Where(eb => BlocksAreExact(y, p, [eb])).ToArray();

            int[] spillRes = FieldResidual(y, p);
            int winWidth = Math.Min(24, n);
            int[] quotWin = SelectQuotientWindow(y, spillRes, p, winWidth, rng, out _);
            var winSet = new HashSet<int>(winWidth);
            for (ulong b = teamMask; b != 0 && winSet.Count < Math.Min(16, winWidth); b &= b - 1)
                winSet.Add(BitOperations.TrailingZeroCount(b));
            if (frozenNeed > 0)
            {
                for (ulong b = frozenCore & ~teamMask; b != 0 && winSet.Count < Math.Min(18, winWidth); b &= b - 1)
                {
                    int t = BitOperations.TrailingZeroCount(b);
                    if (rng.Next(3) == 0) winSet.Add(t);
                }
            }
            foreach (int t in quotWin)
            {
                if (winSet.Count >= winWidth) break;
                winSet.Add(t);
            }
            for (int t = 0; t < n && winSet.Count < winWidth; t++) winSet.Add(t);

            workX = y;
            targetBlocks = targetArr;
            protectedExactBlocks = keptArr;
            recruitedMask = teamMask;
            windowIds = [.. winSet];
            return true;
        }
    }
}
