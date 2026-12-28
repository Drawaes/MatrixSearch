using System.Numerics;

internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        internal enum NonlinearRepairOutcome
        {
            Failed = 0,
            StrictFullCover = 1,
            PartialExploratory = 2,
        }

        internal readonly record struct NonlinearCoverageMetrics(
            int InvisibleErrors,
            int ColdErrors,
            int SelectedSupportCovered,
            int ActualContribCovered,
            int ExactCoeffCleared,
            int HomogeneousQuiet = 0,
            HomogeneousCheck FullCheck = default,
            bool AdaptiveTried = false,
            bool AdaptiveKept = false);

        internal static int TargetNonlinearProductWidth(int rank, int coverMin, Random rng, bool initClean = false, bool allowPartialCover = false)
        {
            if (initClean && coverMin == 0)
                return Math.Clamp(2 + rng.Next(3), 2, Math.Min(rank, 4));
            int band = rank >= 46
                ? 2 + rng.Next(3)
                : rank == 45
                    ? 3 + rng.Next(3)
                    : rank >= 42
                        ? 4 + rng.Next(3)
                        : 6 + rng.Next(3);
            int maxCap = allowPartialCover
                ? Math.Max(2, Math.Min(rank - 10, 8))
                : Math.Max(2, Math.Min(rank - 8, 16));
            return Math.Clamp(Math.Max(band, coverMin), 2, maxCap);
        }

        internal static int TargetLinearHelperWidth(int rank, Random rng) =>
            Math.Min(rank, rank >= 45 ? 12 + 4 * rng.Next(3) : 16 + 4 * rng.Next(3));

        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds,
            out int witnessesCleared, out bool stillObstructed) =>
            TryMultiProductNonlinearRepair(baseX, p, evalBasis, lockedExactBlocks, rng,
                out escapedX, out nonlinearMask, out helperWindowIds, out _,
                out _, out witnessesCleared, out stillObstructed, out _,
                out _, out _, strictSingleLegHelpers: true, allowPartialCover: false);

        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds, out int[] helperAxes,
            out int beforeHelperWitnessesCleared, out int witnessesCleared, out bool stillObstructed,
            out (int Cell, int Weight)[][] baseWitnesses, bool strictSingleLegHelpers = true) =>
            TryMultiProductNonlinearRepair(baseX, p, evalBasis, lockedExactBlocks, rng,
                out escapedX, out nonlinearMask, out helperWindowIds, out helperAxes,
                out beforeHelperWitnessesCleared, out witnessesCleared, out stillObstructed,
                out baseWitnesses, out _, out _, strictSingleLegHelpers, allowPartialCover: !strictSingleLegHelpers);

        // Simultaneous coordinate-aware multi-product two-leg nonlinear repair across distinct support-cover-selected products:
        // partitions original invisible residual cells across chosen cover slots, tests both non-fixed leg orientations per slot,
        // selects compatible spill-minimizing multi-coordinate first-leg deltas so every assigned invisible cell is genuinely
        // activated on all three legs, solves W^T (R(x) - sum_{t in S_2} Delta A_t x Delta B_t x C_t) = 0 (mod p) jointly while
        // setting free required second-leg coordinates to exact invisible-cell cancelling values, projects first-order collateral
        // on disjoint single-leg helpers S_1 (S_1 \cap S_2 = empty), and distinguishes StrictFullCover from PartialExploratory.
        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds, out int[] helperAxes,
            out int beforeHelperWitnessesCleared, out int witnessesCleared, out bool stillObstructed,
            out (int Cell, int Weight)[][] baseWitnesses, out NonlinearRepairOutcome outcome,
            out NonlinearCoverageMetrics coverageMetrics, bool strictSingleLegHelpers = true, bool allowPartialCover = false)
        {
            escapedX = baseX;
            nonlinearMask = 0;
            helperWindowIds = [];
            helperAxes = [];
            beforeHelperWitnessesCleared = 0;
            witnessesCleared = 0;
            stillObstructed = true;
            baseWitnesses = [];
            outcome = NonlinearRepairOutcome.Failed;
            coverageMetrics = default;
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0) return false;

            int n = baseX.Length / Width;
            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            for (int ei = 0; ei < lockedExactBlocks.Length; ei++)
            {
                int eb = lockedExactBlocks[ei];
                if ((uint)eb >= 216) continue;
                var ebc = BlockCoords216[eb];
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 4; h++)
                        lockedCol48[16 * a + ebc[a][h]] = true;
            }

            int[] res = FieldResidual(baseX, p);
            var mw = GetMultiWitnessObstructionBasis(baseX, p, maxWitnesses: 20, res);
            int m = mw.Witnesses.Length;
            baseWitnesses = mw.Witnesses;
            if (mw.NormalWeight == 0 || m == 0)
            {
                stillObstructed = false;
                return false;
            }

            var initSub = Evaluate216(baseX, p, evalBasis, res);
            bool initClean = initSub.DeficientBlocks == 0 && initSub.SpanDeficientBlocks == 0 &&
                initSub.PairedDeficientBlocks == 0 && initSub.LocalRankSumDeficientBlocks == 0;
            var initCover = ComputeNonlinearSupportCover(baseX, p, res);
            int[] invCells = initCover.InvisibleCells ?? [];
            int invCount = invCells.Length;
            coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, 0, 0, 0);

            // By Proposition 1(2), any cold residual coordinate (0 nonzero legs on every product) cannot be closed
            // by a 2-leg + 1-leg helper decomposition; strict full-cover calls explicitly fail rather than claiming coverage.
            if (!allowPartialCover && (initCover.ColdErrors > 0 || !initCover.IsExact || invCount != initCover.InvisibleErrors))
                return false;

            int targetK = TargetNonlinearProductWidth(n, initCover.SelectedCover.Length, rng, initClean, allowPartialCover);
            var chosen = new List<(int Prod, int FixedAxis, bool RequiredCover, UInt128 LegalMask)>(targetK);
            ulong usedProds = 0;
            UInt128 coveredInvisible = UInt128.Zero;

            foreach (var (prod, fixedAx) in initCover.SelectedCover)
            {
                if (chosen.Count >= targetK) break;
                if (((usedProds >> prod) & 1UL) != 0) continue;
                int a1 = (fixedAx + 1) % 3, a2 = (fixedAx + 2) % 3;
                bool hasFreeA1 = false, hasFreeA2 = false;
                for (int c = 0; c < 16; c++)
                {
                    if (!lockedCol48[16 * a1 + c]) hasFreeA1 = true;
                    if (!lockedCol48[16 * a2 + c]) hasFreeA2 = true;
                }
                if (!hasFreeA1 || !hasFreeA2) continue;

                UInt128 rawMask = initCover.SlotSupportMasks != null ? initCover.SlotSupportMasks[3 * prod + fixedAx] : UInt128.Zero;
                UInt128 legalMask = UInt128.Zero;
                int sh1 = 8 - 4 * a1, sh2 = 8 - 4 * a2;
                for (UInt128 z = rawMask; z != UInt128.Zero; z &= z - 1)
                {
                    int b = (int)UInt128.TrailingZeroCount(z);
                    if ((uint)b >= (uint)invCount) continue;
                    int cell = invCells[b];
                    if (!lockedCol48[16 * a1 + ((cell >> sh1) & 15)] && !lockedCol48[16 * a2 + ((cell >> sh2) & 15)])
                        legalMask |= UInt128.One << b;
                }
                chosen.Add((prod, fixedAx, true, legalMask));
                usedProds |= 1UL << prod;
                coveredInvisible |= legalMask;
            }
            int reqCoverSlots = chosen.Count;
            int selectedSupportCovered = (int)UInt128.PopCount(coveredInvisible);
            bool fullCoverSelected = initCover.ColdErrors == 0 &&
                (initCover.AllInvisibleMask == UInt128.Zero || coveredInvisible == initCover.AllInvisibleMask);
            if (!allowPartialCover && !fullCoverSelected)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered, 0, 0);
                return false;
            }

            // Score remaining (product, fixedAxis) pairs against the multi-witness basis W^T to fill extra nonlinear slots.
            int[] slotWitnessHits = new int[3 * n];
            for (int q = 0; q < m; q++)
            {
                var wq = mw.Witnesses[q];
                for (int t = 0; t < n; t++)
                {
                    if (((usedProds >> t) & 1UL) != 0) continue;
                    int baseT = Width * t;
                    bool hit0 = false, hit1 = false, hit2 = false;
                    for (int wi = 0; wi < wq.Length; wi++)
                    {
                        int cell = wq[wi].Cell;
                        if (!hit0 && Mod(baseX[baseT + (cell >> 8)], p) != 0) hit0 = true;
                        if (!hit1 && Mod(baseX[baseT + 16 + ((cell >> 4) & 15)], p) != 0) hit1 = true;
                        if (!hit2 && Mod(baseX[baseT + 32 + (cell & 15)], p) != 0) hit2 = true;
                        if (hit0 && hit1 && hit2) break;
                    }
                    if (hit0) slotWitnessHits[3 * t]++;
                    if (hit1) slotWitnessHits[3 * t + 1]++;
                    if (hit2) slotWitnessHits[3 * t + 2]++;
                }
            }

            int[] legNnzAll = new int[3 * n];
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a, cnt = 0;
                    for (int c = 0; c < 16; c++)
                        if (Mod(baseX[off + c], p) != 0) cnt++;
                    legNnzAll[3 * t + a] = cnt;
                }

            var (ancMask, ancNeed) = DetectPartialAncestorConstraint(baseX, p, evalBasis);
            while (chosen.Count < targetK)
            {
                int bestT = -1, bestFixed = -1, bestSc = int.MinValue;
                for (int t = 0; t < n; t++)
                {
                    if (((usedProds >> t) & 1UL) != 0) continue;
                    int ancBonus = ancNeed > 0 && ((ancMask >> t) & 1UL) != 0 ? 12 : 0;
                    for (int fAx = 0; fAx < 3; fAx++)
                    {
                        int hits = slotWitnessHits[3 * t + fAx];
                        if (hits <= 0) continue;
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        bool ok1 = false, ok2 = false;
                        for (int c = 0; c < 16; c++)
                        {
                            if (!lockedCol48[16 * a1 + c]) ok1 = true;
                            if (!lockedCol48[16 * a2 + c]) ok2 = true;
                        }
                        if (!ok1 || !ok2) continue;
                        int spillPen = legNnzAll[3 * t + fAx] * (1 + Math.Min(legNnzAll[3 * t + a1], legNnzAll[3 * t + a2]));
                        int sc = 16 * hits + ancBonus - spillPen + rng.Next(8);
                        if (sc > bestSc) { bestSc = sc; bestT = t; bestFixed = fAx; }
                    }
                }
                if (bestT < 0) break;
                chosen.Add((bestT, bestFixed, false, UInt128.Zero));
                usedProds |= 1UL << bestT;
            }

            int k = chosen.Count;
            if (k == 0) return false;

            // Partition covered invisible cells disjointly across required cover slots 0..reqCoverSlots-1
            // so shared cells reuse already-opened coordinates on low-density products rather than duplicating spill.
            var assignedInvCells = new List<int>[k];
            for (int sl = 0; sl < k; sl++) assignedInvCells[sl] = new List<int>(8);
            if (reqCoverSlots > 0 && coveredInvisible != UInt128.Zero)
            {
                ushort[] opened1 = new ushort[reqCoverSlots];
                ushort[] opened2 = new ushort[reqCoverSlots];
                var pendingBits = new List<(int Deg, int Bit)>(invCount);
                for (int b = 0; b < invCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    if ((coveredInvisible & bit) == UInt128.Zero) continue;
                    int deg = 0, sole = -1;
                    for (int sl = 0; sl < reqCoverSlots; sl++)
                        if ((chosen[sl].LegalMask & bit) != UInt128.Zero) { deg++; sole = sl; }
                    if (deg == 1 && sole >= 0)
                    {
                        int cell = invCells[b], fAx = chosen[sole].FixedAxis;
                        int sh1 = 8 - 4 * ((fAx + 1) % 3), sh2 = 8 - 4 * ((fAx + 2) % 3);
                        opened1[sole] |= (ushort)(1 << ((cell >> sh1) & 15));
                        opened2[sole] |= (ushort)(1 << ((cell >> sh2) & 15));
                        assignedInvCells[sole].Add(cell);
                    }
                    else if (deg > 1)
                    {
                        pendingBits.Add((deg, b));
                    }
                }
                pendingBits.Sort();
                foreach (var (_, b) in pendingBits)
                {
                    UInt128 bit = UInt128.One << b;
                    int cell = invCells[b];
                    int bestSl = -1, bestCost = int.MaxValue;
                    for (int sl = 0; sl < reqCoverSlots; sl++)
                    {
                        if ((chosen[sl].LegalMask & bit) == UInt128.Zero) continue;
                        int t = chosen[sl].Prod, fAx = chosen[sl].FixedAxis;
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        int c1 = (cell >> (8 - 4 * a1)) & 15, c2 = (cell >> (8 - 4 * a2)) & 15;
                        int newC1 = ((opened1[sl] >> c1) & 1) == 0 ? 1 : 0;
                        int newC2 = ((opened2[sl] >> c2) & 1) == 0 ? 1 : 0;
                        int cost = legNnzAll[3 * t + fAx] * (newC1 * (1 + legNnzAll[3 * t + a2]) + newC2 * (1 + legNnzAll[3 * t + a1])) +
                            2 * assignedInvCells[sl].Count;
                        if (cost < bestCost) { bestCost = cost; bestSl = sl; }
                    }
                    if (bestSl >= 0)
                    {
                        int fAx = chosen[bestSl].FixedAxis;
                        int sh1 = 8 - 4 * ((fAx + 1) % 3), sh2 = 8 - 4 * ((fAx + 2) % 3);
                        opened1[bestSl] |= (ushort)(1 << ((cell >> sh1) & 15));
                        opened2[bestSl] |= (ushort)(1 << ((cell >> sh2) & 15));
                        assignedInvCells[bestSl].Add(cell);
                    }
                }
            }

            // In live exploratory mode (allowPartialCover) on high-invisible-count states, alternate full coordinate melts
            // with bounded 2-cell-per-slot low-collateral partial melts so 3-pass linear CUDA descent can recover directly.
            bool boundedLivePartial = allowPartialCover && invCount >= 10 && rng.Next(2) == 1;
            if (boundedLivePartial)
            {
                for (int sl = 0; sl < reqCoverSlots; sl++)
                {
                    if (assignedInvCells[sl].Count > 2)
                        assignedInvCells[sl].RemoveRange(2, assignedInvCells[sl].Count - 2);
                }
            }

            int[] errCells = new int[res.Count(v => v != 0)];
            {
                int ep = 0;
                for (int u = 0; u < 4096; u++)
                    if (Mod(res[u], p) != 0) errCells[ep++] = u;
            }

            // Precompute witness coupling matrices and required coordinate masks for BOTH orientations ori in {0, 1} per slot:
            // ori == 0: first leg a = (f+1)%3, second leg b = (f+2)%3; ori == 1: first leg a = (f+2)%3, second leg b = (f+1)%3.
            var homWits = mw.HomogeneousGuards ?? [];
            int mHom = homWits.Length;
            int guardCapacity = mHom + HomogeneousQuotient.MaxFeedback;
            int[] coupling = new int[2 * k * m * 256];
            int[] homCoupling = new int[2 * k * guardCapacity * 256];
            var activeCaPerSlotOri = new int[2 * k][];
            var preferredCaPerSlotOri = new int[2 * k][];
            ushort[] reqCaMaskOri = new ushort[2 * k];
            ushort[] reqCbMaskOri = new ushort[2 * k];
            ushort[] resHitCbOri = new ushort[2 * k];
            int[] slotSpillCostOri = new int[2 * k];
            int[] preferredOri = new int[k];

            for (int sl = 0; sl < k; sl++)
            {
                var (t, fAx, _, _) = chosen[sl];
                var uList = assignedInvCells[sl];
                for (int ori = 0; ori < 2; ori++)
                {
                    int ko = 2 * sl + ori;
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                    int offF = Width * t + 16 * fAx;
                    ushort rCa = 0, rCb = 0;
                    for (int ui = 0; ui < uList.Count; ui++)
                    {
                        int cell = uList[ui];
                        rCa |= (ushort)(1 << ((cell >> shA) & 15));
                        rCb |= (ushort)(1 << ((cell >> shB) & 15));
                    }
                    reqCaMaskOri[ko] = rCa;
                    reqCbMaskOri[ko] = rCb;

                    int nnzA = legNnzAll[3 * t + aAx], nnzB = legNnzAll[3 * t + bAx], nnzF = legNnzAll[3 * t + fAx];
                    int nCa = Math.Max(1, BitOperations.PopCount(rCa));
                    int nCb = Math.Max(1, BitOperations.PopCount(rCb));
                    slotSpillCostOri[ko] = nnzF * (nCa * nnzB + nnzA * nCb + nCa * nCb);

                    int koBase = ko * m * 256;
                    ushort caMask = rCa;
                    for (int q = 0; q < m; q++)
                    {
                        var wq = mw.Witnesses[q];
                        int qBase = koBase + q * 256;
                        for (int wi = 0; wi < wq.Length; wi++)
                        {
                            var (cell, weight) = wq[wi];
                            int cv = Mod(baseX[offF + ((cell >> shF) & 15)], p);
                            if (cv == 0) continue;
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15;
                            if (lockedCol48[16 * aAx + ca] || lockedCol48[16 * bAx + cb]) continue;
                            int idx = qBase + (ca << 4) + cb;
                            coupling[idx] = (coupling[idx] + weight * cv) % p;
                        }
                        for (int ca = 0; ca < 16; ca++)
                        {
                            if (lockedCol48[16 * aAx + ca]) continue;
                            for (int cb = 0; cb < 16; cb++)
                                if (coupling[qBase + (ca << 4) + cb] != 0) { caMask |= (ushort)(1 << ca); break; }
                        }
                    }

                    ushort resCaMask = 0, resCbMask = rCb;
                    for (int ei = 0; ei < errCells.Length; ei++)
                    {
                        int cell = errCells[ei];
                        if (Mod(baseX[offF + ((cell >> shF) & 15)], p) == 0) continue;
                        int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15;
                        if (!lockedCol48[16 * aAx + ca] && (caMask & (1 << ca)) != 0)
                            resCaMask |= (ushort)(1 << ca);
                        if (!lockedCol48[16 * bAx + cb])
                            resCbMask |= (ushort)(1 << cb);
                    }
                    resHitCbOri[ko] = resCbMask;

                    var caList = new List<int>(16);
                    var prefList = new List<int>(16);
                    for (int c = 0; c < 16; c++)
                    {
                        if ((caMask & (1 << c)) != 0)
                        {
                            caList.Add(c);
                            if ((resCaMask & (1 << c)) != 0) prefList.Add(c);
                        }
                    }
                    if (caList.Count == 0)
                    {
                        for (int c = 0; c < 16; c++)
                            if (!lockedCol48[16 * aAx + c]) caList.Add(c);
                    }
                    activeCaPerSlotOri[ko] = [.. caList];
                    preferredCaPerSlotOri[ko] = prefList.Count > 0 ? [.. prefList] : activeCaPerSlotOri[ko];
                }
                preferredOri[sl] = slotSpillCostOri[2 * sl + 1] < slotSpillCostOri[2 * sl] ? 1 : 0;
            }

            void AddGuard(int hq, (int Cell, int Weight)[] guard, ReadOnlySpan<bool> locks)
            {
                for (int ko = 0; ko < 2 * k; ko++)
                {
                    var (t, fAx, _, _) = chosen[ko / 2];
                    int aAx = (fAx + 1 + ko % 2) % 3, bAx = (fAx + 2 - ko % 2) % 3;
                    int hBase = (ko * guardCapacity + hq) * 256;
                    foreach (var (cell, weight) in guard)
                    {
                        int cf = (cell >> (8 - 4 * fAx)) & 15;
                        int cv = Mod(baseX[t * Width + 16 * fAx + cf], p);
                        if (cv == 0) continue;
                        int ca = (cell >> (8 - 4 * aAx)) & 15, cb = (cell >> (8 - 4 * bAx)) & 15;
                        if (locks[16 * aAx + ca] || locks[16 * bAx + cb]) continue;
                        int idx = hBase + (ca << 4) + cb;
                        homCoupling[idx] = (homCoupling[idx] + weight * cv) % p;
                    }
                }
            }
            for (int hi = 0; hi < mHom; hi++) AddGuard(hi, homWits[hi], lockedCol48);

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            Span<int> cbAnchorCa = stackalloc int[16];
            Span<int> cbAnchorRatio = stackalloc int[16];

            int colsB = 16 * k;
            int strideG = colsB + 1;
            int maxRowsG = m + guardCapacity;
            int[] matG = new int[maxRowsG * strideG];
            int[] pivColG = new int[maxRowsG];
            int[] homRowWork = new int[strideG];
            bool[] isPivCol = new bool[colsB];
            bool[] isReqCbCol = new bool[colsB];
            int[] exactTargetDb = new int[colsB];
            int[] curOri = new int[k];
            int[] deltaA = new int[16 * k];
            int[] deltaB = new int[colsB];

            int initErr = errCells.Length;
            int primaryMSolve = initClean
                ? Math.Min(m, Math.Max(2, k))
                : Math.Min(m, Math.Max(Math.Max(4, reqCoverSlots), k + 1));
            bool checkFullSub = initClean || initSub.PairedDeficientBlocks <= 8;
            int[]? bestCand = null;
            int[]? bestRes = null;
            ulong bestUsedMask = 0;
            int bestCleared = -1;
            int bestCold = int.MaxValue;
            int bestInv = int.MaxValue;
            int bestErr = int.MaxValue;
            bool bestFullCover = false;
            int bestActualContrib = -1;
            int bestExactCleared = -1;
            HomogeneousQuotient? quotient = null;
            HomogeneousCheck bestCheck = default;
            bool adaptiveTried = false, adaptiveKept = false;

            // Exact zero-cell linear spill scorer for setting deltaA[ca] = daVal on slot (t, aAx, bAx, fAx).
            int ScoreFirstLegLinearSpill(int prod, int aAx, int bAx, int fAx, int ca, int daVal)
            {
                int offB = Width * prod + 16 * bAx, offF = Width * prod + 16 * fAx;
                int spill = 0;
                for (int jb = 0; jb < 16; jb++)
                {
                    int bv = Mod(baseX[offB + jb], p);
                    if (bv == 0) continue;
                    int dab = daVal * bv % p;
                    for (int kf = 0; kf < 16; kf++)
                    {
                        int fv = Mod(baseX[offF + kf], p);
                        if (fv == 0) continue;
                        int idx = aAx switch
                        {
                            0 => bAx == 1 ? (ca << 8) | (jb << 4) | kf : (ca << 8) | (kf << 4) | jb,
                            1 => bAx == 2 ? (kf << 8) | (ca << 4) | jb : (jb << 8) | (ca << 4) | kf,
                            _ => bAx == 0 ? (jb << 8) | (kf << 4) | ca : (kf << 8) | (jb << 4) | ca,
                        };
                        int rv = Mod(res[idx], p);
                        if (rv == 0) spill += 2;
                        else if ((rv - dab * fv) % p == 0) spill -= 3;
                    }
                }
                return spill;
            }

            for (int trial = 0; trial < 14; trial++)
            {
                int mSolve = trial >= 10 && bestCand == null ? Math.Min(m, Math.Max(2, reqCoverSlots)) : primaryMSolve;
                int errCap = (!allowPartialCover && trial >= 10 && !bestFullCover)
                    ? 4096
                    : initErr + 64 * Math.Max(mSolve, k) + 128;

                Array.Clear(deltaA, 0, deltaA.Length);
                Array.Clear(isReqCbCol, 0, colsB);
                Array.Clear(exactTargetDb, 0, colsB);

                for (int sl = 0; sl < k; sl++)
                {
                    var (t, fAx, _, _) = chosen[sl];
                    int ori = (trial >= 4 && ((trial + sl) & 1) == 1) ? (1 - preferredOri[sl]) : preferredOri[sl];
                    curOri[sl] = ori;
                    int ko = 2 * sl + ori;
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                    int offA = Width * t + 16 * aAx, offF = Width * t + 16 * fAx;
                    ushort rCa = reqCaMaskOri[ko];

                    if (rCa != 0)
                    {
                        var uList = assignedInvCells[sl];
                        // Open EVERY required first-leg coordinate in rCa, propagating exact ratios across shared cb fibres
                        // when two assigned invisible cells share cb so a single deltaB[cb] can cancel both simultaneously.
                        cbAnchorCa.Fill(-1);
                        cbAnchorRatio.Clear();
                        for (int ui = 0; ui < uList.Count; ui++)
                        {
                            int cell = uList[ui];
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15, cf = (cell >> shF) & 15;
                            int fv = Mod(baseX[offF + cf], p);
                            if (fv == 0) continue;
                            int rhsOverF = Mod(res[cell], p) * inv[fv] % p;
                            if (rhsOverF == 0) continue;
                            if (cbAnchorCa[cb] < 0)
                            {
                                cbAnchorCa[cb] = ca;
                                cbAnchorRatio[cb] = rhsOverF;
                            }
                            else if (deltaA[16 * sl + ca] == 0 && cbAnchorCa[cb] != ca && deltaA[16 * sl + cbAnchorCa[cb]] != 0)
                            {
                                int baseDa = deltaA[16 * sl + cbAnchorCa[cb]];
                                int linkedDa = baseDa * rhsOverF % p * inv[cbAnchorRatio[cb]] % p;
                                if (linkedDa != 0 && Mod(baseX[offA + ca] + linkedDa, p) != 0)
                                    deltaA[16 * sl + ca] = linkedDa;
                            }
                        }

                        for (int ca = 0; ca < 16; ca++)
                        {
                            if (((rCa >> ca) & 1) == 0 || deltaA[16 * sl + ca] != 0) continue;
                            int curVal = Mod(baseX[offA + ca], p);
                            int bestDa = 0, bestSp = int.MaxValue;
                            for (int dTry = 1; dTry < p; dTry++)
                            {
                                int da = 1 + (dTry - 1 + trial + sl) % (p - 1);
                                if ((curVal + da) % p == 0) continue;
                                int sp = ScoreFirstLegLinearSpill(t, aAx, bAx, fAx, ca, da) + (trial > 0 ? rng.Next(3) : 0);
                                if (sp < bestSp) { bestSp = sp; bestDa = da; }
                            }
                            deltaA[16 * sl + ca] = bestDa != 0 ? bestDa : DrawNonCancellingDelta(curVal, p, rng);

                            // Propagate newly chosen anchor coordinate to any linked ca sharing a cb fibre.
                            for (int ui = 0; ui < uList.Count; ui++)
                            {
                                int cell = uList[ui];
                                int uCa = (cell >> shA) & 15, uCb = (cell >> shB) & 15, uCf = (cell >> shF) & 15;
                                if (cbAnchorCa[uCb] != ca || uCa == ca || deltaA[16 * sl + uCa] != 0) continue;
                                int fv = Mod(baseX[offF + uCf], p);
                                if (fv == 0) continue;
                                int rhsOverF = Mod(res[cell], p) * inv[fv] % p;
                                int linkedDa = deltaA[16 * sl + ca] * rhsOverF % p * inv[cbAnchorRatio[uCb]] % p;
                                if (linkedDa != 0 && Mod(baseX[offA + uCa] + linkedDa, p) != 0)
                                    deltaA[16 * sl + uCa] = linkedDa;
                            }
                        }

                        // Record required second-leg columns and exact invisible-cell cancelling target values for deltaB.
                        for (int ui = 0; ui < uList.Count; ui++)
                        {
                            int cell = uList[ui];
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15, cf = (cell >> shF) & 15;
                            int col = 16 * sl + cb;
                            isReqCbCol[col] = true;
                            if (exactTargetDb[col] == 0)
                            {
                                int effA = Mod(baseX[offA + ca] + deltaA[16 * sl + ca], p);
                                int fv = Mod(baseX[offF + cf], p);
                                if (effA != 0 && fv != 0)
                                    exactTargetDb[col] = Mod(res[cell], p) * inv[effA * fv % p] % p;
                            }
                        }
                        for (int cb = 0; cb < 16; cb++)
                            if (isReqCbCol[16 * sl + cb] && exactTargetDb[16 * sl + cb] == 0)
                                exactTargetDb[16 * sl + cb] = 1;
                    }
                    else
                    {
                        var caOpts = trial < 10 ? preferredCaPerSlotOri[ko] : activeCaPerSlotOri[ko];
                        if (caOpts.Length == 0) continue;
                        int bestC1 = caOpts[0], bestDa = 1, bestSp = int.MaxValue;
                        int sampleCnt = Math.Min(caOpts.Length, 6);
                        for (int si = 0; si < sampleCnt; si++)
                        {
                            int candC = caOpts[(si + trial + sl) % caOpts.Length];
                            int curVal = Mod(baseX[offA + candC], p);
                            int da = DrawNonCancellingDelta(curVal, p, rng);
                            int sp = (curVal == 0 ? 0 : 4) + ScoreFirstLegLinearSpill(t, aAx, bAx, fAx, candC, da);
                            if (sp < bestSp) { bestSp = sp; bestC1 = candC; bestDa = da; }
                        }
                        deltaA[16 * sl + bestC1] = bestDa;
                    }
                }

                Array.Clear(matG, 0, m * strideG);
                for (int q = 0; q < m; q++)
                {
                    int rowOff = q * strideG;
                    matG[rowOff + colsB] = 1;
                    for (int sl = 0; sl < k; sl++)
                    {
                        int ori = curOri[sl];
                        int ko = 2 * sl + ori;
                        int fAx = chosen[sl].FixedAxis;
                        int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                        int qBase = (ko * m + q) * 256;
                        for (int cb = 0; cb < 16; cb++)
                        {
                            if (lockedCol48[16 * bAx + cb]) continue;
                            int sum = 0;
                            for (int ca = 0; ca < 16; ca++)
                            {
                                int da = deltaA[16 * sl + ca];
                                if (da != 0) sum += coupling[qBase + (ca << 4) + cb] * da;
                            }
                            matG[rowOff + 16 * sl + cb] = sum % p;
                        }
                    }
                }

                // Order columns so non-isReqCbCol zero-baseX columns serve as witness pivots first, leaving
                // required invisible-cell columns isReqCbCol free to take their exact cancelling values exactTargetDb!
                int[] colOrder = Enumerable.Range(0, colsB)
                    .OrderBy(col =>
                    {
                        int sl = col / 16, cb = col % 16;
                        int ori = curOri[sl];
                        int ko = 2 * sl + ori;
                        int fAx = chosen[sl].FixedAxis;
                        int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                        bool isZeroB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + cb], p) == 0;
                        bool hitsRes = ((resHitCbOri[ko] >> cb) & 1) != 0;
                        int tier = !isReqCbCol[col] && isZeroB
                            ? (hitsRes ? 0 : 1)
                            : isReqCbCol[col]
                                ? 2
                                : 3;
                        return (tier << 20) + (slotSpillCostOri[ko] << 8) + (((cb + trial) & 15) << 4) + sl;
                    })
                    .ToArray();

                int rkG = 0;
                Array.Clear(isPivCol, 0, colsB);
                for (int ci = 0; ci < colsB && rkG < mSolve; ci++)
                {
                    int col = colOrder[ci];
                    int piv = rkG;
                    while (piv < m && matG[piv * strideG + col] == 0) piv++;
                    if (piv == m) continue;
                    if (piv != rkG)
                        for (int j = 0; j <= colsB; j++)
                            (matG[rkG * strideG + j], matG[piv * strideG + j]) = (matG[piv * strideG + j], matG[rkG * strideG + j]);
                    int sc = inv[matG[rkG * strideG + col]];
                    for (int j = 0; j <= colsB; j++)
                        matG[rkG * strideG + j] = matG[rkG * strideG + j] * sc % p;
                    for (int r = 0; r < m; r++)
                    {
                        if (r == rkG) continue;
                        int f = matG[r * strideG + col];
                        if (f == 0) continue;
                        int mult = p - f;
                        for (int j = 0; j <= colsB; j++)
                            matG[r * strideG + j] = (matG[r * strideG + j] + mult * matG[rkG * strideG + j]) % p;
                    }
                    pivColG[rkG] = col;
                    isPivCol[col] = true;
                    rkG++;
                }
                if (rkG == 0) continue;

                // Append consistent homogeneous cokernel equations u^T Delta_quad = 0 (mod p) for u in K_0 = ker(J^T) \cap R_0^\perp
                // using spare non-isReqCbCol pivots so clearing active witnesses W stops exciting new cokernel obstructions.
                bool adaptivePivot = false;
                if (mHom > 0)
                {
                    int reqCbCount = 0;
                    for (int c = 0; c < colsB; c++)
                        if (isReqCbCol[c]) reqCbCount++;
                    int homBudget = Math.Max(0, Math.Min(mHom, colsB - reqCbCount - rkG - 2));
                    for (int hi = 0; hi < mHom && homBudget > 0; hi++)
                    {
                        int added = mHom - homWits.Length;
                        int hq = hi < added ? homWits.Length + hi : (hi - added + 3 * trial) % homWits.Length;
                        if (hi < added) adaptiveTried = true;
                        Array.Clear(homRowWork, 0, strideG);
                        for (int sl = 0; sl < k; sl++)
                        {
                            int ori = curOri[sl];
                            int ko = 2 * sl + ori;
                            int fAx = chosen[sl].FixedAxis;
                            int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                            int hBase = (ko * guardCapacity + hq) * 256;
                            for (int cb = 0; cb < 16; cb++)
                            {
                                if (lockedCol48[16 * bAx + cb]) continue;
                                int sum = 0;
                                for (int ca = 0; ca < 16; ca++)
                                {
                                    int da = deltaA[16 * sl + ca];
                                    if (da != 0) sum += homCoupling[hBase + (ca << 4) + cb] * da;
                                }
                                homRowWork[16 * sl + cb] = sum % p;
                            }
                        }
                        for (int r = 0; r < rkG; r++)
                        {
                            int pc = pivColG[r];
                            int f = homRowWork[pc];
                            if (f == 0) continue;
                            int mult = p - f;
                            int rOff = r * strideG;
                            for (int j = 0; j <= colsB; j++)
                                homRowWork[j] = (homRowWork[j] + mult * matG[rOff + j]) % p;
                        }
                        int hPivCol = -1;
                        for (int ci = 0; ci < colsB; ci++)
                        {
                            int col = colOrder[ci];
                            if (!isPivCol[col] && !isReqCbCol[col] && homRowWork[col] != 0)
                            {
                                hPivCol = col;
                                break;
                            }
                        }
                        if (hPivCol < 0) continue;
                        if (hi < added) adaptivePivot = true;
                        int hSc = inv[homRowWork[hPivCol]];
                        int dstOff = rkG * strideG;
                        for (int j = 0; j <= colsB; j++)
                            matG[dstOff + j] = homRowWork[j] * hSc % p;
                        for (int r = 0; r < rkG; r++)
                        {
                            int rOff = r * strideG;
                            int f = matG[rOff + hPivCol];
                            if (f == 0) continue;
                            int mult = p - f;
                            for (int j = 0; j <= colsB; j++)
                                matG[rOff + j] = (matG[rOff + j] + mult * matG[dstOff + j]) % p;
                        }
                        pivColG[rkG] = hPivCol;
                        isPivCol[hPivCol] = true;
                        rkG++;
                        homBudget--;
                    }
                }

                Array.Clear(deltaB, 0, colsB);
                for (int r = 0; r < rkG; r++)
                    deltaB[pivColG[r]] = matG[r * strideG + colsB];

                // Step A: Assign every free required invisible-cell column (isReqCbCol && !isPivCol) to its exact
                // invisible-cell cancelling target scalar exactTargetDb[col] != 0, adjusting pivots via RREF nullspace
                // so all rkG witness equations remain identically satisfied!
                for (int col = 0; col < colsB; col++)
                {
                    if (!isReqCbCol[col] || isPivCol[col]) continue;
                    int sl = col / 16, cb = col % 16;
                    int fAx = chosen[sl].FixedAxis;
                    int bAx = curOri[sl] == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int curB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + cb], p);
                    int v = exactTargetDb[col];
                    if (v == 0 || (curB + v) % p == 0)
                        v = DrawNonCancellingDelta(curB, p, rng);
                    deltaB[col] = v;
                    for (int r = 0; r < rkG; r++)
                    {
                        int coeff = matG[r * strideG + col];
                        if (coeff != 0)
                            deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - v * coeff, p);
                    }
                }

                // Step B: If any required invisible-cell column (isReqCbCol && isPivCol) landed on a witness pivot
                // and currently vanishes in baseX + deltaB, activate it via an auxiliary non-isReqCbCol free column
                // (or by shifting a free required column to another nonzero scalar) without zeroing any other required column.
                for (int rPiv = 0; rPiv < rkG; rPiv++)
                {
                    int pCol = pivColG[rPiv];
                    if (!isReqCbCol[pCol]) continue;
                    int pSl = pCol / 16, pCb = pCol % 16;
                    int pFAx = chosen[pSl].FixedAxis;
                    int pBAx = curOri[pSl] == 0 ? (pFAx + 2) % 3 : (pFAx + 1) % 3;
                    int baseValP = Mod(baseX[Width * chosen[pSl].Prod + 16 * pBAx + pCb], p);
                    if ((baseValP + deltaB[pCol]) % p != 0) continue;

                    bool fixedPivot = false;
                    for (int passAux = 0; passAux < 2 && !fixedPivot; passAux++)
                    {
                        for (int auxCol = 0; auxCol < colsB && !fixedPivot; auxCol++)
                        {
                            if (isPivCol[auxCol]) continue;
                            if (passAux == 0 && isReqCbCol[auxCol]) continue;
                            if (passAux == 1 && !isReqCbCol[auxCol]) continue;
                            if (matG[rPiv * strideG + auxCol] == 0) continue;
                            int aSl = auxCol / 16, aCb = auxCol % 16;
                            int aFAx = chosen[aSl].FixedAxis;
                            int aBAx = curOri[aSl] == 0 ? (aFAx + 2) % 3 : (aFAx + 1) % 3;
                            if (lockedCol48[16 * aBAx + aCb]) continue;
                            int baseAux = Mod(baseX[Width * chosen[aSl].Prod + 16 * aBAx + aCb], p);

                            for (int dVal = 1; dVal < p; dVal++)
                            {
                                int newAux = (deltaB[auxCol] + dVal) % p;
                                if (isReqCbCol[auxCol] && (newAux == 0 || (baseAux + newAux) % p == 0)) continue;
                                bool safe = true;
                                for (int r = 0; r < rkG; r++)
                                {
                                    int cR = matG[r * strideG + auxCol];
                                    if (cR == 0) continue;
                                    int oCol = pivColG[r];
                                    if (!isReqCbCol[oCol]) continue;
                                    int oSl = oCol / 16, oCb = oCol % 16;
                                    int oFAx = chosen[oSl].FixedAxis;
                                    int oBAx = curOri[oSl] == 0 ? (oFAx + 2) % 3 : (oFAx + 1) % 3;
                                    int oBase = Mod(baseX[Width * chosen[oSl].Prod + 16 * oBAx + oCb], p);
                                    int oNew = Mod(deltaB[oCol] - dVal * cR, p);
                                    if (oNew == 0 || (oBase + oNew) % p == 0) { safe = false; break; }
                                }
                                if (safe)
                                {
                                    deltaB[auxCol] = newAux;
                                    for (int r = 0; r < rkG; r++)
                                    {
                                        int cR = matG[r * strideG + auxCol];
                                        if (cR != 0) deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - dVal * cR, p);
                                    }
                                    fixedPivot = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                // Step C: Also ensure any required cover slot whose assignedInvCells was empty still moves two legs.
                for (int sl = 0; sl < reqCoverSlots; sl++)
                {
                    bool hasSlotB = false;
                    for (int c = 0; c < 16; c++)
                        if (deltaB[16 * sl + c] != 0) { hasSlotB = true; break; }
                    if (hasSlotB) continue;
                    int fAx = chosen[sl].FixedAxis;
                    int bAx = curOri[sl] == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    for (int cb = 0; cb < 16; cb++)
                    {
                        int freeCol = 16 * sl + ((cb + trial) & 15);
                        if (isPivCol[freeCol] || lockedCol48[16 * bAx + (freeCol & 15)]) continue;
                        int baseB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + (freeCol & 15)], p);
                        for (int v = 1; v < p; v++)
                        {
                            if ((baseB + v) % p == 0) continue;
                            bool safe = true;
                            for (int r = 0; r < rkG; r++)
                            {
                                int cR = matG[r * strideG + freeCol];
                                if (cR == 0 || !isReqCbCol[pivColG[r]]) continue;
                                int oCol = pivColG[r];
                                int oSl = oCol / 16, oCb = oCol % 16;
                                int oFAx = chosen[oSl].FixedAxis;
                                int oBAx = curOri[oSl] == 0 ? (oFAx + 2) % 3 : (oFAx + 1) % 3;
                                int oBase = Mod(baseX[Width * chosen[oSl].Prod + 16 * oBAx + oCb], p);
                                int oNew = Mod(deltaB[oCol] - v * cR, p);
                                if (oNew == 0 || (oBase + oNew) % p == 0) { safe = false; break; }
                            }
                            if (safe)
                            {
                                deltaB[freeCol] = v;
                                for (int r = 0; r < rkG; r++)
                                    if (matG[r * strideG + freeCol] != 0)
                                        deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - v * matG[r * strideG + freeCol], p);
                                break;
                            }
                        }
                        break;
                    }
                }

                int[] cand = baseX.ToArray();
                ulong activeNlMask = 0;
                for (int sl = 0; sl < k; sl++)
                {
                    bool hasDa = false, hasDb = false;
                    for (int c = 0; c < 16; c++)
                    {
                        if (deltaA[16 * sl + c] != 0) hasDa = true;
                        if (deltaB[16 * sl + c] != 0) hasDb = true;
                    }
                    // Include product t in nonlinearMask iff BOTH non-fixed legs genuinely change relative to baseX.
                    if (!hasDa || !hasDb) continue;
                    var (t, fAx, _, _) = chosen[sl];
                    int ori = curOri[sl];
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int offA = Width * t + 16 * aAx, offB = Width * t + 16 * bAx;
                    for (int c = 0; c < 16; c++)
                    {
                        int da = deltaA[16 * sl + c], db = deltaB[16 * sl + c];
                        if (da != 0) cand[offA + c] = (Mod(cand[offA + c], p) + da) % p;
                        if (db != 0) cand[offB + c] = (Mod(cand[offB + c], p) + db) % p;
                    }
                    if (!baseX.AsSpan(offA, 16).SequenceEqual(cand.AsSpan(offA, 16)) &&
                        !baseX.AsSpan(offB, 16).SequenceEqual(cand.AsSpan(offB, 16)))
                    {
                        activeNlMask |= 1UL << t;
                    }
                }
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Count(v => v != 0);
                if (cErr > errCap) continue;
                if (cErr != 0)
                {
                    if (activeNlMask == 0 || !FullFeasible(cand, p)) continue;
                    Evaluate216FastGate(cand, p, evalBasis, out int dOut, out int sOut);
                    if (dOut > initSub.DeficientBlocks || sOut > initSub.SpanDeficientBlocks) continue;
                }
                if (checkFullSub && cErr != 0)
                {
                    var cSub = Evaluate216(cand, p, evalBasis, cRes);
                    if (cSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks) continue;
                    if (initClean && cSub.LocalRankSumDeficientBlocks > 0) continue;
                }
                if (lockedExactBlocks.Length > 0 && !BlocksAreExact(cand, p, lockedExactBlocks, cRes)) continue;

                CountOriginalInvisibleCoverage(cand, p, cRes, invCells, out int actualContrib, out int exactCleared);
                bool candComplete = initCover.ColdErrors == 0 && invCount == initCover.InvisibleErrors &&
                    actualContrib == initCover.InvisibleErrors;

                int cleared = CountAnnihilatedWitnesses(mw.Witnesses, cRes, p);
                quotient ??= ParentReduction(mw, baseX, res);
                var check = quotient.Check(cRes);
                CountInvisibleAndColdFast(cand, p, cRes, out int invNow, out int coldNow);

                // The discrepancy count depends on the pivot order. Prefer actual
                // linear compatibility, then trade two discrepancies for one error.
                int Score(int errors, int invisible, int active, int exact, HomogeneousCheck test) =>
                    2 * (errors + 8 * invisible - 6 * active - 6 * exact - (active >= mSolve ? 8 : 0)) + test.Violations;
                bool better = cErr == 0 || bestCand == null ||
                    (candComplete != bestFullCover
                        ? candComplete
                        : actualContrib != bestActualContrib && !candComplete
                            ? actualContrib > bestActualContrib
                            : check.LinearCompatible != bestCheck.LinearCompatible
                                ? check.LinearCompatible
                            : coldNow != bestCold
                                ? coldNow < bestCold
                                : Score(cErr, invNow, cleared, exactCleared, check) <
                                    Score(bestErr, bestInv, bestCleared, bestExactCleared, bestCheck));
                if (better)
                {
                    bestCand = cand;
                    bestRes = cRes;
                    bestUsedMask = activeNlMask;
                    bestCleared = cleared;
                    bestCold = coldNow;
                    bestInv = invNow;
                    bestErr = cErr;
                    bestFullCover = candComplete;
                    bestActualContrib = actualContrib;
                    bestExactCleared = exactCleared;
                    bestCheck = check;
                    adaptiveKept = adaptivePivot;
                    if (cErr == 0 || (check.Quiet && candComplete && cleared >= mSolve && invNow == 0 && cErr <= initErr + 4))
                        break;
                    // Add a single batch of violated constraints. Later trials use the same
                    // products and solve these rows first within the spare pivot budget.
                    if (!check.Quiet && mHom == homWits.Length && trial < 13)
                    {
                        List<(int Cell, int Weight)[]> cuts = [];
                        quotient.Check(cRes, cuts);
                        foreach (var cut in cuts) AddGuard(mHom++, cut, lockedCol48);
                    }
                }
            }

            if (bestCand == null || bestRes == null || bestUsedMask == 0)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered, 0, 0);
                return false;
            }
            if (!allowPartialCover && !bestFullCover)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered,
                    Math.Max(0, bestActualContrib), Math.Max(0, bestExactCleared));
                return false;
            }

            nonlinearMask = bestUsedMask;
            beforeHelperWitnessesCleared = Math.Max(0, bestCleared);

            // Enforce S_1 \cap S_2 == empty strictly: helperWindowIds never includes any product in nonlinearMask!
            int maxDisjointHelpers = n - BitOperations.PopCount(nonlinearMask);
            int helperW = Math.Min(maxDisjointHelpers, TargetLinearHelperWidth(n, rng));
            int[] quotHelpers = SelectQuotientWindow(bestCand, bestRes, p, Math.Min(n, helperW + BitOperations.PopCount(nonlinearMask)), rng, out _);
            var hList = new List<int>(helperW);
            foreach (int t in quotHelpers)
            {
                if (((nonlinearMask >> t) & 1UL) == 0 && !hList.Contains(t))
                {
                    hList.Add(t);
                    if (hList.Count >= helperW) break;
                }
            }
            for (int t = 0; t < n && hList.Count < helperW; t++)
            {
                if (((nonlinearMask >> t) & 1UL) == 0 && !hList.Contains(t))
                    hList.Add(t);
            }
            helperWindowIds = [.. hList];

            // Fast first-order 1-coordinate projection across disjoint linear helpers S_1:
            // when strictSingleLegHelpers is true, each helper product t in S_1 is locked to AT MOST ONE leg across all steps
            // (and that exact leg is returned in helperAxes for CUDA Pass 0), preserving Theorem 1's W^T R(x) = 0 invariant identically.
            int[] lockedHelperAxis = new int[helperWindowIds.Length];
            Array.Fill(lockedHelperAxis, -1);
            for (int step = 0; step < 8 && bestErr > 0; step++)
            {
                int bestHi = -1, bestId = -1, bestVal = -1, bestDe = 0;
                for (int hi = 0; hi < helperWindowIds.Length; hi++)
                {
                    int t = helperWindowIds[hi];
                    int baseT = Width * t;
                    int fixedAx = strictSingleLegHelpers ? lockedHelperAxis[hi] : -1;
                    int hStart = fixedAx >= 0 ? 16 * fixedAx : 0;
                    int hEnd = fixedAx >= 0 ? 16 * fixedAx + 16 : Width;
                    for (int h = hStart; h < hEnd; h++)
                    {
                        if (lockedCol48[h]) continue;
                        int curV = Mod(bestCand[baseT + h], p);
                        for (int nv = 0; nv < p; nv++)
                        {
                            if (nv == curV) continue;
                            if (initClean && nv == 0 && curV != 0) continue;
                            int de = SingleCoordErrorDelta(bestCand, p, bestRes, baseT + h, nv);
                            if (de < bestDe) { bestDe = de; bestHi = hi; bestId = baseT + h; bestVal = nv; }
                        }
                    }
                }
                if (bestId < 0) break;
                int prevV = bestCand[bestId];
                bestCand[bestId] = bestVal;
                bool okProj = FullFeasible(bestCand, p);
                if (okProj)
                {
                    Evaluate216FastGate(bestCand, p, evalBasis, out int dP, out int sP);
                    if (dP > initSub.DeficientBlocks || sP > initSub.SpanDeficientBlocks) okProj = false;
                }
                if (okProj && checkFullSub)
                {
                    var pSub = Evaluate216(bestCand, p, evalBasis);
                    if (pSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks ||
                        (initClean && pSub.LocalRankSumDeficientBlocks > 0))
                        okProj = false;
                }
                if (!okProj)
                {
                    bestCand[bestId] = prevV;
                    break;
                }
                ApplySingleCoordResidualDelta(bestCand, p, bestRes, bestId, prevV, bestVal);
                bestErr += bestDe;
                if (strictSingleLegHelpers && lockedHelperAxis[bestHi] < 0)
                    lockedHelperAxis[bestHi] = bestId % Width / 16;
            }

            // Re-verify final coordinate-level coverage and witness clearance directly on the returned state bestCand / bestRes!
            CountOriginalInvisibleCoverage(bestCand, p, bestRes, invCells, out int finalActualContrib, out int finalExactCleared);
            int finalHomQuiet = CountAnnihilatedWitnesses(homWits, bestRes, p);
            bool finalComplete = initCover.ColdErrors == 0 && invCount == initCover.InvisibleErrors &&
                finalActualContrib == initCover.InvisibleErrors;
            coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered,
                finalActualContrib, finalExactCleared, finalHomQuiet, quotient!.Check(bestRes), adaptiveTried, adaptiveKept);
            if (!allowPartialCover && !finalComplete)
            {
                escapedX = baseX;
                nonlinearMask = 0;
                helperWindowIds = [];
                helperAxes = [];
                beforeHelperWitnessesCleared = 0;
                witnessesCleared = 0;
                outcome = NonlinearRepairOutcome.Failed;
                return false;
            }

            helperAxes = helperWindowIds.Length > 0
                ? SelectBlockAwareJointAxes(bestCand, p, helperWindowIds, null, rng)
                : [];
            for (int hi = 0; hi < lockedHelperAxis.Length; hi++)
                if (lockedHelperAxis[hi] >= 0)
                    helperAxes[hi] = lockedHelperAxis[hi];

            escapedX = bestCand;
            witnessesCleared = CountAnnihilatedWitnesses(mw.Witnesses, bestRes, p);
            stillObstructed = GetJacobianObstructionWitness(bestCand, p, bestRes).Obstructed;
            outcome = finalComplete ? NonlinearRepairOutcome.StrictFullCover : NonlinearRepairOutcome.PartialExploratory;
            return true;

            static int DrawNonCancellingDelta(int curValModP, int prime, Random random)
            {
                if (curValModP == 0 || prime <= 2) return 1 + random.Next(prime - 1);
                int cancel = prime - curValModP;
                int raw = 1 + random.Next(prime - 2);
                return raw >= cancel ? raw + 1 : raw;
            }

            static void CountOriginalInvisibleCoverage(int[] candX, int prime, int[] candRes, int[] origInvCells,
                out int actualContributing, out int exactCoeffZero)
            {
                int nProd = candX.Length / Width;
                actualContributing = 0;
                exactCoeffZero = 0;
                for (int i = 0; i < origInvCells.Length; i++)
                {
                    int u = origInvCells[i];
                    if (Mod(candRes[u], prime) == 0) exactCoeffZero++;
                    int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                    for (int t = 0; t < nProd; t++)
                    {
                        int bt = Width * t;
                        if (Mod(candX[bt + u0], prime) != 0 &&
                            Mod(candX[bt + 16 + u1], prime) != 0 &&
                            Mod(candX[bt + 32 + u2], prime) != 0)
                        {
                            actualContributing++;
                            break;
                        }
                    }
                }
            }

            static void CountInvisibleAndColdFast(int[] x, int prime, int[] residual, out int invisibleCount, out int coldCount)
            {
                int nProd = x.Length / Width;
                invisibleCount = 0;
                coldCount = 0;
                for (int cell = 0; cell < 4096; cell++)
                {
                    if (Mod(residual[cell], prime) == 0) continue;
                    int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                    int maxActive = 0;
                    for (int t = 0; t < nProd; t++)
                    {
                        int baseT = Width * t;
                        int cnt = (Mod(x[baseT + i0], prime) != 0 ? 1 : 0) +
                                  (Mod(x[baseT + 16 + i1], prime) != 0 ? 1 : 0) +
                                  (Mod(x[baseT + 32 + i2], prime) != 0 ? 1 : 0);
                        if (cnt > maxActive)
                        {
                            maxActive = cnt;
                            if (maxActive >= 2) break;
                        }
                    }
                    if (maxActive <= 1)
                    {
                        invisibleCount++;
                        if (maxActive == 0) coldCount++;
                    }
                }
            }
        }

        internal static int CountAnnihilatedWitnesses((int Cell, int Weight)[][] witnesses, ReadOnlySpan<int> residual, int p)
        {
            if (witnesses.Length == 0 || residual.Length < 4096 || p < 2) return 0;
            int cleared = 0;
            for (int q = 0; q < witnesses.Length; q++)
            {
                int dot = 0;
                var wq = witnesses[q];
                for (int wi = 0; wi < wq.Length; wi++)
                    dot += wq[wi].Weight * Mod(residual[wq[wi].Cell], p);
                if (dot % p == 0) cleared++;
            }
            return cleared;
        }
    }
}
