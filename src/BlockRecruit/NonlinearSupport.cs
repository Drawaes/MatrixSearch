internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private readonly record struct NonlinearSlot(int Prod, int FixedAxis, UInt128 LegalMask);
        private sealed record NonlinearSupport(List<NonlinearSlot> Slots, int RequiredCount,
            int[] LegCounts, List<int>[] Assignments);

        // Reserve a distinct product for each required pair of editable legs. Additional
        // products can then cover witness rows without reusing a reserved product.
        private static NonlinearSupport? SelectNonlinearSupport(int[] baseX, int p, int[]? evalBasis,
            ReadOnlySpan<bool> lockedCol48, MultiWitnessProfile mw, NonlinearCoverProfile initCover,
            int[] invCells, bool initClean, bool allowPartialCover, Random rng, out int selectedSupportCovered)
        {
            int n = baseX.Length / Width, m = mw.Witnesses.Length, invCount = invCells.Length;
            int targetK = TargetNonlinearProductWidth(n, initCover.SelectedCover.Length, rng, initClean, allowPartialCover);
            var chosen = new List<NonlinearSlot>(targetK);
            ulong usedProds = 0;
            UInt128 coveredInvisible = UInt128.Zero;

            foreach (var (prod, fixedAx) in initCover.SelectedCover)
            {
                if (chosen.Count >= targetK)
                    break;
                if (((usedProds >> prod) & 1UL) != 0)
                    continue;
                int a1 = (fixedAx + 1) % 3, a2 = (fixedAx + 2) % 3;
                bool hasFreeA1 = false, hasFreeA2 = false;
                for (int c = 0; c < 16; c++)
                {
                    if (!lockedCol48[16 * a1 + c])
                        hasFreeA1 = true;
                    if (!lockedCol48[16 * a2 + c])
                        hasFreeA2 = true;
                }
                if (!hasFreeA1 || !hasFreeA2)
                    continue;

                UInt128 rawMask = initCover.SlotSupportMasks != null ? initCover.SlotSupportMasks[3 * prod + fixedAx] : UInt128.Zero;
                UInt128 legalMask = UInt128.Zero;
                int sh1 = 8 - 4 * a1, sh2 = 8 - 4 * a2;
                for (UInt128 z = rawMask; z != UInt128.Zero; z &= z - 1)
                {
                    int b = (int)UInt128.TrailingZeroCount(z);
                    if ((uint)b >= (uint)invCount)
                        continue;
                    int cell = invCells[b];
                    if (!lockedCol48[16 * a1 + ((cell >> sh1) & 15)] && !lockedCol48[16 * a2 + ((cell >> sh2) & 15)])
                        legalMask |= UInt128.One << b;
                }
                chosen.Add(new(prod, fixedAx, legalMask));
                usedProds |= 1UL << prod;
                coveredInvisible |= legalMask;
            }
            int reqCoverSlots = chosen.Count;
            selectedSupportCovered = (int)UInt128.PopCount(coveredInvisible);
            bool fullCoverSelected = initCover.ColdErrors == 0 &&
                (initCover.AllInvisibleMask == UInt128.Zero || coveredInvisible == initCover.AllInvisibleMask);
            if (!allowPartialCover && !fullCoverSelected)
                return null;

            // Score remaining (product, fixedAxis) pairs against the multi-witness basis W^T to fill extra nonlinear slots.
            int[] slotWitnessHits = new int[3 * n];
            for (int q = 0; q < m; q++)
            {
                var wq = mw.Witnesses[q];
                for (int t = 0; t < n; t++)
                {
                    if (((usedProds >> t) & 1UL) != 0)
                        continue;
                    int baseT = Width * t;
                    bool hit0 = false, hit1 = false, hit2 = false;
                    for (int wi = 0; wi < wq.Length; wi++)
                    {
                        int cell = wq[wi].Cell;
                        if (!hit0 && Mod(baseX[baseT + (cell >> 8)], p) != 0)
                            hit0 = true;
                        if (!hit1 && Mod(baseX[baseT + 16 + ((cell >> 4) & 15)], p) != 0)
                            hit1 = true;
                        if (!hit2 && Mod(baseX[baseT + 32 + (cell & 15)], p) != 0)
                            hit2 = true;
                        if (hit0 && hit1 && hit2)
                            break;
                    }
                    if (hit0)
                        slotWitnessHits[3 * t]++;
                    if (hit1)
                        slotWitnessHits[3 * t + 1]++;
                    if (hit2)
                        slotWitnessHits[3 * t + 2]++;
                }
            }

            int[] legNnzAll = new int[3 * n];
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a, cnt = 0;
                    for (int c = 0; c < 16; c++)
                        if (Mod(baseX[off + c], p) != 0)
                            cnt++;
                    legNnzAll[3 * t + a] = cnt;
                }

            var (ancMask, ancNeed) = DetectPartialAncestorConstraint(baseX, p, evalBasis);
            while (chosen.Count < targetK)
            {
                int bestT = -1, bestFixed = -1, bestSc = int.MinValue;
                for (int t = 0; t < n; t++)
                {
                    if (((usedProds >> t) & 1UL) != 0)
                        continue;
                    int ancBonus = ancNeed > 0 && ((ancMask >> t) & 1UL) != 0 ? 12 : 0;
                    for (int fAx = 0; fAx < 3; fAx++)
                    {
                        int hits = slotWitnessHits[3 * t + fAx];
                        if (hits <= 0)
                            continue;
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        bool ok1 = false, ok2 = false;
                        for (int c = 0; c < 16; c++)
                        {
                            if (!lockedCol48[16 * a1 + c])
                                ok1 = true;
                            if (!lockedCol48[16 * a2 + c])
                                ok2 = true;
                        }
                        if (!ok1 || !ok2)
                            continue;
                        int spillPen = legNnzAll[3 * t + fAx] * (1 + Math.Min(legNnzAll[3 * t + a1], legNnzAll[3 * t + a2]));
                        int sc = 16 * hits + ancBonus - spillPen + rng.Next(8);
                        if (sc > bestSc)
                        {
                            bestSc = sc;
                            bestT = t;
                            bestFixed = fAx;
                        }
                    }
                }
                if (bestT < 0)
                    break;
                chosen.Add(new(bestT, bestFixed, UInt128.Zero));
                usedProds |= 1UL << bestT;
            }
            if (chosen.Count == 0)
                return null;
            var assigned = AssignInvisibleCells(chosen, reqCoverSlots, coveredInvisible, invCells, legNnzAll,
                allowPartialCover, rng);
            return new(chosen, reqCoverSlots, legNnzAll, assigned);
        }

        // Assign each invisible cell to one product. Reuse coordinates already open
        // on the required legs to limit errors outside the assigned cells.
        private static List<int>[] AssignInvisibleCells(List<NonlinearSlot> chosen, int reqCoverSlots,
            UInt128 coveredInvisible, int[] invCells, int[] legNnzAll, bool allowPartialCover, Random rng)
        {
            int k = chosen.Count, invCount = invCells.Length;
            var assignedInvCells = new List<int>[k];
            for (int sl = 0; sl < k; sl++)
                assignedInvCells[sl] = new List<int>(8);
            if (reqCoverSlots > 0 && coveredInvisible != UInt128.Zero)
            {
                ushort[] opened1 = new ushort[reqCoverSlots];
                ushort[] opened2 = new ushort[reqCoverSlots];
                var pendingBits = new List<(int Deg, int Bit)>(invCount);
                for (int b = 0; b < invCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    if ((coveredInvisible & bit) == UInt128.Zero)
                        continue;
                    int deg = 0, sole = -1;
                    for (int sl = 0; sl < reqCoverSlots; sl++)
                        if ((chosen[sl].LegalMask & bit) != UInt128.Zero)
                        {
                            deg++;
                            sole = sl;
                        }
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
                        if ((chosen[sl].LegalMask & bit) == UInt128.Zero)
                            continue;
                        int t = chosen[sl].Prod, fAx = chosen[sl].FixedAxis;
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        int c1 = (cell >> (8 - 4 * a1)) & 15, c2 = (cell >> (8 - 4 * a2)) & 15;
                        int newC1 = ((opened1[sl] >> c1) & 1) == 0 ? 1 : 0;
                        int newC2 = ((opened2[sl] >> c2) & 1) == 0 ? 1 : 0;
                        int cost = legNnzAll[3 * t + fAx] * (newC1 * (1 + legNnzAll[3 * t + a2]) + newC2 * (1 + legNnzAll[3 * t + a1])) +
                            2 * assignedInvCells[sl].Count;
                        if (cost < bestCost)
                        {
                            bestCost = cost;
                            bestSl = sl;
                        }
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

            // Exploratory high-deficit trials sometimes limit each slot to two cells
            // so subsequent linear passes have less collateral to remove.
            bool boundedLivePartial = allowPartialCover && invCount >= 10 && rng.Next(2) == 1;
            if (boundedLivePartial)
            {
                for (int sl = 0; sl < reqCoverSlots; sl++)
                {
                    if (assignedInvCells[sl].Count > 2)
                        assignedInvCells[sl].RemoveRange(2, assignedInvCells[sl].Count - 2);
                }
            }
            return assignedInvCells;
        }
    }
}
