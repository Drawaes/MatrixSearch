using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Exact distinct-product two-leg fixed-support set-cover profile for linearly invisible residual coordinates
        // (cells u = (i, j, k) with R_u != 0 where every product vanishes on at least two of (i, j, k), forcing e_u^T J(x) = 0).
        // Enforces at most one fixed axis per distinct product (Proposition 1(3)); when the node budget expires before closing
        // the optimality gap, IsExact is false, LowerBound <= UpperBound bracket kappa_2(P), and TwoLegCoverSize equals LowerBound.
        internal readonly record struct NonlinearCoverProfile(
            int InvisibleErrors,
            int ColdErrors,
            int TargetInvisibleErrors,
            int TwoLegCoverSize,
            int MaxSingleLegTouch,
            (int Product, int FixedAxis)[] SelectedCover,
            int[] ColdCells,
            bool IsExact = true,
            int LowerBound = 0,
            int UpperBound = 0,
            int RelaxedLowerBound = 0,
            UInt128 AllInvisibleMask = default,
            UInt128[]? SlotSupportMasks = null,
            int[]? InvisibleCells = null);

        // Computes linearly invisible residual counts, cold (0-leg) residual coordinates, and the exact minimum
        // fixed-leg support cover (branch-and-bound over UInt128 up to 128 invisible coordinates) required for any
        // simultaneous update modifying at most two legs per product to touch every non-cold invisible residual entry.
        internal static NonlinearCoverProfile ComputeNonlinearSupportCover(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> residual)
        {
            int n = x.Length / Width;
            if (n == 0 || p < 2 || residual.Length < 4096)
                return new(0, 0, 0, 0, 0, [], []);

            int invisible = 0, cold = 0, targetInv = 0, bitCount = 0;
            List<int> coldCells = [];
            Span<int> invCells = stackalloc int[128];
            Span<ulong> support = stackalloc ulong[Width];
            x = ReducedCoordinates(x, p);
            FillCoordinateSupport(x, support);
            var sets = new UInt128[3 * n];

            for (int u = 0; u < 4096; u++)
            {
                if (residual[u] == 0 || residual[u] % p == 0)
                    continue;
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                ulong a = support[u0], b = support[16 + u1], c = support[32 + u2];

                // A coordinate is visible to the Jacobian if any one product
                // has two nonzero legs there.
                if (((a & b) | ((a | b) & c)) != 0)
                    continue;
                invisible++;
                if ((u0 & 3) == u1 >> 2 && (u1 & 3) == u2 >> 2 && (u2 & 3) == u0 >> 2)
                    targetInv++;

                if ((a | b | c) == 0)
                {
                    cold++;
                    coldCells.Add(u);
                    continue;
                }

                if (bitCount == invCells.Length)
                    continue;
                invCells[bitCount] = u;
                UInt128 bit = UInt128.One << bitCount++;
                AddSlots(sets, a, 0, bit);
                AddSlots(sets, b, 1, bit);
                AddSlots(sets, c, 2, bit);
            }

            static void AddSlots(UInt128[] sets, ulong owners, int axis, UInt128 bit)
            {
                for (; owners != 0; owners &= owners - 1)
                    sets[3 * BitOperations.TrailingZeroCount(owners) + axis] |= bit;
            }

            if (bitCount == 0)
                return new(invisible, cold, targetInv, 0, 0, [], [.. coldCells],
                    SlotSupportMasks: sets, InvisibleCells: []);

            UInt128 allBits = bitCount == 128 ? UInt128.MaxValue : (UInt128.One << bitCount) - 1;
            int maxTouch = 0;
            foreach (var set in sets)
                maxTouch = Math.Max(maxTouch, (int)UInt128.PopCount(set));

            int[] slotSpillCost = new int[3 * n];
            for (int t = 0; t < n; t++)
            {
                int a = 16 - x.Slice(Width * t, 16).Count(0);
                int b = 16 - x.Slice(Width * t + 16, 16).Count(0);
                int c = 16 - x.Slice(Width * t + 32, 16).Count(0);
                slotSpillCost[3 * t] = a * (1 + b + c);
                slotSpillCost[3 * t + 1] = b * (1 + c + a);
                slotSpillCost[3 * t + 2] = c * (1 + a + b);
            }

            // Step 1: Prune dominated axes ONLY within the SAME product t (same ownership bit 1UL << t),
            // keeping all distinct product owners so cross-product ownership constraints are never relaxed.
            var candidates = new List<(UInt128 Mask, int Slot, int Prod, int Axis, int Pop)>(sets.Length);
            for (int t = 0; t < n; t++)
            {
                for (int a = 0; a < 3; a++)
                {
                    UInt128 ma = sets[3 * t + a];
                    if (ma == UInt128.Zero)
                        continue;
                    bool sameProdDominated = false;
                    for (int b = 0; b < 3; b++)
                    {
                        if (b == a)
                            continue;
                        UInt128 mb = sets[3 * t + b];
                        if ((ma & mb) == ma && (mb != ma || b < a))
                        {
                            sameProdDominated = true;
                            break;
                        }
                    }
                    if (!sameProdDominated)
                        candidates.Add((ma, 3 * t + a, t, a, (int)UInt128.PopCount(ma)));
                }
            }
            candidates.Sort((a, b) =>
            {
                int cmp = b.Pop.CompareTo(a.Pop);
                if (cmp != 0)
                    return cmp;
                int spCmp = slotSpillCost[a.Slot].CompareTo(slotSpillCost[b.Slot]);
                return spCmp != 0 ? spCmp : a.Slot.CompareTo(b.Slot);
            });

            // Step 2: Compute a valid distinct-product greedy upper bound first (breaking equal-gain ties by minimum leg-density spill).
            var greedyPick = new List<int>(8);
            ulong greedyUsed = 0;
            UInt128 remGreedy = allBits;
            while (remGreedy != UInt128.Zero)
            {
                int bestIdx = -1, bestGain = 0, bestCost = int.MaxValue;
                for (int i = 0; i < candidates.Count; i++)
                {
                    if ((greedyUsed & (1UL << candidates[i].Prod)) != 0)
                        continue;
                    int g = (int)UInt128.PopCount(candidates[i].Mask & remGreedy);
                    int sc = slotSpillCost[candidates[i].Slot];
                    if (g > bestGain || (g == bestGain && g > 0 && sc < bestCost))
                    {
                        bestGain = g;
                        bestCost = sc;
                        bestIdx = i;
                    }
                }
                if (bestIdx < 0)
                    break;
                greedyPick.Add(candidates[bestIdx].Slot);
                greedyUsed |= 1UL << candidates[bestIdx].Prod;
                remGreedy &= ~candidates[bestIdx].Mask;
            }
            bool greedyCoveredAll = remGreedy == UInt128.Zero;

            // Step 3: Compute the fast relaxed set-cover lower bound (ignoring product-uniqueness) and test
            // whether the relaxed cover admits a direct distinct-product owner assignment via bipartite matching.
            int maxPopGlobal = candidates.Count > 0 ? candidates[0].Pop : 1;
            int relaxedLb = (bitCount + maxPopGlobal - 1) / maxPopGlobal;
            bool relaxedExact = true;
            UInt128[]? relaxedSolutionMasks = null;
            {
                var relMaximal = new List<(UInt128 Mask, int Pop)>(candidates.Count);
                for (int i = 0; i < candidates.Count; i++)
                {
                    UInt128 mi = candidates[i].Mask;
                    bool dom = false;
                    for (int j = 0; j < candidates.Count; j++)
                    {
                        if (i == j)
                            continue;
                        UInt128 mj = candidates[j].Mask;
                        if ((mi & mj) == mi && (mj != mi || j < i))
                        {
                            dom = true;
                            break;
                        }
                    }
                    if (!dom)
                        relMaximal.Add((mi, candidates[i].Pop));
                }
                relMaximal.Sort((a, b) => b.Pop.CompareTo(a.Pop));
                var relByBit = new int[bitCount][];
                for (int b = 0; b < bitCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    var list = new List<int>(8);
                    for (int i = 0; i < relMaximal.Count; i++)
                        if ((relMaximal[i].Mask & bit) != UInt128.Zero)
                            list.Add(i);
                    relByBit[b] = [.. list];
                }
                int relCap = greedyCoveredAll ? greedyPick.Count : n;
                HashSet<(UInt128, int)> relSeen = [];
                var relChosen = new UInt128[Math.Max(1, relCap + 1)];
                int relNodes = 0;
                const int maxRelNodes = 16384;
                bool relBudgetHit = false;

                bool FindRelaxed(UInt128 rem, int left, int depth)
                {
                    if (rem == UInt128.Zero)
                        return true;
                    if (left <= 0 || (int)UInt128.PopCount(rem) > left * maxPopGlobal)
                        return false;
                    if (relNodes >= maxRelNodes)
                    {
                        relBudgetHit = true;
                        return false;
                    }
                    if (!relSeen.Add((rem, left)))
                        return false;
                    relNodes++;

                    int pivBit = (int)UInt128.TrailingZeroCount(rem);
                    int pivDeg = relByBit[pivBit].Length;
                    if (pivDeg > 1)
                    {
                        for (UInt128 z = rem & (rem - 1); z != UInt128.Zero; z &= z - 1)
                        {
                            int b = (int)UInt128.TrailingZeroCount(z);
                            int d = relByBit[b].Length;
                            if (d < pivDeg)
                            {
                                pivBit = b;
                                pivDeg = d;
                                if (pivDeg <= 1)
                                    break;
                            }
                        }
                    }
                    if (pivDeg == 0)
                        return false;
                    foreach (int idx in relByBit[pivBit])
                    {
                        relChosen[depth] = relMaximal[idx].Mask;
                        if (FindRelaxed(rem & ~relMaximal[idx].Mask, left - 1, depth + 1))
                            return true;
                    }
                    return false;
                }

                for (int k = relaxedLb; k <= relCap; k++)
                {
                    relSeen.Clear();
                    relBudgetHit = false;
                    if (FindRelaxed(allBits, k, 0))
                    {
                        relaxedLb = k;
                        relaxedSolutionMasks = relChosen[..k].ToArray();
                        break;
                    }
                    if (relBudgetHit)
                    {
                        relaxedExact = false;
                        break;
                    }
                    relaxedLb = k + 1;
                }
            }

            int lowerBound = Math.Max(1, relaxedLb);
            int upperBound = greedyCoveredAll ? greedyPick.Count : n + 1;
            int[] bestPick = greedyCoveredAll ? [.. greedyPick] : [];

            // Fast Hall-matching lift: check if the relaxed optimum masks already admit pairwise-distinct product owners.
            if (relaxedExact && relaxedSolutionMasks is { Length: > 0 } relMasks && relMasks.Length < upperBound)
            {
                int rk = relMasks.Length;
                var ownersPerMask = new int[rk][];
                bool allHaveOwners = true;
                for (int q = 0; q < rk; q++)
                {
                    UInt128 targetM = relMasks[q];
                    var oList = new List<int>(4);
                    for (int i = 0; i < candidates.Count; i++)
                        if ((candidates[i].Mask & targetM) == targetM)
                            oList.Add(i);
                    if (oList.Count == 0)
                    {
                        allHaveOwners = false;
                        break;
                    }
                    oList.Sort((i1, i2) => slotSpillCost[candidates[i1].Slot].CompareTo(slotSpillCost[candidates[i2].Slot]));
                    ownersPerMask[q] = [.. oList];
                }
                if (allHaveOwners)
                {
                    int[] orderQ = Enumerable.Range(0, rk).OrderBy(q => ownersPerMask[q].Length).ToArray();
                    int[] assignedSlot = new int[rk];
                    bool MatchOwners(int pos, ulong used)
                    {
                        if (pos == rk)
                            return true;
                        int q = orderQ[pos];
                        foreach (int candIdx in ownersPerMask[q])
                        {
                            ulong pBit = 1UL << candidates[candIdx].Prod;
                            if ((used & pBit) != 0)
                                continue;
                            assignedSlot[q] = candidates[candIdx].Slot;
                            if (MatchOwners(pos + 1, used | pBit))
                                return true;
                        }
                        return false;
                    }
                    if (MatchOwners(0, 0))
                    {
                        bestPick = assignedSlot;
                        upperBound = rk;
                        lowerBound = rk;
                    }
                }
            }

            // Step 4: Iterative-deepening exact distinct-product search with (rem, usedProductsMask, left) memoization
            // and explicit budget-exhaustion tracking so an unfinished search never overstates LowerBound.
            bool isExact = lowerBound == upperBound;
            if (!isExact && lowerBound < upperBound)
            {
                var byBit = new int[bitCount][];
                for (int b = 0; b < bitCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    var list = new List<int>(8);
                    for (int i = 0; i < candidates.Count; i++)
                        if ((candidates[i].Mask & bit) != UInt128.Zero)
                            list.Add(i);
                    byBit[b] = [.. list];
                }

                const int maxNodes = 65536;
                int totalNodes = 0;
                HashSet<(UInt128 Rem, ulong Used, int Left)> seenStates = [];
                int[] curPick = new int[Math.Min(n, upperBound)];

                for (int target = lowerBound; target < upperBound && target <= n; target++)
                {
                    seenStates.Clear();
                    bool budgetHit = false;

                    bool SearchDistinct(UInt128 rem, ulong used, int left, int depth)
                    {
                        if (rem == UInt128.Zero)
                            return true;
                        if (left <= 0)
                            return false;

                        int maxAvailPop = 0;
                        for (int i = 0; i < candidates.Count; i++)
                        {
                            if ((used & (1UL << candidates[i].Prod)) == 0)
                            {
                                maxAvailPop = candidates[i].Pop; // candidates is sorted by descending Pop!
                                break;
                            }
                        }
                        if (maxAvailPop == 0 || (int)UInt128.PopCount(rem) > left * maxAvailPop)
                            return false;

                        if (totalNodes >= maxNodes)
                        {
                            budgetHit = true;
                            return false;
                        }
                        if (!seenStates.Add((rem, used, left)))
                            return false;
                        totalNodes++;

                        // Choose the uncovered bit with the fewest currently unused covering options.
                        int pivotBit = -1, pivotDeg = int.MaxValue;
                        for (UInt128 z = rem; z != UInt128.Zero; z &= z - 1)
                        {
                            int b = (int)UInt128.TrailingZeroCount(z);
                            var bOpts = byBit[b];
                            int deg = 0;
                            for (int i = 0; i < bOpts.Length; i++)
                                if ((used & (1UL << candidates[bOpts[i]].Prod)) == 0)
                                    deg++;
                            if (deg < pivotDeg)
                            {
                                pivotBit = b;
                                pivotDeg = deg;
                                if (pivotDeg <= 1)
                                    break;
                            }
                        }
                        if (pivotDeg == 0 || pivotBit < 0)
                            return false;

                        var opts = byBit[pivotBit];
                        var triedTransitions = opts.Length > 3 ? new HashSet<(UInt128, ulong)>(opts.Length) : null;
                        for (int k = 0; k < opts.Length; k++)
                        {
                            int idx = opts[k];
                            ulong prodBit = 1UL << candidates[idx].Prod;
                            if ((used & prodBit) != 0)
                                continue;
                            UInt128 nextRem = rem & ~candidates[idx].Mask;
                            if (triedTransitions != null && !triedTransitions.Add((nextRem, prodBit)))
                                continue;
                            curPick[depth] = candidates[idx].Slot;
                            if (SearchDistinct(nextRem, used | prodBit, left - 1, depth + 1))
                                return true;
                            if (budgetHit)
                                return false;
                        }
                        return false;
                    }

                    if (SearchDistinct(allBits, 0, target, 0))
                    {
                        bestPick = curPick[..target].ToArray();
                        upperBound = target;
                        lowerBound = target;
                        isExact = true;
                        break;
                    }
                    if (budgetHit)
                    {
                        isExact = false;
                        break;
                    }
                    lowerBound = target + 1;
                }
                if (lowerBound == upperBound)
                    isExact = true;
            }

            var selected = new (int Product, int FixedAxis)[bestPick.Length];
            for (int i = 0; i < bestPick.Length; i++)
                selected[i] = (bestPick[i] / 3, bestPick[i] % 3);

            // A feasible selection on a prefix certifies only a lower bound on the full problem.
            // n + 1 denotes that no feasible upper bound is available for the n owners.
            if (invisible - cold > bitCount)
            {
                isExact = false;
                upperBound = n + 1;
            }
            return new(invisible, cold, targetInv, lowerBound, maxTouch, selected, [.. coldCells],
                IsExact: isExact, LowerBound: lowerBound, UpperBound: upperBound,
                RelaxedLowerBound: Math.Min(relaxedLb, lowerBound),
                AllInvisibleMask: allBits, SlotSupportMasks: sets, InvisibleCells: invCells[..bitCount].ToArray());
        }
    }
}
