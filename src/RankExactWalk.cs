internal static partial class RankGpu
{
    internal sealed record ExactNode(int[] Values, ulong Key);
    internal sealed partial class Progress
    {
        public ExactNode[] ExactPool { get; set; } = [];
        public long ExactWalks { get; set; }
        public long RecursiveWalks { get; set; }
        public long ExactSplits { get; set; }
        public long AlignedSplits { get; set; }
        public long ExactFlips { get; set; }
        public long ExactMerges { get; set; }
        public long Returned48 { get; set; }
        public long Distinct48 { get; set; }
        public long WalkScreens { get; set; }
        public long WalkFits { get; set; }
        public long WalkStarts { get; set; }
        public long WalkPromising { get; set; }
        public long WalkRecovered { get; set; }
        public long ExactSeeds { get; set; }
        public long[] Heights { get; set; } = new long[8];
    }

    private const int WalkGrid = 16;
    private static bool BalanceTerm(int[] f, int start)
    {
        for (int offset = 0; offset < 32; offset += 16)
        {
            var leg = f.AsSpan(start + offset, 16);
            while (leg.ContainsAnyExceptInRange(-WalkGrid, WalkGrid))
            {
                for (int i = 0; i < 16; i++)
                {
                    if ((leg[i] & 1) != 0 || Math.Abs(f[start + 32 + i]) > WalkGrid * 32)
                        return false;
                    leg[i] /= 2;
                    f[start + 32 + i] *= 2;
                }
            }
            if (!leg.ContainsAnyExcept(0))
                return false;
        }
        var w = f.AsSpan(start + 32, 16);
        return w.ContainsAnyExcept(0) && !w.ContainsAnyExceptInRange(-64 * WalkGrid, 64 * WalkGrid);
    }

    private static bool ValidNode(int[] f) => f.Length >= 48 * Width && f.Length <= 56 * Width &&
        f.Length % Width == 0 && !f.Where((x, j) => Math.Abs((long)x) > GridLimit(j, WalkGrid)).Any() &&
        HasProducts(f) && !GridResidual(f, WalkGrid).AsSpan().ContainsAnyExcept(0);

    private static void ValidateExactWalk(Progress h)
    {
        if (h.Heights.Length == 4)
        {
            h.Heights = [.. h.Heights, 0, 0, 0, 0];
            if (h.ExactPool.Any(x => !ValidNode(x.Values) || x.Key != LegacyWalkKey(x.Values)))
                throw new InvalidDataException("Invalid legacy walk");
            h.ExactPool = h.ExactPool.Select(x => new ExactNode(x.Values, WalkKey(x.Values))).ToArray();
        }
        if (h.RationalSeeds.Length > 12 || h.CurveDeletionStarts < 0 ||
            h.RationalSeeds.Any(x => x.Length != 48 * Width || x.Any(v => Math.Abs((long)v) > 64L * Scale) || !HasProducts(x) || !Exact(x)))
            throw new InvalidDataException("Invalid rational curve endpoint");
        RestoreCurves(h);
        if (h.Heights.Length != 8 || h.Unexplored.Length > 32 || h.CurveSeeds.Length > 24 ||
            h.Unexplored.Any(x => !ValidNode(x.Values) || x.Key != WalkKey(x.Values)) ||
            h.CurveSeeds.Any(x => x.Length != 48 * Width || !ValidNode(x)) || h.ExactPool.Length > 20 || h.RecentTargets.Length > 256 ||
            h.ExactPool.Any(x => !ValidNode(x.Values) || x.Key != WalkKey(x.Values)))
            throw new InvalidDataException("Invalid exact walk");
    }

    private static ulong WalkKey(int[] f) => MixGroup(LegacyWalkKey(f) ^ WeightedTraceKey(f, WalkGrid));
    private static ulong LegacyWalkKey(int[] f) => MixGroup(FamilyKey(f, WalkGrid) ^ StructureKey(f, WalkGrid, []));

    // Build shared factors even on an isolated formula. Prefer a difference
    // parallel to a third term, so the split creates two possible flips.
    private static int[]? SplitAligned(int[] f, Random rng, out bool aligned)
    {
        aligned = false;
        int n = f.Length / Width;
        int[]? fallback = null;
        int first = rng.Next(3);
        int[] order = Enumerable.Range(0, n).ToArray();
        rng.Shuffle(order);
        bool aim = rng.Next(4) != 0;
        for (int turn = 0; turn < 3; turn++)
        {
            int leg = (first + turn) % 3, off = 16 * leg;
            for (int i = 0; i < (aim ? Math.Min(n, 12) : n); i++)
                for (int j = 1; j < n; j++)
                {
                    int a = order[i] * Width, b = order[(i + j) % n] * Width;
                    if (ParallelLeg(f, a + off, b + off, out _, out _))
                        continue;
                    int sign = rng.Next(2) * 2 - 1;
                    for (int s = 0; s < 2; s++, sign = -sign)
                    {
                        bool hit = false;
                        if (aim)
                        {
                            for (int c = off; c < f.Length; c += Width)
                            {
                                if (c == a + off || c == b + off)
                                    continue;
                                int num = 0, den = 0;
                                for (int m = 0; m < 16; m++)
                                {
                                    int x = f[a + off + m] - sign * f[b + off + m], y = f[c + m];
                                    if ((x == 0) != (y == 0))
                                        break;
                                    if (y != 0 && den == 0)
                                    {
                                        num = x;
                                        den = y;
                                    }
                                    if (x * den != y * num)
                                        break;
                                    if (m == 15 && den != 0)
                                        hit = true;
                                }
                                if (hit)
                                    break;
                            }
                        }
                        if (!hit && fallback != null)
                            continue;
                        int[] g = [.. f, .. f.AsSpan(a, Width)];
                        for (int m = 0; m < 16; m++)
                        {
                            int part = sign * f[b + off + m];
                            g[a + off + m] -= part;
                            g[f.Length + off + m] = part;
                        }
                        if (!BalanceTerm(g, a) || !BalanceTerm(g, f.Length))
                            continue;
                        if (hit || !aim)
                        {
                            aligned = hit;
                            return g;
                        }
                        fallback = g;
                    }
                }
        }
        return fallback;
    }

    private static int[]? WalkFlip(int[] f, Random rng, Progress h, HashSet<ulong> visited, bool seekMerge = false)
    {
        int[] order = Enumerable.Range(0, f.Length / Width).ToArray();
        rng.Shuffle(order);
        int first = rng.Next(3);
        foreach (int i in order)
            foreach (int j in order)
            {
                if (i == j)
                    continue;
                int a = i * Width, b = j * Width;
                for (int turn = 0; turn < 3; turn++)
                {
                    int leg = (turn + first) % 3;
                    if (!ParallelLeg(f, a + 16 * leg, b + 16 * leg, out int num, out int den))
                        continue;
                    int u = 16 * ((leg + 1) % 3), v = 16 * ((leg + 2) % 3);
                    if (ParallelLeg(f, a + u, b + u, out _, out _) || ParallelLeg(f, a + v, b + v, out _, out _))
                        continue;
                    int sign = rng.Next(2) * 2 - 1;
                    int[] steps = [2 * sign, -2 * sign, sign, -sign, 4 * sign, -4 * sign];
                    if (rng.Next(3) == 0)
                        rng.Shuffle(steps);
                    foreach (int step in steps)
                    {
                        var g = (int[])f.Clone();
                        bool ok = true;
                        for (int k = 0; k < 16; k++)
                        {
                            long x = (long)num * step * f[b + u + k], y = step * f[a + v + k];
                            if (x % (2 * den) != 0 || y % 2 != 0)
                            {
                                ok = false;
                                break;
                            }
                            g[a + u + k] += (int)(x / (2 * den));
                            g[b + v + k] -= (int)(y / 2);
                        }
                        if (ok && BalanceTerm(g, a) && BalanceTerm(g, b) &&
                            (!seekMerge || OpensMerge(g, a) || OpensMerge(g, b)) && FreshMove(h, visited, g))
                            return g;
                    }
                }
            }
        return null;
    }

    private static bool OpensMerge(int[] f, int a)
    {
        for (int b = 0; b < f.Length; b += Width)
        {
            if (b == a)
                continue;
            int matches = 0;
            for (int l = 0; l < Width; l += 16)
                if (ParallelLeg(f, a + l, b + l, out _, out _) && ++matches == 2)
                    return true;
        }
        return false;
    }

    // Parallel pairs on two legs can be merged after moving their common
    // scale onto the remaining leg. An exact cancellation removes both.
    private static int[]? WalkMerge(int[] f, Random rng, Progress? h = null, HashSet<ulong>? visited = null)
    {
        int[] order = Enumerable.Range(0, f.Length / Width).ToArray();
        rng.Shuffle(order);
        foreach (int i in order)
            foreach (int j in order)
            {
                if (i == j)
                    continue;
                int a = i * Width, b = j * Width;
                for (int l = 0; l < 3; l++)
                {
                    int u = 16 * l, v = 16 * ((l + 1) % 3), w = 16 * ((l + 2) % 3);
                    if (!ParallelLeg(f, a + u, b + u, out int x, out int y) ||
                        !ParallelLeg(f, a + v, b + v, out int z, out int t))
                        continue;
                    var g = (int[])f.Clone();
                    bool ok = true;
                    for (int k = 0; k < 16; k++)
                    {
                        long delta = (long)x * z * f[b + w + k];
                        if (delta % (y * t) != 0)
                        {
                            ok = false;
                            break;
                        }
                        g[a + w + k] += (int)(delta / (y * t));
                    }
                    if (!ok)
                        continue;
                    if (!g.AsSpan(a + w, 16).ContainsAnyExcept(0))
                    {
                        int left = Math.Min(a, b), right = Math.Max(a, b);
                        int[] reduced = [.. f.AsSpan(0, left), .. f.AsSpan(left + Width, right - left - Width), .. f.AsSpan(right + Width)];
                        if (visited == null || FreshMove(h!, visited, reduced))
                            return reduced;
                        continue;
                    }
                    if (BalanceTerm(g, a))
                    {
                        int[] reduced = [.. g.AsSpan(0, b), .. g.AsSpan(b + Width)];
                        if (visited == null || FreshMove(h!, visited, reduced))
                            return reduced;
                    }
                }
            }
        return null;
    }

    private static int[]? ExactWalk(Progress h, double[]? source, Random rng, out int[]? seed)
    {
        seed = null;
        if (source?.Length != 48 * Width)
            return null;
        if (CheckCurveMerges(h) is { } merged)
            return merged;
        if (h.ExactPool.Length == 0)
        {
            var original = RepairControl(source, 0, out int d);
            if (original == null)
                return null;
            var start = Array.ConvertAll(original, x => x * (WalkGrid / d));
            if (!ValidNode(start))
                throw new InvalidOperationException("Invalid exact start");
            h.ExactPool = [new(start, WalkKey(start))];
        }
        if (h.FamilyRuns == 0 || h.ExactWalks % 256 == 0)
        {
            int[] center = h.ExactPool.Last(x => x.Values.Length == 48 * Width).Values;
            if (h.FamilyRuns % 3 == 1 && h.CurveSeeds.Length > 0)
                center = h.CurveSeeds[rng.Next(h.CurveSeeds.Length)];
            if (h.FamilyRuns % 3 == 2)
            {
                var alternate = Array.ConvertAll(OrbitPlans.Value[2].Seed, x => (int)Math.Round(x * WalkGrid));
                if (Enumerable.Range(0, 48).All(i => BalanceTerm(alternate, i * Width)) && ValidNode(alternate))
                    center = alternate;
            }
            if (ExploreTangent(h, center, rng) is { } exact)
                return exact;
        }
        int height = 49 + (int)(h.ExactWalks++ % 8);
        var choices = h.ExactPool.Where(x => x.Values.Length <= height * Width).ToArray();
        var f = (h.ExactWalks % 3 == 1 ? choices[0] : choices[rng.Next(choices.Length)]).Values;
        if (h.ExactWalks % 5 == 0 && h.CurveSeeds.Length != 0)
        {
            f = h.CurveSeeds[(int)(h.TangentStarts++ % h.CurveSeeds.Length)];
        }
        else if (h.ExactWalks % 11 == 0)
        {
            f = HybridControl(height, rng);
            h.HybridWalks++;
        }
        else if (h.ExactWalks % 7 == 0)
        {
            f = Array.ConvertAll(RecursiveSeed, x => (int)(x * WalkGrid));
            h.RecursiveWalks++;
        }
        else if (h.ExactWalks % 3 != 0 && h.Unexplored.Where(x => x.Values.Length <= height * Width)
                .OrderByDescending(x => x.Distance + Math.Min(64, (h.ExactWalks - x.Round) / 8)).FirstOrDefault() is { } next)
        {
            f = next.Values;
            h.Unexplored = h.Unexplored.Where(x => x != next).ToArray();
            h.ResumedBranches++;
        }
        if (h.ExactWalks % 16 == 4)
            f = SixProducts.Value[(int)(h.ExactWalks / 16 * 197 % 768)].ToArray();
        var parent = f;
        HashSet<ulong> visited = [StateHash(f)];
        while (f.Length < height * Width)
        {
            var split = SplitAligned(f, rng, out bool aligned);
            if (split == null)
                break;
            h.ExactSplits++;
            if (aligned)
                h.AlignedSplits++;
            if (!FreshMove(h, visited, split))
                break;
            f = split;
            if (WalkFlip(f, rng, h, visited) is { } flipped)
            {
                f = flipped;
                h.ExactFlips++;
            }
        }
        if (f.Length > 48 * Width)
        {
            var heights = (long[])h.Heights.Clone();
            heights[f.Length / Width - 49]++;
            h.Heights = heights;
        }
        bool deep = h.ExactWalks % 3 != 0;
        if (deep)
            h.LongWalks++;
        int steps = deep ? 48 : 16;
        for (int step = 0; step < steps; step++)
        {
            if (step == 8 || step == 24)
                OfferBranch(h, f, parent);
            if (step > 0 || rng.Next(2) == 0)
            {
                if (WalkMerge(f, rng, h, visited) is { } compressed)
                {
                    h.ExactMerges++;
                    f = compressed;
                    if (f.Length < 48 * Width)
                        return VerifiedGrid(f, WalkGrid) ??
                        throw new InvalidOperationException("Invalid compression");
                    continue;
                }
            }
            var changed = step >= 2 && step % 3 == 2 ? WalkFlip(f, rng, h, visited, true) : null;
            changed ??= WalkFlip(f, rng, h, visited);
            if (changed == null)
                break;
            f = changed;
            h.ExactFlips++;
        }
        if (!ValidNode(f))
            throw new InvalidOperationException("Exact walk lost the tensor");
        RetainExact(h, f);
        seed = f;
        return null;
    }

    private static void RetainExact(Progress h, int[] f, bool countReturn = true)
    {
        bool back = f.Length == 48 * Width;
        if (back && countReturn)
            h.Returned48++;
        ulong key = WalkKey(f);
        if (!h.ExactPool.Any(x => x.Key == key))
        {
            if (back && countReturn)
                h.Distinct48++;
            // Keep the initial control and separate quotas for the two pools.
            h.ExactPool = [h.ExactPool[0], .. h.ExactPool.Skip(1).Append(new(f,key))
                .GroupBy(x=>x.Values.Length==48*Width).SelectMany(g=>g.TakeLast(g.Key?7:12))];
        }
    }

    // Refit a subset of a verified wider identity with fewer products. Drop
    // from the original terms and include the new terms in the movable set.
    private static int[]? CompressWalk(Progress h, int[] seed, int round, Random rng, ref double ms)
    {
        int n = seed.Length / Width;
        int target = n == 48 || h.ExactWalks % 3 == 1 ? 47 : 48;
        int remove = n - target;
        for (int attempt = 0; attempt < 7; attempt++)
        {
            int k = 8 + attempt * 3;
            int[] order = Enumerable.Range(0, Math.Min(48, n)).ToArray();
            rng.Shuffle(order);
            int[] take = [.. order.Skip(remove), .. Enumerable.Range(48, n - 48)];
            var f = new int[target * Width];
            for (int i = 0; i < target; i++)
                Array.Copy(seed, take[i] * Width, f, i * Width, Width);
            int[] slots = [.. Enumerable.Range(0, k - (n - 48)), .. Enumerable.Range(target - (n - 48), n - 48)];
            int[] residual = GridResidual(f, WalkGrid);
            int[] local = LocalTensor(f, residual, slots);
            h.WalkScreens++;
            if (CompletionBound(local, k, 5) > k || k <= 16 && ViolatesSlices(local, k))
                continue;
            var fit = FitLocal(f, WalkGrid, slots, local, rng, 256, 48, frozen: true);
            ms += fit.Milliseconds;
            if (fit.Volume > 0)
            {
                h.WalkFits++;
                h.WalkStarts += 256;
            }
            if (fit.Volume > 0 && target == 47)
                h.FitsTo47++;
            if (fit.Loss < .01)
            {
                h.WalkPromising++;
                if (target == 47)
                    h.Promising47++;
                else
                    h.Promising48++;
            }
            if (fit.Exact != null)
            {
                if (target == 47)
                    return fit.Exact;
                h.WalkRecovered++;
                int unit = Scale / WalkGrid;
                if (fit.Exact.All(x => x % unit == 0))
                {
                    var exact = Array.ConvertAll(fit.Exact, x => x / unit);
                    if (ValidNode(exact))
                        RetainExact(h, exact);
                }
            }
            else if (target == 47 && fit.Grid is { } grid && HasProducts(grid))
            {
                int[] r = GridResidual(grid, WalkGrid);
                if (!r.AsSpan().ContainsAnyExcept(0))
                    return VerifiedGrid(grid, WalkGrid);
                RememberRepair(h, grid, WalkGrid, r, round);
            }
            break;
        }
        return null;
    }
}
