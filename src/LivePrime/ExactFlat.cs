using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Exact re-decomposition of a drop set. Dropping the k products of a set S leaves
        // G_S = residual + sum of the dropped products, and a repair that keeps the other products
        // exists iff rank(G_S) <= k. Let k* be the largest dimension of a mode span of G_S:
        // rank(G_S) >= k*, and when two modes reach k* the mode-1 and mode-2 legs of every k*-term
        // decomposition are bases, so its blocks along the directions of mode 0 are unique and are
        // computed here over F_p instead of searched. The tensor is read at the pivot coordinates of
        // its three mode spans (its Tucker core) and a pencil recursion runs on the core:
        // T(v) = sum_i v_i G[i, :, :]; with T(x) of full row rank, M = T(y) T(x)^+ is diagonal in the
        // basis of mode-1 legs, so the spectral projectors of M split the products into blocks, each
        // either one mode-0 direction times a matrix of rank t or the same problem with fewer terms.
        // Once T(x) has full row rank, a pencil that is not diagonalizable over F_p, or a block that
        // is not reproduced, proves rank(G_S) > k*. Over a small field no such x may exist, and
        // then nothing is proven: the verdict is undecided.
        //
        // The replacement bound code screens candidate drop sets on the scheduler's critical path,
        // so verdicts are cached by candidate, set and prime: known ones are applied at once, unknown
        // ones are settled inline within a small time budget or queued for the worker, and the bound
        // of a candidate tightens on a later call once all its subsets are settled. Joint windows go
        // through the same cache when they are prepared. The cache and the worker belong to the
        // process; each search delivers a found repair once.

        internal enum FlatVerdict : byte { Queued, Undecided, Dead, Live }

        // What the pencil recursion established about a core with t terms.
        private enum FlatOutcome : byte { Inconclusive, ExceedsRank, Solved }

        // Verdicts kept before the cache starts over.
        internal static int FlatVerdictCapacity { get; set; } = 1 << 18;
        private const int FlatQueueCapacity = 256;
        private const double FlatInlineBudgetMs = 2;
        // A mode span has at most 16 dimensions, so a drop set of more products is never dead.
        private const int FlatMaxProducts = 16;
        private static readonly ConcurrentDictionary<ulong, FlatVerdict> flatVerdicts = [];
        private static readonly Queue<(int[] Factors, ulong Set, int P, ulong Key)> flatPending = new();
        private static readonly object flatGate = new();
        private static Task? flatWorker;
        private static readonly object flatRepairsGate = new();
        private static readonly List<(int P, int[] Factors)> flatRepairs = [];
        private int flatDelivered;
        internal static long FlatExactQueued, FlatExactTried, FlatExactDead, FlatExactUndecided, FlatExactLive, FlatExactFailed, FlatExactPruned;
        internal static long FlatWindowTried, FlatWindowDead, FlatWindowUndecided, FlatWindowLive;

        // A search delivers the repairs found from its creation on.
        public LiveState()
        {
            lock (flatRepairsGate)
                flatDelivered = flatRepairs.Count;
        }

        // Exact check of a joint window, whose products are at `starts`: can they be replaced, all
        // legs free, by as many new products? A live verdict is an exact endpoint and is delivered
        // as a worker hit. Dead and undecided verdicts only count: a window that cannot be closed
        // still serves the single-leg passes, which descend without closing.
        internal static FlatVerdict CheckJointWindow(int[] x, int p, int[] starts)
        {
            ulong set = 0;
            foreach (int start in starts)
                set |= 1UL << (start / Width);
            // Dead needs k* = k and a mode span has at most 16 dimensions, so more products are never
            // dead; their repair would have at most 16 terms, a collapse of several ranks.
            if (BitOperations.PopCount(set) > FlatMaxProducts)
                return FlatVerdict.Undecided;
            ulong key = FlatKey(HashFactors64(x), set, p);
            if (!flatVerdicts.TryGetValue(key, out FlatVerdict verdict))
            {
                if (!flatVerdicts.TryAdd(key, FlatVerdict.Queued))
                    return FlatVerdict.Queued;
                verdict = SettleExactFlat(x, set, p, key);
            }
            if (verdict == FlatVerdict.Queued)
                return verdict;
            Interlocked.Increment(ref FlatWindowTried);
            if (verdict == FlatVerdict.Dead)
                Interlocked.Increment(ref FlatWindowDead);
            else if (verdict == FlatVerdict.Live)
                Interlocked.Increment(ref FlatWindowLive);
            else
                Interlocked.Increment(ref FlatWindowUndecided);
            return verdict;
        }

        // Applies the verdicts to the subsets a screen kept. Dead ones leave, so a candidate whose
        // subsets are all dead reaches a larger bound. Unknown subsets are settled inline while that
        // stays within a small time budget; the rest are queued for the worker, so the bound of a
        // candidate with many subsets tightens on a later call.
        private static void ResolveExactFlats(int[] x, int p, List<ulong> viable)
        {
            long start = Stopwatch.GetTimestamp();
            ulong candidate = HashFactors64(x);
            for (int i = viable.Count - 1; i >= 0; i--)
            {
                ulong set = viable[i];
                if (BitOperations.PopCount(set) > FlatMaxProducts)
                    continue;
                ulong key = FlatKey(candidate, set, p);
                if (!flatVerdicts.TryGetValue(key, out FlatVerdict verdict))
                {
                    if (!flatVerdicts.TryAdd(key, FlatVerdict.Queued))
                        continue;
                    if (Stopwatch.GetElapsedTime(start).TotalMilliseconds > FlatInlineBudgetMs)
                    {
                        QueueExactFlat(x, p, set, key);
                        continue;
                    }
                    verdict = SettleExactFlat(x, set, p, key);
                }
                if (verdict != FlatVerdict.Dead)
                    continue;
                viable.RemoveAt(i);
                Interlocked.Increment(ref FlatExactPruned);
            }
            Phases.Named("flat.resolve", start);
        }

        private static ulong FlatKey(ulong candidate, ulong set, int p)
        {
            ulong key = unchecked(candidate ^ (set * 0x9E3779B97F4A7C15UL) ^ ((ulong)p * 0xBF58476D1CE4E5B9UL));
            return key == 0 ? 1 : key;
        }

        private static void QueueExactFlat(int[] x, int p, ulong set, ulong key)
        {
            lock (flatGate)
            {
                // A full queue forgets the key, so a later call asks again.
                if (flatPending.Count >= FlatQueueCapacity)
                {
                    flatVerdicts.TryRemove(key, out _);
                    return;
                }
                flatPending.Enqueue((x.ToArray(), set, p, key));
                Interlocked.Increment(ref FlatExactQueued);
                flatWorker ??= Task.Run(RunExactFlatLoop);
            }
        }

        private static void RunExactFlatLoop()
        {
            while (true)
            {
                (int[] Factors, ulong Set, int P, ulong Key) item;
                lock (flatGate)
                {
                    // Retire under the producer lock so a concurrent enqueue always has a consumer.
                    if (!flatPending.TryDequeue(out item))
                    {
                        flatWorker = null;
                        return;
                    }
                }
                SettleExactFlat(item.Factors, item.Set, item.P, item.Key);
            }
        }

        // Decides one drop set, records the verdict, publishes a repair for the searches to deliver
        // and returns the verdict. The cache may start over inside, so the verdict is not read back.
        private static FlatVerdict SettleExactFlat(int[] x, ulong set, int p, ulong key)
        {
            FlatVerdict verdict;
            int[]? repair;
            try
            {
                verdict = DecideExactFlat(x, set, p, out repair);
            }
            catch (Exception)
            {
                // A fault in this refinement must not take the search down; the subset stays undecided.
                verdict = FlatVerdict.Undecided;
                repair = null;
                Interlocked.Increment(ref FlatExactFailed);
            }
            flatVerdicts[key] = verdict;
            if (verdict == FlatVerdict.Live)
            {
                Interlocked.Increment(ref FlatExactLive);
                lock (flatRepairsGate)
                    flatRepairs.Add((p, repair!));
            }
            else if (verdict == FlatVerdict.Dead)
                Interlocked.Increment(ref FlatExactDead);
            else
                Interlocked.Increment(ref FlatExactUndecided);
            Interlocked.Increment(ref FlatExactTried);
            if (flatVerdicts.Count > FlatVerdictCapacity)
                flatVerdicts.Clear();
            return verdict;
        }

        // Repairs found since this search last looked; the caller delivers them to Lift.
        private void CollectExactFlats(bool finish)
        {
            // A drop set still on the thread pool is settled before anything freezes the state.
            if (finish)
            {
                Task? worker;
                lock (flatGate)
                    worker = flatWorker;
                worker?.GetAwaiter().GetResult();
            }
            (int P, int[] Factors)[] fresh;
            lock (flatRepairsGate)
            {
                fresh = flatRepairs.GetRange(flatDelivered, flatRepairs.Count - flatDelivered).ToArray();
                flatDelivered = flatRepairs.Count;
            }
            foreach (var (p, factors) in fresh)
                QueueWorkerHit(factors, p);
        }

        // Verdict on dropping the products of `set` from `x`. A live verdict comes with the full
        // candidate: the kept products followed by the replacement products, which may be fewer
        // than the dropped ones.
        internal static FlatVerdict DecideExactFlat(int[] x, ulong set, int p, out int[]? repair)
        {
            repair = null;
            int k = BitOperations.PopCount(set);
            int n = x.Length / Width;
            int[] goal = FieldResidual(x, p);
            for (ulong it = set; it != 0; it &= it - 1)
                FlatAddTerm(goal, x, BitOperations.TrailingZeroCount(it), p);
            int kept = n - k;
            if (!goal.AsSpan().ContainsAnyExcept(0))
            {
                repair = new int[kept * Width];
                FlatKeepProducts(x, set, repair, 0);
                return FlatVerdict.Live;
            }
            int[][] basis = new int[3][];
            int[][] pivotColumns = new int[3][];
            int[] dims = new int[3];
            Span<int> pivots = stackalloc int[16];
            for (int a = 0; a < 3; a++)
            {
                // Rows are the 256 fibres of mode a and columns its 16 coordinates: the row space is
                // the mode span in reduced form, so the core coordinate of a leg is its pivot entry.
                var span = new int[256 * 16];
                for (int h = 0; h < 256; h++)
                    for (int i = 0; i < 16; i++)
                        span[h * 16 + i] = goal[Index47(a, i, h)];
                dims[a] = FlatRref(span, 256, 16, p, pivots);
                basis[a] = span[..(dims[a] * 16)];
                pivotColumns[a] = pivots[..dims[a]].ToArray();
            }
            int kStar = dims.Max();
            if (kStar > k)
                return FlatVerdict.Dead;
            // Each mode whose other two spans have dimension k* is contracted in turn until one run is
            // decisive. The draws of a run depend on the drop set alone, so a verdict replays.
            var random = new Random(unchecked((int)FlatKey(HashFactors64(x), set, p)));
            var products = new List<int[]>();
            FlatOutcome outcome = FlatOutcome.Inconclusive;
            int m0 = 0, b = 0, c = 0, d0 = 0;
            for (int mode = 0; mode < 3 && outcome == FlatOutcome.Inconclusive; mode++)
            {
                int first = -1, second = -1;
                for (int a = 0; a < 3; a++)
                {
                    if (a == mode || dims[a] != kStar)
                        continue;
                    if (first < 0)
                        first = a;
                    else
                        second = a;
                }
                if (second < 0)
                    continue;
                int width = dims[mode];
                var core = new int[width * kStar * kStar];
                for (int i = 0; i < width; i++)
                    for (int j = 0; j < kStar; j++)
                        for (int l = 0; l < kStar; l++)
                            core[(i * kStar + j) * kStar + l] = goal[(pivotColumns[mode][i] << (8 - 4 * mode)) +
                                (pivotColumns[first][j] << (8 - 4 * first)) + (pivotColumns[second][l] << (8 - 4 * second))];
                products.Clear();
                outcome = FlatSolve(core, width, kStar, kStar, null, p, random, products);
                if (outcome != FlatOutcome.Inconclusive)
                {
                    m0 = mode;
                    b = first;
                    c = second;
                    d0 = width;
                }
            }
            if (outcome == FlatOutcome.Inconclusive)
                return FlatVerdict.Undecided;
            // With k* < k the tensor may still have rank k* + 1 .. k with dependent legs.
            FlatVerdict unresolved = kStar < k ? FlatVerdict.Undecided : FlatVerdict.Dead;
            if (outcome == FlatOutcome.ExceedsRank)
                return unresolved;
            // Lift the core coordinates with the mode bases; the verdict is read off the full candidate.
            var candidate = new int[(kept + products.Count) * Width];
            FlatKeepProducts(x, set, candidate, 0);
            for (int s = 0; s < products.Count; s++)
            {
                var product = products[s];
                FlatExpandLeg(product, 0, d0, basis[m0], candidate.AsSpan((kept + s) * Width + 16 * m0, 16), p);
                FlatExpandLeg(product, d0, kStar, basis[b], candidate.AsSpan((kept + s) * Width + 16 * b, 16), p);
                FlatExpandLeg(product, d0 + kStar, kStar, basis[c], candidate.AsSpan((kept + s) * Width + 16 * c, 16), p);
            }
            if (FieldResidual(candidate, p).AsSpan().ContainsAnyExcept(0))
                return unresolved;
            repair = candidate;
            return FlatVerdict.Live;
        }

        private static void FlatKeepProducts(int[] x, ulong set, int[] destination, int offset)
        {
            for (int t = 0; t < x.Length / Width; t++)
            {
                if ((set >> t & 1) != 0)
                    continue;
                Array.Copy(x, t * Width, destination, offset, Width);
                offset += Width;
            }
        }

        // Y is d0 x t x d2 ([i, j, l]) with t independent mode-1 legs. A t-term decomposition of Y
        // with independent mode-1 legs, if it exists, is appended as core products
        // (alpha: d0 | beta: t | gamma: d2). ExceedsRank is returned only for a run that had a
        // contraction T(x) of full row rank, where Theorem 1(4) turns a failure into a proof.
        private static FlatOutcome FlatSolve(int[] y, int d0, int t, int d2, int[]? regularX, int p, Random random, List<int[]> products)
        {
            if (t == 1)
            {
                for (int i = 0; i < d0; i++)
                    for (int l = 0; l < d2; l++)
                        if (y[i * d2 + l] != 0)
                        {
                            int inv = Reciprocal(y[i * d2 + l], p);
                            var one = new int[d0 + 1 + d2];
                            for (int ii = 0; ii < d0; ii++)
                                one[ii] = y[ii * d2 + l] * inv % p;
                            one[d0] = 1;
                            Array.Copy(y, i * d2, one, d0 + 1, d2);
                            products.Add(one);
                            return FlatOutcome.Solved;
                        }
                return FlatOutcome.Inconclusive;
            }
            var right = new int[d2 * t];
            var tx = new int[t * d2];
            if (regularX == null)
            {
                // T(x) has full row rank off the union of the hyperplanes x . alpha_r = 0. Over a small
                // field k* hyperplanes can cover the whole space, so finding none proves nothing.
                bool regular = false;
                for (int attempt = 0; attempt < 400 && !regular; attempt++)
                {
                    regularX = FlatRandom(d0, p, random);
                    regular = FlatRightInverse(FlatContract(y, d0, t, d2, regularX, tx, p), t, d2, p, right);
                }
                if (!regular)
                    return FlatOutcome.Inconclusive;
            }
            else if (!FlatRightInverse(FlatContract(y, d0, t, d2, regularX, tx, p), t, d2, p, right))
                return FlatOutcome.Inconclusive;
            // One mode-0 direction is the single block: a matrix of rank t, factored.
            if (FlatRank(y, d0, t * d2, p) == 1)
            {
                var (alpha, h) = FlatRankOne(y, d0, t, d2, p);
                var factors = FlatFactor(h, t, d2, p);
                if (factors.Count != t)
                    return FlatOutcome.Inconclusive;
                foreach (var (xs, ys) in factors)
                    products.Add([.. alpha, .. xs, .. ys]);
                return FlatOutcome.Solved;
            }
            // y = e_i gives the product r the eigenvalue (x . alpha_r)^-1 alpha_r[i], so it separates two
            // products unless their normalized mode-0 legs agree in coordinate i. Some coordinate does
            // separate, because the legs span at least two directions.
            var probe = new int[d0];
            for (int draw = 0; draw < d0 + 8; draw++)
            {
                if (draw < d0)
                {
                    Array.Clear(probe);
                    probe[draw] = 1;
                }
                else
                    probe = FlatRandom(d0, p, random);
                int[] ty = FlatContract(y, d0, t, d2, probe, new int[t * d2], p);
                var m = new int[t * t];
                for (int i = 0; i < t; i++)
                    for (int j = 0; j < t; j++)
                    {
                        int s = 0;
                        for (int l = 0; l < d2; l++)
                            s += ty[i * d2 + l] * right[l * t + j];
                        m[i * t + j] = s % p;
                    }
                if (!FlatEigenvalues(m, t, p, out int[] roots))
                    return FlatOutcome.ExceedsRank;
                if (roots.Length < 2)
                    continue;
                var local = new List<int[]>();
                int covered = 0;
                foreach (int lambda in roots)
                {
                    int[] block = FlatApply(FlatProjector(m, t, roots, lambda, p), t, y, d0, d2, p);
                    int tl = FlatMode1Space(block, d0, t, d2, p, out int[] blockBasis, out int[] blockPivots);
                    // A diagonalizable pencil gives every eigenvalue between one and t - 1 products.
                    if (tl == 0 || tl >= t)
                        return FlatOutcome.Inconclusive;
                    covered += tl;
                    if (FlatRank(block, d0, t * d2, p) == 1)
                    {
                        var (alpha, h) = FlatRankOne(block, d0, t, d2, p);
                        var factors = FlatFactor(h, t, d2, p);
                        if (factors.Count != tl)
                            return FlatOutcome.Inconclusive;
                        foreach (var (xs, ys) in factors)
                            local.Add([.. alpha, .. xs, .. ys]);
                    }
                    else
                    {
                        // Coordinates of the block in the reduced basis of its mode-1 span: a vector of
                        // that span has its coordinates at the pivot entries.
                        var child = new int[d0 * tl * d2];
                        for (int i = 0; i < d0; i++)
                            for (int r = 0; r < tl; r++)
                                Array.Copy(block, (i * t + blockPivots[r]) * d2, child, (i * tl + r) * d2, d2);
                        var sub = new List<int[]>();
                        switch (FlatSolve(child, d0, tl, d2, regularX, p, random, sub))
                        {
                            case FlatOutcome.ExceedsRank:
                                return FlatOutcome.ExceedsRank;
                            case FlatOutcome.Inconclusive:
                                return FlatOutcome.Inconclusive;
                        }
                        foreach (var product in sub)
                        {
                            var beta = new int[t];
                            for (int s = 0; s < tl; s++)
                            {
                                int coefficient = product[d0 + s];
                                if (coefficient == 0)
                                    continue;
                                for (int j = 0; j < t; j++)
                                    beta[j] = (beta[j] + coefficient * blockBasis[s * t + j]) % p;
                            }
                            local.Add([.. product.AsSpan(0, d0).ToArray(), .. beta, .. product.AsSpan(d0 + tl, d2).ToArray()]);
                        }
                    }
                }
                if (covered != t)
                    return FlatOutcome.Inconclusive;
                products.AddRange(local);
                return FlatOutcome.Solved;
            }
            return FlatOutcome.ExceedsRank;
        }

        private static int[] FlatRandom(int n, int p, Random random)
        {
            var v = new int[n];
            do
            {
                for (int i = 0; i < n; i++)
                    v[i] = random.Next(p);
            }
            while (!v.AsSpan().ContainsAnyExcept(0));
            return v;
        }

        // T(v)[j, l] = sum_i v[i] Y[i, j, l].
        private static int[] FlatContract(int[] y, int d0, int t, int d2, int[] v, int[] result, int p)
        {
            Array.Clear(result);
            for (int i = 0; i < d0; i++)
            {
                int vi = v[i];
                if (vi == 0)
                    continue;
                for (int j = 0; j < t; j++)
                    for (int l = 0; l < d2; l++)
                        result[j * d2 + l] = (result[j * d2 + l] + vi * y[(i * t + j) * d2 + l]) % p;
            }
            return result;
        }

        // Fills `right` with a d2 x t matrix R satisfying T R = I_t; false when T has rank below t.
        private static bool FlatRightInverse(int[] matrix, int t, int d2, int p, int[] right)
        {
            int cols = d2 + t;
            var aug = new int[t * cols];
            for (int i = 0; i < t; i++)
            {
                Array.Copy(matrix, i * d2, aug, i * cols, d2);
                aug[i * cols + d2 + i] = 1;
            }
            Span<int> pivots = stackalloc int[16];
            // The identity block makes the augmented matrix full rank; T itself is full rank only when
            // every pivot sits in one of its columns.
            if (FlatRref(aug, t, cols, p, pivots) < t || pivots[t - 1] >= d2)
                return false;
            Array.Clear(right);
            for (int s = 0; s < t; s++)
                Array.Copy(aug, s * cols + d2, right, pivots[s] * t, t);
            return true;
        }

        // The eigenvalues in F_p of M, which is returned diagonalizable over F_p exactly when the
        // nullities of M - lambda I add up to its size. Every eigenvalue is found, none is assumed.
        private static bool FlatEigenvalues(int[] m, int t, int p, out int[] roots)
        {
            var found = new List<int>(t);
            var shifted = new int[t * t];
            Span<int> pivots = stackalloc int[16];
            int covered = 0;
            for (int lambda = 0; lambda < p; lambda++)
            {
                for (int i = 0; i < t; i++)
                {
                    Array.Copy(m, i * t, shifted, i * t, t);
                    shifted[i * t + i] = Mod(shifted[i * t + i] - lambda, p);
                }
                int nullity = t - FlatRref(shifted, t, t, p, pivots);
                if (nullity == 0)
                    continue;
                found.Add(lambda);
                covered += nullity;
                if (covered == t)
                {
                    roots = [.. found];
                    return true;
                }
            }
            roots = [];
            return false;
        }

        // The spectral projector of lambda: the product over the other eigenvalues mu of M - mu I,
        // divided by its scalar prod (lambda - mu) on the lambda eigenspace.
        private static int[] FlatProjector(int[] m, int t, int[] roots, int lambda, int p)
        {
            var projector = new int[t * t];
            for (int i = 0; i < t; i++)
                projector[i * t + i] = 1;
            int scale = 1;
            foreach (int mu in roots)
            {
                if (mu == lambda)
                    continue;
                scale = scale * Mod(lambda - mu, p) % p;
                var next = new int[t * t];
                for (int i = 0; i < t; i++)
                    for (int j = 0; j < t; j++)
                    {
                        int s = 0;
                        for (int q = 0; q < t; q++)
                            s += projector[i * t + q] * m[q * t + j];
                        next[i * t + j] = Mod(s - mu * projector[i * t + j], p);
                    }
                projector = next;
            }
            int inv = Reciprocal(scale, p);
            if (inv != 1)
                for (int h = 0; h < projector.Length; h++)
                    if (projector[h] != 0)
                        projector[h] = projector[h] * inv % p;
            return projector;
        }

        // The projector applied to mode 1 of Y: the block of its eigenvalue.
        private static int[] FlatApply(int[] projector, int t, int[] y, int d0, int d2, int p)
        {
            var z = new int[y.Length];
            for (int i = 0; i < d0; i++)
                for (int j2 = 0; j2 < t; j2++)
                    for (int l = 0; l < d2; l++)
                    {
                        int s = 0;
                        for (int j = 0; j < t; j++)
                            s += projector[j2 * t + j] * y[(i * t + j) * d2 + l];
                        z[(i * t + j2) * d2 + l] = s % p;
                    }
            return z;
        }

        // Dimension of the span of the mode-1 legs of a block, with its reduced basis (rows) and the
        // pivot columns of that basis.
        private static int FlatMode1Space(int[] block, int d0, int t, int d2, int p, out int[] basis, out int[] pivots)
        {
            var m = new int[d0 * d2 * t];
            for (int i = 0; i < d0; i++)
                for (int l = 0; l < d2; l++)
                    for (int j = 0; j < t; j++)
                        m[(i * d2 + l) * t + j] = block[(i * t + j) * d2 + l];
            Span<int> columns = stackalloc int[16];
            int r = FlatRref(m, d0 * d2, t, p, columns);
            basis = m[..(r * t)];
            pivots = columns[..r].ToArray();
            return r;
        }

        private static int FlatRank(int[] m, int rows, int cols, int p)
        {
            Span<int> pivots = stackalloc int[16];
            return FlatRref((int[])m.Clone(), rows, cols, p, pivots);
        }

        // For a block of mode-0 rank 1: its mode-0 direction and the matrix H with block = alpha (x) H.
        private static (int[] Alpha, int[] H) FlatRankOne(int[] block, int d0, int t, int d2, int p)
        {
            int i0 = 0, h0 = 0;
            while (block[i0 * t * d2 + h0] == 0)
                if (++h0 == t * d2)
                {
                    h0 = 0;
                    i0++;
                }
            int inv = Reciprocal(block[i0 * t * d2 + h0], p);
            var alpha = new int[d0];
            for (int i = 0; i < d0; i++)
                alpha[i] = block[i * t * d2 + h0] * inv % p;
            var h = new int[t * d2];
            Array.Copy(block, i0 * t * d2, h, 0, t * d2);
            return (alpha, h);
        }

        // A matrix of rank r as r rank-1 matrices X_s Y_s^T through its row space: the coordinates
        // of a row in the reduced basis are its pivot entries.
        private static List<(int[] X, int[] Y)> FlatFactor(int[] h, int rows, int cols, int p)
        {
            var rref = (int[])h.Clone();
            Span<int> pivots = stackalloc int[16];
            int r = FlatRref(rref, rows, cols, p, pivots);
            var result = new List<(int[], int[])>();
            for (int s = 0; s < r; s++)
            {
                var xs = new int[rows];
                for (int i = 0; i < rows; i++)
                    xs[i] = h[i * cols + pivots[s]];
                var ys = new int[cols];
                Array.Copy(rref, s * cols, ys, 0, cols);
                result.Add((xs, ys));
            }
            return result;
        }

        private static void FlatExpandLeg(int[] product, int offset, int count, int[] basis, Span<int> leg, int p)
        {
            leg.Clear();
            for (int r = 0; r < count; r++)
            {
                int coefficient = product[offset + r];
                if (coefficient == 0)
                    continue;
                for (int i = 0; i < 16; i++)
                    leg[i] = (leg[i] + coefficient * basis[r * 16 + i]) % p;
            }
        }

        private static void FlatAddTerm(int[] sum, int[] x, int t, int p)
        {
            for (int i = 0; i < 16; i++)
            {
                int a = x[Width * t + i];
                if (a == 0)
                    continue;
                for (int j = 0; j < 16; j++)
                {
                    int b = x[Width * t + 16 + j];
                    if (b == 0)
                        continue;
                    int ab = a * b % p;
                    for (int l = 0; l < 16; l++)
                    {
                        int c = x[Width * t + 32 + l];
                        if (c != 0)
                            sum[256 * i + 16 * j + l] = (sum[256 * i + 16 * j + l] + ab * c) % p;
                    }
                }
            }
        }

        // Row-reduces m (rows x cols, row-major) in place over F_p; returns the rank and the pivot columns.
        private static int FlatRref(int[] m, int rows, int cols, int p, Span<int> pivots)
        {
            int rank = 0;
            for (int col = 0; col < cols && rank < rows; col++)
            {
                int piv = rank;
                while (piv < rows && m[piv * cols + col] == 0)
                    piv++;
                if (piv == rows)
                    continue;
                if (piv != rank)
                    for (int j = col; j < cols; j++)
                        (m[rank * cols + j], m[piv * cols + j]) = (m[piv * cols + j], m[rank * cols + j]);
                int inv = Reciprocal(m[rank * cols + col], p);
                for (int j = col; j < cols; j++)
                    m[rank * cols + j] = m[rank * cols + j] * inv % p;
                for (int i = 0; i < rows; i++)
                {
                    if (i == rank)
                        continue;
                    int f = m[i * cols + col];
                    if (f == 0)
                        continue;
                    for (int j = col; j < cols; j++)
                        m[i * cols + j] = Mod(m[i * cols + j] - f * m[rank * cols + j], p);
                }
                pivots[rank++] = col;
            }
            return rank;
        }
    }
}
