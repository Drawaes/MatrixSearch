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
        // rank(G_S) >= k*, and when two modes reach k* every k*-term decomposition has independent
        // legs in both, so it is unique (Kruskal) and is computed here over F_p instead of searched.
        // The tensor is read at the pivot coordinates of its three mode spans (its Tucker core) and
        // a pencil recursion runs on the core: T(v) = sum_i v_i G[i, :, :]; with T(x) of full row
        // rank, M = T(y) T(x)^+ equals B diag(nu / mu) B^-1, so the spectral projectors of M split
        // the products into blocks, each either one mode-0 direction times a matrix of rank t or the
        // same problem with fewer terms. A pencil that is not diagonalizable, or a reconstruction
        // that is not exact, proves rank(G_S) > k*.
        //
        // The replacement bound code screens candidate drop sets on the scheduler's critical path,
        // so verdicts are cached by candidate and set: known ones are applied at once, unknown ones
        // are settled inline within a small time budget or queued for the worker, and the bound of a
        // candidate tightens on a later call once all its subsets are settled. Joint windows go
        // through the same cache when they are prepared.

        internal enum FlatVerdict : byte { Queued, Undecided, Dead, Live }

        private const int FlatVerdictCapacity = 1 << 18;
        private const int FlatQueueCapacity = 256;
        private const double FlatInlineBudgetMs = 2;
        private static readonly ConcurrentDictionary<ulong, FlatVerdict> flatVerdicts = [];
        private static readonly Queue<(int[] Factors, ulong Set, int P, ulong Key)> flatPending = new();
        private static readonly object flatGate = new();
        private static readonly ConcurrentQueue<(int P, int[] Factors)> flatHits = new();
        private static Task? flatWorker;
        internal static long FlatExactQueued, FlatExactTried, FlatExactDead, FlatExactUndecided, FlatExactLive, FlatExactFailed, FlatExactPruned;
        internal static long FlatWindowTried, FlatWindowDead, FlatWindowUndecided, FlatWindowLive;

        // Exact check of a joint window, whose products are at `starts`: can they be replaced, all
        // legs free, by as many new products? A live verdict is an exact endpoint and is delivered
        // as a worker hit. Dead and undecided verdicts only count: a window that cannot be closed
        // still serves the single-leg passes, which descend without closing.
        internal static FlatVerdict CheckJointWindow(int[] x, int p, int[] starts)
        {
            ulong set = 0;
            foreach (int start in starts)
                set |= 1UL << (start / Width);
            ulong key = FlatKey(HashFactors64(x), set);
            if (!flatVerdicts.TryGetValue(key, out FlatVerdict verdict))
            {
                if (!flatVerdicts.TryAdd(key, FlatVerdict.Queued))
                    return FlatVerdict.Queued;
                SettleExactFlat(x, set, p, key);
                verdict = flatVerdicts[key];
            }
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
                ulong key = FlatKey(candidate, viable[i]);
                if (!flatVerdicts.TryGetValue(key, out FlatVerdict verdict))
                {
                    if (!flatVerdicts.TryAdd(key, FlatVerdict.Queued))
                        continue;
                    if (Stopwatch.GetElapsedTime(start).TotalMilliseconds > FlatInlineBudgetMs)
                    {
                        QueueExactFlat(x, p, viable[i], key);
                        continue;
                    }
                    SettleExactFlat(x, viable[i], p, key);
                    verdict = flatVerdicts[key];
                }
                if (verdict != FlatVerdict.Dead)
                    continue;
                viable.RemoveAt(i);
                Interlocked.Increment(ref FlatExactPruned);
            }
            Phases.Named("flat.resolve", start);
        }

        private static ulong FlatKey(ulong candidate, ulong set)
        {
            ulong key = unchecked(candidate ^ (set * 0x9E3779B97F4A7C15UL));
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

        // Decides one drop set, records the verdict, and hands a repair to the dispatch thread.
        private static void SettleExactFlat(int[] x, ulong set, int p, ulong key)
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
                flatHits.Enqueue((p, repair!));
            }
            else if (verdict == FlatVerdict.Dead)
                Interlocked.Increment(ref FlatExactDead);
            else
                Interlocked.Increment(ref FlatExactUndecided);
            Interlocked.Increment(ref FlatExactTried);
            if (flatVerdicts.Count > FlatVerdictCapacity)
                flatVerdicts.Clear();
        }

        // Exact repairs found by the flat worker; the caller delivers them to Lift.
        private void CollectExactFlats()
        {
            while (flatHits.TryDequeue(out var hit))
                QueueWorkerHit(hit.Factors, hit.P);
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
            int b = Array.IndexOf(dims, kStar);
            int c = -1;
            for (int a = 0; a < 3; a++)
                if (a != b && dims[a] == kStar)
                    c = a;
            if (c < 0)
                return FlatVerdict.Undecided;
            int m0 = 3 - b - c;
            int d0 = dims[m0];
            var core = new int[d0 * kStar * kStar];
            for (int i = 0; i < d0; i++)
                for (int j = 0; j < kStar; j++)
                    for (int l = 0; l < kStar; l++)
                        core[(i * kStar + j) * kStar + l] = goal[(pivotColumns[m0][i] << (8 - 4 * m0)) +
                            (pivotColumns[b][j] << (8 - 4 * b)) + (pivotColumns[c][l] << (8 - 4 * c))];
            var products = new List<int[]>();
            bool solved = FlatSolve(core, d0, kStar, kStar, p, products);
            // With k* < k the tensor may still have rank k* + 1 .. k with dependent legs.
            FlatVerdict unresolved = kStar < k ? FlatVerdict.Undecided : FlatVerdict.Dead;
            if (!solved)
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

        // Y is d0 x t x d2 ([i, j, l]). A t-term decomposition of Y with independent mode-1 legs, if
        // one exists, is appended as core products (alpha: d0 | beta: t | gamma: d2).
        private static bool FlatSolve(int[] y, int d0, int t, int d2, int p, List<int[]> products)
        {
            if (t == 0)
                return false;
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
                            return true;
                        }
                return false;
            }
            var right = new int[d2 * t];
            bool regular = false;
            for (int attempt = 0; attempt < 400 && !regular; attempt++)
                regular = FlatRightInverse(FlatContract(y, d0, t, d2, FlatRandom(d0, p), new int[t * d2], p), t, d2, p, right);
            if (!regular)
                return false;
            for (int attempt = 0; attempt < 24; attempt++)
            {
                int[] ty = FlatContract(y, d0, t, d2, FlatRandom(d0, p), new int[t * d2], p);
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
                    return false;
                var local = new List<int[]>();
                int covered = 0;
                bool retry = false;
                foreach (int lambda in roots)
                {
                    int[] block = FlatProject(m, t, y, d0, d2, roots, lambda, p);
                    int tl = FlatMode1Space(block, d0, t, d2, p, out int[] blockBasis, out int[] blockPivots);
                    if (tl == 0)
                        continue;
                    covered += tl;
                    if (FlatRank(block, d0, t * d2, p) == 1)
                    {
                        var (alpha, h) = FlatRankOne(block, d0, t, d2, p);
                        if (FlatRank(h, t, d2, p) != tl)
                        {
                            retry = true;
                            break;
                        }
                        foreach (var (xs, ys) in FlatFactor(h, t, d2, p))
                            local.Add([.. alpha, .. xs, .. ys]);
                    }
                    else if (tl == t)
                    {
                        retry = true;
                        break;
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
                        if (!FlatSolve(child, d0, tl, d2, p, sub))
                            return false;
                        foreach (var product in sub)
                        {
                            var beta = new int[t];
                            for (int s = 0; s < tl; s++)
                            {
                                int c = product[d0 + s];
                                if (c == 0)
                                    continue;
                                for (int j = 0; j < t; j++)
                                    beta[j] = (beta[j] + c * blockBasis[s * t + j]) % p;
                            }
                            local.Add([.. product.AsSpan(0, d0).ToArray(), .. beta, .. product.AsSpan(d0 + tl, d2).ToArray()]);
                        }
                    }
                }
                if (retry || covered != t)
                    continue;
                products.AddRange(local);
                return true;
            }
            return false;
        }

        private static int[] FlatRandom(int n, int p)
        {
            var v = new int[n];
            do
            {
                for (int i = 0; i < n; i++)
                    v[i] = Random.Shared.Next(p);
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

        // The distinct roots in F_p of the minimal polynomials of (M, v) for random v; false as soon
        // as one of them has a repeated root or a factor without roots, which a diagonalizable M
        // never has.
        private static bool FlatEigenvalues(int[] m, int t, int p, out int[] roots)
        {
            var found = new List<int>();
            Span<int> pivots = stackalloc int[16];
            for (int trial = 0; trial < 12; trial++)
            {
                // Krylov matrix, row-major with the vectors v, M v, ..., M^t v as columns.
                var krylov = new int[t * (t + 1)];
                int[] v = FlatRandom(t, p);
                for (int i = 0; i < t; i++)
                    krylov[i * (t + 1)] = v[i];
                for (int c = 1; c <= t; c++)
                    for (int i = 0; i < t; i++)
                    {
                        int s = 0;
                        for (int j = 0; j < t; j++)
                            s += m[i * t + j] * krylov[j * (t + 1) + c - 1];
                        krylov[i * (t + 1) + c] = s % p;
                    }
                int degree = FlatRref(krylov, t, t + 1, p, pivots);
                // Column `degree` of the reduced matrix is the first dependency:
                // M^degree v = sum_{r < degree} K[r, degree] M^r v.
                var q = new int[degree + 1];
                q[degree] = 1;
                for (int r = 0; r < degree; r++)
                    q[r] = Mod(-krylov[r * (t + 1) + degree], p);
                int left = degree;
                for (int lambda = 0; lambda < p && left > 0; lambda++)
                {
                    int multiplicity = 0;
                    while (q.Length > 1 && FlatPolyEval(q, lambda, p) == 0)
                    {
                        q = FlatSynthetic(q, lambda, p);
                        multiplicity++;
                        left--;
                    }
                    if (multiplicity > 1)
                    {
                        roots = [];
                        return false;
                    }
                    if (multiplicity == 1 && !found.Contains(lambda))
                        found.Add(lambda);
                }
                if (left > 0)
                {
                    roots = [];
                    return false;
                }
                if (degree == t)
                    break;
            }
            roots = [.. found];
            return true;
        }

        private static int FlatPolyEval(int[] q, int x, int p)
        {
            int y = 0;
            for (int i = q.Length - 1; i >= 0; i--)
                y = (y * x + q[i]) % p;
            return y;
        }

        // Quotient of q by (x - root), which must divide q.
        private static int[] FlatSynthetic(int[] q, int root, int p)
        {
            int degree = q.Length - 1;
            var d = new int[degree];
            d[degree - 1] = q[degree];
            for (int i = degree - 1; i >= 1; i--)
                d[i - 1] = Mod(q[i] + root * d[i], p);
            return d;
        }

        // (the product over the other roots mu of M - mu I) applied to mode 1 of Y, divided by its
        // scalar prod (lambda - mu) on the lambda eigenspace: the spectral block of lambda.
        private static int[] FlatProject(int[] m, int t, int[] y, int d0, int d2, int[] roots, int lambda, int p)
        {
            var z = (int[])y.Clone();
            int scale = 1;
            foreach (int mu in roots)
            {
                if (mu == lambda)
                    continue;
                scale = scale * Mod(lambda - mu, p) % p;
                var next = new int[z.Length];
                for (int j2 = 0; j2 < t; j2++)
                    for (int i = 0; i < d0; i++)
                        for (int l = 0; l < d2; l++)
                        {
                            int s = 0;
                            for (int j = 0; j < t; j++)
                                s += m[j2 * t + j] * z[(i * t + j) * d2 + l];
                            next[(i * t + j2) * d2 + l] = Mod(s - mu * z[(i * t + j2) * d2 + l], p);
                        }
                z = next;
            }
            int inv = Reciprocal(scale, p);
            if (inv != 1)
                for (int h = 0; h < z.Length; h++)
                    if (z[h] != 0)
                        z[h] = z[h] * inv % p;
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
                int c = product[offset + r];
                if (c == 0)
                    continue;
                for (int i = 0; i < 16; i++)
                    leg[i] = (leg[i] + c * basis[r * 16 + i]) % p;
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
