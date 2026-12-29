using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        public sealed record Node(int[] X, int Modulus)
        {
            public bool Retry { get; init; }
            public int Certificates { get; init; }
            public Repair? Plan { get; init; }
        }
        private const int QueueLimit = 16, MaxModulus = 256;

        // Solve all 16 coordinate fibres on one leg with the same binary
        // elimination. For a column B*C divisible by 2^v, the legal step
        // m/2^v reaches the next digit without changing lower digits.
        internal static int[]? RepairDigit(int[] x, int q, int axis, Random rng)
            => RepairDigit(x, q, axis, rng, -1);

        private static int[]? RepairDigit(int[] x, int q, int axis, Random rng, int anchor, int frozen = -1)
        {
            int errors = Inspect(x, q, out _, out int m);
            if (errors == 0)
                return null;
            int[] residual = Residual(x, q, 2 * m);
            int rank = x.Length / 48;
            Span<int> step = stackalloc int[64], order = stackalloc int[64];
            Span<ulong> rows = stackalloc ulong[256], pivots = stackalloc ulong[64];
            Span<int> rhs = stackalloc int[64], delta = stackalloc int[64];
            rows.Clear();
            pivots.Clear();
            rhs.Clear();
            delta.Clear();
            for (int t = 0; t < rank; t++)
                order[t] = t;
            rng.Shuffle(order[..rank]);
            for (int col = 0; col < rank; col++)
            {
                int t = order[col] * 48, v = t + 16 * ((axis + 1) % 3), w = t + 16 * ((axis + 2) % 3);
                int a = 0, b = 0;
                for (int j = 0; j < 16; j++)
                {
                    a |= x[v + j];
                    b |= x[w + j];
                }
                int shift = BitOperations.TrailingZeroCount((uint)a) + BitOperations.TrailingZeroCount((uint)b);
                if (shift > BitOperations.Log2((uint)m))
                {
                    step[col] = 0;
                    continue;
                }
                step[col] = m >> shift;
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        if (((x[v + j] * x[w + k] >> shift) & 1) != 0)
                            rows[16 * j + k] |= 1UL << col;
            }
            // Pivot a damaged equation first. If every fibre is obstructed,
            // the resulting partial solution still supplies a different
            // high digit for GPU refinement without touching lower digits.
            int start = anchor < 0 ? rng.Next(4096) : anchor;
            while (residual[start] == 0)
                start = (start + 1) & 4095;
            int first = axis == 0 ? start & 255 : axis == 1 ? 16 * (start % 16) + start / 256 : start / 16;
            int inconsistent = 0, active = 0;
            for (int index = 0; index < 256; index++)
            {
                int j = (first + index) & 255;
                ulong row = rows[j];
                int right = 0;
                for (int i = 0; i < 16; i++)
                {
                    int h = axis == 0 ? 256 * i + j : axis == 1 ? 256 * (j % 16) + 16 * i + j / 16 : 16 * j + i;
                    if (residual[h] != 0)
                        right |= 1 << i;
                }
                active |= right;
                while (row != 0)
                {
                    int p = BitOperations.TrailingZeroCount(row);
                    if (pivots[p] == 0)
                    {
                        pivots[p] = row;
                        rhs[p] = right;
                        right = 0;
                        break;
                    }
                    row ^= pivots[p];
                    right ^= rhs[p];
                }
                inconsistent |= right;
            }
            int solve = active & ~inconsistent;
            if (frozen >= 0)
            {
                // Keep a coupled correction intact. Only use fibres that
                // can be repaired completely without touching its entry.
                solve &= ~(1 << ((frozen >> (8 - 4 * axis)) & 15));
                if (solve == 0)
                    return null;
            }
            else if (solve == 0)
                solve = 1 << ((start >> (8 - 4 * axis)) & 15);
            int[] child = x.ToArray();
            for (int col = rank - 1; col >= 0; col--)
            {
                ulong tail = pivots[col] & ~(1UL << col);
                int bits = rhs[col] & solve;
                while (tail != 0)
                {
                    bits ^= delta[BitOperations.TrailingZeroCount(tail)];
                    tail &= tail - 1;
                }
                delta[col] = bits;
                while (bits != 0)
                {
                    int j = 48 * order[col] + 16 * axis + BitOperations.TrailingZeroCount((uint)bits);
                    child[j] = ((child[j] + step[col] + q) & (2 * q - 1)) - q;
                    bits &= bits - 1;
                }
            }
            return !child.AsSpan().SequenceEqual(x) && HasProducts(child) ? child : null;
        }

        // Below 2q keep the unexamined digits. Once a full modular zero
        // has been reached, branches carry ordinary nonnegative residues.
        internal static void Enqueue(Lane lane, int[] x, int m, int q) => Enqueue(lane, x, m, q, false);

        private static void Enqueue(Lane lane, int[] x, int m, int q, bool retry, int certificates = 0, Repair? plan = null)
        {
            int mask = Math.Max(m, 2 * q) - 1;
            int[] y = Array.ConvertAll(x, v => v & mask);
            if (!HasProducts(y))
                return;
            if (lane.Pending.Any(b => b.Modulus == m && b.X.AsSpan().SequenceEqual(y)))
                return;
            // Depth first, then the number of cleared constraints.
            int pos = lane.Pending.FindIndex(b => b.Modulus < m || b.Modulus == m && b.Certificates < certificates);
            if (pos < 0)
                pos = lane.Pending.Count;
            if (pos == QueueLimit)
                return;
            lane.Pending.Insert(pos, new(y, m) { Retry = retry, Certificates = certificates, Plan = plan });
            if (retry)
                lane.Retries++;
            if (lane.Pending.Count > QueueLimit)
                lane.Pending.RemoveAt(QueueLimit);
            if (m == 2 * q)
                lane.Liftable++;
        }

        private static int[]? Extract(int[] x, int q, int m)
        {
            var y = Array.ConvertAll(x, v => v > m / 2 ? v - m : v);
            if (Residual(y, q, 1 << 24).Any(v => v != 0))
                return null;
            for (int i = 0; i < y.Length; i++)
                y[i] *= i % 48 >= 32 ? Scale / q : Scale;
            return HasProducts(y) && Exact(y) ? y : null;
        }

        internal static int[]? Advance(Lane lane, int q, int seed)
        {
            if (lane.Pending.Count == 0)
                return null;
            var node = lane.Pending[0];
            var (x, m) = node;
            lane.Pending.RemoveAt(0);
            if (m < 2 || m > MaxModulus || !BitOperations.IsPow2(m) || x.Length is 0 or > 3072 ||
                x.Length % 48 != 0 || x.Any(v => (uint)v >= Math.Max(m, 2 * q)) || !HasProducts(x) ||
                Residual(x, q, m).Any(v => v != 0))
                throw new InvalidDataException("Invalid scaled lift checkpoint");
            RecordModulus(lane, m, q, false);
            if (m >= q)
                lane.FrontierAttempts++;
            if (m == q)
                lane.QAttempts++;
            if (m >= 2 * q && Extract(x, q, m) is { } exact)
                return exact;
            if (m == MaxModulus)
                return null;
            // Extend negative representatives with a leading one before
            // computing the RHS, so free columns retain their small values.
            if (m >= 2 * q)
                x = Array.ConvertAll(x, v => v > m / 2 ? v + m : v);
            int[] residual = Residual(x, q, 2 * m);
            if (node.Plan is { } plan)
                ValidatePlan(node, plan, q, residual);
            var corrections = JointCorrections(x, residual, m, seed, out var conflicts, out var lower, out bool complete, true);
            if (corrections == null)
            {
                lane.Obstructions++;
                if (conflicts.Count == 0)
                    throw new InvalidDataException("Missing scaled obstruction");
                var failure = new Obstruction(m, Array.ConvertAll(x, v => checked((byte)v)), conflicts[0])
                {
                    Additional = conflicts.Skip(1).ToArray()
                };
                // Deep imported failures cannot direct a modulo-2q CUDA
                // row. Keep their certificates out of the four guided slots.
                var archive = m > 2 * q ? lane.DeepFailed : lane.Failed;
                failure = Combine(failure, q, archive);
                if (!VerifyObstruction(failure, q))
                    throw new InvalidDataException("Scaled obstruction replay failed");
                int count = 1 + failure.Additional.Length;
                if (count > 1)
                    lane.MultiFailures++;
                RememberFailure(archive, failure);
                if (m == q && (!node.Retry || node.Plan != null))
                {
                    if (m >= 8 && !complete)
                        lane.TwoDigitBlocks++;
                    RepairFrontier(lane, node, failure, q, seed, lower, complete);
                    return null;
                }
                var rng = new Random(seed);
                bool requireEarlier = m >= 8 && !complete;
                if (requireEarlier)
                    lane.TwoDigitBlocks++;
                if (!node.Retry && ChangeDigit(failure, q, rng, lower: lower, complete: complete, requireEarlier: requireEarlier) is { } retry)
                {
                    var child = complete ? retry : Refine(retry, failure, q, rng);
                    if (requireEarlier && SamePrefix(child, x, m / 2))
                        child = retry;
                    if (complete)
                        lane.CompleteRepairs++;
                    if (!Clears(child, q, failure))
                        throw new InvalidDataException("Incomplete scaled repair");
                    if (count > 1)
                        lane.MultiCleared++;
                    Enqueue(lane, child, m, q, true, count);
                }
                return null;
            }
            bool counted = false;
            for (int bit = 1; bit <= 4; bit <<= 1)
            {
                var y = x.ToArray();
                for (int j = 0; j < y.Length; j++)
                    if ((corrections[j] & bit) != 0)
                        y[j] ^= m;
                if (Residual(y, q, 2 * m).Any(v => v != 0))
                    throw new InvalidDataException("Scaled digit replay failed");
                if (!HasProducts(y))
                    continue;
                int next = 2 * m;
                if (m < 2 * q)
                {
                    lane.DigitRepairs++;
                    int errors = Inspect(y, q, out ulong support, out next, out long precision);
                    var bytes = Array.ConvertAll(y, v => unchecked((byte)(v >= q ? v - 2 * q : v)));
                    Retain(lane, new(bytes, errors, support, next) { Precision = precision }, q);
                    lane.DeletionBest = Math.Min(lane.DeletionBest, errors);
                    RecordFrontier(lane, next, q, errors);
                }
                else
                    lane.Digits++;
                if (node.Retry && !counted)
                {
                    lane.RetryWins++;
                    if (node.Certificates > 1)
                        lane.MultiLifts++;
                }
                if (m == q && !counted)
                {
                    lane.QLifts++;
                    if (node.Retry)
                        lane.QRetryLifts++;
                    if (node.Plan is { } solved)
                    {
                        lane.AxisLifts[solved.Axis]++;
                        if (solved.Round > 0)
                            lane.FeedbackLifts++;
                    }
                }
                counted = true;
                RecordModulus(lane, next, q, node.Retry);
                Enqueue(lane, y, next, q);
                lane.Branches++;
            }
            return null;
        }

        // Synchronous compatibility entry point for standalone controls.
        internal static int[]? Extend(int[] seed, int q, Lane lane)
        {
            if (seed.Length is 0 or > 3072 || seed.Length % 48 != 0)
                return null;
            int[] x = Array.ConvertAll(seed, v => v & (2 * q - 1));
            if (!HasProducts(x) || Residual(x, q, 2 * q).Any(v => v != 0))
                return null;
            var work = new Lane();
            Enqueue(work, x, 2 * q, q);
            int[]? proof = null;
            for (int i = 0; i < 32 && proof == null && work.Pending.Count > 0; i++)
                proof = Advance(work, q, i);
            lane.Liftable += work.Liftable;
            lane.Digits += work.Digits;
            lane.Branches += work.Branches;
            lane.Obstructions += work.Obstructions;
            lane.HighestModulus = Math.Max(lane.HighestModulus, work.HighestModulus);
            return proof;
        }
    }
}
