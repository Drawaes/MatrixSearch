using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        private readonly record struct Move(int Offset, ulong Terms, int Step, int Second = 0, int Delta = 0);

        // A column is a legal move, represented by its effect on every
        // failed parity. Keep a basis and the actual moves used to form it.
        private sealed class Responses(int count, ulong target)
        {
            private readonly ulong[] pivot = new ulong[count], combination = new ulong[count];
            private readonly ulong[] original = new ulong[count];
            private readonly Move[] moves = new Move[count];
            private int size;

            public void Add(ulong effect, Move move)
            {
                ulong column = effect;
                ulong path = 1UL << size;
                while (effect != 0)
                {
                    int j = BitOperations.TrailingZeroCount(effect);
                    if (pivot[j] == 0)
                    {
                        pivot[j] = effect;
                        combination[j] = path;
                        original[size] = column;
                        moves[size++] = move;
                        return;
                    }
                    effect ^= pivot[j];
                    path ^= combination[j];
                }
            }

            public void Include(Responses other)
            {
                for (int i = 0; i < other.size; i++)
                    Add(other.original[i], other.moves[i]);
            }

            public int[]? Solve(int[] x, int mask)
            {
                ulong right = target, path = 0;
                while (right != 0)
                {
                    int j = BitOperations.TrailingZeroCount(right);
                    if (pivot[j] == 0)
                        return null;
                    right ^= pivot[j];
                    path ^= combination[j];
                }
                int[] child = x.ToArray();
                for (; path != 0; path &= path - 1)
                {
                    var move = moves[BitOperations.TrailingZeroCount(path)];
                    for (ulong terms = move.Terms; terms != 0; terms &= terms - 1)
                    {
                        int j = 48 * BitOperations.TrailingZeroCount(terms) + move.Offset;
                        child[j] = (child[j] + move.Step) & mask;
                        if (move.Delta != 0)
                        {
                            j += move.Second - move.Offset;
                            child[j] = (child[j] + move.Delta) & mask;
                        }
                    }
                }
                return child;
            }
        }

        // For m=2,4 a mixed-axis update can change the next digit through
        // quadratic terms. Same-axis columns are exactly additive. Mixed
        // proposals are accepted only after replaying the whole tensor.
        internal static int[]? ChangeDigit(Obstruction failure, int q, Random rng,
            IReadOnlyList<Obstruction>? previous = null, int[]? lower = null, bool complete = false, bool requireEarlier = false,
            int firstAxis = -1, int[][]? extra = null)
        {
            if (previous != null)
                failure = Combine(failure, q, previous);
            int m = failure.Modulus, mask = 2 * Math.Max(m, q) - 1;
            var x = Array.ConvertAll(failure.Data, b => (int)b);
            int rank = x.Length / 48;
            int[]? best = null;
            int cost = int.MaxValue;
            void Consider(int[]? candidate)
            {
                if (candidate == null || !HasProducts(candidate))
                    return;
                if (requireEarlier && SamePrefix(candidate, x, m / 2))
                    return;
                if (m >= 2 * q)
                {
                    for (int j = 0; j < candidate.Length; j++)
                        candidate[j] &= m - 1;
                    if (!HasProducts(candidate))
                        return;
                }
                int[] residual = Residual(candidate, q, 2 * m);
                if (!ClearsAll(residual, failure, extra))
                    return;
                int errors = CountNonzero(residual);
                if (errors < cost)
                {
                    cost = errors;
                    best = candidate;
                }
            }
            if (lower != null)
            {
                for (int bit = 1; bit <= 4; bit <<= 1)
                {
                    var child = x.ToArray();
                    for (int j = 0; j < x.Length; j++)
                        if ((lower[j] & bit) != 0)
                            child[j] = (child[j] + m / 2) & mask;
                    Consider(child);
                    if (cost == 0)
                        return best;
                }
                if (complete)
                    return best;
            }

            // A retry can expose a parity that was zero on this parent.
            // Preserve those zeros while fixing the original contradictions.
            var supports = failure.Supports.Concat(extra ?? []).ToArray();
            if (supports.Length > 64)
                throw new InvalidDataException("Too many scaled constraints");
            var residual = Residual(x, q, 2 * m);
            ulong target = 0;
            for (int k = 0; k < supports.Length; k++)
                foreach (int h in supports[k])
                    if ((residual[h] & m) != 0)
                        target ^= 1UL << k;
            var gradients = supports.Select(rows => Contract(x, rows)).ToArray();
            int count = gradients.Length;
            ulong[] effects = new ulong[x.Length], odd = new ulong[x.Length];
            var high = new Responses(count, target);
            for (int j = 0; j < x.Length; j++)
            {
                for (int k = 0; k < count; k++)
                {
                    if ((gradients[k][j] & 2) != 0)
                        effects[j] |= 1UL << k;
                    if ((gradients[k][j] & 1) != 0)
                        odd[j] |= 1UL << k;
                }
                // A child witness may no longer annihilate the original
                // derivative. Allow the parent's high digit in that row.
                if (odd[j] != 0)
                    high.Add(odd[j], new(j % 48, 1UL << (j / 48), m));
            }

            var mixed = new Responses(count, target);
            Responses[] axes = [new(count, target), new(count, target), new(count, target)];
            mixed.Include(high);
            foreach (var basis in axes)
                basis.Include(high);
            Span<ulong> pivot = stackalloc ulong[64];
            int first = firstAxis < 0 ? rng.Next(3) : firstAxis;
            for (int pass = 0; pass < 3; pass++)
            {
                int axis = (first + pass) % 3, a = 16 * axis, b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
                var axisMoves = axes[axis];
                pivot.Clear();
                // Nullspace of the 256 by rank matrix of outer products.
                // The same basis works for all 16 fibres of this axis.
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        ulong row = 0;
                        for (int t = 0; t < rank; t++)
                            if ((x[48 * t + b + j] & x[48 * t + c + k] & 1) != 0)
                                row |= 1UL << t;
                        while (row != 0)
                        {
                            int col = BitOperations.TrailingZeroCount(row);
                            if (pivot[col] == 0)
                            {
                                pivot[col] = row;
                                break;
                            }
                            row ^= pivot[col];
                        }
                    }
                int start = rng.Next(rank);
                for (int trial = 0; trial < rank; trial++)
                {
                    int free = (start + trial) % rank;
                    if (pivot[free] != 0)
                        continue;
                    ulong d = 1UL << free;
                    for (int col = free - 1; col >= 0; col--)
                        if ((BitOperations.PopCount(d & pivot[col]) & 1) != 0)
                            d |= 1UL << col;
                    for (int i = 0; i < 16; i++)
                    {
                        ulong effect = 0, low = 0;
                        for (ulong u = d; u != 0; u &= u - 1)
                        {
                            int j = 48 * BitOperations.TrailingZeroCount(u) + a + i;
                            effect ^= effects[j] ^ (low & odd[j]);
                            low ^= odd[j];
                        }
                        if (effect == 0)
                            continue;
                        var move = new Move(a + i, d, rng.Next(2) == 0 ? m / 2 : -m / 2);
                        axisMoves.Add(effect, move);
                        mixed.Add(effect, move);
                    }
                }
                Consider(axisMoves.Solve(x, mask));
                if (cost == 0)
                    return best;
            }
            Consider(mixed.Solve(x, mask));
            if (best != null)
                return best;

            // Preserve the older digits whenever possible. Only relax one
            // when the other legs absorb its entire power of two.
            // If the full mod-four projection is inconsistent, put those
            // earlier moves first so that an infeasible pivot cannot mask one.
            Responses[]? recent = null;
            Responses? recentMixed = null;
            if (requireEarlier)
            {
                recent = axes;
                recentMixed = mixed;
                axes = [new(count, target), new(count, target), new(count, target)];
                mixed = new(count, target);
            }
            for (int pass = 0; pass < 3; pass++)
            {
                int axis = (first + pass) % 3, a = 16 * axis, b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
                var axisMoves = axes[axis];
                for (int t = 0; t < rank; t++)
                {
                    int u = 0, v = 0;
                    for (int i = 0; i < 16; i++)
                    {
                        u |= x[48 * t + b + i];
                        v |= x[48 * t + c + i];
                    }
                    int divisor = Math.Min(m, (u * v) & -(u * v));
                    if (divisor < 4)
                        continue;
                    for (int i = 0; i < 16; i++)
                    {
                        ulong effect = 0;
                        for (int k = 0; k < count; k++)
                            if ((gradients[k][48 * t + a + i] & divisor) != 0)
                                effect |= 1UL << k;
                        if (effect == 0)
                            continue;
                        var move = new Move(a + i, 1UL << t, m / divisor);
                        axisMoves.Add(effect, move);
                        mixed.Add(effect, move);
                    }
                }
                if (recent != null)
                    axisMoves.Include(recent[axis]);
                Consider(axisMoves.Solve(x, mask));
                if (cost == 0)
                    return best;
            }
            if (recentMixed != null)
                mixed.Include(recentMixed);
            Consider(mixed.Solve(x, mask));
            if (best == null && firstAxis >= 0)
            {
                var pairs = new Responses(count, target);
                AddPairs(pairs, x, m, first, gradients, supports);
                pairs.Include(mixed);
                Consider(pairs.Solve(x, mask));
                mixed.Include(pairs);
                Consider(mixed.Solve(x, mask));
            }
            return best;
        }

        // When the three leg valuations sum to log2(m), changing two
        // normalized coordinates together contributes a cross term at m.
        // It can reach rows invisible to either single-coordinate move.
        // Generate pairs only at coordinates of the original witnesses.
        private static void AddPairs(Responses pairs, int[] x, int m, int first, int[][] gradients, int[][] supports)
        {
            Span<int> power = stackalloc int[3];
            int[] anchors = supports.Take(WitnessLimit).SelectMany(rows => rows).Take(32).ToArray();
            for (int t = 0; t < x.Length; t += 48)
            {
                for (int axis = 0; axis < 3; axis++)
                {
                    int bits = 0;
                    for (int i = 0; i < 16; i++)
                        bits |= x[t + 16 * axis + i];
                    power[axis] = bits & -bits;
                }
                if (power[0] * power[1] * power[2] != m)
                    continue;
                for (int pass = 0; pass < 3; pass++)
                {
                    int a = (first + pass) % 3, b = (a + 1) % 3, c = (a + 2) % 3;
                    int shift = 8 - 4 * c, other = 4095 ^ (15 << shift);
                    foreach (int h in anchors)
                    {
                        int u = 16 * a + ((h >> (8 - 4 * a)) & 15), v = 16 * b + ((h >> (8 - 4 * b)) & 15);
                        ulong effect = 0;
                        for (int k = 0; k < supports.Length; k++)
                        {
                            int change = power[a] * gradients[k][t + u] + power[b] * gradients[k][t + v];
                            foreach (int row in supports[k])
                                if (((row ^ h) & other) == 0)
                                    change += power[a] * power[b] * x[t + 16 * c + ((row >> shift) & 15)];
                            if ((change & m) != 0)
                                effect |= 1UL << k;
                        }
                        if (effect != 0)
                            pairs.Add(effect, new(u, 1UL << (t / 48), power[a], v, power[b]));
                    }
                }
            }
        }

        private static bool SamePrefix(int[] x, int[] y, int modulus)
        {
            for (int i = 0; i < x.Length; i++)
                if (((x[i] ^ y[i]) & (modulus - 1)) != 0)
                    return false;
            return true;
        }

        // Redistributing a factor can make old left-null vectors visible
        // to the current digit. Solve their parities simultaneously again.
        private static int[]? GaugeCorrection(int[] x, Obstruction failure, int q)
        {
            var g = failure.Supports.Select(w => Contract(x, w)).ToArray();
            var system = new Responses(g.Length, (1UL << g.Length) - 1);
            for (int j = 0; j < x.Length; j++)
            {
                uint effect = 0;
                for (int k = 0; k < g.Length; k++)
                    if ((g[k][j] & 1) != 0)
                        effect |= 1U << k;
                if (effect != 0)
                    system.Add(effect, new(j % 48, 1UL << (j / 48), failure.Modulus));
            }
            var y = system.Solve(x, 2 * q - 1);
            return y != null && HasProducts(y) && Clears(y, q, failure) ? y : null;
        }
    }
}
