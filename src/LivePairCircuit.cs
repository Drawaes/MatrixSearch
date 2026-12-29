using System.Numerics;

internal static partial class RankGpu
{
    // The factors of a product occupy three little-endian blocks of 16 bits.
    // Moves always address a sorted multiset. A circuit is a simultaneous
    // exchange, not a sequence of fixed-rank pair flips.
    internal static class PairCircuit
    {
        internal sealed record Move(string Kind, int Axis, int I, int J = -1, ulong Mask = 0);
        internal sealed record Route(ulong[] Start, Move[] Steps, ulong[] End);
        internal sealed record Bridge(Route Into, Move Exchange, Route Out);
        private static ulong Part(ulong t, int a) => (t >> (16 * a)) & 65535;
        private static bool Valid(ulong x) => x >> 48 == 0 && Part(x, 0) * Part(x, 1) * Part(x, 2) != 0;

        // Factor the xor of selected outer products. Over F2 a nonzero
        // rank-one matrix has identical nonzero rows.
        private static ulong Pair(ulong[] terms, int a, ulong mask, bool collapse = false)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            Span<ushort> rows = stackalloc ushort[16];
            rows.Clear();
            for (ulong m = mask; m != 0; m &= m - 1)
            {
                ulong t = terms[BitOperations.TrailingZeroCount(m)];
                for (ulong x = Part(t, b); x != 0; x &= x - 1)
                    rows[BitOperations.TrailingZeroCount(x)] ^= (ushort)Part(t, c);
            }
            ulong left = 0, right = 0;
            for (int k = 0; k < 16; k++)
            {
                if (rows[k] == 0)
                    continue;
                if (collapse)
                    throw new InvalidDataException("Nonzero pair relation");
                if (right != 0 && rows[k] != right)
                    return 0;
                left |= 1UL << k;
                right = rows[k];
            }
            return (left << (16 * b)) | (right << (16 * c));
        }

        internal static ulong[] Apply(ulong[] terms, Move move)
        {
            var (kind, a, i, j, mask) = move;
            if ((uint)a >= 3 || (uint)i >= terms.Length || terms.Length > 64)
                throw new InvalidDataException("Invalid circuit index");
            var y = (ulong[])terms.Clone();
            int b = (a + 1) % 3, c = (a + 2) % 3;
            switch (kind)
            {
                case "split":
                    if (mask is 0 or > 65535)
                        throw new InvalidDataException("Invalid split");
                    Array.Resize(ref y, y.Length + 1);
                    y[^1] = (y[i] & ~(65535UL << (16 * a))) | (mask << (16 * a));
                    y[i] ^= mask << (16 * a);
                    break;
                case "flip":
                    if ((uint)j >= terms.Length || i == j || Part(y[i], a) != Part(y[j], a))
                        throw new InvalidDataException("Invalid flip");
                    y[i] ^= Part(y[j], b) << (16 * b);
                    y[j] ^= Part(y[i], c) << (16 * c);
                    break;
                case "cancel":
                    if ((uint)j >= terms.Length || i == j || y[i] != y[j])
                        throw new InvalidDataException("Invalid cancellation");
                    y = y.Where((_, k) => k != i && k != j).ToArray();
                    break;
                case "merge":
                    if ((uint)j >= terms.Length || i == j || ((y[i] ^ y[j]) & ~(65535UL << (16 * a))) != 0)
                        throw new InvalidDataException("Invalid merge");
                    y[i] ^= Part(y[j], a) << (16 * a);
                    y[j] = y[^1];
                    Array.Resize(ref y, y.Length - 1);
                    break;
                case "collapse":
                case "exchange":
                    if (terms.Length == 64 || BitOperations.PopCount(mask) < 2 || mask >> terms.Length != 0 || (mask & (1UL << i)) == 0)
                        throw new InvalidDataException("Invalid circuit support");
                    ulong z = Pair(terms, a, mask, kind == "collapse");
                    if (z == 0 && kind == "exchange")
                        throw new InvalidDataException("Sum of pairs is not rank one");
                    ulong v = Part(terms[i], a) << (16 * a);
                    for (ulong m = mask; m != 0; m &= m - 1)
                        y[BitOperations.TrailingZeroCount(m)] ^= v;
                    // The pivot disappears for a kernel relation. Other
                    // selected products vanish exactly when their free leg
                    // equals the pivot's. Never discard an unrelated zero.
                    y[i] = z == 0 ? 0 : z | v;
                    int count = 0;
                    for (int k = 0; k < y.Length; k++)
                        if ((mask & (1UL << k)) == 0 || Part(y[k], a) != 0)
                            y[count++] = y[k];
                    if (count != y.Length)
                        Array.Resize(ref y, count);
                    break;
                default:
                    throw new InvalidDataException("Invalid circuit move");
            }
            if (!y.All(Valid))
                throw new InvalidDataException("Invalid product");
            Array.Sort(y);
            return y;
        }

        // Each of the 256 equations for a pair relation is the intersection
        // of two bit planes. A missing pivot gives a free variable. Solve
        // backwards to recover a basis of actual zero sums for replay.
        internal static List<Move> Collapses(ulong[] x)
        {
            List<Move> moves = [];
            Span<ulong> planes = stackalloc ulong[48], basis = stackalloc ulong[64];
            planes.Clear();
            for (int i = 0; i < x.Length; i++)
                for (ulong t = x[i]; t != 0; t &= t - 1)
                    planes[BitOperations.TrailingZeroCount(t)] |= 1UL << i;
            for (int a = 0; a < 3; a++)
            {
                basis.Clear();
                int b = 16 * ((a + 1) % 3), c = 16 * ((a + 2) % 3), rank = 0;
                for (int j = b; j < b + 16 && rank < x.Length; j++)
                    for (int k = c; k < c + 16; k++)
                    {
                        ulong row = planes[j] & planes[k];
                        while (row != 0)
                        {
                            int h = BitOperations.TrailingZeroCount(row);
                            if (basis[h] == 0)
                            {
                                basis[h] = row;
                                rank++;
                                break;
                            }
                            row ^= basis[h];
                        }
                    }
                if (rank == x.Length)
                    continue;
                for (int i = 0; i < x.Length; i++)
                {
                    if (basis[i] != 0)
                        continue;
                    ulong mask = 1UL << i;
                    for (int h = i - 1; h >= 0; h--)
                        if ((BitOperations.PopCount(basis[h] & mask) & 1) != 0)
                            mask |= 1UL << h;
                    // Two equal pairs already have a local merge (or cancel).
                    if (BitOperations.PopCount(mask) == 2 && x[i] != x[BitOperations.TrailingZeroCount(mask)])
                        continue;
                    for (ulong m = mask; m != 0; m &= m - 1)
                        moves.Add(new("collapse", a, BitOperations.TrailingZeroCount(m), Mask: mask));
                }
            }
            return moves;
        }

        internal static Move[] Elementary(Bridge bridge, int tries)
        {
            Move[]? best = null;
            for (uint seed = 1; seed <= tries; seed++)
            {
                var steps = Expand(bridge.Into.End, bridge.Exchange, seed);
                if (steps.Any(m => m.Kind == "cancel"))
                    continue;
                if (best == null || steps.Length < best.Length)
                    best = steps;
            }
            if (best == null)
                return [];
            Move[] route = [.. bridge.Into.Steps, .. best, .. bridge.Out.Steps];
            var state = bridge.Into.Start;
            foreach (var op in route)
            {
                state = Apply(state, op);
                Check(state);
            }
            if (!state.SequenceEqual(bridge.Out.End))
                throw new InvalidDataException("Wrong elementary endpoint");
            return route;
        }

        internal static void Check(ulong[] x)
        {
            if (x.Length is < 2 or > 64 || !x.All(Valid) || !x.SequenceEqual(x.Order()) ||
               FieldResidual(RankBinary.Expand(x), 2).Any(r => r != 0))
                throw new InvalidDataException("Invalid binary tensor");
        }

        internal static void Verify(Bridge proof)
        {
            var x = proof.Into.Start;
            Check(x);
            void Run(Route path)
            {
                if (!x.SequenceEqual(path.Start))
                    throw new InvalidDataException("Disconnected route");
                foreach (var step in path.Steps)
                {
                    if (step.Kind is not ("split" or "flip" or "merge"))
                        throw new InvalidDataException("Expected a local move");
                    x = Apply(x, step);
                    Check(x);
                }
                if (!x.SequenceEqual(path.End))
                    throw new InvalidDataException("Wrong route endpoint");
            }
            Run(proof.Into);
            if (proof.Exchange.Kind != "exchange")
                throw new InvalidDataException("Missing exchange");
            x = Apply(x, proof.Exchange);
            Check(x);
            Run(proof.Out);
        }

        // Invert each short descent using the actual operands after sorting.
        internal static Route Reverse(Route route)
        {
            var x = route.Start;
            List<Move> inverse = [];
            foreach (var step in route.Steps)
            {
                int a = step.Axis, i = step.I, j = step.J;
                var y = Apply(x, step);
                if (step.Kind == "merge")
                {
                    int t = Array.IndexOf(y, x[i] ^ (Part(x[j], a) << (16 * a)));
                    inverse.Add(new("split", a, t, Mask: Part(x[j], a)));
                }
                else if (step.Kind == "flip")
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int t = Array.IndexOf(y, x[i] ^ (Part(x[j], b) << (16 * b)));
                    int u = Array.IndexOf(y, x[j] ^ (Part(x[i], c) << (16 * c)));
                    inverse.Add(new("flip", a, t, u));
                }
                else
                    throw new InvalidDataException("Expected a local descent");
                x = y;
            }
            inverse.Reverse();
            return new(route.End, inverse.ToArray(), route.Start);
        }

        private static int MergeLeg(ulong diff)
        {
            if (diff == 0)
                return -1;
            int leg = BitOperations.TrailingZeroCount(diff) / 16;
            return (diff & ~(65535UL << (16 * leg))) == 0 ? leg : -1;
        }

        // Try an immediate merge and every one-flip setup for a merge.
        internal static IEnumerable<Route> Descents(ulong[] root)
        {
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                for (int i = 0; i < root.Length; i++)
                    for (int j = 0; j < root.Length; j++)
                    {
                        if (i == j || Part(root[i], a) != Part(root[j], a))
                            continue;
                        if (Part(root[i], b) == Part(root[j], b))
                        {
                            if (i < j && root[i] != root[j])
                            {
                                Move m = new("merge", c, i, j);
                                yield return new(root, [m], Apply(root, m));
                            }
                            continue;
                        }
                        if (Part(root[i], c) == Part(root[j], c))
                            continue;
                        // Only the two modified products can create a new
                        // merge. Defer allocation and sorting until one can.
                        ulong[]? y = null;
                        Move? flip = null;
                        for (int side = 0; side < 2; side++)
                        {
                            int k = side == 0 ? i : j;
                            int q = k == i ? b : c;
                            ulong changed = root[k] ^ (Part(root[k == i ? j : i], q) << (16 * q));
                            if (y == null)
                            {
                                // The modified operands still differ on b and c.
                                bool possible = false;
                                for (int h = 0; h < root.Length; h++)
                                {
                                    if (h == i || h == j)
                                        continue;
                                    if (MergeLeg(changed ^ root[h]) >= 0)
                                    {
                                        possible = true;
                                        break;
                                    }
                                }
                                if (!possible)
                                    continue;
                                flip = new("flip", a, i, j);
                                y = Apply(root, flip);
                            }
                            int t = Array.IndexOf(y, changed);
                            for (int h = 0; h < y.Length; h++)
                            {
                                int leg = MergeLeg(changed ^ y[h]);
                                if (leg < 0)
                                    continue;
                                Move m = new("merge", leg, t, h);
                                yield return new(root, [flip!, m], Apply(y, m));
                            }
                        }
                    }
            }
        }

        // Split off the pivot's free leg from each selected product. The
        // resulting common-leg slice is a 16x16 matrix. Keep independent
        // row and column factors by eliminating dependences after each
        // insertion. At most 16 accumulated terms and one incoming term
        // coexist alongside the 47 other products.
        private static int Relation(List<ulong> slice, int leg)
        {
            Span<int> basis = stackalloc int[16], coeff = stackalloc int[16];
            basis.Clear();
            for (int i = 0; i < slice.Count; i++)
            {
                int x = (int)Part(slice[i], leg), mask = 1 << i;
                while (x != 0)
                {
                    int k = BitOperations.TrailingZeroCount(x);
                    if (basis[k] == 0)
                    {
                        basis[k] = x;
                        coeff[k] = mask;
                        break;
                    }
                    x ^= basis[k];
                    mask ^= coeff[k];
                }
                if (x == 0)
                    return mask;
            }
            return 0;
        }

        internal static Move[] Expand(ulong[] root, Move exchange, uint seed = 0)
        {
            if (root.Length > 48 || exchange.Kind != "exchange")
                throw new InvalidDataException("Invalid slice");
            var target = Apply(root, exchange);
            var state = root;
            List<Move> moves = [];
            int a = exchange.Axis, b = (a + 1) % 3, c = (a + 2) % 3;
            ulong pivot = root[exchange.I], v = Part(pivot, a);
            List<ulong> slice = [pivot];
            void Emit(Move op)
            {
                state = Apply(state, op);
                moves.Add(op);
            }
            void Compress()
            {
                while (true)
                {
                    int leg = b, mask = Relation(slice, b);
                    if (mask == 0)
                    {
                        leg = c;
                        mask = Relation(slice, c);
                    }
                    if (mask == 0)
                        return;
                    int other = leg == b ? c : b;
                    int i = BitOperations.TrailingZeroCount(mask);
                    mask &= mask - 1;
                    for (; mask != 0; mask &= mask - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mask);
                        ulong x = slice[i], y = slice[j];
                        int u = Array.IndexOf(state, x), w = Array.IndexOf(state, y);
                        if (x == y)
                        {
                            Emit(new("cancel", a, u, Array.IndexOf(state, x, u + 1)));
                            slice.RemoveAt(j);
                            slice.RemoveAt(i);
                            break;
                        }
                        if (Part(x, leg) == Part(y, leg) || Part(x, other) == Part(y, other))
                        {
                            int free = Part(x, leg) == Part(y, leg) ? other : leg;
                            Emit(new("merge", free, u, w));
                            slice[i] = x ^ (Part(y, free) << (16 * free));
                            slice.RemoveAt(j);
                            break;
                        }
                        Emit(leg == b ? new("flip", a, u, w) : new("flip", a, w, u));
                        slice[i] = x ^ (Part(y, leg) << (16 * leg));
                        slice[j] = y ^ (Part(x, other) << (16 * other));
                    }
                }
            }
            ulong support = exchange.Mask ^ (1UL << exchange.I);
            while (support != 0)
            {
                ulong available = support;
                if (seed != 0)
                {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    int skip = (int)(seed % BitOperations.PopCount(support));
                    while (skip-- > 0)
                        available &= available - 1;
                }
                int next = BitOperations.TrailingZeroCount(available);
                support ^= 1UL << next;
                ulong x = root[next];
                Emit(new("split", a, Array.IndexOf(state, x), Mask: v));
                slice.Add((x & ~(65535UL << (16 * a))) | (v << (16 * a)));
                Compress();
            }
            if (slice.Count != 1 || !state.SequenceEqual(target))
                throw new InvalidDataException("Bad slice elimination");
            return moves.ToArray();
        }

        internal static IEnumerable<Move> Exchanges(ulong[] x)
        {
            ulong all = (1UL << x.Length) - 1;
            for (int a = 0; a < 3; a++)
                for (int skip = -1; skip < x.Length; skip++)
                {
                    ulong mask = skip < 0 ? all : all ^ (1UL << skip);
                    if (Pair(x, a, mask) == 0)
                        continue;
                    for (ulong m = mask; m != 0; m &= m - 1)
                    {
                        int pivot = BitOperations.TrailingZeroCount(m);
                        bool unique = true;
                        for (int t = 0; t < x.Length; t++)
                            if (t != pivot && (mask & (1UL << t)) != 0 && Part(x[t], a) == Part(x[pivot], a))
                            {
                                unique = false;
                                break;
                            }
                        if (unique)
                            yield return new("exchange", a, pivot, Mask: mask);
                    }
                }
        }
    }
}
