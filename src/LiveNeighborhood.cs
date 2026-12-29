using System.Numerics;

internal static partial class RankGpu
{
    internal static class Neighborhood
    {
        // Indices always address the sorted multiset BEFORE the operation.
        // A split is an inverse merge. A reduction mask gives a linear
        // dependency among outer products on the other two legs.
        internal sealed record Move(int Axis, int I, int J, ulong Mask = 0, ushort Split = 0);
        internal sealed record Path(ulong[] Terms, Move[] Steps);
        internal sealed record Survey(ulong[] Root, bool Reverse, int Depth, int[] Layers, int[] Reducible,
            long Drops, bool Truncated, Path[] Results)
        {
            internal int DetourFlips { get; init; }
        }
        private const ulong Leg = 65535;
        private const int Limit = 20000;
        private static ulong Part(ulong x, int axis) => (x >> (16 * axis)) & Leg;
        private static bool Whole(ulong x) => Part(x, 0) != 0 && Part(x, 1) != 0 && Part(x, 2) != 0;

        internal static ulong[] Apply(ulong[] terms, Move move)
        {
            int i = move.I, j = move.J, a = move.Axis, b = (a + 1) % 3, c = (a + 2) % 3;
            var y = (ulong[])terms.Clone();
            if (move.Split != 0)
            {
                if (move.Split == Part(y[i], a))
                    throw new InvalidDataException("Degenerate split");
                ulong mask = (ulong)move.Split << (16 * a);
                Array.Resize(ref y, y.Length + 1);
                y[^1] = (y[i] & ~(Leg << (16 * a))) | mask;
                y[i] ^= mask;
            }
            else if (move.Mask != 0)
            {
                ulong m = move.Mask;
                if ((m & (1UL << i)) == 0)
                    throw new InvalidDataException("Missing reduction pivot");
                Span<ushort> rows = stackalloc ushort[16];
                rows.Clear();
                for (ulong bits = m; bits != 0; bits &= bits - 1)
                {
                    ulong t = y[BitOperations.TrailingZeroCount(bits)];
                    for (ulong u = Part(t, b); u != 0; u &= u - 1)
                        rows[BitOperations.TrailingZeroCount(u)] ^= (ushort)Part(t, c);
                }
                if (rows.ContainsAnyExcept((ushort)0))
                    throw new InvalidDataException("Invalid reduction relation");
                ulong v = Part(y[i], a) << (16 * a);
                for (; m != 0; m &= m - 1)
                    y[BitOperations.TrailingZeroCount(m)] ^= v;
                y = Array.FindAll(y, Whole);
            }
            else
            {
                if (i == j || Part(y[i], a) != Part(y[j], a))
                    throw new InvalidDataException("Invalid binary flip");
                y[i] ^= Part(y[j], b) << (16 * b);
                y[j] ^= Part(y[i], c) << (16 * c);
                if (!Whole(y[i]) || !Whole(y[j]))
                    y = Array.FindAll(y, Whole);
            }
            Array.Sort(y);
            return y;
        }

        private static List<Move>? Reductions(ulong[] x)
        {
            List<Move>? result = null;
            Span<ulong> basis = stackalloc ulong[5 * 256], line = stackalloc ulong[5];
            for (int a = 0; a < 3; a++)
            {
                basis.Clear();
                for (int t = 0; t < x.Length; t++)
                {
                    ulong u = Part(x[t], (a + 1) % 3), v = Part(x[t], (a + 2) % 3);
                    line.Clear();
                    line[4] = 1UL << t;
                    while (u != 0)
                    {
                        int k = BitOperations.TrailingZeroCount(u);
                        line[k / 4] |= v << (16 * (k % 4));
                        u &= u - 1;
                    }
                    for (int z = 0; z < 4; z++)
                    {
                        while (line[z] != 0)
                        {
                            var row = basis.Slice(5 * (64 * z + BitOperations.TrailingZeroCount(line[z])), 5);
                            if (row[4] == 0)
                            {
                                line.CopyTo(row);
                                goto Independent;
                            }
                            for (int h = z; h < 5; h++)
                                line[h] ^= row[h];
                        }
                    }
                    for (ulong m = line[4]; m != 0; m &= m - 1)
                        (result ??= []).Add(new(a, BitOperations.TrailingZeroCount(m), -1, line[4]));
                Independent:
                    ;
                }
            }
            return result;
        }

        private sealed class Multiset : IEqualityComparer<ulong[]>
        {
            public bool Equals(ulong[]? a, ulong[]? b) => a.AsSpan().SequenceEqual(b);
            public int GetHashCode(ulong[] x)
            {
                HashCode h = new();
                foreach (ulong t in x)
                    h.Add(t);
                return h.ToHashCode();
            }
        }

        // A simultaneous elementary row operation and its contragredient
        // column operation change the basis in which splits are enumerated.
        internal static int[] Orient(int[] factors, int orientation)
        {
            if (orientation == 0)
                return factors;
            var x = (int[])factors.Clone();
            Random rng = new(orientation);
            for (int step = 0; step < 24; step++)
            {
                int a = step % 3, i = rng.Next(4), j = (i + 1 + rng.Next(3)) % 4;
                for (int t = 0; t < x.Length; t += 48)
                    for (int k = 0; k < 4; k++)
                    {
                        int row = t + 16 * a + k, col = t + 16 * ((a + 2) % 3) + 4 * k;
                        x[row + 4 * i] ^= x[row + 4 * j];
                        x[col + j] ^= x[col + i];
                    }
            }
            return x;
        }

        internal static Survey Explore(int[] factors, bool reverse, int depth = 3)
            => Search(factors, reverse, depth, null, 0);

        // Sorted multiset difference, including repeated products. A long
        // sequence of flips on just the split pair is still a local edit.
        internal static int Changed(ulong[] root, ulong[] terms)
        {
            int i = 0, j = 0, common = 0;
            while (i < root.Length && j < terms.Length)
            {
                if (root[i] < terms[j])
                    i++;
                else if (root[i] > terms[j])
                    j++;
                else
                {
                    i++;
                    j++;
                    common++;
                }
            }
            return root.Length - common;
        }

        // Splitting A into A+D and D creates a flip against a second
        // product D E F. If a sum A+D, B+E or C+F is already present,
        // a third product can enter without another split.
        private static IEnumerable<Move> InteractingSplits(ulong[] root, ulong[]? target, int seed)
        {
            HashSet<ulong>[] legs = [[], [], []], goal = [[], [], []];
            for (int a = 0; a < 3; a++)
            {
                foreach (ulong term in root)
                    legs[a].Add(Part(term, a));
                if (target != null)
                    foreach (ulong term in target)
                    {
                        ulong leg = Part(term, a);
                        goal[a].Add(leg);
                        // Allow a one-bit mismatch in the independently
                        // oriented target when prioritizing an interaction.
                        for (int bit = 0; bit < 16; bit++)
                            goal[a].Add(leg ^ (1UL << bit));
                    }
            }
            List<Move> chains = [], matches = [], other = [];
            for (int i = 0; i < root.Length; i++)
                for (int j = 0; j < root.Length; j++)
                {
                    ulong diff = root[i] ^ root[j];
                    if (!Whole(diff))
                        continue;
                    bool chain = false, match = false;
                    for (int a = 0; a < 3; a++)
                    {
                        chain |= legs[a].Contains(Part(diff, a));
                        match |= goal[a].Contains(Part(diff, a));
                    }
                    var list = chain ? chains : match ? matches : other;
                    for (int a = 0; a < 3; a++)
                        list.Add(new(a, i, -1, Split: (ushort)Part(root[j], a)));
                }
            Random random = new(seed);
            random.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(chains));
            random.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(matches));
            random.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(other));
            int c = 0, m = 0, o = 0;
            while (c < chains.Count || m < matches.Count || o < other.Count)
            {
                for (int k = 0; k < 5 && c < chains.Count; k++)
                    yield return chains[c++];
                if (m < matches.Count)
                    yield return matches[m++];
                if (o < other.Count)
                    yield return other[o++];
            }
        }

        private static IEnumerable<Move> BasisSplits(ulong[] root)
        {
            for (int t = 0; t < root.Length; t++)
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 16; h++)
                        yield return new(a, t, -1, Split: (ushort)(1 << h));
        }

        internal static Survey Search(int[] factors, bool reverse, int depth, ulong[]? target, int seed, int budget = Limit,
            bool detours = false, IEnumerable<ulong[]>? predecessors = null)
        {
            if (factors.Length % 48 != 0 || factors.Length > 54 * 48 || factors.AsSpan().ContainsAnyExcept(0, 1))
                throw new InvalidDataException("Invalid neighbourhood seed");
            ulong[] root = RankBinary.Pack(factors);
            Array.Sort(root);
            if (!Exact(root))
                throw new InvalidDataException("Invalid neighbourhood seed");
            int[] layers = new int[depth + 1], reducible = new int[depth + 1];
            HashSet<ulong[]> seen = new(new Multiset()) { root }, ends = new(new Multiset());
            if (predecessors != null)
                seen.UnionWith(predecessors);
            Queue<Path> queue = new();
            List<Path> results = [];
            long drops = 0;
            int detourFlips = 0;
            bool truncated = false;
            if (reverse)
            {
                // Keep the exhaustive basis control separate from live
                // expansion. The live frontier spends its budget on flips.
                var splits = seed == 0 ? BasisSplits(root) : InteractingSplits(root, target, seed);
                int width = seed == 0 ? int.MaxValue : depth switch { <= 6 => 96, <= 8 => 64, _ => 32 };
                foreach (var split in splits)
                {
                    if (Part(root[split.I], split.Axis) == split.Split)
                        continue;
                    var x = Apply(root, split);
                    if (!seen.Add(x))
                        continue;
                    queue.Enqueue(new(x, [split]));
                    if (queue.Count == width)
                    {
                        truncated = true;
                        break;
                    }
                }
            }
            else
            {
                queue.Enqueue(new(root, []));
                // A second split belongs to the forward proof only. Its
                // temporary rank-49 states never become archive vertices.
                if (detours && root.Length == 48)
                {
                    foreach (var split in InteractingSplits(root, null, seed))
                    {
                        var x = Apply(root, split);
                        if (seen.Add(x))
                            queue.Enqueue(new(x, [split]));
                        if (queue.Count >= 7)
                            break;
                    }
                }
            }

            while (queue.TryDequeue(out var p))
            {
                var x = p.Terms;
                int d = p.Steps.Length;
                if (d <= depth)
                    layers[d]++;
                int branches = int.MaxValue;
                bool opening = detours && d == 1 && p.Steps[0].Split != 0;
                if (!reverse && !opening && x.Length > 47 && Reductions(x) is { } moves)
                {
                    if (d <= depth)
                        reducible[d]++;
                    foreach (var move in moves)
                    {
                        var z = Apply(x, move);
                        drops++;
                        if (ends.Add(z))
                        {
                            Path child = new(z, [.. p.Steps, move]);
                            results.Add(child);
                            if (z.Length > 47 && seen.Add(z))
                                queue.Enqueue(child);
                        }
                        if (results.Count >= budget || seen.Count >= budget)
                        {
                            truncated = true;
                            goto Full;
                        }
                    }
                    // A reduction can just undo the incoming split. Keep
                    // several fixed-rank exits as well as every direct drop.
                    if (seed != 0)
                        branches = 4;
                }
                if (reverse)
                    results.Add(p);
                if (d >= depth || (!reverse && x.Length <= 47))
                    continue;
                int offset = reverse ? 0 : (int)((uint)(seed + d * 17) % x.Length);
                for (int h = 0; h < x.Length; h++)
                {
                    int i = (h + offset) % x.Length;
                    for (int j = 0; j < x.Length; j++)
                        if (i != j)
                            for (int a = 0; a < 3; a++)
                                if (Part(x[i], a) == Part(x[j], a))
                                {
                                    if (opening && (a != p.Steps[0].Axis || Part(x[i], a) != p.Steps[0].Split))
                                        continue;
                                    Move op = new(a, i, j);
                                    var z = Apply(x, op);
                                    // Zero legs remove terms. The reverse search only
                                    // uses reversible, fixed-rank flips after a split.
                                    if ((reverse || opening) && z.Length != x.Length)
                                        continue;
                                    if (z.Length == x.Length && branches == 0)
                                    {
                                        if (!seen.Contains(z))
                                            truncated = true;
                                        continue;
                                    }
                                    if (!seen.Add(z))
                                        continue;
                                    if (opening)
                                        detourFlips++;
                                    if (z.Length < x.Length)
                                    {
                                        drops++;
                                        Path child = new(z, [.. p.Steps, op]);
                                        if (ends.Add(z))
                                            results.Add(child);
                                        if (z.Length > 47)
                                            queue.Enqueue(child);
                                    }
                                    else
                                    {
                                        branches--;
                                        queue.Enqueue(new(z, [.. p.Steps, op]));
                                    }
                                    if (seen.Count >= budget || results.Count >= budget)
                                    {
                                        truncated = true;
                                        goto Full;
                                    }
                                }
                }
                continue;
            Full:
                break;
            }
            // Every enqueued reverse state has a witness, including the
            // unexpanded frontier at the search limit.
            if (reverse)
                foreach (var p in queue)
                {
                    layers[p.Steps.Length]++;
                    results.Add(p);
                }
            var ordered = reverse ? results.ToArray() : detours ? results.Where(p => p.Terms.Length <= 47).ToArray() :
                results.OrderBy(p => p.Terms.Length).ThenBy(p => p.Steps.Length)
                .ThenBy(p => p.Terms[0] ^ p.Terms[^1]).Take(Math.Max(128, results.Count(p => p.Terms.Length <= 47))).ToArray();
            foreach (var p in ordered)
                Replay(root, p);
            return new(root, reverse, depth, layers, reducible, drops, truncated, ordered) { DetourFlips = detourFlips };
        }

        internal static void Replay(ulong[] root, Path path)
        {
            var x = root;
            foreach (var move in path.Steps)
                x = Apply(x, move);
            if (!x.AsSpan().SequenceEqual(path.Terms) || !Exact(x))
                throw new InvalidDataException("Neighbourhood path replay failed");
        }

        // Evaluate all 4096 tensor cells using 16-bit slices of the third leg.
        private static bool Exact(ulong[] terms)
        {
            Span<ushort> rows = stackalloc ushort[256];
            rows.Clear();
            for (int i = 0; i < 16; i++)
                for (int k = 0; k < 4; k++)
                    rows[16 * i + 4 * (i % 4) + k] = (ushort)(1 << (4 * k + i / 4));
            foreach (ulong t in terms)
            {
                if (!Whole(t))
                    return false;
                for (ulong a = Part(t, 0); a != 0; a &= a - 1)
                    for (ulong b = Part(t, 1); b != 0; b &= b - 1)
                        rows[16 * BitOperations.TrailingZeroCount(a) + BitOperations.TrailingZeroCount(b)] ^= (ushort)Part(t, 2);
            }
            return !rows.ContainsAnyExcept((ushort)0);
        }

        // Re-sort after every operation. The two edited terms may have
        // moved or have identical copies elsewhere in the multiset.
        internal static Move[] Inverse(ulong[] root, Path path)
        {
            Move[] back = new Move[path.Steps.Length];
            var x = root;
            int n = back.Length;
            foreach (var op in path.Steps)
            {
                int a = op.Axis, b = (a + 1) % 3, c = (a + 2) % 3;
                ulong left = x[op.I], right;
                if (op.Split != 0)
                {
                    ulong bit = (ulong)op.Split << (16 * a);
                    right = (left & ~(Leg << (16 * a))) | bit;
                    left ^= bit;
                }
                else
                {
                    right = x[op.J];
                    left ^= Part(right, b) << (16 * b);
                    right ^= Part(left, c) << (16 * c);
                }
                x = Apply(x, op);
                int i = Array.IndexOf(x, left), j = Array.IndexOf(x, right, left == right ? i + 1 : 0);
                if (i < 0 || j < 0)
                    throw new InvalidDataException("Irreversible neighbourhood step");
                back[--n] = op.Split == 0 ? new(a, i, j) : new(a, i, -1, (1UL << i) | (1UL << j));
            }
            Replay(path.Terms, new(root, back));
            return back;
        }
    }
}
