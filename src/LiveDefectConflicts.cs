using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        private const int ConflictLimit = 8;

        internal struct WindowStats
        {
            internal bool Bridged, Resumed, Rejected, Cached, Escape;
            internal int Width;
            internal int[]? Locked;
            internal int Passes, Conflicts, Exchanges, Gains;
        }

        internal sealed partial class WindowWorkspace
        {
            internal readonly int[] Pivot = new int[MaxVars];
            internal int Conflicts;
            internal readonly int[] Witness = new int[ConflictLimit * (MaxVars + 1)];
            internal readonly int[] Sizes = new int[ConflictLimit];

            // Replay elimination on demand. A violated row after full back
            // substitution is dependent. Express it in normalized pivots,
            // then expand those pivots back into original tensor equations.
            internal void LearnConflict(int id, ReadOnlySpan<int> shifts, ReadOnlySpan<int> ends, int p)
            {
                int vars = 16 * shifts.Length;
                Span<int> weights = stackalloc int[MaxVars], row = stackalloc int[MaxVars];
                weights.Clear();
                int start = Conflicts * (MaxVars + 1), n = 0;
                for (int limit = vars; limit >= 0; limit--)
                {
                    int scale = 1;
                    if (limit < vars)
                    {
                        if (weights[limit] == 0)
                            continue;
                        id = Pivot[limit] >> 8;
                        scale = (p - weights[limit]) * (Pivot[limit] & 255) % p;
                    }
                    Witness[start + n++] = (id << 8) | scale;
                    row[..vars].Clear();
                    UInt128 packed = Rows[id];
                    while (packed != 0)
                    {
                        int h = (int)UInt128.TrailingZeroCount(packed) >> 2;
                        row[16 * h + ((id >> shifts[h]) & 15)] = (int)(packed >> (4 * h)) & 15;
                        packed &= ~((UInt128)15 << (4 * h));
                    }
                    for (int col = 0; col < limit; col++)
                    {
                        int skip = row[col..limit].IndexOfAnyExcept(0);
                        if (skip < 0)
                            break;
                        col += skip;
                        int d = row[col];
                        weights[col] = (weights[col] + scale * d) % p;
                        for (int j = col * MaxVars; j < ends[col]; j++)
                        {
                            int t = Columns[j];
                            row[t] = (row[t] + (p - d) * Values[j]) % p;
                        }
                    }
                }
                Sizes[Conflicts++] = n;
            }

            // For a contradiction y A = 0, y b != 0, an added column
            // must have nonzero pairing with y. Sum by free coordinate
            // before testing so that cancellations in the field count.
            internal int Breaks(ReadOnlySpan<byte> term, int axis, int p)
            {
                Span<int> sums = stackalloc int[16];
                int b = (axis + 1) % 3, c = (axis + 2) % 3;
                int mask = 0;
                for (int k = 0; k < Conflicts; k++)
                {
                    sums.Clear();
                    int occupied = 0;
                    foreach (int item in Witness.AsSpan(k * (MaxVars + 1), Sizes[k]))
                    {
                        int id = item >> 8;
                        int v = term[16 * b + ((id >> (8 - 4 * b)) & 15)] *
                            term[16 * c + ((id >> (8 - 4 * c)) & 15)];
                        if (v == 0)
                            continue;
                        int a = (id >> (8 - 4 * axis)) & 15;
                        sums[a] += (item & 255) * v;
                        occupied |= 1 << a;
                    }
                    while (occupied != 0)
                    {
                        int a = BitOperations.TrailingZeroCount(occupied);
                        if (sums[a] % p != 0)
                        {
                            mask |= 1 << k;
                            break;
                        }
                        occupied &= occupied - 1;
                    }
                }
                return mask;
            }

            internal int Exchange(ReadOnlySpan<byte> factors, Span<int> legs, int p, Random rng,
                Span<byte> tried, bool protect)
            {
                Span<int> masks = stackalloc int[tried.Length], cost = stackalloc int[tried.Length];
                foreach (int leg in legs)
                    tried[leg / 16] = 1;
                for (int i = 0; i < tried.Length; i++)
                {
                    masks[i] = 0;
                    if (tried[i] != 0)
                        continue;
                    if (protect && (i / 3 == legs[0] / Width || i / 3 == legs[1] / Width))
                        continue;
                    var term = factors.Slice(i / 3 * Width, Width);
                    int axis = i % 3;
                    masks[i] = Breaks(term, axis, p);
                    if (masks[i] == 0)
                        continue;
                    cost[i] = (16 - term.Slice(16 * ((axis + 1) % 3), 16).Count((byte)0)) *
                        (16 - term.Slice(16 * ((axis + 2) % 3), 16).Count((byte)0));
                }

                // Greedily cover distinct contradictions, then try alternate
                // ways to break the same ones. Keep one free leg per product.
                int missing = (1 << Conflicts) - 1, added = 0;
                ulong selected = 0;
                while (added < Math.Min(legs.Length, 6))
                {
                    int winner = -1, best = int.MinValue;
                    for (int i = 0; i < masks.Length; i++)
                    {
                        if (masks[i] == 0 || (selected & (1UL << (i / 3))) != 0)
                            continue;
                        int score = 4096 * BitOperations.PopCount((uint)(masks[i] & missing)) +
                            128 * BitOperations.PopCount((uint)masks[i]) - 8 * cost[i] + rng.Next(8);
                        if (score <= best)
                            continue;
                        best = score;
                        winner = i;
                    }
                    if (winner < 0)
                        break;
                    int product = winner / 3;
                    int replace = rng.Next(Math.Min(2, legs.Length - added - 1), legs.Length - added);
                    for (int j = 0; j < legs.Length; j++)
                        if (legs[j] / Width == product)
                        {
                            replace = j;
                            break;
                        }
                    legs[replace] = legs[legs.Length - 1 - added];
                    legs[legs.Length - 1 - added] = winner * 16;
                    selected |= 1UL << product;
                    missing &= ~masks[winner];
                    added++;
                }
                return added;
            }
        }

        // For a single free coefficient the nonzero fixed pair touches
        // exactly area rows. Each occupied row removes one potential new
        // error and votes for the one delta that also clears it.
        internal static int Tighten(Span<byte> factors, Span<int> support, int n, ReadOnlySpan<int> required, int p)
        {
            var inverse = InverseFor(p);
            Span<int> votes = stackalloc int[16 * p];
            Span<int> filled = stackalloc int[16];
            for (int step = 0; step < 4 && n > 0; step++)
            {
                int best = 0, pos = -1, delta = 0;
                for (int offset = 0; offset < factors.Length; offset += Width)
                    for (int a = 0; a < 3; a++)
                    {
                        var term = factors.Slice(offset, Width);
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        int area = (16 - term.Slice(16 * b, 16).Count((byte)0)) *
                            (16 - term.Slice(16 * c, 16).Count((byte)0));
                        if (area + best >= 2 * n)
                            continue;
                        votes.Clear();
                        filled.Clear();
                        for (int i = -required.Length; i < n; i++)
                        {
                            int item = i < 0 ? required[i + required.Length] : support[i];
                            int id = item >> 8;
                            int v = term[16 * b + ((id >> (8 - 4 * b)) & 15)] *
                                term[16 * c + ((id >> (8 - 4 * c)) & 15)] % p;
                            if (v == 0)
                                continue;
                            int j = (id >> (8 - 4 * a)) & 15;
                            if (i < 0)
                            {
                                filled[j] = -1;
                                continue;
                            }
                            if (filled[j] < 0)
                                continue;
                            int d = (item & 255) * inverse[v] % p;
                            int at = j * p;
                            int count = ++votes[at + d];
                            if (count > votes[at + votes[at]])
                                votes[at] = d;
                            d = votes[at];
                            int gain = ++filled[j] + votes[at + d] - area;
                            if (gain <= best)
                                continue;
                            int index = 16 * a + j;
                            if (term[index] + d == p && term.Slice(16 * a, 16).Count((byte)0) == 15)
                                continue;
                            best = gain;
                            pos = offset + index;
                            delta = d;
                        }
                    }
                if (pos < 0)
                    break;
                if (!Change(factors.Slice(pos / Width * Width, Width), pos % Width, delta, support, ref n, p))
                    throw new InvalidDataException("Invalid window correction");
            }
            return n;
        }

        internal static bool RefineWindow(Span<byte> initial, ReadOnlySpan<int> support,
            ReadOnlySpan<int> required, Span<int> legs, int p, Span<byte> dst, Random rng,
            int passes, ref WindowStats stats, out int[] residual)
        {
            residual = [];
            var w = windowWorkspace ??= new();
            Span<byte> candidate = stackalloc byte[initial.Length], tried = stackalloc byte[initial.Length / 16];
            tried.Clear();
            Span<int> ranks = stackalloc int[3];
            int best = SupportLimit + 1;
            for (int pass = 0; pass < passes; pass++)
            {
                stats.Passes++;
                bool ok = SolveWindow(initial, support, required, legs, p, candidate, rng, out var remaining,
                    pass + 1 < passes);
                stats.Conflicts += w.Conflicts;
                if (ok && remaining.Length < best)
                {
                    FlatteningRanks(remaining, p, ranks);
                    if (ranks is not [1, 1, 1])
                    {
                        if (pass != 0)
                            stats.Gains++;
                        candidate.CopyTo(dst);
                        residual = remaining;
                        best = residual.Length;
                        if (best == 0)
                            return true;
                        // Only the free legs changed. The witness still
                        // annihilates their columns and the new RHS differs
                        // by an element of their span. Freeze the edits before
                        // rotating any product to a different free axis.
                        candidate.CopyTo(initial);
                        support = remaining;
                    }
                }
                if (w.Conflicts == 0)
                    break;
                int changed = w.Exchange(initial, legs, p, rng, tried, best > SupportLimit);
                if (changed == 0)
                    break;
                stats.Exchanges += changed;
            }
            if (passes > 1 && best <= SupportLimit)
            {
                Span<int> sparse = stackalloc int[SupportLimit + 256];
                residual.CopyTo(sparse);
                dst.CopyTo(candidate);
                int n = Tighten(candidate, sparse, best, required, p);
                if (n < best)
                {
                    FlatteningRanks(sparse[..n], p, ranks);
                    if (ranks is not [1, 1, 1])
                    {
                        stats.Gains++;
                        candidate.CopyTo(dst);
                        residual = sparse[..n].ToArray();
                        Array.Sort(residual);
                    }
                }
            }
            return best <= SupportLimit;
        }
    }
}
