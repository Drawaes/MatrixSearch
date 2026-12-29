internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        // One free leg per product after the nonlinear bridge edits.
        // Each tensor equation sees at most one coefficient per product.
        // Four bits suffice for all three fields, including zero.
        internal const int WindowSize = 16, MaxWindow = 32, MaxVars = 16 * MaxWindow;
        internal static readonly int[] Widths = [16, 20, 24, 32];

        private static int WindowLeg(ReadOnlySpan<byte> f, int id, ulong used, bool open, Random rng)
        {
            int best = int.MaxValue, pick = -1;
            for (int axis = 0; axis < 3; axis++)
            {
                int b = (axis + 1) % 3, c = (axis + 2) % 3;
                int j = 16 * b + ((id >> (8 - 4 * b)) & 15);
                int k = 16 * c + ((id >> (8 - 4 * c)) & 15);
                for (int offset = 0; offset < f.Length; offset += Width)
                {
                    if ((used & (1UL << (offset / Width))) != 0)
                        continue;
                    var term = f.Slice(offset, Width);
                    bool missing = term[j] == 0 || term[k] == 0;
                    if (missing && (!open || term[j] == term[k]))
                        continue;
                    int area = (16 - term.Slice(16 * b, 16).Count((byte)0)) *
                        (16 - term.Slice(16 * c, 16).Count((byte)0));
                    if (missing)
                        area *= 16 - term.Slice(16 * axis, 16).Count((byte)0);
                    int cost = area + rng.Next(12) + (missing ? 512 : 0);
                    if (cost >= best)
                        continue;
                    best = cost;
                    pick = offset + 16 * axis;
                }
            }
            return pick;
        }

        internal static bool RepairWindow(Entry parent, int p, Span<byte> dst, Random rng,
            out int[] residual, out WindowStats stats, ReadOnlySpan<int> locked = default, int passes = 3, int width = WindowSize, bool direct = false)
        {
            residual = [];
            stats = default;
            stats.Resumed = !locked.IsEmpty;
            Span<byte> initial = stackalloc byte[parent.Factors.Length];
            parent.Factors.CopyTo(initial);
            Span<int> support = stackalloc int[Math.Max(SupportLimit, parent.Errors) + 2 * 256];
            parent.Support.CopyTo(support);
            int n = parent.Support.Length;
            Span<int> required = stackalloc int[locked.Length + 2];
            locked.CopyTo(required);
            if (width < 2 || width > MaxWindow || width * Width > initial.Length || n == 0)
                return false;
            Span<int> legs = stackalloc int[width];
            stats.Width = width;
            ulong used = 0;
            int first = rng.Next(n);
            int second = (first + (n == 2 ? 1 : rng.Next(1, n))) % n;
            required[^2] = parent.Support[first];
            required[^1] = parent.Support[second];
            stats.Locked = required.ToArray();
            int mode = rng.Next(4);
            for (int h = 0; h < width; h++)
            {
                int id = h < 2 ? required[locked.Length + h] >> 8 : support[rng.Next(n)] >> 8;
                int leg = WindowLeg(initial, id, used, h < 2, rng);
                if (leg < 0)
                {
                    if (h < 2)
                        return false;
                    int slot = rng.Next(initial.Length / Width);
                    while ((used & (1UL << slot)) != 0)
                        slot = (slot + 1) % (initial.Length / Width);
                    leg = slot * Width + 16 * rng.Next(3);
                }
                used |= 1UL << (leg / Width);
                if (h >= 2)
                {
                    legs[h] = leg;
                    continue;
                }
                // No linear edit sees a pivot with two missing coordinates.
                // Activate one of them and retain ALL collateral equations.
                // The subsequent solve sees the updated pair, so it includes
                // the cross term of the two edits on this product.
                var term = initial.Slice(leg / Width * Width, Width);
                int visible = -1, count = 0;
                for (int a = 0; a < 3; a++)
                    if (term[16 * a + ((id >> (8 - 4 * a)) & 15)] != 0)
                    {
                        visible = a;
                        count++;
                    }
                // With only one visible coordinate, also try freeing that
                // leg and moving both fixed factors onto the missing point.
                if (count == 1 && mode == 3)
                    leg = leg / Width * Width + 16 * visible;
                legs[h] = leg;
                for (int axis = 0; axis < 3; axis++)
                {
                    if (axis == leg % Width / 16)
                        continue;
                    int pos = 16 * axis + ((id >> (8 - 4 * axis)) & 15);
                    if (term[pos] != 0)
                        continue;
                    if (!Change(term, pos, rng.Next(1, p), support, ref n, p))
                        return false;
                    stats.Bridged = true;
                    // Moving instead of extending support avoids the extra
                    // outer product of the old leg and the new correction.
                    if (mode == 0)
                        continue;
                    for (int j = 16 * axis; j < 16 * axis + 16; j++)
                        if (j != pos && term[j] != 0 &&
                            !Change(term, j, p - term[j], support, ref n, p))
                            return false;
                }
                if (n == 0)
                {
                    initial.CopyTo(dst);
                    return true;
                }
            }
            if (direct && Screen(parent, p, used, out stats.Cached))
            {
                stats.Rejected = true;
                return false;
            }
            stats.Escape = !direct;
            return RefineWindow(initial, support[..n], required, legs, p, dst, rng, passes, ref stats, out residual);
        }

        // Reused only within a synchronous generation worker. A window never
        // publishes scratch storage to a batch, selector or checkpoint.
        [ThreadStatic] internal static WindowWorkspace? windowWorkspace;
        internal sealed partial class WindowWorkspace
        {
            internal readonly UInt128[] Rows = new UInt128[4096];
            internal readonly byte[] Rhs = new byte[4096];
            internal readonly int[] Cells = new int[4096];
            internal readonly ushort[] Columns = new ushort[MaxVars * MaxVars];
            internal readonly byte[] Values = new byte[MaxVars * MaxVars];
        }

        internal static bool SolveWindow(ReadOnlySpan<byte> initial, ReadOnlySpan<int> support,
            ReadOnlySpan<int> required, ReadOnlySpan<int> legs, int p, Span<byte> dst, Random rng,
            out int[] residual, bool learn = false)
        {
            residual = [];
            var w = windowWorkspace ??= new();
            w.Conflicts = 0;
            Array.Clear(w.Rows);
            Array.Clear(w.Rhs);
            int length = 0;
            foreach (int item in support)
            {
                w.Rhs[item >> 8] = (byte)(item & 255);
                w.Cells[length++] = item >> 8;
            }
            Span<int> shifts = stackalloc int[MaxWindow];
            for (int h = 0; h < legs.Length; h++)
            {
                int axis = legs[h] % Width / 16;
                shifts[h] = 8 - 4 * axis;
                var term = initial.Slice(legs[h] / Width * Width, Width);
                var b = term.Slice(16 * ((axis + 1) % 3), 16);
                var c = term.Slice(16 * ((axis + 2) % 3), 16);
                for (int j = 0; j < 16; j++)
                {
                    if (b[j] == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        if (c[k] == 0)
                            continue;
                        UInt128 coefficient = (UInt128)(b[j] * c[k] % p) << (4 * h);
                        int cell = Index47(axis, 0, 16 * j + k);
                        for (int a = 0; a < 16; a++)
                        {
                            int id = cell | (a << shifts[h]);
                            if (w.Rows[id] == 0 && w.Rhs[id] == 0)
                                w.Cells[length++] = id;
                            w.Rows[id] |= coefficient;
                        }
                    }
                }
            }

            int vars = 16 * legs.Length, rank = 0, hard = 0, bad = 0;
            Span<int> born = stackalloc int[MaxVars], ends = stackalloc int[MaxVars];
            Span<int> rhs = stackalloc int[MaxVars], row = stackalloc int[MaxVars];
            born.Clear();
            var inv = InverseFor(p);
            // Eliminate both original errors first. Then include the bridge
            // spill, followed by every touched zero. A consistent system
            // gives a full closure. Prefixes are useful only for near misses.
            int start = rng.Next(Math.Max(1, length - support.Length));
            for (int q = -required.Length; q < length && rank < vars; q++)
            {
                int id;
                if (q < 0)
                    id = required[q + required.Length] >> 8;
                else if (q < support.Length)
                    id = w.Cells[q];
                else
                    id = w.Cells[support.Length + (q - support.Length + start) % (length - support.Length)];
                int value = w.Rhs[id];
                UInt128 packed = w.Rows[id];
                // Sparse windows have many singleton rows. A scalar pivot
                // needs neither a dense row nor a search for its next entry.
                if (packed != 0)
                {
                    int h = (int)UInt128.TrailingZeroCount(packed) >> 2;
                    int scalar = 16 * h + ((id >> shifts[h]) & 15);
                    if (packed >> (4 * h) < 16 && (born[scalar] == 0 || ends[scalar] == MaxVars * scalar))
                    {
                        int v = value * inv[(int)(packed >> (4 * h))] % p;
                        if (born[scalar] == 0)
                        {
                            born[scalar] = ++rank;
                            w.Pivot[scalar] = (id << 8) | inv[(int)(packed >> (4 * h))];
                            ends[scalar] = MaxVars * scalar;
                            rhs[scalar] = v;
                        }
                        else if (q < 0 && rhs[scalar] != v)
                        {
                            if (learn)
                                w.LearnConflict(id, shifts[..legs.Length], ends, p);
                            return false;
                        }
                        if (q < 0)
                            hard = rank;
                        if (q < support.Length)
                            bad = rank;
                        continue;
                    }
                }
                row[..vars].Clear();
                while (packed != 0)
                {
                    int h = (int)UInt128.TrailingZeroCount(packed) >> 2;
                    row[16 * h + ((id >> shifts[h]) & 15)] = (int)(packed >> (4 * h)) & 15;
                    packed &= ~((UInt128)15 << (4 * h));
                }
                int col = 0;
                while (col < vars)
                {
                    int next = row[col..vars].IndexOfAnyExcept(0);
                    if (next < 0)
                        break;
                    col += next;
                    int d = row[col];
                    if (born[col] == 0)
                    {
                        born[col] = ++rank;
                        w.Pivot[col] = (id << 8) | inv[d];
                        rhs[col] = value * inv[d] % p;
                        int pos = col * MaxVars;
                        for (int j = col + 1; j < vars; j++)
                        {
                            int skip = row[j..vars].IndexOfAnyExcept(0);
                            if (skip < 0)
                                break;
                            j += skip;
                            w.Columns[pos] = (ushort)j;
                            w.Values[pos++] = (byte)(row[j] * inv[d] % p);
                        }
                        ends[col] = pos;
                        value = 0;
                        break;
                    }
                    value = (value + (p - d) * rhs[col]) % p;
                    for (int j = col * MaxVars; j < ends[col]; j++)
                    {
                        int t = w.Columns[j];
                        row[t] = (row[t] + (p - d) * w.Values[j]) % p;
                    }
                    col++;
                }
                if (q < 0 && value != 0)
                {
                    if (learn)
                        w.LearnConflict(id, shifts[..legs.Length], ends, p);
                    return false;
                }
                if (q < 0)
                    hard = rank;
                if (q < support.Length)
                    bad = rank;
            }

            Span<int> delta = stackalloc int[MaxVars];
            Span<int> previous = stackalloc int[MaxVars];
            Span<int> errors = stackalloc int[SupportLimit];
            Span<int> winner = stackalloc int[SupportLimit];
            int best = SupportLimit + 1;
            Span<int> prefixes = [rank, (rank + bad) / 2, bad, hard];
            int last = -1;
            foreach (int prefix in prefixes)
            {
                if (prefix == last)
                    continue;
                last = prefix;
                for (int col = vars - 1; col >= 0; col--)
                {
                    if (born[col] == 0 || born[col] > prefix)
                    {
                        delta[col] = 0;
                        continue;
                    }
                    int value = rhs[col];
                    for (int j = col * MaxVars; j < ends[col]; j++)
                        value -= delta[w.Columns[j]] * w.Values[j];
                    delta[col] = Mod(value, p);
                }
                if (prefix != rank && delta[..vars].SequenceEqual(previous[..vars]))
                    continue;
                delta[..vars].CopyTo(previous);
                int loss = 0;
                for (int q = 0; q < length; q++)
                {
                    int id = w.Cells[q], value = w.Rhs[id];
                    UInt128 packed = w.Rows[id];
                    while (packed != 0)
                    {
                        int h = (int)UInt128.TrailingZeroCount(packed) >> 2;
                        value -= ((int)(packed >> (4 * h)) & 15) * delta[h * 16 + ((id >> shifts[h]) & 15)];
                        packed &= ~((UInt128)15 << (4 * h));
                    }
                    value = Mod(value, p);
                    if (value == 0)
                        continue;
                    if (learn && prefix == rank && w.Conflicts < ConflictLimit)
                        w.LearnConflict(id, shifts[..legs.Length], ends, p);
                    if (++loss >= best)
                        break;
                    errors[loss - 1] = (id << 8) | value;
                }
                if (loss >= best)
                    continue;
                bool valid = true;
                for (int h = 0; h < legs.Length; h++)
                {
                    int a = 0;
                    while (a < 16 && (initial[legs[h] + a] + delta[h * 16 + a]) % p == 0)
                        a++;
                    if (a == 16)
                    {
                        valid = false;
                        break;
                    }
                }
                if (!valid && loss != 0)
                    continue;
                initial.CopyTo(dst);
                for (int h = 0; h < legs.Length; h++)
                    for (int a = 0; a < 16; a++)
                        dst[legs[h] + a] = (byte)((dst[legs[h] + a] + delta[h * 16 + a]) % p);
                // A closure with a vanished product is a lower-rank
                // identity. Split a nonzero product to restore the exact
                // requested count, then use normal full hit verification.
                if (!valid)
                    Pack(FillProducts(Expand(dst.ToArray()), p)).CopyTo(dst);
                best = loss;
                errors[..loss].CopyTo(winner);
                if (loss == 0)
                    break;
            }
            if (best > SupportLimit)
                return false;
            residual = winner[..best].ToArray();
            Array.Sort(residual);
            return true;
        }
    }
}
