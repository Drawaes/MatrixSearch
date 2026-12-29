internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        // Each variable edits one coefficient of a different product. Its
        // column is a slice of the other two legs, even when the free legs
        // differ across products. Distinct products make the update linear.
        internal static bool JointRecode(Entry parent, Span<byte> dst, int p, int count, Random rng, out int errors)
        {
            errors = parent.Errors;
            if (parent.Support.Length == 0)
                return false;
            int pivot = parent.Support[rng.Next(parent.Support.Length)] >> 8;
            int rank = parent.Factors.Length / Width;
            Span<int> edits = stackalloc int[count];
            ulong used = 0;
            int first = rng.Next(3);
            for (int h = 0; h < count; h++)
            {
                int address = h == 0 || rng.Next(2) == 0 ? pivot : parent.Support[rng.Next(parent.Support.Length)] >> 8;
                int start = rng.Next(rank), best = int.MaxValue, chosen = -1;
                // The first product must see the bad coordinate. Prefer other
                // products that see an error, with small pair support.
                for (int turn = 0; turn < 3; turn++)
                {
                    int axis = (first + h + turn) % 3;
                    int b = (axis + 1) % 3, c = (axis + 2) % 3;
                    int j = (address >> (8 - 4 * b)) & 15, k = (address >> (8 - 4 * c)) & 15;
                    for (int q = 0; q < rank; q++)
                    {
                        int t = (start + q) % rank;
                        if ((used & (1UL << t)) != 0)
                            continue;
                        var term = parent.Factors.AsSpan(Width * t, Width);
                        bool sees = term[16 * b + j] != 0 && term[16 * c + k] != 0;
                        if (!sees && (h == 0 || best < 256))
                            continue;
                        int cost = (16 - term.Slice(16 * b, 16).Count((byte)0)) *
                            (16 - term.Slice(16 * c, 16).Count((byte)0));
                        cost += (sees ? 0 : 256) + rng.Next(8);
                        if (cost >= best)
                            continue;
                        chosen = t * Width + 16 * axis + ((address >> (8 - 4 * axis)) & 15);
                        best = cost;
                    }
                    if (best < 256)
                        break;
                }
                if (chosen < 0)
                    return false;
                edits[h] = chosen;
                used |= 1UL << (chosen / Width);
            }
            return SolveEdits(parent, dst, edits, pivot, p, rng, out errors);
        }

        // Store up to six coefficients per affected tensor entry in one word.
        // An independent prefix starting at pivot interpolates the residual;
        // shorter prefixes leave free variables for full-support alternatives.
        internal static bool SolveEdits(Entry parent, Span<byte> dst, ReadOnlySpan<int> edits,
            int pivot, int p, Random rng, out int errors,
            ReadOnlySpan<int> required = default, bool opposite = false)
        {
            int n = edits.Length, length = 0;
            Span<ulong> rows = stackalloc ulong[4096];
            Span<byte> rhs = stackalloc byte[4096];
            Span<int> cells = stackalloc int[6 * 256];
            Span<int> forbidden = stackalloc int[6];
            rows.Clear();
            rhs.Clear();
            errors = parent.Errors;
            if (required.Length > n)
                return false;
            foreach (int packed in parent.Support)
                rhs[packed >> 8] = (byte)(packed & 255);
            int outside = parent.Errors;
            for (int h = 0; h < n; h++)
            {
                int pos = edits[h], axis = pos % Width / 16;
                var term = parent.Factors.AsSpan(pos / Width * Width, Width);
                var b = term.Slice(16 * ((axis + 1) % 3), 16);
                var c = term.Slice(16 * ((axis + 2) % 3), 16);
                int old = parent.Factors[pos];
                forbidden[h] = old != 0 && term.Slice(axis * 16, 16).Count((byte)0) == 15 ? p - old : 0;
                for (int j = 0; j < 16; j++)
                {
                    if (b[j] == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        if (c[k] == 0)
                            continue;
                        int id = Index47(axis, pos % 16, 16 * j + k);
                        if (rows[id] == 0)
                        {
                            cells[length++] = id;
                            if (rhs[id] != 0)
                                outside--;
                        }
                        rows[id] |= (ulong)(b[j] * c[k] % p) << (8 * h);
                    }
                }
            }
            if (rows[pivot] == 0 || rhs[pivot] == 0)
                return false;

            Span<int> basis = stackalloc int[6 * 7], pivots = stackalloc int[6];
            int rank = 0, minimum = 1;
            int[] inv = InverseFor(p);
            // Interpolate the sampled error first, then other affected errors,
            // then zero constraints in a random cyclic order.
            int start = rng.Next(length);
            // Each mandatory row must contribute an independent constraint.
            // A doubled correction gives the complementary residue -R.
            for (int q = -Math.Max(1, required.Length); q < 2 * length && rank < n; q++)
            {
                bool hard = q < 0 && !required.IsEmpty;
                int cell = hard ? required[required.Length + q] : q < 0 ? pivot : cells[(start + q) % length];
                if (q >= 0 && (cell == pivot || (rhs[cell] == 0) != (q >= length)))
                    continue;
                var row = basis.Slice(7 * rank, n + 1);
                ulong packed = rows[cell];
                for (int h = 0; h < n; h++)
                    row[h] = (byte)(packed >> (8 * h));
                row[n] = hard && opposite ? 2 * rhs[cell] % p : rhs[cell];
                for (int j = 0; j < rank; j++)
                {
                    int v = row[pivots[j]];
                    if (v == 0)
                        continue;
                    for (int h = 0; h <= n; h++)
                        row[h] = (row[h] + (p - v) * basis[7 * j + h]) % p;
                }
                int col = row[..n].IndexOfAnyExcept(0);
                if (col < 0)
                {
                    if (hard)
                        return false;
                    continue;
                }
                int scale = inv[row[col]];
                for (int h = 0; h <= n; h++)
                    row[h] = row[h] * scale % p;
                pivots[rank++] = col;
                if (hard)
                    minimum = rank;
            }

            Span<int> delta = stackalloc int[6], winner = stackalloc int[6];
            int best = int.MaxValue;
            for (int r = rank; r >= minimum && best != outside; r--)
                for (int sample = 0; sample < (r == n ? 1 : 3); sample++)
                {
                    for (int h = 0; h < n; h++)
                    {
                        int d = rng.Next(1, p);
                        delta[h] = d == forbidden[h] ? (d == 1 ? 2 : 1) : d;
                    }
                    bool valid = true;
                    for (int j = r - 1; j >= 0; j--)
                    {
                        int col = pivots[j], v = basis[7 * j + n];
                        for (int h = 0; h < n; h++)
                            if (h != col)
                                v -= basis[7 * j + h] * delta[h];
                        int d = Mod(v, p);
                        if (d == 0 || d == forbidden[col])
                        {
                            valid = false;
                            break;
                        }
                        delta[col] = d;
                    }
                    if (!valid)
                        continue;
                    int loss = outside;
                    foreach (int id in cells[..length])
                    {
                        ulong row = rows[id];
                        int v = rhs[id];
                        for (int h = 0; h < n; h++)
                            v -= (byte)(row >> (8 * h)) * delta[h];
                        if (v % p != 0 && ++loss >= best)
                            break;
                    }
                    if (loss >= best)
                        continue;
                    best = loss;
                    delta[..n].CopyTo(winner);
                }
            if (best == int.MaxValue)
                return false;
            parent.Factors.CopyTo(dst);
            for (int h = 0; h < n; h++)
            {
                int pos = edits[h];
                dst[pos] = (byte)((dst[pos] + winner[h]) % p);
            }
            errors = best;
            return true;
        }
    }
}
