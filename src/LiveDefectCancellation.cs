internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        // Select independent error equations and distinct products with
        // nonzero coefficients at those coordinates. Prefer sparse columns
        // so that satisfying one constraint does little damage elsewhere.
        private static bool Coordinate(Entry source, Span<byte> dst, int p, bool opposite, Random rng,
            out int equations, out int[] residual)
        {
            equations = 0;
            residual = [];
            if (source.Errors is < 2 or > SupportLimit)
                return false;
            Span<int> cells = stackalloc int[4], edits = stackalloc int[4];
            int wanted = rng.Next(2, Math.Min(4, source.Errors) + 1);
            int rank = source.Factors.Length / Width;
            int first = rng.Next(source.Errors);
            ulong used = 0;
            for (int q = 0; q < Math.Min(8, source.Errors) && equations < wanted; q++)
            {
                int id = source.Support[(first + q) % source.Errors] >> 8;
                int start = rng.Next(rank), chosen = -1, best = int.MaxValue;
                for (int axis = 0; axis < 3; axis++)
                {
                    int b = (axis + 1) % 3, c = (axis + 2) % 3;
                    int j = 16 * b + ((id >> (8 - 4 * b)) & 15);
                    int k = 16 * c + ((id >> (8 - 4 * c)) & 15);
                    for (int t = 0; t < rank; t++)
                    {
                        int slot = (start + t) % rank;
                        if ((used & (1UL << slot)) != 0)
                            continue;
                        var term = source.Factors.AsSpan(slot * Width, Width);
                        if (term[j] == 0 || term[k] == 0)
                            continue;
                        int size = (16 - term.Slice(16 * b, 16).Count((byte)0)) *
                            (16 - term.Slice(16 * c, 16).Count((byte)0));
                        int cost = size + rng.Next(9);
                        if (cost >= best)
                            continue;
                        chosen = slot * Width + 16 * axis + ((id >> (8 - 4 * axis)) & 15);
                        best = cost;
                    }
                }
                if (chosen < 0)
                    continue;
                cells[equations] = id;
                edits[equations++] = chosen;
                used |= 1UL << (chosen / Width);
            }
            // An overconstrained or degenerate sample can still have a
            // smaller simultaneous repair. Never relax to one equation.
            while (equations >= 2)
            {
                if (SolveEdits(source, dst, edits[..equations], cells[0], p, rng, out int errors,
                    cells[..equations], opposite) && errors <= SupportLimit)
                {
                    Span<int> support = stackalloc int[SupportLimit + 4 * 256];
                    int n = source.Errors;
                    source.Support.CopyTo(support);
                    Span<byte> term = stackalloc byte[Width];
                    foreach (int pos in edits[..equations])
                    {
                        source.Factors.AsSpan(pos / Width * Width, Width).CopyTo(term);
                        if (!Change(term, pos % Width, Mod(dst[pos] - source.Factors[pos], p), support, ref n, p))
                            throw new InvalidDataException("Invalid coordinated edit");
                    }
                    if (n != errors)
                        throw new InvalidDataException("Coordinated score mismatch");
                    residual = support[..n].ToArray();
                    Array.Sort(residual);
                    return true;
                }
                equations--;
            }
            return false;
        }

        // Explore new supports even when no original residual coordinate
        // is visible to a single linear edit. Bound both the local cost
        // and the distance above the best nontrivial scheme.
        private static bool Uphill(Entry source, Span<byte> dst, int p, int ceiling, Random rng, out int[] residual)
        {
            residual = [];
            if (source.Errors >= ceiling)
                return false;
            Span<int> support = stackalloc int[SupportLimit];
            Span<int> ranks = stackalloc int[3];
            source.Factors.CopyTo(dst);
            for (int attempt = 0; attempt < 24; attempt++)
            {
                int offset = Width * rng.Next(dst.Length / Width);
                int pos = rng.Next(Width), axis = pos / 16;
                var term = dst.Slice(offset, Width);
                int volume = (16 - term.Slice(16 * ((axis + 1) % 3), 16).Count((byte)0)) *
                    (16 - term.Slice(16 * ((axis + 2) % 3), 16).Count((byte)0));
                if (volume > 12)
                    continue;
                int n = source.Errors;
                source.Support.CopyTo(support);
                if (Change(term, pos, rng.Next(1, p), support, ref n, p) &&
                    n > source.Errors && n <= Math.Min(ceiling, source.Errors + 8))
                {
                    FlatteningRanks(support[..n], p, ranks);
                    if (ranks is not [1, 1, 1])
                    {
                        residual = support[..n].ToArray();
                        Array.Sort(residual);
                        return true;
                    }
                }
                term[pos] = source.Factors[offset + pos];
            }
            return false;
        }

        // On each product at least two legs agree, so averaging the free
        // legs represents the average tensor at exactly the original rank.
        // In particular, residues of opposite sign cancel without cross terms.
        internal static bool Combine(Entry left, Entry right, Span<byte> dst, int p,
            out int canceled, out int[] residual)
        {
            canceled = 0;
            residual = [];
            if (left.Errors > SupportLimit || right.Errors > SupportLimit ||
                left.Factors.Length != right.Factors.Length)
                return false;
            int half = (p + 1) / 2;
            for (int t = 0; t < left.Factors.Length; t += Width)
            {
                bool changed = false;
                for (int a = t; a < t + Width; a += 16)
                {
                    var x = left.Factors.AsSpan(a, 16);
                    var y = right.Factors.AsSpan(a, 16);
                    var z = dst.Slice(a, 16);
                    if (x.SequenceEqual(y))
                    {
                        x.CopyTo(z);
                        continue;
                    }
                    if (changed)
                        return false;
                    changed = true;
                    for (int k = 0; k < 16; k++)
                        z[k] = (byte)((x[k] + y[k]) * half % p);
                    if (!z.ContainsAnyExcept((byte)0))
                        return false;
                }
            }
            Span<int> merged = stackalloc int[2 * SupportLimit];
            int i = 0, j = 0, n = 0;
            while (i < left.Errors || j < right.Errors)
            {
                int x = i < left.Errors ? left.Support[i] : int.MaxValue;
                int y = j < right.Errors ? right.Support[j] : int.MaxValue;
                int id = Math.Min(x, y) >> 8;
                int value = 0;
                if (x >> 8 == id)
                {
                    value += x & 255;
                    i++;
                }
                if (y >> 8 == id)
                {
                    value += y & 255;
                    j++;
                }
                value = value * half % p;
                if (value == 0)
                    canceled++;
                else
                    merged[n++] = (id << 8) | value;
            }
            if (canceled < 2)
                return false;
            residual = merged[..n].ToArray();
            return true;
        }
    }
}
