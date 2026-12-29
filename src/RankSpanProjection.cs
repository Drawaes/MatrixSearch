using System.Buffers;
using System.Numerics;

internal static class RankSpanProjection
{
    internal static int Wrong(int[] f, int p) => RankGpu.CountFieldErrors(f, p);

    // Reduce the 256 paired rows with 16 target columns appended. Pivots in
    // the appended columns count the dimension of the target modulo the span.
    // The order of the first independent rows also determines the recoding.
    internal static int Axis(int[] f, int p, int a, Random? rng = null)
    {
        Span<int> order = stackalloc int[256];
        for (int i = 0; i < order.Length; i++)
            order[i] = i;
        rng?.Shuffle(order);

        int rank = f.Length / 48;
        int width = rank + 16;
        int b = 16 * ((a + 1) % 3), c = 16 * ((a + 2) % 3);
        Span<ulong> active = stackalloc ulong[32];
        if (rank <= 64)
            MarkActiveProducts(f, b, c, active);

        // Work directly in the next free row. Only independent rows survive
        // to the next iteration, and a dependent row is overwritten in full.
        Span<int> pivots = width <= 80 ? stackalloc int[width] : new int[width];
        pivots.Fill(-1);
        int[] basis = ArrayPool<int>.Shared.Rent(Math.Min(width, 256) * width);
        try
        {
            int count = 0, deficit = 0;
            foreach (int j in order)
            {
                int left = b + j / 16, right = c + j % 16;
                // In each cyclic orientation the pair (u,v), (v,w)
                // contributes to exactly the target column (w,u).
                bool target = (j / 16) % 4 == (j % 16) / 4;
                int offset = count * width;
                var row = basis.AsSpan(offset, width);
                if (rank <= 64)
                {
                    ulong mask = active[j / 16] & active[16 + j % 16];
                    if (mask == 0 && !target)
                        continue;
                    row.Clear();
                    for (; mask != 0; mask &= mask - 1)
                    {
                        int t = BitOperations.TrailingZeroCount(mask);
                        row[t] = f[48 * t + left] * f[48 * t + right] % p;
                    }
                }
                else
                {
                    for (int t = 0; t < rank; t++)
                        row[t] = f[48 * t + left] * f[48 * t + right] % p;
                    row[rank..].Clear();
                }
                if (target)
                    row[rank + 4 * (j % 4) + j / 64] = 1;

                int pivot = ReduceRow(row, p, basis, pivots);
                if (pivot < 0)
                    continue;
                pivots[pivot] = offset;
                if (pivot >= rank)
                    deficit++;
                if (++count == width)
                    break;
            }

            if (rng != null)
                BackSubstitute(f, p, a, basis, pivots[..rank]);
            return deficit;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(basis);
        }
    }

    // A bit marks each product using a coordinate of the first or second leg.
    private static void MarkActiveProducts(int[] f, int b, int c, Span<ulong> active)
    {
        active.Clear();
        for (int t = 0; t < f.Length / 48; t++)
        {
            ulong bit = 1UL << t;
            for (int i = 0; i < 16; i++)
            {
                if (f[48 * t + b + i] != 0)
                    active[i] |= bit;
                if (f[48 * t + c + i] != 0)
                    active[16 + i] |= bit;
            }
        }
    }

    // Store only the normalized tail after the pivot. The leading entry
    // is implicitly one, and no later operation reads its prefix.
    private static int ReduceRow(Span<int> row, int p, int[] basis, ReadOnlySpan<int> pivots)
    {
        for (int t = 0; t < row.Length; t++)
        {
            if (row[t] == 0)
                continue;
            int offset = pivots[t];
            if (offset < 0)
            {
                int inverse = RankGpu.Reciprocal(row[t], p);
                if (inverse != 1)
                    for (int k = t + 1; k < row.Length; k++)
                        row[k] = row[k] * inverse % p;
                return t;
            }

            int scale = p - row[t];
            for (int k = t + 1; k < row.Length; k++)
            {
                int value = basis[offset + k];
                if (value != 0)
                    row[k] = (row[k] + scale * value) % p;
            }
        }
        return -1;
    }

    // Only pivot products change. Free products keep their current legs.
    private static void BackSubstitute(int[] f, int p, int axis, int[] basis, ReadOnlySpan<int> pivots)
    {
        int rank = pivots.Length;
        for (int j = rank - 1; j >= 0; j--)
        {
            int offset = pivots[j];
            if (offset < 0)
                continue;
            var dest = f.AsSpan(48 * j + 16 * axis, 16);
            basis.AsSpan(offset + rank, 16).CopyTo(dest);
            for (int t = j + 1; t < rank; t++)
            {
                int coefficient = basis[offset + t];
                if (coefficient == 0)
                    continue;
                var source = f.AsSpan(48 * t + 16 * axis, 16);
                for (int i = 0; i < 16; i++)
                    dest[i] += (p - coefficient) * source[i];
            }
            for (int i = 0; i < 16; i++)
                dest[i] %= p;
        }
    }

    internal static int Sum(int[] f, int p) => Axis(f, p, 0) + Axis(f, p, 1) + Axis(f, p, 2);

    internal static int[]? Improve(int[] seed, int p, Random rng, out int changed)
    {
        int[] x = seed.ToArray();
        int[] copy = new int[x.Length];
        int best = Sum(x, p), err = Wrong(x, p);
        int start = rng.Next(3);
        for (int j = 0; j < 18; j++)
        {
            int a = (start + j) % 3;
            x.CopyTo(copy, 0);
            int da = Axis(copy, p, a, rng);
            if (copy.AsSpan().SequenceEqual(x) || !RankGpu.HasProducts(copy))
                continue;
            int next = da + Axis(copy, p, (a + 1) % 3);
            if (next > best)
                continue;
            next += Axis(copy, p, (a + 2) % 3);
            if (next > best)
                continue;
            int wrong = Wrong(copy, p);
            if (next < best || wrong < err)
            {
                best = next;
                err = wrong;
                (x, copy) = (copy, x);
                if (err == 0)
                    break;
            }
        }
        changed = 0;
        for (int t = 0; t < seed.Length; t += 48)
            if (!x.AsSpan(t, 48).SequenceEqual(seed.AsSpan(t, 48)))
                changed++;
        return changed == 0 ? null : x;
    }
}
