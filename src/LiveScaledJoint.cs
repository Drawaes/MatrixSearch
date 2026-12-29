using System.Buffers;
using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // The binary derivative is the same at every lifting depth. Build
        // only its nonzero entries and eliminate 64 columns per word. The
        // three back substitutions share each pivot traversal.
        internal static int[]? JointCorrections(int[] x, int[] residual, int m, int seed)
            => JointCorrections(x, residual, m, seed, out _, out _, out _, false);

        private const int WitnessLimit = 32;

        internal static int[]? JointCorrections(int[] x, int[] residual, int m, int seed,
            out List<int[]> conflicts, out int[]? lower, out bool complete, bool rescue)
        {
            conflicts = [];
            lower = null;
            complete = false;
            int entries = 0;
            int width = (x.Length + 63) / 64;
            var rows = ArrayPool<ulong>.Shared.Rent(4096 * width);
            var high = rescue && m >= 8 ? ArrayPool<ulong>.Shared.Rent(4096 * width) : null;
            // For each pivot remember the earlier pivot rows XORed into
            // it. Expand this triangular dependency graph only on failure.
            var history = ArrayPool<ulong>.Shared.Rent(4096 * 64);
            try
            {
                Array.Clear(rows, 0, 4096 * width);
                if (high != null)
                    Array.Clear(high, 0, 4096 * width);
                for (int t = 0; t < x.Length; t += 48)
                    for (int axis = 0; axis < 3; axis++)
                    {
                        int a = t + 16 * axis, b = t + 16 * ((axis + 1) % 3), c = t + 16 * ((axis + 2) % 3);
                        int step = 256 >> (axis * 4);
                        for (int j = 0; j < 16; j++)
                        {
                            if ((x[b + j] & 3) == 0)
                                continue;
                            for (int k = 0; k < 16; k++)
                            {
                                int product = x[b + j] * x[c + k];
                                if ((product & 3) == 0)
                                    continue;
                                int h = axis == 0 ? 16 * j + k : axis == 1 ? 256 * k + j : 256 * j + 16 * k;
                                int at = h * width + a / 64;
                                for (int i = 0; i < 16; i++, at += step * width)
                                {
                                    if ((product & 1) != 0)
                                        rows[at] |= 1UL << (a + i);
                                    if (high != null && (product & 2) != 0)
                                        high[at] |= 1UL << (a + i);
                                }
                            }
                        }
                    }
                Span<int> pivot = stackalloc int[x.Length];
                Span<byte> rhs = stackalloc byte[4096];
                Span<ulong> used = stackalloc ulong[64];
                pivot.Fill(-1);
                for (int h = 0; h < 4096; h++)
                {
                    if ((residual[h] & (m - 1)) != 0)
                        return null;
                    used.Clear();
                    byte value = (byte)((residual[h] & m) == 0 ? 0 : 7);
                    int at = h * width, word = 0;
                    while (true)
                    {
                        while (word < width && rows[at + word] == 0)
                            word++;
                        if (word == width)
                        {
                            rhs[h] = value;
                            if (value != 0 && conflicts.Count < WitnessLimit && entries < 8192)
                            {
                                for (int prior = h - 1; prior >= 0; prior--)
                                {
                                    if ((used[prior >> 6] & (1UL << prior)) == 0)
                                        continue;
                                    for (int i = 0; i <= (prior >> 6); i++)
                                        used[i] ^= history[prior * 64 + i];
                                }
                                List<int> witness = [];
                                for (int i = 0; i < h; i++)
                                    if ((used[i >> 6] & (1UL << i)) != 0)
                                        witness.Add(i);
                                witness.Add(h);
                                // h is a new dependent row, never a pivot.
                                // It distinguishes this witness from all
                                // the previous dependencies at this point.
                                conflicts.Add(witness.ToArray());
                                entries += witness.Count;
                                if (!rescue)
                                    return null;
                            }
                            break;
                        }
                        int col = word * 64 + BitOperations.TrailingZeroCount(rows[at + word]);
                        int p = pivot[col];
                        if (p < 0)
                        {
                            pivot[col] = h;
                            rhs[h] = value;
                            used[..((h >> 6) + 1)].CopyTo(history.AsSpan(h * 64));
                            break;
                        }
                        used[p >> 6] ^= 1UL << p;
                        value ^= rhs[p];
                        int other = p * width;
                        // Sum the rows modulo four, including the carry
                        // from the binary addition. Upper bits can occur
                        // before the first set bit of the low plane.
                        if (high != null)
                            for (int j = 0; j < width; j++)
                                high[at + j] ^= high[other + j] ^ (rows[at + j] & rows[other + j]);
                        for (int j = word; j < width; j++)
                            rows[at + j] ^= rows[other + j];
                    }
                }

                if (conflicts.Count == 0)
                    return BackSubstitute(rows, width, pivot, rhs, seed);
                if (high != null)
                {
                    lower = CompleteLower(rows, high, width, pivot, rhs, seed);
                    complete = lower != null;
                }
                return null;
            }
            finally
            {
                ArrayPool<ulong>.Shared.Return(history);
                if (high != null)
                    ArrayPool<ulong>.Shared.Return(high);
                ArrayPool<ulong>.Shared.Return(rows);
            }
        }

        // Solve J(d+2e)=2r mod 4. Each odd pivot constrains d modulo
        // two and leaves one pivot for e. All remaining equations have
        // even coefficients, so dividing them by two gives the complete
        // set of compatibility conditions on d, including zero RHS rows.
        private static int[]? CompleteLower(ulong[] rows, ulong[] high, int width,
            ReadOnlySpan<int> original, Span<byte> rhs, int seed)
        {
            Span<int> pivot = stackalloc int[original.Length];
            original.CopyTo(pivot);
            Span<byte> retained = stackalloc byte[4096];
            retained.Clear();
            foreach (int h in pivot)
            {
                if (h < 0)
                    continue;
                Array.Copy(rows, h * width, high, h * width, width);
                rhs[h] = 0;
                retained[h] = 1;
            }
            for (int h = 0; h < 4096; h++)
            {
                if (retained[h] != 0)
                    continue;
                if (!Insert(high, width, pivot, rhs, h, rhs[h]))
                    return null;
            }
            return BackSubstitute(high, width, pivot, rhs, seed);
        }

        private static bool Insert(ulong[] rows, int width, Span<int> pivot, Span<byte> rhs, int h, byte value)
        {
            int at = h * width, word = 0;
            while (true)
            {
                while (word < width && rows[at + word] == 0)
                    word++;
                if (word == width)
                    return value == 0;
                int col = word * 64 + BitOperations.TrailingZeroCount(rows[at + word]);
                int p = pivot[col];
                if (p < 0)
                {
                    pivot[col] = h;
                    rhs[h] = value;
                    return true;
                }
                value ^= rhs[p];
                for (int j = word; j < width; j++)
                    rows[at + j] ^= rows[p * width + j];
            }
        }

        private static int[] BackSubstitute(ulong[] rows, int width, ReadOnlySpan<int> pivot,
            ReadOnlySpan<byte> rhs, int seed)
        {
            var bits = new int[pivot.Length];
            int free = 0;
            for (int i = 0; i < bits.Length && free < 2; i++)
            {
                int col = (int)(((uint)seed + (uint)i) % (uint)bits.Length);
                if (pivot[col] < 0)
                    bits[col] = 2 << free++;
            }
            for (int i = bits.Length - 1; i >= 0; i--)
            {
                int p = pivot[i];
                if (p < 0)
                    continue;
                int v = rhs[p];
                for (int w = i / 64; w < width; w++)
                {
                    ulong tail = rows[p * width + w];
                    if (w == i / 64)
                        tail &= ~(1UL << i);
                    while (tail != 0)
                    {
                        v ^= bits[64 * w + BitOperations.TrailingZeroCount(tail)];
                        tail &= tail - 1;
                    }
                }
                bits[i] = v;
            }
            return bits;
        }
    }
}
