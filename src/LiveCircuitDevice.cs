using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_circuits", EntryPoint = "circuit_search")]
    private static unsafe partial int CircuitSearch(ulong* terms, int axis, ulong* masks, int count,
        uint* flags, out float ms);

    [LibraryImport("matrix_circuits", EntryPoint = "circuit_enumerate")]
    private static unsafe partial int CircuitEnumerate(ulong* roots, int count, int bits, int capacity,
        uint* counts, ulong* masks, out float ms);

    internal static class LiveCircuitDevice
    {
        private static long fallbacks;
        public static long Fallbacks => Interlocked.Read(ref fallbacks);

        public static (ulong[][] Masks, float Ms) Enumerate(ulong[][] roots) =>
            EnumerateBatch(roots, 6, 64, 128);

        private static ulong[] FindFallback(ulong[] root, int axis)
        {
            Interlocked.Increment(ref fallbacks);
            // A zero pair map has no rank-one images. Avoid enumerating
            // all 2^48 kernel elements on this degenerate input.
            int left = 16 * ((axis + 1) % 3), right = 16 * ((axis + 2) % 3);
            foreach (ulong term in root)
                if (((term >> left) & 65535) != 0 && ((term >> right) & 65535) != 0)
                    return ExactSupports.Find(root, axis);
            return [];
        }

        // Split large calls into independent launches. The native counts are
        // authoritative only when they fit. Recompute an entire failed axis
        // so a partial device result can never reach the exact-root ledger.
        internal static unsafe (ulong[][] Masks, float Ms) EnumerateBatch(ulong[][] roots, int bits, int tile, int capacity)
        {
            ArgumentNullException.ThrowIfNull(roots);
            if (bits is not (6 or 8) || tile is < 1 or > 64 || capacity is < 1 or > 256)
                throw new ArgumentOutOfRangeException();
            foreach (var root in roots)
            {
                if (root is not { Length: 48 })
                    throw new ArgumentException("Expected 48 products per root.", nameof(roots));
                foreach (ulong term in root)
                    if (term >> 48 != 0)
                        throw new ArgumentException("Expected three 16-bit legs.", nameof(roots));
            }
            if (roots.Length == 0)
                return ([], 0);
            var result = new ulong[checked(3 * roots.Length)][];
            tile = Math.Min(tile, roots.Length);
            var input = ArrayPool<ulong>.Shared.Rent(tile * 48);
            var output = ArrayPool<ulong>.Shared.Rent(tile * 3 * capacity);
            Span<uint> counts = stackalloc uint[3 * tile];
            float total = 0;
            try
            {
                bool available = true;
                for (int start = 0; start < roots.Length; start += tile)
                {
                    int n = Math.Min(roots.Length - start, tile);
                    if (available)
                    {
                        for (int i = 0; i < n; i++)
                            roots[start + i].CopyTo(input, 48 * i);
                        try
                        {
                            fixed (ulong* src = input, dst = output)
                            fixed (uint* sizes = counts)
                            {
                                int rc = CircuitEnumerate(src, n, bits, capacity, sizes, dst, out float ms);
                                available = rc == 0 && ms >= 0 && float.IsFinite(ms);
                                if (available)
                                    total += ms;
                            }
                        }
                        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
                        {
                            available = false;
                        }
                    }
                    for (int i = 0; i < 3 * n; i++)
                    {
                        result[3 * start + i] = !available || counts[i] > capacity
                            ? FindFallback(roots[start + i / 3], i % 3)
                            : output.AsSpan(i * capacity, (int)counts[i]).ToArray();
                    }
                }
                return (result, total);
            }
            finally
            {
                ArrayPool<ulong>.Shared.Return(input);
                ArrayPool<ulong>.Shared.Return(output);
            }
        }

        // A bit identifies a position in the input multiset. The caller
        // decides which supports have valid pivots for a particular move.
        public static unsafe (ulong[] Masks, float Ms) Search(ulong[] terms, int axis, ulong[] masks)
        {
            ArgumentNullException.ThrowIfNull(terms);
            ArgumentNullException.ThrowIfNull(masks);
            if (terms.Length != 48)
                throw new ArgumentException("Expected 48 products.", nameof(terms));
            if ((uint)axis >= 3)
                throw new ArgumentOutOfRangeException(nameof(axis));
            foreach (ulong term in terms)
                if (term >> 48 != 0)
                    throw new ArgumentException("Expected three 16-bit legs.", nameof(terms));
            if (masks.Length == 0)
                return ([], 0);

            int words = (masks.Length - 1) / 32 + 1;
            uint[] flags = ArrayPool<uint>.Shared.Rent(words);
            try
            {
                float ms;
                fixed (ulong* t = terms, m = masks)
                fixed (uint* f = flags)
                {
                    int rc = CircuitSearch(t, axis, m, masks.Length, f, out ms);
                    if (rc == -1)
                        throw new ArgumentException("Support exceeds 48 products.", nameof(masks));
                    if (rc != 0)
                        throw new InvalidOperationException($"CUDA circuit search failed with error {rc}.");
                }
                int count = 0;
                for (int i = 0; i < words; i++)
                    count += BitOperations.PopCount(flags[i]);
                if (count == 0)
                    return ([], ms);
                if (count == masks.Length)
                    return ((ulong[])masks.Clone(), ms);

                // Enumerate ballots in order. Only matching masks need to be
                // read again on the host, and repeated inputs stay repeated.
                var result = new ulong[count];
                int next = 0;
                for (int i = 0; i < words; i++)
                    for (uint bits = flags[i]; bits != 0; bits &= bits - 1)
                        result[next++] = masks[i * 32 + BitOperations.TrailingZeroCount(bits)];
                return (result, ms);
            }
            finally
            {
                ArrayPool<uint>.Shared.Return(flags);
            }
        }
    }
}
