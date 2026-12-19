using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    [LibraryImport("matrix_circuits", EntryPoint = "circuit_search")]
    private static partial int CircuitSearch(ulong* terms, int axis, ulong* masks, int count,
        uint* flags, out float ms);

    private static class LiveCircuitDevice
    {
        // A bit identifies a position in the input multiset. The caller
        // decides which supports have valid pivots for a particular move.
        public static (ulong[] Masks, float Ms) Search(ulong[] terms, int axis, ulong[] masks)
        {
            ArgumentNullException.ThrowIfNull(terms);
            ArgumentNullException.ThrowIfNull(masks);
            if (terms.Length != 48) throw new ArgumentException("Expected 48 products.", nameof(terms));
            if ((uint)axis >= 3) throw new ArgumentOutOfRangeException(nameof(axis));
            foreach (ulong term in terms)
                if (term >> 48 != 0) throw new ArgumentException("Expected three 16-bit legs.", nameof(terms));
            if (masks.Length == 0) return ([], 0);

            int words = (masks.Length - 1) / 32 + 1;
            uint[] flags = ArrayPool<uint>.Shared.Rent(words);
            try
            {
                float ms;
                fixed (ulong* t = terms, m = masks)
                fixed (uint* f = flags)
                {
                    int rc = CircuitSearch(t, axis, m, masks.Length, f, out ms);
                    if (rc == -1) throw new ArgumentException("Support exceeds 48 products.", nameof(masks));
                    if (rc != 0) throw new InvalidOperationException($"CUDA circuit search failed with error {rc}.");
                }
                int count = 0;
                for (int i = 0; i < words; i++) count += BitOperations.PopCount(flags[i]);
                if (count == 0) return ([], ms);
                if (count == masks.Length) return ((ulong[])masks.Clone(), ms);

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
