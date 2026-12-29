using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;

internal static partial class RankGpu
{
    // A novelty key for the three binary spaces span{X_t tensor Y_t}.
    // All measurements are dimensions of linear images of a space. Changing
    // its generating set (including redundant products) cannot affect them.
    internal sealed class LiveSpan
    {
        private const int Points = 15;
        private const int Lines = 35;
        private const int Axis = 3 * Lines;
        private const int Side = 2 * Axis;
        private const int Pair = 1 + 2 * Side;
        public const int Size = 3 * Pair;

        public static string Profile(ulong[] sortedTerms) => Describe(sortedTerms, stackalloc byte[Size]);

        public static string Describe(ulong[] sortedTerms, Span<byte> data)
        {
            if (data.Length != Size)
                throw new ArgumentException("Wrong profile size", nameof(data));
            ArgumentNullException.ThrowIfNull(sortedTerms);
            int count = sortedTerms.Length;
            if (count is < 1 or > 64)
                throw new ArgumentOutOfRangeException(nameof(sortedTerms));
            Span<ushort> legs = stackalloc ushort[3 * count];
            Span<ulong> supports = stackalloc ulong[3 * 16];
            supports.Clear();
            for (int t = 0; t < count; t++)
            {
                ulong word = sortedTerms[t];
                if ((word >> 48) != 0)
                    throw new ArgumentException("Expected three binary 4x4 matrices", nameof(sortedTerms));
                for (int a = 0; a < 3; a++)
                {
                    uint x = (uint)(word >> (16 * a)) & 65535;
                    legs[a * count + t] = (ushort)x;
                    for (; x != 0; x &= x - 1)
                        supports[16 * a + BitOperations.TrailingZeroCount(x)] |= 1UL << t;
                }
            }

            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3;
                var left = legs.Slice(a * count, count);
                var right = legs.Slice(b * count, count);
                var pair = data.Slice(a * Pair, Pair);
                pair[0] = Dimension(supports.Slice(16 * a, 16), supports.Slice(16 * b, 16), count);
                Measure(left, right, pair.Slice(1, Side));
                Measure(right, left, pair[(1 + Side)..]);
                Order(pair[1..], Side);
            }
            // The three pairs are unordered under trace symmetries.
            Order(data, Pair);
            Order(data[Pair..], Pair);
            Order(data, Pair);
            return string.Create(68, data, static (key, bytes) =>
            {
                "PS1-".CopyTo(key);
                Span<byte> digest = stackalloc byte[32];
                SHA256.HashData(bytes, digest);
                Convert.TryToHexString(digest, key[4..], out _);
            });
        }

        // Compare dimensions before hashing. Minimize over permutations of
        // the three pair spaces, both factor orders and both transpositions.
        // Give each full dimension the weight of one contraction axis.
        public static double Distance(ReadOnlySpan<byte> left, ReadOnlySpan<byte> right)
        {
            Span<int> costs = stackalloc int[9];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                {
                    var x = left.Slice(i * Pair, Pair);
                    var y = right.Slice(j * Pair, Pair);
                    costs[3 * i + j] = Axis * Math.Abs(x[0] - y[0]) + Match(x[1..], y[1..], Side);
                }
            int best = int.MaxValue;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    if (i != j)
                        best = Math.Min(best, costs[i] + costs[3 + j] + costs[6 + (3 - i - j)]);
            return best / (15.0 * Axis);
        }

        private static int Match(ReadOnlySpan<byte> x, ReadOnlySpan<byte> y, int block)
        {
            if (block == 0)
            {
                int sum = 0, i = 0;
                // Each endpoint comparison visits 144 pairs of axis lists.
                // SAD sums each group of eight byte differences into a lane.
                if (Avx2.IsSupported)
                {
                    var partials = Vector256<ulong>.Zero;
                    for (; i + 32 <= Axis; i += 32)
                    {
                        var a = Vector256.LoadUnsafe(in x[i]);
                        var b = Vector256.LoadUnsafe(in y[i]);
                        partials += Avx2.SumAbsoluteDifferences(a, b).AsUInt64();
                    }
                    sum = (int)Vector256.Sum(partials);
                }
                for (; i < Axis; i++)
                    sum += Math.Abs(x[i] - y[i]);
                return sum;
            }
            int next = block == Side ? Axis : 0;
            return Math.Min(Match(x[..block], y[..block], next) + Match(x[block..], y[block..], next),
                            Match(x[..block], y[block..], next) + Match(x[block..], y[..block], next));
        }

        private static void Order(Span<byte> blocks, int size)
        {
            var first = blocks[..size];
            var second = blocks.Slice(size, size);
            if (first.SequenceCompareTo(second) <= 0)
                return;
            for (int i = 0; i < size; i++)
                (first[i], second[i]) = (second[i], first[i]);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool Insert(Span<ulong> basis, ulong x)
        {
            while (x != 0)
            {
                int i = BitOperations.TrailingZeroCount(x);
                if (basis[i] == 0)
                {
                    basis[i] = x;
                    return true;
                }
                x ^= basis[i];
            }
            return false;
        }

        // Each row of the 256 x count matrix of generators is the intersection
        // of two entry supports. Its row rank is the pair-space dimension.
        private static byte Dimension(ReadOnlySpan<ulong> x, ReadOnlySpan<ulong> y, int count)
        {
            Span<ulong> basis = stackalloc ulong[64];
            basis.Clear();
            byte rank = 0;
            foreach (ulong a in x)
                foreach (ulong b in y)
                    if (Insert(basis, a & b) && ++rank == count)
                        return rank;
            return rank;
        }

        // Nibble v holds v^T X for v in F2^4. Each row contributes to exactly
        // the eight nibbles whose index has the corresponding bit set.
        private static ulong Images(uint x) =>
            (x & 15) * 0x1010101010101010UL ^
            ((x >> 4) & 15) * 0x1100110011001100UL ^
            ((x >> 8) & 15) * 0x1111000011110000UL ^
            (x >> 12) * 0x1111111100000000UL;

        private static uint Transpose(uint x)
        {
            uint swap = (x ^ (x >> 3)) & 0x0a0a;
            x ^= swap ^ (swap << 3);
            swap = (x ^ (x >> 6)) & 0x00cc;
            return x ^ swap ^ (swap << 6);
        }

        // GL(4,2) preserves the 35 lines {u, v, u+v} on the 15 points.
        // Keep the sorted triple of dimensions on each line. This retains
        // point multiplicities (each occurs seven times) and some incidence
        // information lost by sorting the 15 dimensions alone.
        private static void LineProfile(ReadOnlySpan<byte> ranks, Span<byte> result)
        {
            Span<int> triples = stackalloc int[Lines];
            int n = 0;
            for (int u = 1; u <= Points; u++)
                for (int v = u + 1; v <= Points; v++)
                {
                    int w = u ^ v;
                    if (w <= v)
                        continue;
                    int x = ranks[u], y = ranks[v], z = ranks[w];
                    int lo = Math.Min(x, Math.Min(y, z));
                    int hi = Math.Max(x, Math.Max(y, z));
                    int mid = x + y + z - lo - hi;
                    triples[n++] = (lo << 16) | (mid << 8) | hi;
                }
            triples.Sort();
            for (int i = 0; i < Lines; i++)
            {
                result[3 * i] = (byte)(triples[i] >> 16);
                result[3 * i + 1] = (byte)((triples[i] >> 8) & 255);
                result[3 * i + 2] = (byte)(triples[i] & 255);
            }
        }

        // A basis change permutes the nonzero contraction vectors and acts
        // invertibly on the remaining indices. Transposition swaps the two
        // lists. Keep the two distributions together for each matrix.
        private static void Measure(ReadOnlySpan<ushort> x, ReadOnlySpan<ushort> y, Span<byte> result)
        {
            Span<ulong> images = stackalloc ulong[x.Length];
            Span<ulong> basis = stackalloc ulong[64];
            Span<byte> ranks = stackalloc byte[Points + 1];
            for (int axis = 0; axis < 2; axis++)
            {
                for (int t = 0; t < x.Length; t++)
                    images[t] = Images(axis == 0 ? x[t] : Transpose(x[t]));
                for (int v = 1; v <= Points; v++)
                {
                    basis.Clear();
                    byte rank = 0;
                    for (int t = 0; t < x.Length; t++)
                    {
                        ulong row = (images[t] >> (4 * v)) & 15;
                        // Spread four bits into four 16-bit lanes and form
                        // the 64 coordinates of (v^T X_t) tensor Y_t.
                        ulong lanes = (row * 0x0000200040008001UL) & 0x0001000100010001UL;
                        if (Insert(basis, lanes * y[t]))
                            rank++;
                    }
                    ranks[v] = rank;
                }
                LineProfile(ranks, result.Slice(axis * Axis, Axis));
            }
            Order(result, Axis);
        }
    }
}
