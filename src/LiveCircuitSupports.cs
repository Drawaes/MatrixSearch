using System.Numerics;

internal static partial class RankGpu
{
    // Columns are the paired factors of 48 products over F2. A projection
    // with rank > 1 rules out the entire matrix being rank one. CUDA tests
    // all surviving supports against the unprojected 16 x 16 matrix.
    internal static class CircuitSupports
    {
        internal const ulong All = (1UL << 48) - 1;
        private const int Half = 12, Side = 1 << Half;
        internal const int Budget = 32768;
        internal static readonly ulong[] Dense = Omissions();
        private static readonly ushort[] Allowed = ProjectedTargets();

        // Exhaustive for zero, one, two or three omitted products.
        private static ulong[] Omissions()
        {
            List<ulong> masks = [All];
            for (int i = 0; i < 48; i++)
            {
                ulong x = All ^ (1UL << i);
                masks.Add(x);
                for (int j = 0; j < i; j++)
                {
                    ulong y = x ^ (1UL << j);
                    masks.Add(y);
                    for (int k = 0; k < j; k++)
                        masks.Add(y ^ (1UL << k));
                }
            }
            return masks.ToArray();
        }

        private static ushort Outer(int x, int y)
        {
            int word = 0;
            for (; x != 0; x &= x - 1)
                word |= y << (4 * BitOperations.TrailingZeroCount(x));
            return (ushort)word;
        }

        private static ushort[] ProjectedTargets()
        {
            List<ushort> targets = [0];
            for (int i = 1; i < 16; i++)
                for (int j = 1; j < 16; j++)
                    targets.Add(Outer(i, j));
            return targets.ToArray();
        }

        private static int Project(ulong word, int leg, ReadOnlySpan<int> rows)
        {
            int result = 0, x = (ushort)(word >> (leg * 16));
            for (int k = 0; k < 4; k++)
                result |= (BitOperations.PopCount((uint)(x & rows[k])) & 1) << k;
            return result;
        }

        private static void HalfSums(ReadOnlySpan<int> terms, ReadOnlySpan<ushort> pairs,
            Span<ushort> sums, Span<ulong> masks)
        {
            sums[0] = 0;
            masks[0] = 0;
            for (int i = 1; i < Side; i++)
            {
                int t = terms[BitOperations.TrailingZeroCount(i)], previous = i & (i - 1);
                sums[i] = (ushort)(sums[previous] ^ pairs[t]);
                masks[i] = masks[previous] | (1UL << t);
            }
        }

        // Join two 12-bit subset tables on the projected outer-product xor.
        // Each invocation fixes the other 24 membership bits. A seed selects
        // the variable products, projections, background and traversal order.
        internal static ulong[] Generate(ulong[] words, int axis, int seed, int budget = Budget)
        {
            if (words.Length != 48 || (uint)axis >= 3 || budget < 0 || budget > Budget)
                throw new ArgumentOutOfRangeException();
            var rng = new Random(seed);
            Span<int> permutation = stackalloc int[48], projection = stackalloc int[8];
            Span<ushort> pairs = stackalloc ushort[48];
            for (int i = 0; i < 8; i++)
                projection[i] = rng.Next(1, 65536);
            for (int t = 0; t < 48; t++)
            {
                permutation[t] = t;
                pairs[t] = Outer(Project(words[t], (axis + 1) % 3, projection[..4]),
                    Project(words[t], (axis + 2) % 3, projection[4..]));
            }
            rng.Shuffle(permutation);
            ulong background = 0;
            int offset = 0, mode = rng.Next(3);
            for (int i = 24; i < 48; i++)
            {
                if (mode == 0 || mode == 1 && rng.Next(2) == 0)
                    continue;
                int t = permutation[i];
                background |= 1UL << t;
                offset ^= pairs[t];
            }
            ushort[] left = new ushort[Side], right = new ushort[Side];
            ulong[] x = new ulong[Side], y = new ulong[Side];
            HalfSums(permutation[..12], pairs, left, x);
            HalfSums(permutation[12..24], pairs, right, y);
            // Index+1 permits a zero-initialized empty table. Keep collisions:
            // distinct exact supports can have the same projection.
            ushort[] heads = new ushort[65536], next = new ushort[Side];
            for (int i = 0; i < Side; i++)
            {
                next[i] = heads[right[i]];
                heads[right[i]] = (ushort)(i + 1);
            }
            ulong[] result = new ulong[Dense.Length + budget];
            Dense.CopyTo(result, 0);
            int count = Dense.Length;
            int start = rng.Next(Side), stride = 2 * rng.Next(Side / 2) + 1;
            for (int k = 0; k < Side && count < result.Length; k++)
            {
                int i = (start + k * stride) & (Side - 1);
                int target = offset ^ left[i];
                foreach (int h in Allowed)
                {
                    for (int j = heads[h ^ target] - 1; j >= 0; j = next[j] - 1)
                    {
                        ulong mask = background | x[i] | y[j];
                        if (BitOperations.PopCount(mask) is < 4 or > 44)
                            continue;
                        result[count++] = mask;
                        if (count == result.Length)
                            return result;
                    }
                }
            }
            if (count != result.Length)
                Array.Resize(ref result, count);
            return result;
        }
    }
}
