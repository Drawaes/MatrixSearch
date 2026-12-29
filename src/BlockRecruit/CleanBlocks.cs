using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static int[][]? s_coordToBlocks216;
        private static byte[][]? s_coordBlockLookup216;
        private static int[][] CoordToBlocks216 => s_coordToBlocks216 ??= BuildCoordToBlocks216();
        private static byte[][] CoordBlockLookup216 => s_coordBlockLookup216 ??= BuildCoordBlockLookup216();

        private static int[][] BuildCoordToBlocks216()
        {
            var res = new int[Width][];
            for (int h = 0; h < Width; h++)
            {
                int a = h / 16, c = h % 16;
                var list = new List<int>(54);
                for (int b = 0; b < 216; b++)
                    if (Array.IndexOf(BlockCoords216[b][a], c) >= 0)
                        list.Add(b);
                res[h] = [.. list];
            }
            return res;
        }

        private static byte[][] BuildCoordBlockLookup216()
        {
            var res = new byte[Width][];
            for (int h = 0; h < Width; h++)
            {
                // Zero means absent. Otherwise index the coordinate's 54 incident blocks
                // with a one-based byte so one ulong can hold a subset of them.
                var map = new byte[216];
                int[] blocks = CoordToBlocks216[h];
                for (int i = 0; i < blocks.Length; i++)
                    map[blocks[i]] = (byte)(i + 1);
                res[h] = map;
            }
            return res;
        }

        // The score adds activity shortfall (weight 4), local rank-sum shortfall,
        // span shortfall (weight 3) and paired rank shortfall. Callers that need
        // only feasibility can stop on the first failed condition.
        internal static int BlockNeed4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv) =>
            ScoreBlock(x, p, blockId, inv, stopOnDeficit: false);

        internal static bool IsBlockClean4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv) =>
            ScoreBlock(x, p, blockId, inv, stopOnDeficit: true) == 0;

        private static int ScoreBlock(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv, bool stopOnDeficit)
        {
            // Store the twelve restricted entries once per active product. A partially
            // filled inactive slot is overwritten by the next product.
            var block = BlockCoords216[blockId];
            Span<int> active = stackalloc int[12 * 64];

            // Distinct leading coordinates give independent columns. For a paired
            // column, its leading coordinate comes from the two leading leg entries.
            Span<uint> leading = stackalloc uint[3];
            Span<uint> paired = stackalloc uint[3];
            leading.Clear();
            paired.Clear();
            int count = 0;
            for (int start = 0; start < x.Length; start += Width)
            {
                int offset = 12 * count;
                int a = ReadRestrictedLeg(x, start, block[0], p, active, offset);
                if (a < 0)
                    continue;
                int b = ReadRestrictedLeg(x, start + 16, block[1], p, active, offset + 4);
                if (b < 0)
                    continue;
                int c = ReadRestrictedLeg(x, start + 32, block[2], p, active, offset + 8);
                if (c < 0)
                    continue;
                count++;
                leading[0] |= 1u << a;
                leading[1] |= 1u << b;
                leading[2] |= 1u << c;
                paired[0] |= 1u << (4 * b + c);
                paired[1] |= 1u << (4 * c + a);
                paired[2] |= 1u << (4 * a + b);
            }
            active = active[..(12 * count)];
            int need = 4 * Math.Max(0, 7 - count);
            if (stopOnDeficit && need > 0)
                return need;

            for (int axis = 0; axis < 3; axis++)
            {
                int rankSum = count;
                for (int i = 4 * axis; rankSum < 8 && i < active.Length; i += 12)
                    if ((active[i] * active[i + 3] - active[i + 1] * active[i + 2]) % p != 0)
                        rankSum++;
                need += Math.Max(0, 8 - rankSum);
                if (stopOnDeficit && need > 0)
                    return need;
                if (leading[axis] != 0b1111)
                    need += 3 * (4 - RestrictedRank(active, axis, paired: false, p, inv));
                if (stopOnDeficit && need > 0)
                    return need;
            }

            for (int axis = 0; axis < 3; axis++)
            {
                if (BitOperations.PopCount(paired[axis]) >= 7)
                    continue;
                need += 7 - RestrictedRank(active, axis, paired: true, p, inv);
                if (stopOnDeficit && need > 0)
                    return need;
            }
            return need;
        }

        // A negative result means the restricted leg vanishes over the field.
        private static int ReadRestrictedLeg(ReadOnlySpan<int> x, int start, int[] coords, int p, Span<int> active, int offset)
        {
            int a = x[start + coords[0]], b = x[start + coords[1]];
            int c = x[start + coords[2]], d = x[start + coords[3]];
            if ((a | b | c | d) == 0)
                return -1;
            if ((uint)a >= (uint)p)
                a = Mod(a, p);
            if ((uint)b >= (uint)p)
                b = Mod(b, p);
            if ((uint)c >= (uint)p)
                c = Mod(c, p);
            if ((uint)d >= (uint)p)
                d = Mod(d, p);
            active[offset] = a;
            active[offset + 1] = b;
            active[offset + 2] = c;
            active[offset + 3] = d;
            return a != 0 ? 0 : b != 0 ? 1 : c != 0 ? 2 : d != 0 ? 3 : -1;
        }

        // Form columns only until the required rank is reached.
        private static int RestrictedRank(ReadOnlySpan<int> active, int axis, bool paired, int p, ReadOnlySpan<int> inverse)
        {
            int required = paired ? 7 : 4;
            Span<int> column = stackalloc int[16];
            Span<int> basis = stackalloc int[16 * 16];
            Span<uint> supports = stackalloc uint[16];
            supports.Clear();
            int rank = 0;
            int u = 4 * ((axis + 1) % 3), v = 4 * ((axis + 2) % 3);
            for (int start = 0; start < active.Length; start += 12)
            {
                uint support = 0;
                if (paired)
                {
                    column.Clear();
                    for (int i = 0; i < 4; i++)
                    {
                        int left = active[start + u + i];
                        if (left == 0)
                            continue;
                        for (int j = 0; j < 4; j++)
                        {
                            int value = left * active[start + v + j];
                            if (value == 0)
                                continue;
                            int pos = 4 * i + j;
                            column[pos] = value % p;
                            support |= 1u << pos;
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < 4; i++)
                    {
                        column[i] = active[start + 4 * axis + i];
                        if (column[i] != 0)
                            support |= 1u << i;
                    }
                }
                if (!AddBlockColumn(column, support, basis, supports, p, inverse))
                    continue;
                if (++rank == required)
                    return rank;
            }
            return rank;
        }

        // Recruitment already has the paired columns in a dense row-major matrix.
        private static int CappedBlockRank(Span<int> matrix, int columns, int rows, int required,
            int p, ReadOnlySpan<int> inverse)
        {
            Span<int> column = stackalloc int[16];
            Span<int> basis = stackalloc int[16 * 16];
            Span<uint> supports = stackalloc uint[16];
            supports.Clear();
            int rank = 0;
            for (int col = 0; col < columns; col++)
            {
                uint support = 0;
                for (int row = 0; row < rows; row++)
                {
                    column[row] = matrix[row * columns + col];
                    if (column[row] != 0)
                        support |= 1u << row;
                }
                if (!AddBlockColumn(column, support, basis, supports, p, inverse))
                    continue;
                if (++rank == required)
                    return rank;
            }
            return rank;
        }

        // Pivot columns have an implicit leading one. Only entries in their
        // support masks participate, including after cancellation modulo p.
        private static bool AddBlockColumn(Span<int> column, uint support, Span<int> basis, Span<uint> supports,
            int p, ReadOnlySpan<int> inverse)
        {
            while (support != 0)
            {
                int pivot = BitOperations.TrailingZeroCount(support);
                int offset = pivot * 16;
                uint previous = supports[pivot];
                if (previous == 0)
                {
                    supports[pivot] = support;
                    int scale = inverse[column[pivot]];
                    for (uint tail = support & (support - 1); tail != 0; tail &= tail - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(tail);
                        basis[offset + j] = column[j] * scale % p;
                    }
                    return true;
                }

                support &= support - 1;
                int factor = p - column[pivot];
                for (uint tail = previous & (previous - 1); tail != 0; tail &= tail - 1)
                {
                    int j = BitOperations.TrailingZeroCount(tail);
                    column[j] = (column[j] + factor * basis[offset + j]) % p;
                    if (column[j] == 0)
                        support &= ~(1u << j);
                    else
                        support |= 1u << j;
                }
            }
            return false;
        }

        private static bool IsDualFrameClean4Law(int[] x, int p, int[]? evalBasis)
        {
            if (evalBasis is not { Length: 48 } || IsIdentityFrame48(evalBasis))
                return true;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            int[] orig = UnapplyBasisFrame(x, evalBasis, p);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(orig, p, b, inv))
                    return false;
            return true;
        }
    }
}
