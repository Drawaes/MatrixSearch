internal static unsafe partial class RankGpu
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
                for (int i = 0; i < blocks.Length; i++) map[blocks[i]] = (byte)(i + 1);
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
            int count = 0;
            for (int start = 0; start < x.Length; start += Width)
            {
                int axis = 0;
                for (; axis < 3; axis++)
                {
                    var coords = block[axis];
                    int offset = 12 * count + 4 * axis;
                    int leg = start + 16 * axis;
                    int nonzero = 0;
                    for (int i = 0; i < 4; i++)
                    {
                        int value = x[leg + coords[i]];
                        if ((uint)value >= (uint)p) value = Mod(value, p);
                        active[offset + i] = value;
                        nonzero |= value;
                    }
                    if (nonzero == 0) break;
                }
                if (axis == 3) count++;
            }
            int need = 4 * Math.Max(0, 7 - count);
            if (stopOnDeficit && need > 0) return need;

            Span<int> matrix = stackalloc int[16 * 64];
            for (int axis = 0; axis < 3; axis++)
            {
                int rankSum = count;
                for (int i = 0; i < count; i++)
                {
                    int offset = 12 * i + 4 * axis;
                    int a = active[offset], b = active[offset + 1], c = active[offset + 2], d = active[offset + 3];
                    matrix[i] = a;
                    matrix[count + i] = b;
                    matrix[2 * count + i] = c;
                    matrix[3 * count + i] = d;
                    if (rankSum < 8 && (a * d - b * c) % p != 0) rankSum++;
                }
                need += Math.Max(0, 8 - rankSum);
                if (stopOnDeficit && need > 0) return need;
                need += 3 * (4 - CappedBlockRank(matrix, count, 4, 4, p, inv));
                if (stopOnDeficit && need > 0) return need;
            }

            for (int axis = 0; axis < 3; axis++)
            {
                int u = 4 * ((axis + 1) % 3), v = 4 * ((axis + 2) % 3);
                for (int i = 0; i < count; i++)
                {
                    int right = 12 * i + v;
                    for (int r = 0; r < 4; r++)
                    {
                        int left = active[12 * i + u + r];
                        int row = 4 * r * count + i;
                        matrix[row] = left * active[right] % p;
                        matrix[row + count] = left * active[right + 1] % p;
                        matrix[row + 2 * count] = left * active[right + 2] % p;
                        matrix[row + 3 * count] = left * active[right + 3] % p;
                    }
                }
                need += 7 - CappedBlockRank(matrix, count, 16, 7, p, inv);
                if (stopOnDeficit && need > 0) return need;
            }
            return need;
        }

        private static int CappedBlockRank(Span<int> matrix, int columns, int rows, int required,
            int p, ReadOnlySpan<int> inverse)
        {
            int rank = 0;
            for (int col = 0; col < columns; col++)
            {
                int pivot = rank;
                while (pivot < rows && matrix[pivot * columns + col] == 0) pivot++;
                if (pivot == rows) continue;
                if (rank + 1 == required) return required;

                int top = rank * columns;
                if (pivot != rank)
                    for (int j = col; j < columns; j++)
                        (matrix[top + j], matrix[pivot * columns + j]) = (matrix[pivot * columns + j], matrix[top + j]);
                int scale = inverse[matrix[top + col]];
                for (int j = col + 1; j < columns; j++)
                    matrix[top + j] = matrix[top + j] * scale % p;
                for (int i = rank + 1; i < rows; i++)
                {
                    int offset = i * columns;
                    int factor = matrix[offset + col];
                    if (factor == 0) continue;
                    for (int j = col + 1; j < columns; j++)
                        matrix[offset + j] = (matrix[offset + j] + (p - factor) * matrix[top + j]) % p;
                }
                rank++;
            }
            return rank;
        }

        private static bool IsDualFrameClean4Law(int[] x, int p, int[]? evalBasis)
        {
            if (evalBasis is not { Length: 48 } || IsIdentityFrame48(evalBasis)) return true;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++) inv[v] = Reciprocal(v, p);
            int[] orig = UnapplyBasisFrame(x, evalBasis, p);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(orig, p, b, inv))
                    return false;
            return true;
        }
    }
}
