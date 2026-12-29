internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        private static int[][]? s_coordToBlocks216;
        private static bool[][]? s_coordBlockLookup216;
        private static int[][] CoordToBlocks216 => s_coordToBlocks216 ??= BuildCoordToBlocks216();
        private static bool[][] CoordBlockLookup216 => s_coordBlockLookup216 ??= BuildCoordBlockLookup216();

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

        private static bool[][] BuildCoordBlockLookup216()
        {
            var res = new bool[Width][];
            for (int h = 0; h < Width; h++)
            {
                var map = new bool[216];
                foreach (int b in CoordToBlocks216[h]) map[b] = true;
                res[h] = map;
            }
            return res;
        }

        // Joint four-law deficit score on a single <2, 2, 2> block b (0 iff activity >= 7, 4D spans == 4,
        // 16D paired-column ranks >= 7, and local 2x2 matrix-rank sums >= 8 on all three orientations).
        internal static int BlockNeed4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv)
        {
            var b = BlockCoords216[blockId];
            Span<int> active = stackalloc int[64];
            Span<int> actIds = stackalloc int[64];
            Span<int> mat = stackalloc int[16 * 64];
            int m = 0;
            for (int offT = 0; offT < x.Length; offT += Width)
            {
                int a = 0;
                for (; a < 3; a++)
                {
                    var q = b[a];
                    int h = offT + 16 * a;
                    if ((Mod(x[h + q[0]], p) | Mod(x[h + q[1]], p) | Mod(x[h + q[2]], p) | Mod(x[h + q[3]], p)) == 0)
                        break;
                }
                if (a == 3)
                {
                    active[m] = offT;
                    actIds[m] = offT / Width;
                    m++;
                }
            }
            int need = 4 * Math.Max(0, 7 - m);
            if (m == 0) return need + 3 * (8 + 12 + 7);
            var actSlice = actIds.Slice(0, m);
            for (int a = 0; a < 3; a++)
            {
                var q = b[a];
                int srank = 0;
                for (int i = 0; i < m; i++)
                {
                    int h = active[i] + 16 * a;
                    int c0 = Mod(x[h + q[0]], p), c1 = Mod(x[h + q[1]], p), c2 = Mod(x[h + q[2]], p), c3 = Mod(x[h + q[3]], p);
                    mat[i] = c0;
                    mat[m + i] = c1;
                    mat[2 * m + i] = c2;
                    mat[3 * m + i] = c3;
                    srank += (c0 * c3 - c1 * c2) % p == 0 ? 1 : 2;
                }
                need += Math.Max(0, 8 - srank) + 3 * (4 - Rank4WithCoLoops(mat.Slice(0, 4 * m), m, p, inv, actSlice, out _));

                int u = (a + 1) % 3, v = (a + 2) % 3;
                var bu = b[u];
                var bv = b[v];
                for (int i = 0; i < m; i++)
                {
                    int offU = active[i] + 16 * u, offV = active[i] + 16 * v;
                    for (int k = 0; k < 16; k++)
                        mat[k * m + i] = Mod(x[offU + bu[k >> 2]], p) * Mod(x[offV + bv[k & 3]], p) % p;
                }
                need += 7 - PairedRankCap7WithCoLoops(mat.Slice(0, 16 * m), m, p, inv, actSlice, out _);
            }
            return need;
        }

        // Fast early-exit boolean 4-law check on a single <2, 2, 2> block b (true iff BlockNeed4Law(x, p, blockId, inv) == 0),
        // avoiding co-loop back-substitution and immediately rejecting on activity < 7, local rank sum < 8, 4D span < 4, or paired rank < 7.
        internal static bool IsBlockClean4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv)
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
            if (count < 7) return false;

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
                if (rankSum < 8 || !HasBlockRank(matrix, count, 4, 4, p, inv)) return false;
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
                if (!HasBlockRank(matrix, count, 16, 7, p, inv)) return false;
            }
            return true;
        }

        private static bool HasBlockRank(Span<int> matrix, int columns, int rows, int required,
            int p, ReadOnlySpan<int> inverse)
        {
            int rank = 0;
            for (int col = 0; col < columns; col++)
            {
                if (columns - col < required - rank) return false;
                int pivot = rank;
                while (pivot < rows && matrix[pivot * columns + col] == 0) pivot++;
                if (pivot == rows) continue;
                if (rank + 1 == required) return true;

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
            return false;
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
