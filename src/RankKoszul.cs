using System.Numerics;

internal static partial class RankGpu
{
    // Pivot rows select actual integer coordinates. A nonzero minor over the
    // field is a witness in characteristic zero, even if other minors vanish.
    private static int[] ModeRows(int[] tensor, int axis)
    {
        int[]?[] pivots = new int[256][];
        List<int> rows = [];
        for (int i = 0; i < 16; i++)
        {
            int[] row = new int[256];
            for (int j = 0; j < row.Length; j++)
                row[j] = tensor[SliceIndex(axis, i, j / 16, j % 16)] % Prime;
            for (int j = 0; j < row.Length; j++)
            {
                long v = row[j];
                if (v == 0)
                    continue;
                if (pivots[j] is not { } other)
                {
                    pivots[j] = row;
                    rows.Add(i);
                    break;
                }
                long u = other[j];
                for (int k = j; k < row.Length; k++)
                    row[k] = (int)((row[k] * u - other[k] * v) % Prime);
            }
        }
        return rows.ToArray();
    }

    private static int[][] ModeSupports(int[] tensor) =>
        [ModeRows(tensor, 0), ModeRows(tensor, 1), ModeRows(tensor, 2)];

    // Apply the wedge map B* x Lambda^degree A -> C x Lambda^(degree+1) A.
    // Each rank-one product contributes rank at most C(dim(A)-1, degree).
    private static int WedgeBound(int[] tensor, int[][] supports, int axis, int size, int degree, int cutoff)
    {
        var a = supports[axis];
        var b = supports[(axis + 1) % 3];
        var c = supports[(axis + 2) % 3];
        int divisor = (int)ChooseCount(size - 1, degree);
        int cols = (int)ChooseCount(size, degree) * b.Length;
        int[] offsets = new int[1 << size];
        int next = 0;
        for (int m = 0; m < offsets.Length; m++)
            if (BitOperations.PopCount((uint)m) == degree)
            {
                offsets[m] = next;
                next += b.Length;
            }

        // Project the first mode using small integer coefficients. Identity
        // projection keeps sparse tensors sparse at their natural dimension.
        int[,,] data = new int[size, c.Length, b.Length];
        long seed = 42;
        for (int x = 0; x < size; x++)
            for (int i = 0; i < a.Length; i++)
            {
                seed = seed * 16807 % 2147483647;
                int weight = size == a.Length ? (i == x ? 1 : 0) : (int)(seed % 101) - 50;
                if (weight == 0)
                    continue;
                for (int z = 0; z < c.Length; z++)
                    for (int y = 0; y < b.Length; y++)
                    {
                        int v = tensor[SliceIndex(axis, a[i], b[y], c[z])];
                        data[x, z, y] = (int)((data[x, z, y] + (long)weight * v) % Prime);
                    }
            }

        // Store normalized nonzero pivot entries only. Stop at the first
        // sufficient witness when checking a fixed product budget.
        GridEntry[]?[] pivots = new GridEntry[cols][];
        int[] row = new int[cols];
        int rank = 0;
        for (int m = 1; m < offsets.Length; m++)
        {
            if (BitOperations.PopCount((uint)m) != degree + 1)
                continue;
            for (int z = 0; z < c.Length; z++)
            {
                Array.Clear(row);
                int sign = 1;
                for (int bits = m; bits != 0; bits &= bits - 1)
                {
                    int x = BitOperations.TrailingZeroCount((uint)bits);
                    int offset = offsets[m ^ (1 << x)];
                    for (int y = 0; y < b.Length; y++)
                        row[offset + y] = sign * data[x, z, y];
                    sign = -sign;
                }
                for (int j = 0; j < cols; j++)
                {
                    long v = row[j];
                    if (v == 0)
                        continue;
                    if (pivots[j] is { } pivot)
                    {
                        foreach (var (index, w) in pivot)
                            row[index] = (int)((row[index] - v * w) % Prime);
                        continue;
                    }
                    if (++rank > (long)cutoff * divisor)
                        return (rank + divisor - 1) / divisor;
                    long inv = Inverse((int)v);
                    List<GridEntry> entries = [];
                    for (int k = j + 1; k < cols; k++)
                        if (row[k] != 0)
                            entries.Add(new(k, (int)(row[k] * inv % Prime)));
                    pivots[j] = entries.ToArray();
                    break;
                }
            }
        }
        return (rank + divisor - 1) / divisor;
    }

    private static int CompletionBound(int[] tensor, int cutoff, int maxSize = 9)
    {
        var supports = ModeSupports(tensor);
        int best = supports.Max(s => s.Length);
        if (best > cutoff || best < 3)
            return best;
        for (int size = 3; size <= Math.Min(best, maxSize); size++)
        {
            for (int axis = 0; axis < 3; axis++)
            {
                int a = supports[axis].Length;
                if (a < size || size % 2 == 0 && a > size + 1)
                    continue;
                int b = supports[(axis + 1) % 3].Length, c = supports[(axis + 2) % 3].Length;
                for (int k = (size - 1) / 2; k <= size / 2; k++)
                {
                    long cols = ChooseCount(size, k) * b, rows = ChooseCount(size, k + 1) * c;
                    if (Math.Max(rows, cols) > 1200 || Math.Min(rows, cols) <= best * ChooseCount(size - 1, k))
                        continue;
                    best = Math.Max(best, WedgeBound(tensor, supports, axis, size, k, cutoff));
                    if (best > cutoff)
                        return best;
                }
            }
        }
        return best;
    }
}
