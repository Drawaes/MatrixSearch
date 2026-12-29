using System.Buffers;
using System.Numerics;

internal static unsafe partial class RankGpu
{
    internal sealed record JointPrepared(int[] X, int P, int[] Starts, int[] Axes, int[][]? Images,
        int[]?[][]? Blocks, int Cols, int Trials, uint Seed, int[] Offsets, int[] Terms, byte[] Rhs,
        Func<int[], bool>? Accept, int MaxDistinct = 24, int ScoreCeiling = int.MaxValue);

    internal static JointPrepared PrepareJoint(int[] x, int p, int[] starts, int[] axes, int[][]? images,
        int seed, int trials, int[]?[][]? blocks = null, Func<int[], bool>? accept = null, int maxDistinct = 24,
        int[]? knownSparseSupport = null, int scoreCeiling = int.MaxValue)
    {
        int n = 16 * starts.Length;
        int[] offsets = new int[n + 1];
        byte[] rhs;
        if (knownSparseSupport != null)
        {
            rhs = new byte[4096];
            foreach (int h in knownSparseSupport) rhs[h >> 8] = (byte)(h & 255);
        }
        else
        {
            Span<int> residual = stackalloc int[4096];
            FieldResidual(x, p, residual);
            rhs = GC.AllocateUninitializedArray<byte>(residual.Length);
            for (int i = 0; i < residual.Length; i++)
                rhs[i] = (byte)residual[i];
        }
        Span<int> inverse = stackalloc int[Math.Max(16, p)];
        for (int v = 1; v < p; v++) inverse[v] = Reciprocal(v, p);
        Span<ushort> editable = stackalloc ushort[starts.Length];
        int[] terms = TryGetEditableColumns(axes, images, blocks, editable)
            ? BuildJointColumns(x, p, starts, axes, editable, offsets, inverse)
            : BuildTiedColumns(x, p, starts, axes, images, blocks, offsets, inverse);
        return new(x, p, starts, axes, images, blocks, n, trials, (uint)seed, offsets, terms, rhs, accept, maxDistinct, scoreCeiling);
    }

    // A null image changes just the coordinate. An empty one locks it. A nonempty
    // image couples several coordinates and needs the general accumulation path.
    private static bool TryGetEditableColumns(int[] axes, int[][]? images, int[]?[][]? blocks, Span<ushort> editable)
    {
        editable.Fill(ushort.MaxValue);
        if (images == null && blocks == null) return true;
        for (int slot = 0; slot < editable.Length; slot++)
        {
            var map = blocks?[slot] ?? images;
            if (map == null) continue;
            for (int i = 0; i < 16; i++)
            {
                var image = map[16 * axes[slot] + i];
                if (image == null) continue;
                if (image.Length > 0) return false;
                editable[slot] &= (ushort)~(1 << i);
            }
        }
        return true;
    }

    private static int[] BuildJointColumns(int[] x, int p, int[] starts, int[] axes, ReadOnlySpan<ushort> editable,
        int[] offsets, ReadOnlySpan<int> inverse)
    {
        int length = 0;
        for (int k = 0; k < starts.Length; k++)
        {
            int b = starts[k] + 16 * ((axes[k] + 1) % 3);
            int c = starts[k] + 16 * ((axes[k] + 2) % 3);
            int nzB = 0, nzC = 0;
            for (int j = 0; j < 16; j++)
            {
                if (x[b + j] % p != 0) nzB++;
                if (x[c + j] % p != 0) nzC++;
            }
            length += BitOperations.PopCount(editable[k]) * nzB * nzC;
        }

        // Visit the two fixed axes in tensor index order. Every editable column
        // repeats the same sorted outer product, shifted along the remaining axis.
        int[] terms = new int[length];
        Span<int> pairs = stackalloc int[256];
        int cursor = 0;
        for (int k = 0; k < starts.Length; k++)
        {
            int axis = axes[k], first = axis == 0 ? 1 : 0, second = axis == 2 ? 1 : 2;
            int count = 0;
            for (int j = 0; j < 16; j++)
            {
                int b = Mod(x[starts[k] + 16 * first + j], p);
                if (b == 0) continue;
                for (int l = 0; l < 16; l++)
                {
                    int c = Mod(x[starts[k] + 16 * second + l], p);
                    if (c == 0) continue;
                    int product = b * c % p;
                    int cell = (j << (8 - 4 * first)) | (l << (8 - 4 * second));
                    pairs[count++] = (cell << 8) | (product << 4) | inverse[product];
                }
            }
            for (int i = 0; i < 16; i++)
            {
                if ((editable[k] & (1 << i)) != 0)
                {
                    int shift = i << (16 - 4 * axis);
                    for (int q = 0; q < count; q++) terms[cursor++] = shift | pairs[q];
                }
                offsets[16 * k + i + 1] = cursor;
            }
        }
        return terms;
    }

    private static int[] BuildTiedColumns(int[] x, int p, int[] starts, int[] axes, int[][]? images,
        int[]?[][]? blocks, int[] offsets, ReadOnlySpan<int> inverse)
    {
        int n = 16 * starts.Length;
        Span<int> sum = stackalloc int[4096];
        Span<ulong> cells = stackalloc ulong[64];
        sum.Clear();
        cells.Clear();
        int cursor = 0;
        var pool = ArrayPool<int>.Shared;
        int[] terms = pool.Rent(Math.Max(4096, n * 128));
        try
        {
            for (int j = 0; j < n; j++)
            {
                int slot = j / 16;
                int start = starts[slot], col = axes[slot] * 16 + j % 16;
                int[]? image = (blocks?[slot] ?? images)?[col];
                int end = image?.Length ?? (col + 1);
                ulong groups = 0;
                for (int u = image == null ? col : 0; u < end; u++)
                {
                    int scale = image?[u] ?? 1;
                    if (scale == 0) continue;
                    // S3 may move a leg to a different mode in each image.
                    int mode = u % Width / 16;
                    int t = start + u / Width * Width;
                    int b = t + 16 * ((mode + 1) % 3), c = t + 16 * ((mode + 2) % 3);
                    for (int v = 0; v < 16; v++)
                    {
                        if (x[b + v] == 0) continue;
                        int factor = scale * x[b + v];
                        for (int w = 0; w < 16; w++)
                        {
                            if (x[c + w] == 0) continue;
                            int id = Index47(mode, u % 16, 16 * v + w);
                            sum[id] += factor * x[c + w];
                            groups |= 1UL << (id >> 6);
                            cells[id >> 6] |= 1UL << (id & 63);
                        }
                    }
                }

                // Each set bit names a group of 64 tensor cells. Visiting bits from
                // low to high emits each coefficient once, in tensor address order.
                if (terms.Length - cursor < 4096)
                {
                    int[] larger = pool.Rent(terms.Length * 2);
                    terms.AsSpan(0, cursor).CopyTo(larger);
                    pool.Return(terms);
                    terms = larger;
                }
                for (; groups != 0; groups &= groups - 1)
                {
                    int group = BitOperations.TrailingZeroCount(groups);
                    for (ulong bits = cells[group]; bits != 0; bits &= bits - 1)
                    {
                        int id = (group << 6) + BitOperations.TrailingZeroCount(bits);
                        int v = sum[id] % p;
                        sum[id] = 0;
                        if (v != 0) terms[cursor++] = (id << 8) | (v << 4) | inverse[v];
                    }
                    cells[group] = 0;
                }
                offsets[j + 1] = cursor;
            }
            return terms.AsSpan(0, cursor).ToArray();
        }
        finally
        {
            pool.Return(terms);
        }
    }
}
