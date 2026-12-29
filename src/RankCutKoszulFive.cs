using System.Buffers;
using System.Numerics;

internal static partial class RankLineCover
{
    private const int ExteriorSize = 10 * 16;
    private static readonly (int RowBase, int SliceBase, int ColBase, bool Neg)[] ExteriorFiveBlocks = BuildExteriorFiveBlocks();

    private static (int RowBase, int SliceBase, int ColBase, bool Neg)[] BuildExteriorFiveBlocks()
    {
        int[] rows = Enumerable.Range(1, 31).Where(i => BitOperations.PopCount((uint)i) == 2).ToArray();
        var blocks = new List<(int, int, int, bool)>(30);
        for (int i = 0; i < 10; i++)
        {
            for (int l = 0; l < 5; l++)
            {
                if ((rows[i] & (1 << l)) != 0)
                    continue;
                int j = Array.IndexOf(rows, 31 ^ (rows[i] | (1 << l)));
                bool neg = BitOperations.PopCount((uint)(rows[i] & ((1 << l) - 1))) % 2 != 0;
                blocks.Add((16 * i, 256 * l, 16 * j, neg));
            }
        }
        return [.. blocks];
    }

    // Compress one mode to dimension five. Exterior multiplication by
    // a nonzero vector maps the ten 2-forms to 3-forms with rank six.
    // A minor of order 6r+1 witnesses impossibility at budget r.
    internal static bool KoszulFive(int[] e, int p, int limit, int trials = 9)
    {
        if (e.Length != 4096 || p is not (3 or 5 or 7 or 11 or 13) || limit <= 0)
            throw new ArgumentException();
        if (6 * limit >= ExteriorSize)
            return false;

        var rng = new Random(4711);
        Span<int> slices = stackalloc int[5 * 256];
        Span<int> coeff = stackalloc int[5 * 16];
        Span<byte> signed = stackalloc byte[2 * 5 * 256];
        Span<int> inverse = stackalloc int[16];
        for (int v = 1; v < p; v++)
            inverse[v] = RankGpu.Reciprocal(v, p);
        // A reduced entry plus the product of two reduced entries is at most
        // p(p-1) <= 156. The same table covers all elimination steps.
        Span<byte> mod = stackalloc byte[256];
        for (int i = 0; i < p * p; i++)
            mod[i] = (byte)(i % p);

        byte[] buffer = ArrayPool<byte>.Shared.Rent(ExteriorSize * ExteriorSize);
        try
        {
            var matrix = buffer.AsSpan(0, ExteriorSize * ExteriorSize);
            for (int pass = 0; pass < trials; pass++)
            {
                for (int h = 0; h < coeff.Length; h++)
                    coeff[h] = rng.Next(p);
                CompressFive(e, pass % 3, coeff, slices);
                FillExteriorFive(matrix, slices, signed, p);
                if (ExceedsExteriorRank(matrix, p, 6 * limit, inverse, mod))
                    return true;
            }
            return false;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static void CompressFive(ReadOnlySpan<int> e, int axis, ReadOnlySpan<int> coeff, Span<int> slices)
    {
        int xShift = 8 - 4 * axis;
        int yShift = 8 - 4 * ((axis + 1) % 3);
        int zShift = 8 - 4 * ((axis + 2) % 3);
        slices.Clear();
        for (int i = 0; i < e.Length; i++)
        {
            int value = e[i];
            if (value == 0)
                continue;
            int x = (i >> xShift) & 15;
            int yz = 16 * ((i >> yShift) & 15) + ((i >> zShift) & 15);
            for (int l = 0; l < 5; l++)
                slices[256 * l + yz] += coeff[16 * l + x] * value;
        }
    }

    private static void FillExteriorFive(Span<byte> matrix, ReadOnlySpan<int> slices, Span<byte> signed, int p)
    {
        // Each slice occurs in six blocks. Compute both signs once.
        for (int h = 0; h < slices.Length; h++)
        {
            int value = slices[h] % p;
            if (value < 0)
                value += p;
            signed[h] = (byte)value;
            signed[slices.Length + h] = (byte)(value == 0 ? 0 : p - value);
        }
        matrix.Clear();
        foreach (var (rowBase, sliceBase, colBase, neg) in ExteriorFiveBlocks)
        {
            int start = neg ? slices.Length + sliceBase : sliceBase;
            for (int i = 0; i < 16; i++)
                signed.Slice(start + 16 * i, 16).CopyTo(matrix.Slice(ExteriorSize * (rowBase + i) + colBase, 16));
        }
    }

    private static bool ExceedsExteriorRank(Span<byte> matrix, int p, int limit, ReadOnlySpan<int> inverse, ReadOnlySpan<byte> mod)
    {
        int rank = 0;
        for (int col = 0; col < ExteriorSize; col++)
        {
            if (rank + ExteriorSize - col <= limit)
                break;
            int i = rank;
            while (i < ExteriorSize && matrix[ExteriorSize * i + col] == 0)
                i++;
            if (i == ExteriorSize)
                continue;
            if (rank >= limit)
                return true;

            var pivot = matrix.Slice(ExteriorSize * rank, ExteriorSize);
            if (i != rank)
            {
                var other = matrix.Slice(ExteriorSize * i, ExteriorSize);
                for (int k = col; k < ExteriorSize; k++)
                    (other[k], pivot[k]) = (pivot[k], other[k]);
            }
            int inv = inverse[pivot[col]];
            for (int u = rank + 1; u < ExteriorSize; u++)
            {
                var row = matrix.Slice(ExteriorSize * u, ExteriorSize);
                if (row[col] == 0)
                    continue;
                int scale = p - mod[row[col] * inv];
                for (int k = col + 1; k < ExteriorSize; k++)
                    row[k] = mod[row[k] + scale * pivot[k]];
            }
            rank++;
        }
        return false;
    }
}
