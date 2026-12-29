using System.Numerics;

internal static partial class RankGpu
{
    // Recover three integer directions of a rank-one residual. The common
    // rational scale does not affect column independence.
    private static int[]? MissingDirections(int[] residual)
    {
        int n = Array.FindIndex(residual, x => x != 0);
        if (n < 0)
            return null;
        int[] v = new int[Width];
        for (int i = 0; i < 16; i++)
        {
            v[i] = residual[256 * i + (n & 255)];
            v[16 + i] = residual[(n & 0xf0f) + 16 * i];
            v[32 + i] = residual[(n & 0xff0) + i];
        }
        Int128 square = (Int128)residual[n] * residual[n];
        for (int j = 0; j < residual.Length; j++)
            if ((Int128)v[j >> 8] * v[16 + ((j >> 4) & 15)] * v[32 + (j & 15)] != square * residual[j])
                return null;
        return v;
    }

    // Return the support of an exact column relation. A nonzero k-column
    // minor must omit an index in this support.
    private static int DependencyMask(int[] f, int[] missing, int[] group, int axis)
    {
        int rows = group.Length + 1, stride = 16 + rows;
        BigInteger[] a = new BigInteger[rows * stride];
        for (int i = 0; i < rows; i++)
        {
            int p = i * stride;
            for (int j = 0; j < 16; j++)
                a[p + j] = i == 0 ? missing[axis * 16 + j] : f[group[i - 1] * Width + axis * 16 + j];
            a[p + 16 + i] = 1;
        }
        for (int r = 0; r < rows; r++)
        {
            int p = r * stride, col = 0;
            while (col < 16 && a[p + col].IsZero)
                col++;
            if (col == 16)
            {
                int support = 0;
                for (int j = 0; j < rows; j++)
                    if (!a[p + 16 + j].IsZero)
                        support |= 1 << j;
                return support;
            }
            for (int s = r + 1; s < rows; s++)
            {
                int q = s * stride;
                if (a[q + col].IsZero)
                    continue;
                var gcd = BigInteger.GreatestCommonDivisor(a[p + col], a[q + col]);
                var left = a[p + col] / gcd;
                var right = a[q + col] / gcd;
                for (int j = 0; j < stride; j++)
                    a[q + j] = left * a[q + j] - right * a[p + j];
            }
        }
        return 0;
    }

    private static bool UnfoldingAtLeast(int[] tensor, int axis, int k)
    {
        int[] m = new int[4096];
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 256; j++)
                m[i * 256 + j] = tensor[SliceIndex(axis, i, j / 16, j % 16)] % Prime;
        int rank = 0;
        for (int i = 0; i < 16; i++)
        {
            int p = i * 256, c = 0;
            while (c < 256 && m[p + c] == 0)
                c++;
            if (c == 256)
                continue;
            if (++rank >= k)
                return true;
            for (int j = i + 1; j < 16; j++)
            {
                int q = j * 256;
                long a = m[p + c], b = m[q + c];
                if (b == 0)
                    continue;
                for (int s = 0; s < 256; s++)
                    m[q + s] = (int)((a * m[q + s] - b * m[p + s]) % Prime);
            }
        }
        return false;
    }

    // Two full modes of a k-term decomposition require a rank-k contraction
    // over an infinite field. Disjoint dependencies preclude every common
    // k-column minor of the k+1 given terms, by Cauchy-Binet.
    private static bool SingularGroup(int[] f, int[] missing, int[] group, int[] tensor)
    {
        Span<int> masks = stackalloc int[3];
        masks.Clear();
        for (int l = 0; l < 3; l++)
        {
            int mask = DependencyMask(f, missing, group, l);
            if (mask == 0 || !UnfoldingAtLeast(tensor, l, group.Length))
                continue;
            for (int prior = 0; prior < l; prior++)
                if (masks[prior] != 0 && (masks[prior] & mask) == 0)
                    return true;
            masks[l] = mask;
        }
        return false;
    }
}
