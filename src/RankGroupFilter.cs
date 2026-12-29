using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_rank", EntryPoint = "rank_groups")]
    private static unsafe partial int FilterKernel(int* planes, int* slots, int rank, int k, int count, int* rejected, float* ms);

    private static long ChooseCount(int n, int k)
    {
        long result = 1;
        for (int j = 1; j <= k; j++)
            result = checked((long)((Int128)result * (n - j + 1) / j));
        return result;
    }

    // Lexicographic unranking once per chunk, then advance in place.
    private static int[] GroupRange(int rank, int k, long offset, int count)
    {
        if (offset < 0 || count < 1 || offset + count > ChooseCount(rank, k))
            throw new ArgumentOutOfRangeException();
        int[] groups = new int[count * k];
        for (int t = 0, start = 0; t < k; t++, start++)
        {
            while (true)
            {
                long span = ChooseCount(rank - start - 1, k - t - 1);
                if (offset < span)
                    break;
                offset -= span;
                start++;
            }
            groups[t] = start;
        }
        for (int p = k; p < groups.Length; p += k)
        {
            Array.Copy(groups, p - k, groups, p, k);
            int i = k - 1;
            while (groups[p + i] == rank - k + i)
                i--;
            groups[p + i]++;
            for (int j = i + 1; j < k; j++)
                groups[p + j] = groups[p + j - 1] + 1;
        }
        return groups;
    }

    private static int[] LocalTensor(int[] f, int[] residual, ReadOnlySpan<int> group)
    {
        int[] target = (int[])residual.Clone();
        foreach (int t in group)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int w = f[t * Width + i] * f[t * Width + 16 + j];
                    if (w == 0)
                        continue;
                    for (int l = 0; l < 16; l++)
                        target[i * 256 + j * 16 + l] += w * f[t * Width + 32 + l];
                }
        return target;
    }

    // Right multiplication by a fixed 256 x 16 matrix cannot increase rank.
    // A nonzero minor modulo Prime certifies a nonzero integer minor.
    private static readonly int[] GroupProjection = MakeProjection();
    private static int[] MakeProjection()
    {
        Random rng = new(34891);
        return Enumerable.Range(0, 4096).Select(_ => rng.Next(Prime)).ToArray();
    }

    private static int[] ProjectGroups(int[] f, int[] residual)
    {
        int rank = f.Length / Width;
        int[] planes = new int[(rank + 1) * 768];
        for (int l = 0; l < 3; l++)
        {
            int p = l * (rank + 1) * 256;
            for (int t = 0; t < rank; t++)
            {
                int a = t * Width + 16 * l, b = t * Width + 16 * ((l + 1) % 3), c = t * Width + 16 * ((l + 2) % 3);
                for (int j = 0; j < 16; j++)
                {
                    long dot = 0;
                    for (int u = 0; u < 16; u++)
                    {
                        if (f[b + u] == 0)
                            continue;
                        for (int v = 0; v < 16; v++)
                            dot += (long)f[b + u] * f[c + v] * GroupProjection[u * 256 + v * 16 + j];
                    }
                    dot %= Prime;
                    for (int i = 0; i < 16; i++)
                        planes[p + t * 256 + 16 * i + j] = (int)(dot * f[a + i] % Prime);
                }
            }
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    long dot = 0;
                    for (int u = 0; u < 256; u++)
                        dot += (long)residual[SliceIndex(l, i, u / 16, u % 16)] * GroupProjection[u * 16 + j];
                    planes[p + rank * 256 + i * 16 + j] = (int)(dot % Prime);
                }
        }
        return planes;
    }

    private static unsafe int[] ScreenGroups(int[] planes, int[] groups, int rank, int k, out float ms)
    {
        int[] rejected = new int[groups.Length / k];
        if (planes.Length != (rank + 1) * 768 || groups.Length % k != 0)
            throw new ArgumentException();
        float elapsed;
        fixed (int* p = planes, g = groups, r = rejected)
        {
            int error = FilterKernel(p, g, rank, k, rejected.Length, r, &elapsed);
            if (error != 0)
                throw new InvalidOperationException($"CUDA group filter failed ({error})");
        }
        ms = elapsed;
        return rejected;
    }

    // For k rank-one terms and invertible A, three k x k slices factor
    // through common left/right bases. B adj(A) C = C adj(A) B must hold.
    private static bool ViolatesSlices(int[] target, int k)
    {
        int[] x = GroupProjection;
        int width = 3 * k;
        long[] sums = new long[k * width];
        int[] a = new int[sums.Length], original = new int[sums.Length];
        for (int axis = 0; axis < 3; axis++)
        {
            Array.Clear(sums);
            for (int n = 0; n < target.Length; n++)
            {
                if (target[n] == 0)
                    continue;
                int index = axis == 0 ? n : axis == 1 ? ((n & 255) << 4) + (n >> 8) : ((n & 15) << 8) + (n >> 4);
                int u = index >> 8, v = (index >> 4) & 15, w = index & 15;
                for (int i = 0; i < k; i++)
                    for (int j = 0; j < k; j++)
                    {
                        long weight = (long)x[16 * v + i] * x[256 + 16 * w + j] % Prime * target[n] % Prime;
                        for (int z = 0; z < 3; z++)
                            sums[i * width + z * k + j] += weight * x[512 + 16 * u + z];
                    }
            }
            for (int n = 0; n < a.Length; n++)
                original[n] = a[n] = (int)(sums[n] % Prime);
            bool singular = false;
            for (int i = 0; i < k; i++)
            {
                int p = i;
                while (p < k && a[p * width + i] == 0)
                    p++;
                if (p == k)
                {
                    singular = true;
                    break;
                }
                int top = i * width;
                if (p != i)
                    for (int j = 0; j < width; j++)
                        (a[top + j], a[p * width + j]) = (a[p * width + j], a[top + j]);
                long inv = Inverse(a[top + i]);
                for (int j = i; j < width; j++)
                    a[top + j] = (int)(a[top + j] * inv % Prime);
                for (int row = 0; row < k; row++)
                {
                    if (row == i)
                        continue;
                    long w = a[row * width + i];
                    for (int j = i; j < width; j++)
                        a[row * width + j] = (int)((a[row * width + j] - w * a[top + j]) % Prime);
                }
            }
            if (singular)
                continue;
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++)
                {
                    long delta = 0;
                    for (int t = 0; t < k; t++)
                        delta += (long)original[i * width + k + t] * a[t * width + 2 * k + j] -
                                 (long)original[i * width + 2 * k + t] * a[t * width + k + j];
                    if (delta % Prime != 0)
                        return true;
                }
        }
        return false;
    }
}
