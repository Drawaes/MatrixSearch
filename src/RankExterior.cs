using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_rank", EntryPoint = "rank_exterior")]
    private static unsafe partial int ExteriorKernel(int* slices, int* slots, int rank, int k, int count, int* result, float* ms);

    // Contract the residual and each term separately. The GPU can then assemble
    // each candidate's three skew matrices without rebuilding the tensor.
    private static int[] ProjectExterior(int[] f, int[] residual)
    {
        int rank = f.Length / Width;
        int[] slices = new int[(rank + 1) * 2304];
        for (int axis = 0; axis < 3; axis++)
            for (int l = 0; l < 3; l++)
            {
                int pos = axis * (rank + 1) * 768 + l * 256;
                int projection = (axis * 3 + l) * 16;
                for (int t = 0; t < rank; t++)
                {
                    int a = t * Width + axis * 16, b = t * Width + (axis + 1) % 3 * 16, c = t * Width + (axis + 2) % 3 * 16;
                    long dot = 0;
                    for (int i = 0; i < 16; i++)
                        dot += (long)GroupProjection[projection + i] * f[a + i];
                    dot %= Prime;
                    for (int j = 0; j < 16; j++)
                        for (int m = 0; m < 16; m++)
                            slices[pos + t * 768 + j * 16 + m] = (int)(dot * f[b + j] * f[c + m] % Prime);
                }
                for (int j = 0; j < 16; j++)
                    for (int m = 0; m < 16; m++)
                    {
                        long dot = 0;
                        for (int i = 0; i < 16; i++)
                            dot += (long)GroupProjection[projection + i] * residual[SliceIndex(axis, i, j, m)];
                        slices[pos + rank * 768 + 16 * j + m] = (int)(dot % Prime);
                    }
            }
        return slices;
    }

    // Rank of this skew flattening is at most twice the number of products.
    // Reuse each projection across CPU subsets, independent of CUDA scheduling.
    private static int ProjectedWitness(int[] slices, int rank, ReadOnlySpan<int> group, int cutoff, int[] m)
    {
        for (int axis = 0; axis < 3; axis++)
        {
            Array.Clear(m);
            for (int l = 0; l < 3; l++)
            {
                int pos = axis * (rank + 1) * 768 + l * 256;
                int a = 16 * ((l + 1) % 3), b = 16 * ((l + 2) % 3);
                for (int n = 0; n < 256; n++)
                {
                    int v = slices[pos + rank * 768 + n];
                    foreach (int t in group)
                        v += slices[pos + t * 768 + n];
                    m[(a + n / 16) * 48 + b + n % 16] = v % Prime;
                    m[(b + n / 16) * 48 + a + n % 16] = -v % Prime;
                }
            }
            if (FieldMatrixRank(m, 48, 48) > 2 * cutoff)
                return 4 + axis;
        }
        return 0;
    }

    // Codes 1..3 identify ordinary unfolding witnesses, 4..6 exterior witnesses.
    private static unsafe double ScreenExterior(int[] f, int[] residual, int[] groups, int k, int[] rejected)
    {
        int count = rejected.Count(x => x == 0);
        if (count == 0)
            return 0;
        int rank = f.Length / Width;
        if (groups.Length != rejected.Length * k || count > 32768)
            throw new ArgumentException();
        int[] slices = ProjectExterior(f, residual), pending = new int[count * k], answer = new int[count];
        for (int i = 0, j = 0; i < rejected.Length; i++)
            if (rejected[i] == 0)
                Array.Copy(groups, i * k, pending, j++ * k, k);
        float elapsed;
        fixed (int* p = slices, g = pending, a = answer)
        {
            int error = ExteriorKernel(p, g, rank, k, count, a, &elapsed);
            if (error != 0)
                throw new InvalidOperationException($"CUDA exterior test failed ({error})");
        }
        for (int i = 0, j = 0; i < rejected.Length; i++)
            if (rejected[i] == 0 && answer[j++] != 0)
                rejected[i] = 3 + answer[j - 1];
        return elapsed;
    }
}
