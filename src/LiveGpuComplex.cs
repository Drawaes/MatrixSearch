using System.Runtime.InteropServices;

internal static unsafe partial class LiveGpuComplex
{
    [LibraryImport("matrix_complex", EntryPoint = "complex_varpro")]
    private static partial int VarPro(double* re, double* im, int rank, int count,
        int steps, double ridge, out float milliseconds);

    // Term-major triples A_ij, B_jk, C_ki, with rank*48 entries per lane in
    // each buffer. A zero step count still performs the regularized projection.
    internal static double Run(double[] re, double[] im, int rank, int count, int steps, double ridge)
    {
        ArgumentNullException.ThrowIfNull(re);
        ArgumentNullException.ThrowIfNull(im);
        if (ReferenceEquals(re, im)) throw new ArgumentException("Use separate real and imaginary buffers.");
        if (rank is < 1 or > 48) throw new ArgumentOutOfRangeException(nameof(rank));
        if (count < 1 || count > int.MaxValue / (48 * rank)) throw new ArgumentOutOfRangeException(nameof(count));
        ArgumentOutOfRangeException.ThrowIfNegative(steps);
        if (!(ridge > 0 && double.IsFinite(ridge))) throw new ArgumentOutOfRangeException(nameof(ridge));
        int length = rank * count * 48;
        if (re.Length < length || im.Length < length) throw new ArgumentException("Incomplete complex batch.");
        for (int start = 0; start < length; start += 16)
        {
            double norm = 0;
            for (int j = start; j < start + 16; j++) norm += re[j] * re[j] + im[j] * im[j];
            if (!double.IsFinite(norm) || (start % 48 != 32 && norm == 0))
                throw new ArgumentException($"Invalid leg norm at index {start}.");
        }

        fixed (double* a = re, b = im)
        {
            int rc = VarPro(a, b, rank, count, steps, ridge, out float ms);
            if (rc == -1) throw new ArithmeticException("Complex CUDA projection failed independent tensor replay.");
            if (rc != 0) throw new InvalidOperationException($"Complex CUDA projection failed with CUDA error {rc}.");
            return ms;
        }
    }
}
