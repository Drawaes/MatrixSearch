using System.Runtime.InteropServices;

internal static partial class LiveGpuComplex
{
    [LibraryImport("matrix_complex", EntryPoint = "complex_varpro")]
    private static unsafe partial int VarPro(double* re, double* im, int rank, int count,
        int steps, double ridge, out float milliseconds);

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct Metrics(double Sse, double NormRatio)
    {
        internal double Relative => Math.Sqrt(Sse) / 8;
    }

    [LibraryImport("matrix_complex", EntryPoint = "complex_varpro_stats")]
    private static unsafe partial int VarProStats(double* re, double* im, int rank, int count,
        int steps, double ridge, out float milliseconds, Metrics* metrics, double* ridges);

    // Term-major triples A_ij, B_jk, C_ki, with rank*48 entries per lane in
    // each buffer. A zero step count still performs the regularized projection.
    internal static double Run(double[] re, double[] im, int rank, int count, int steps, double ridge) =>
        new Batch(re, im, rank, count, ridge).Run(steps);

    // Construct on the seed producer. The producer relinquishes the two
    // validated arrays until Run completes on the CUDA dispatch thread.
    internal sealed class Batch
    {
        internal double[] Real { get; }
        internal double[] Imaginary { get; }
        internal int Rank { get; }
        internal int Count { get; }
        private readonly double ridge;
        private readonly double[]? ridges;
        internal double RidgeAt(int lane) => ridges?[lane] ?? ridge;

        internal Batch(double[] re, double[] im, int rank, int count, double ridge, double[]? ridges = null)
        {
            Validate(re, im, rank, count, ridge);
            if (ridges != null && (ridges.Length != count || ridges.Any(x => !(x > 0 && double.IsFinite(x)))))
                throw new ArgumentException("Expected a positive finite ridge per lane.", nameof(ridges));
            Real = re;
            Imaginary = im;
            Rank = rank;
            Count = count;
            this.ridge = ridge;
            this.ridges = ridges;
        }

        internal unsafe double Run(int steps, Metrics[]? metrics = null)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(steps);
            if (ridges != null)
                metrics ??= new Metrics[Count];
            if (metrics != null && metrics.Length < Count)
                throw new ArgumentException("Expected one result per lane.", nameof(metrics));
            fixed (double* a = Real, b = Imaginary)
            fixed (double* penalties = ridges)
            fixed (Metrics* scores = metrics)
            {
                float ms;
                int rc = scores == null
                    ? VarPro(a, b, Rank, Count, steps, ridge, out ms)
                    : VarProStats(a, b, Rank, Count, steps, ridge, out ms, scores, penalties);
                if (rc == -1)
                    throw new ArithmeticException("Complex CUDA projection failed independent tensor replay.");
                if (rc != 0)
                    throw new InvalidOperationException($"Complex CUDA projection failed with CUDA error {rc}.");
                return ms;
            }
        }
    }

    private static void Validate(double[] re, double[] im, int rank, int count, double ridge)
    {
        ArgumentNullException.ThrowIfNull(re);
        ArgumentNullException.ThrowIfNull(im);
        if (ReferenceEquals(re, im))
            throw new ArgumentException("Use separate real and imaginary buffers.");
        if (rank is < 1 or > 48)
            throw new ArgumentOutOfRangeException(nameof(rank));
        if (count < 1 || count > int.MaxValue / (48 * rank))
            throw new ArgumentOutOfRangeException(nameof(count));
        if (!(ridge > 0 && double.IsFinite(ridge)))
            throw new ArgumentOutOfRangeException(nameof(ridge));
        int length = rank * count * 48;
        if (re.Length < length || im.Length < length)
            throw new ArgumentException("Incomplete complex batch.");
        for (int start = 0; start < length; start += 16)
        {
            double norm = 0;
            for (int j = start; j < start + 16; j++)
                norm += re[j] * re[j] + im[j] * im[j];
            if (!double.IsFinite(norm) || (start % 48 != 32 && norm == 0))
                throw new ArgumentException($"Invalid leg norm at index {start}.");
        }
    }

    // Lanes interleave caps. Vary the start within each cap so even-sized
    // groups don't lock a particular cap to a single variant.
    internal static int StartVariant(int lane, int groups, bool focused)
    {
        int sample = lane / groups;
        return focused || sample % 2 == 0 ? 4 : (sample / 2 + lane % groups) % 6;
    }

    // Center a short logarithmic sweep on the rank-specific 768 fit. A
    // single ridge across caps drives the smallest tiers over their limits.
    internal static double TierRidge(int rank, int cap, int sample)
    {
        if (cap == 65536)
            return 1e-10;
        ReadOnlySpan<double> factors = [1, .5, 2, .75, 1.25, .25, 4, 1];
        double anchor = rank == 47 ? 6.4e-9 : 1.56e-8;
        return anchor * Math.Pow(768d / cap, 3.35) * factors[sample & 7];
    }
}
