using System.Runtime.InteropServices;

internal static partial class LiveTrajectoryDevice
{
    [LibraryImport("matrix_trajectory", EntryPoint = "trajectory_refine")]
    private static unsafe partial int RefineNative(int rank, int steps, int lanes, double* factors,
        double* targetNorms, ulong* masks, out float milliseconds);

    // Each step solves one projected, damped Gauss-Newton system per lane.
    // A positive norm is an equality constraint, including the frozen terms.
    internal static unsafe double Refine(int rank, int steps, double[] factors, double[] targetNorms, ulong[] masks)
    {
        ArgumentNullException.ThrowIfNull(factors);
        ArgumentNullException.ThrowIfNull(targetNorms);
        ArgumentNullException.ThrowIfNull(masks);
        if (rank is < 1 or > 64)
            throw new ArgumentOutOfRangeException(nameof(rank));
        if (steps < 0)
            throw new ArgumentOutOfRangeException(nameof(steps));
        if (targetNorms.Length != masks.Length || factors.Length != 48L * rank * masks.Length)
            throw new ArgumentException("Expected rank * 48 factors, one target norm and one mask per lane.");
        foreach (double target in targetNorms)
            if (!(target >= 0 && double.IsFinite(target)))
                throw new ArgumentOutOfRangeException(nameof(targetNorms));
        if (steps == 0 || masks.Length == 0)
            return 0;

        fixed (double* x = factors, targets = targetNorms)
        fixed (ulong* active = masks)
        {
            int rc = RefineNative(rank, steps, masks.Length, x, targets, active, out float ms);
            if (rc != 0)
                throw new InvalidOperationException($"CUDA trajectory_refine failed with error {rc}.");
            return ms;
        }
    }
}
