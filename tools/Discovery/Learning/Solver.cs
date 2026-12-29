using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal readonly record struct Step(double Omega, double Prox = 0, double Ridge = 0)
{
    internal static readonly Step[] Menu =
    [
        new(1), new(1.25), new(1.5), new(1.75),
        new(1.6, .02), new(1.85, .1), new(1.4, 0, .003), new(1.7, 0, .03)
    ];
}

internal readonly record struct Metrics(double Error, double Ratio);

// Each mode contains contiguous 16-vectors, one per product. W pairs with C^T.
internal sealed class Solver(double[][] initial)
{
    internal readonly double[][] X = initial.Select(a => a.ToArray()).ToArray();
    readonly int rank = initial[0].Length / 16;
    readonly double[] lower = new double[initial[0].Length / 16 * (initial[0].Length / 16)];
    readonly double[] rhs = new double[initial[0].Length];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static double Dot(double[] a, int i, int j) =>
        Vector512.Sum(Vector512.LoadUnsafe(ref a[i]) * Vector512.LoadUnsafe(ref a[j])
            + Vector512.LoadUnsafe(ref a[i + 8]) * Vector512.LoadUnsafe(ref a[j + 8]));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void Subtract(int i, int j, double weight)
    {
        var w = Vector512.Create(weight);
        (Vector512.LoadUnsafe(ref rhs[i]) - w * Vector512.LoadUnsafe(ref rhs[j])).StoreUnsafe(ref rhs[i]);
        (Vector512.LoadUnsafe(ref rhs[i + 8]) - w * Vector512.LoadUnsafe(ref rhs[j + 8])).StoreUnsafe(ref rhs[i + 8]);
    }

    // The target is cyclic. For each mode the right side is the transpose of BC.
    void Update(double[] a, double[] b, double[] c, Step step)
    {
        for (int i = 0; i < rank; i++)
        {
            int p = i * 16, row = i * rank;
            for (int h = 0; h < 4; h++)
                for (int k = 0; k < 4; k++)
                {
                    double v = step.Prox * a[p + h * 4 + k];
                    for (int j = 0; j < 4; j++)
                        v += b[p + k * 4 + j] * c[p + j * 4 + h];
                    rhs[p + h * 4 + k] = v;
                }

            for (int j = 0; j <= i; j++)
            {
                double g = Dot(b, p, j * 16) * Dot(c, p, j * 16);
                if (i == j)
                    g += step.Prox + step.Ridge + 1e-9;
                for (int k = 0; k < j; k++)
                    g -= lower[row + k] * lower[j * rank + k];
                if (i == j)
                {
                    lower[row + i] = 1 / Math.Sqrt(g);
                    for (int d = p; d < p + 16; d++)
                        rhs[d] *= lower[row + i];
                }
                else
                {
                    lower[row + j] = g * lower[j * rank + j];
                    Subtract(p, j * 16, lower[row + j]);
                }
            }
        }
        for (int i = rank - 1; i >= 0; i--)
        {
            for (int j = i + 1; j < rank; j++)
                Subtract(i * 16, j * 16, lower[j * rank + i]);
            for (int d = i * 16; d < i * 16 + 16; d++)
            {
                rhs[d] *= lower[i * rank + i];
                a[d] += step.Omega * (rhs[d] - a[d]);
            }
        }
    }

    internal void Balance()
    {
        Span<double> lengths = stackalloc double[3];
        for (int i = 0; i < rank * 16; i += 16)
        {
            double product = 1;
            for (int m = 0; m < 3; m++)
            {
                lengths[m] = Math.Sqrt(Dot(X[m], i, i));
                product *= lengths[m];
            }
            if (product < 1e-30)
                continue;
            double common = Math.Cbrt(product);
            for (int m = 0; m < 3; m++)
            {
                double scale = common / lengths[m];
                for (int j = i; j < i + 16; j++)
                    X[m][j] *= scale;
            }
        }
    }

    internal void Sweep(Step step)
    {
        for (int m = 0; m < 3; m++)
            Update(X[m], X[(m + 1) % 3], X[(m + 2) % 3], step);
        Balance();
    }

    internal Metrics Measure()
    {
        double[] a = X[0], b = X[1], c = X[2];
        double loss = 0, norm = 0;
        for (int p = 0; p < a.Length; p += 16)
            norm += Math.Sqrt(Dot(a, p, p) * Dot(b, p, p) * Dot(c, p, p));
        Span<double> target = stackalloc double[16];
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                target.Clear();
                if (i % 4 == j / 4)
                    target[j % 4 * 4 + i / 4] = 1;
                var lo = Vector512.LoadUnsafe(ref target[0]);
                var hi = Vector512.LoadUnsafe(ref target[8]);
                for (int p = 0; p < a.Length; p += 16)
                {
                    var w = Vector512.Create(a[p + i] * b[p + j]);
                    lo -= w * Vector512.LoadUnsafe(ref c[p]);
                    hi -= w * Vector512.LoadUnsafe(ref c[p + 8]);
                }
                loss += Vector512.Sum(lo * lo + hi * hi);
            }
        if (!double.IsFinite(loss + norm))
            throw new ArithmeticException("Non-finite factors");
        return new(Math.Sqrt(loss) / 8, norm / 8);
    }
}
