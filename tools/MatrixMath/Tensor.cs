namespace MatrixMath;

// A product is three consecutive row-major 4x4 factors in trace order.
/// <summary>Operations on the 4 by 4 matrix multiplication tensor in trace order.</summary>
public static class Tensor
{
    /// <summary>Indices of the 64 unit entries in the target tensor.</summary>
    public static readonly int[] Target = (from i in Enumerable.Range(0, 4)
                                           from j in Enumerable.Range(0, 4)
                                           from k in Enumerable.Range(0, 4)
                                           select 256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i).ToArray();

    /// <summary>Maps cyclically ordered coordinates back to a flat tensor index.</summary>
    public static int Index(int axis, int i, int j, int k) => axis switch
    {
        0 => 256 * i + 16 * j + k,
        1 => 256 * k + 16 * i + j,
        2 => 256 * j + 16 * k + i,
        _ => throw new ArgumentOutOfRangeException(nameof(axis))
    };

    /// <summary>Adds one scaled outer product to a tensor.</summary>
    public static void Add(double[] tensor, ReadOnlySpan<double> a, ReadOnlySpan<double> b,
        ReadOnlySpan<double> c, double scale = 1)
    {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                double uv = scale * a[i] * b[j];
                if (uv == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                    tensor[256 * i + 16 * j + k] += uv * c[k];
            }
    }

    /// <summary>Evaluates the sum of products minus the target over the reals.</summary>
    public static double[] Residual(double[] factors)
    {
        if (factors.Length % 48 != 0)
            throw new ArgumentException("Expected consecutive triples");
        double[] result = new double[4096];
        foreach (int h in Target)
            result[h] = -1;
        for (int i = 0; i < factors.Length; i += 48)
            Add(result, factors.AsSpan(i), factors.AsSpan(i + 16), factors.AsSpan(i + 32));
        return result;
    }

    /// <summary>Evaluates the target minus the sum of products in a prime field.</summary>
    public static int[] Defect(int[] x, PrimeField field)
    {
        if (x.Length % 48 != 0)
            throw new ArgumentException("Expected consecutive triples");
        int[] result = new int[4096];
        foreach (int h in Target)
            result[h] = 1;
        for (int t = 0; t < x.Length; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int ab = x[t + i] * x[t + 16 + j];
                    if (ab == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        result[256 * i + 16 * j + k] -= ab * x[t + 32 + k];
                }
        for (int i = 0; i < result.Length; i++)
            result[i] = field.Reduce(result[i]);
        return result;
    }
}
