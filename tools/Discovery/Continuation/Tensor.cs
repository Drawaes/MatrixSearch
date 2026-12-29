using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal static class Tensor
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Dot(double[] a, int i, double[] b, int j)
    {
        var sum = Vector256.LoadUnsafe(ref a[i]) * Vector256.LoadUnsafe(ref b[j]);
        sum += Vector256.LoadUnsafe(ref a[i + 4]) * Vector256.LoadUnsafe(ref b[j + 4]);
        sum += Vector256.LoadUnsafe(ref a[i + 8]) * Vector256.LoadUnsafe(ref b[j + 8]);
        sum += Vector256.LoadUnsafe(ref a[i + 12]) * Vector256.LoadUnsafe(ref b[j + 12]);
        return Vector256.Sum(sum);
    }

    internal static double Weight(double[] x, int k) =>
        Math.Sqrt(Dot(x, k, x, k) * Dot(x, k + 16, x, k + 16) * Dot(x, k + 32, x, k + 32));

    internal static double Norm(double[] x)
    {
        double s = 0;
        for (int i = 0; i < x.Length; i += 16)
            s += Dot(x, i, x, i);
        return Math.Sqrt(s);
    }

    internal static double Distance(double[] a, double[] b)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++)
            s += (a[i] - b[i]) * (a[i] - b[i]);
        return Math.Sqrt(s);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Add(double[] dest, int i, double alpha, double[] src, int j)
    {
        var scale = Vector256.Create(alpha);
        for (int k = 0; k < 16; k += 4)
            (Vector256.LoadUnsafe(ref dest[i + k]) + scale * Vector256.LoadUnsafe(ref src[j + k])).StoreUnsafe(ref dest[i + k]);
    }

    internal static double[] Map(double[] x)
    {
        var t = new double[4096];
        for (int k = 0; k < x.Length; k += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    Add(t, 256 * i + 16 * j, x[k + i] * x[k + 16 + j], x, k + 32);
        return t;
    }

    // Store three cyclic unfoldings so each contraction uses contiguous dots.
    internal static double[][] Pack(double[] t)
    {
        double[][] p = [t, new double[4096], new double[4096]];
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                    p[1][256 * j + 16 * k + i] = p[2][256 * k + 16 * i + j] = t[256 * i + 16 * j + k];
        return p;
    }

    internal static void Project(double[] t, double[] x, int b, int c, double[] dest, int d)
    {
        for (int i = 0; i < 16; i++)
        {
            double y = 0;
            for (int j = 0; j < 16; j++)
                y += x[b + j] * Dot(t, 256 * i + 16 * j, x, c);
            dest[d + i] = y;
        }
    }
}
