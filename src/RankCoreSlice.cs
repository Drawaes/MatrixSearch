internal static partial class RankGpu
{
    private sealed record SliceChart(int[] Direction, double[] Left, double[] Right, float[] Target);

    private static double[] Matrix8(double[] a, double[] b)
    {
        double[] c = new double[64];
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                for (int k = 0; k < 8; k++)
                    c[8 * i + j] += a[8 * i + k] * b[8 * k + j];
        return c;
    }

    private static double[] Invert8(double[] matrix)
    {
        var a = (double[])matrix.Clone();
        double[] inv = new double[64];
        for (int i = 0; i < 8; i++)
            inv[9 * i] = 1;
        for (int i = 0; i < 8; i++)
        {
            int p = i;
            for (int j = i + 1; j < 8; j++)
                if (Math.Abs(a[8 * j + i]) > Math.Abs(a[8 * p + i]))
                    p = j;
            if (Math.Abs(a[8 * p + i]) < 1e-12)
                throw new InvalidDataException("Singular core slice");
            for (int k = 0; k < 8; k++)
            {
                (a[8 * i + k], a[8 * p + k]) = (a[8 * p + k], a[8 * i + k]);
                (inv[8 * i + k], inv[8 * p + k]) = (inv[8 * p + k], inv[8 * i + k]);
            }
            double pivot = a[8 * i + i];
            for (int k = 0; k < 8; k++)
            {
                a[8 * i + k] /= pivot;
                inv[8 * i + k] /= pivot;
            }
            for (int j = 0; j < 8; j++)
            {
                if (j == i)
                    continue;
                double v = a[8 * j + i];
                for (int k = 0; k < 8; k++)
                {
                    a[8 * j + k] -= v * a[8 * i + k];
                    inv[8 * j + k] -= v * inv[8 * i + k];
                }
            }
        }
        return inv;
    }

    // M = sum d_i T_i. In coordinates Y_i = P^-1 T_i (P^-1 M)^-1,
    // sum d_i Y_i = I. Search only the off-diagonal residual. The other
    // eight products are e_j e_j^T with exactly determined coefficients.
    private static SliceChart NewSlice(long visit, Random rng)
    {
        var d = CoreFixture.Value;
        var direction = d.Anchors[visit % d.Anchors.Length];
        double[] m = new double[64], left = new double[64];
        for (int i = 0; i < 8; i++)
        {
            left[i * 9] = 1;
            for (int j = 0; j < 64; j++)
                m[j] += direction[i] * d.Tensor[64 * i + j];
        }
        // Elementary shears keep P invertible. Visit every direction once
        // in each cycle and vary P even on repeated directions.
        int shears = (int)((visit + visit / d.Anchors.Length) % 5) * 3;
        for (int j = 0; j < shears; j++)
        {
            int a = rng.Next(8), b = (a + rng.Next(1, 8)) % 8;
            double scale = (rng.Next(2) == 0 ? -1 : 1) * (rng.Next(2) == 0 ? .5 : 1);
            for (int k = 0; k < 8; k++)
                left[8 * k + a] += scale * left[8 * k + b];
        }
        var inverse = Invert8(left);
        var right = Matrix8(inverse, m);
        var invRight = Invert8(right);
        var target = new float[512];
        for (int i = 0; i < 8; i++)
        {
            double[] t = Array.ConvertAll(d.Tensor[(64 * i)..(64 * i + 64)], v => (double)v);
            var y = Matrix8(Matrix8(inverse, t), invRight);
            for (int j = 0; j < 64; j++)
                target[64 * i + j] = (float)y[j];
        }
        return new(direction, left, right, target);
    }

    private static float[] FromSlice(SliceChart chart, ReadOnlySpan<float> seven)
    {
        float[] result = new float[15 * Width];
        for (int j = 0; j < 8; j++)
        {
            int off = Width * j;
            for (int i = 0; i < 8; i++)
            {
                result[off + i] = chart.Target[64 * i + 9 * j];
                result[off + 16 + i] = (float)chart.Left[8 * i + j];
                result[off + 32 + i] = (float)chart.Right[8 * j + i];
            }
        }
        int pivot = Array.FindIndex(chart.Direction, x => x != 0);
        for (int t = 0; t < 7; t++)
        {
            int offset = (t + 8) * Width;
            var v = seven.Slice(t * 24, 24);
            double sum = 0;
            for (int i = 0; i < 8; i++)
            {
                result[offset + i] = v[i];
                sum += chart.Direction[i] * v[i];
            }
            result[offset + pivot] -= (float)(sum / chart.Direction[pivot]);
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < 8; i++)
                {
                    result[j * Width + i] -= result[offset + i] * v[8 + j] * v[16 + j];
                    result[offset + 16 + i] += (float)chart.Left[8 * i + j] * v[8 + j];
                    result[offset + 32 + i] += v[16 + j] * (float)chart.Right[8 * j + i];
                }
        }
        return result;
    }

    private static double SliceStarts(long visit, Random rng, int count, out float[] starts, out double score)
    {
        var chart = NewSlice(visit, rng);
        float[] seed = GC.AllocateUninitializedArray<float>(count * 168), costs = new float[count];
        double ms = CoreKernel(seed, chart.Target, costs, 0, 56, (uint)rng.Next(1, int.MaxValue));
        var top = LocalLeaders(costs, Math.Min(count, 128));
        if (top.Length == 0)
            throw new InvalidOperationException("No finite slice fit");
        score = costs[top[0]];
        starts = new float[top.Length * 15 * Width];
        for (int j = 0; j < top.Length; j++)
            FromSlice(chart, seed.AsSpan(168 * top[j], 168)).CopyTo(starts, j * 15 * Width);
        return ms;
    }
}
