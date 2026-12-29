internal static partial class RankGpu
{
    // Smooth the maximum of the 4096 products per term by a power mean.
    // Their Gibbs weights factor by leg. The 18-dimensional covariance then
    // needs just three small weighted sums per term.
    private static double[] JointPeakRotation(double[] input)
    {
        double best = LargestPeak(input);
        if (best < 63.8)
            return input;
        double[] current = input, trial = new double[input.Length];
        var weights = new double[input.Length];
        var term = new double[input.Length / 48];
        var mat = new double[18 * 18];
        var mean = new double[18];
        Span<double> local = stackalloc double[18];
        Span<double> combined = stackalloc double[18];
        Span<int> indices = stackalloc int[6];
        Span<double> values = stackalloc double[6];
        for (int power = 128; power <= 32768 && best >= 63.6; power *= 4)
        {
            for (int iter = 0; iter < 4; iter++)
            {
                double sum = 0;
                for (int t = 0; t < current.Length; t += 48)
                {
                    double peak = 1, prod = 1;
                    for (int a = t; a < t + 48; a += 16)
                    {
                        double m = 0, w = 0;
                        for (int j = a; j < a + 16; j++)
                            m = Math.Max(m, Math.Abs(current[j]));
                        if (!(m > 0))
                            return current;
                        peak *= m;
                        for (int j = a; j < a + 16; j++)
                        {
                            double v = Math.Abs(current[j]) / m;
                            if (v < .75)
                                v = 0;
                            else
                                for (int z = 1; z < power; z *= 2)
                                    v *= v;
                            w += weights[j] = v;
                        }
                        for (int j = a; j < a + 16; j++)
                            weights[j] /= w;
                        prod *= w;
                    }
                    double ratio = peak / best;
                    for (int z = 1; z < power; z *= 2)
                        ratio *= ratio;
                    sum += term[t / 48] = prod * ratio;
                }
                Array.Clear(mat);
                Array.Clear(mean);
                for (int t = 0; t < current.Length; t += 48)
                {
                    double prob = term[t / 48] / sum;
                    if (prob < 1e-14)
                        continue;
                    combined.Clear();
                    for (int leg = 0; leg < 3; leg++)
                    {
                        local.Clear();
                        int start = t + 16 * leg;
                        for (int i = 0; i < 16; i++)
                        {
                            double w = weights[start + i];
                            if (w < 1e-14)
                                continue;
                            int nz = 0;
                            for (int side = 0; side < 2; side++)
                            {
                                int axis = (leg + side) % 3, k = side == 0 ? i / 4 : i % 4;
                                for (int h = 0; h < 4; h++)
                                    if (h != k)
                                    {
                                        int lo = Math.Min(h, k), hi = Math.Max(h, k);
                                        indices[nz] = axis * 6 + lo * (7 - lo) / 2 + hi - lo - 1;
                                        int pos = start + i + (h - k) * (side == 0 ? 4 : 1);
                                        values[nz++] = (h < k ? 1 : -1) * current[pos] / current[start + i];
                                    }
                            }
                            for (int h = 0; h < 6; h++)
                            {
                                int a = indices[h];
                                double v = w * values[h];
                                local[a] += v;
                                for (int j = 0; j < 6; j++)
                                    mat[a * 18 + indices[j]] += prob * v * values[j];
                            }
                        }
                        for (int i = 0; i < 18; i++)
                        {
                            combined[i] += local[i];
                            for (int j = 0; j < 18; j++)
                                mat[18 * i + j] -= prob * local[i] * local[j];
                        }
                    }
                    for (int i = 0; i < 18; i++)
                    {
                        mean[i] += prob * combined[i];
                        for (int j = 0; j < 18; j++)
                            mat[18 * i + j] += prob * combined[i] * combined[j];
                    }
                }
                for (int i = 0; i < 18; i++)
                    for (int j = 0; j <= i; j++)
                    {
                        double v = power * (mat[18 * i + j] - mean[i] * mean[j]) + (i == j ? 6 : 0);
                        for (int k = 0; k < j; k++)
                            v -= mat[18 * i + k] * mat[18 * j + k];
                        if (i == j && !(v > 0))
                            return current;
                        mat[18 * i + j] = i == j ? 1 / Math.Sqrt(v) : v * mat[18 * j + j];
                    }
                for (int i = 0; i < 18; i++)
                {
                    for (int j = 0; j < i; j++)
                        mean[i] -= mat[18 * i + j] * mean[j];
                    mean[i] *= mat[18 * i + i];
                }
                double norm = 0;
                for (int i = 17; i >= 0; i--)
                {
                    for (int j = i + 1; j < 18; j++)
                        mean[i] -= mat[18 * j + i] * mean[j];
                    mean[i] *= mat[18 * i + i];
                    norm += mean[i] * mean[i];
                }
                bool moved = false;
                for (double f = Math.Min(1, .03 / Math.Sqrt(norm)); f >= .001; f *= .25)
                {
                    current.CopyTo(trial, 0);
                    for (int j = 0; j < 18; j++)
                    {
                        var (leg, a, b) = Planes[j];
                        RotateBasis(trial, leg, a, b, -mean[j] * f);
                    }
                    double peak = LargestPeak(trial);
                    if (!(peak < best - 1e-9))
                        continue;
                    best = peak;
                    moved = true;
                    (current, trial) = (trial, current == input ? new double[input.Length] : current);
                    break;
                }
                if (!moved)
                    break;
            }
        }
        return current;
    }
}
