internal static class RankGaugeFit
{
    // Coordinate minimizers of the squared leg energy on GL(4)^3.
    // Left multiplication by I+sEij is paired with right multiplication
    // by I-sEij on the preceding factor. Diagonal steps are reciprocal.
    internal static bool Balance(double[] f, int sweeps)
    {
        Span<double> n = stackalloc double[3];
        for (int pass = 0; pass <= sweeps; pass++)
        {
            for (int k = 0; k < f.Length; k += 48)
            {
                for (int a = 0; a < 3; a++)
                {
                    double sum = 0;
                    for (int i = k + a * 16; i < k + a * 16 + 16; i++)
                        sum += f[i] * f[i];
                    if (!(sum > 1e-24 && sum < 1e24))
                        return false;
                    n[a] = Math.Sqrt(sum);
                }
                double t = Math.Cbrt(n[0] * n[1] * n[2]);
                for (int i = 0; i < 48; i++)
                    f[k + i] *= t / n[i / 16];
            }
            if (pass == sweeps)
                break;
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        double x = 0, y = 0, h = 0;
                        int prev = 16 * ((a + 2) % 3);
                        for (int k = 0; k < f.Length; k += 48)
                            for (int l = 0; l < 4; l++)
                            {
                                int u = k + 16 * a + l, v = k + prev + l * 4;
                                x += f[u + 4 * j] * f[u + 4 * j];
                                y += f[v + i] * f[v + i];
                                h += f[u + 4 * j] * f[u + 4 * i] - f[v + i] * f[v + j];
                            }
                        if (x < 1e-20 || y < 1e-20)
                            continue;
                        double s = i == j ? Math.Sqrt(Math.Sqrt(y / x)) : -h / (x + y);
                        for (int k = 0; k < f.Length; k += 48)
                            for (int l = 0; l < 4; l++)
                            {
                                int u = k + 16 * a + l, v = k + prev + l * 4;
                                if (i == j)
                                {
                                    f[u + 4 * i] *= s;
                                    f[v + i] /= s;
                                }
                                else
                                {
                                    f[u + 4 * i] += s * f[u + 4 * j];
                                    f[v + j] -= s * f[v + i];
                                }
                            }
                    }
        }
        return true;
    }

    // Normalize the last two legs, then eliminate the first one via a
    // regularized Gram solve. All comparisons use the full tensor afterwards.
    internal static double Project(double[] f, double ridge, double[]? grad = null)
    {
        if (ridge <= 0)
            throw new ArgumentOutOfRangeException(nameof(ridge));
        int n = f.Length / 48;
        var gram = new double[n * n];
        for (int i = 0; i < f.Length; i += 48)
            for (int k = i + 16; k <= i + 32; k += 16)
            {
                double a = 0;
                for (int j = k; j < k + 16; j++)
                    a += f[j] * f[j];
                if (!(a > 1e-24))
                    return double.PositiveInfinity;
                a = Math.Sqrt(a);
                for (int j = k; j < k + 16; j++)
                    f[j] /= a;
            }
        for (int i = 0; i < n; i++)
        {
            int u = i * 48;
            for (int j = 0; j <= i; j++)
            {
                int v = j * 48;
                double x = 0, y = 0;
                for (int k = 16; k < 32; k++)
                {
                    x += f[u + k] * f[v + k];
                    y += f[u + k + 16] * f[v + k + 16];
                }
                double value = x * y + (i == j ? ridge : 0);
                for (int k = 0; k < j; k++)
                    value -= gram[i * n + k] * gram[j * n + k];
                gram[i * n + j] = i == j ? Math.Sqrt(value) : value / gram[j * n + j];
            }
            for (int l = 0; l < 16; l++)
            {
                double value = 0;
                for (int k = 0; k < 4; k++)
                    value += f[u + 16 + 4 * (l % 4) + k] * f[u + 32 + 4 * k + l / 4];
                for (int k = 0; k < i; k++)
                    value -= gram[i * n + k] * f[48 * k + l];
                f[u + l] = value / gram[i * n + i];
            }
        }
        double penalty = 0;
        for (int i = n - 1; i >= 0; i--)
            for (int l = 0; l < 16; l++)
            {
                double value = f[i * 48 + l];
                for (int k = i + 1; k < n; k++)
                    value -= gram[k * n + i] * f[k * 48 + l];
                f[i * 48 + l] = value /= gram[i * n + i];
                penalty += value * value;
            }
        double loss = 64 - ridge * penalty;
        if (grad != null)
            Array.Clear(grad);
        for (int u = 0; u < f.Length; u += 48)
        {
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        int a = u + 4 * i + j, b = u + 16 + 4 * j + k, c = u + 32 + 4 * k + i;
                        loss -= f[a] * f[b] * f[c];
                        if (grad != null)
                        {
                            grad[b] -= f[a] * f[c];
                            grad[c] -= f[a] * f[b];
                        }
                    }
            if (grad == null)
                continue;
            for (int v = 0; v < f.Length; v += 48)
            {
                double x = 0, y = 0, z = 0;
                for (int i = 0; i < 16; i++)
                {
                    x += f[u + i] * f[v + i];
                    y += f[u + 16 + i] * f[v + 16 + i];
                    z += f[u + 32 + i] * f[v + 32 + i];
                }
                for (int i = 0; i < 16; i++)
                {
                    grad[u + 16 + i] += x * z * f[v + 16 + i];
                    grad[u + 32 + i] += x * y * f[v + 32 + i];
                }
            }
            for (int k = u + 16; k <= u + 32; k += 16)
            {
                double dot = 0;
                for (int i = k; i < k + 16; i++)
                    dot += grad[i] * f[i];
                for (int i = k; i < k + 16; i++)
                    grad[i] = 2 * (grad[i] - dot * f[i]);
            }
        }
        return loss + ridge * penalty;
    }
    internal static double[] Trial(double[] source, double ridge, int sweeps = 0)
    {
        double[] f = source.ToArray(), g = new double[f.Length];
        if (!Balance(f, sweeps))
            return source;
        double value = Project(f, ridge, g);
        double step = 1 / Math.Max(1, Math.Sqrt(g.Sum(x => x * x)));
        for (int j = 0; j < 12; j++, step *= .25)
        {
            double[] y = new double[g.Length];
            for (int i = 0; i < g.Length; i++)
                y[i] = f[i] - step * g[i];
            if (Project(y, ridge) < value && Balance(y, 0))
                return y;
        }
        return Balance(f, 0) ? f : source;
    }
}
