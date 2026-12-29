using static Tensor;

internal sealed class Admm
{
    private readonly int r;
    private readonly double[] x, z, u, gram, rhs;
    private readonly double[][] target;
    private readonly double rho, peak;
    internal double Primal { get; private set; }
    internal double Dual { get; private set; }
    internal int Clipped { get; private set; }
    internal double Bound { get; private set; }

    internal Admm(double[] start, double[] goal)
    {
        x = [.. start];
        z = [.. start];
        u = new double[x.Length];
        r = x.Length / 48;
        gram = new double[r * r];
        rhs = new double[16 * r];
        target = Pack(goal);
        peak = x.Max(Math.Abs);
        rho = Math.Max(.2, .05 * peak * peak);
    }

    // One Gauss-Seidel sweep on the augmented objective for X, fixing Z and U.
    // Each mode has 16 RHS and one positive definite r by r system.
    private void Sweep()
    {
        for (int m = 0; m < 3; m++)
        {
            int a = 16 * m, b = (a + 16) % 48, c = (a + 32) % 48;
            for (int i = 0; i < r; i++)
            {
                int p = i * 48;
                Project(target[m], x, p + b, p + c, rhs, 16 * i);
                for (int h = 0; h < 16; h++)
                    rhs[i * 16 + h] += rho * (z[p + a + h] - u[p + a + h]);
                for (int j = 0; j <= i; j++)
                {
                    int q = j * 48;
                    double s = Dot(x, p + b, x, q + b) * Dot(x, p + c, x, q + c);
                    for (int k = 0; k < j; k++)
                        s -= gram[i * r + k] * gram[j * r + k];
                    if (i == j)
                        gram[i * r + i] = Math.Sqrt(s + rho);
                    else
                    {
                        gram[i * r + j] = s / gram[j * r + j];
                        Add(rhs, 16 * i, -gram[i * r + j], rhs, 16 * j);
                    }
                }
                for (int h = 0; h < 16; h++)
                    rhs[i * 16 + h] /= gram[i * r + i];
            }
            for (int i = r - 1; i >= 0; i--)
            {
                for (int j = i + 1; j < r; j++)
                    Add(rhs, 16 * i, -gram[j * r + i], x, j * 48 + a);
                for (int h = 0; h < 16; h++)
                    x[i * 48 + a + h] = rhs[i * 16 + h] / gram[i * r + i];
            }
        }
    }

    internal double[] Step(double progress, bool shrink, bool box, bool gentle)
    {
        Sweep();
        Sweep();
        double lambda = gentle ? .00008 : .01;
        double threshold = shrink ? lambda * Math.Pow(1e-4, progress) / rho : 0;
        Bound = !box ? double.PositiveInfinity : gentle ? peak * (.997 + .025 * progress)
            : Math.Max(1.8 + .25 * progress, peak * (1 - .16 * progress));
        double p = 0, d = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double y = x[i] + u[i];
            double soft = Math.CopySign(Math.Max(0, Math.Abs(y) - threshold), y);
            if (Math.Abs(soft) > Bound)
                Clipped++;
            double next = Math.Clamp(soft, -Bound, Bound);
            d += (next - z[i]) * (next - z[i]);
            z[i] = next;
            u[i] += x[i] - next;
            p += (x[i] - next) * (x[i] - next);
        }
        Primal = Math.Sqrt(p);
        Dual = rho * Math.Sqrt(d);
        return z;
    }
}
