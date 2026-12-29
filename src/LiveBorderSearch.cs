using System.Numerics;

internal static partial class LiveBorder
{
    internal static Fit Search(double[] source, Fit? prior, int seed, int sweeps = 12, int degree = 1)
    {
        if (degree is < 1 or > 3)
            throw new ArgumentOutOfRangeException(nameof(degree));
        if (sweeps < 0)
            throw new ArgumentOutOfRangeException(nameof(sweeps));
        int rank = source.Length / 48, stride = 48 * (degree + 1);
        if (rank is < 1 or > 64 || source.Length != rank * 48 || !source.All(double.IsFinite))
            throw new ArgumentException("Expected finite 4x4 factor triples", nameof(source));
        if (prior != null && (prior.Degree != degree || prior.Coefficients.Length != rank * stride ||
            !prior.Coefficients.All(double.IsFinite)))
            throw new ArgumentException("Polynomial rank or degree mismatch", nameof(prior));

        var rng = new Random(seed);
        double[] x = prior == null ? Start(source, degree, rng, (seed & 1) == 0) : (double[])prior.Coefficients.Clone();
        if (!Balance(x, degree))
            throw new ArithmeticException("Non-finite polynomial gauge");
        var score = MeasureBalanced(x, degree);
        if (!double.IsFinite(score.Loss))
            throw new ArithmeticException("Non-finite polynomial objective");
        double[] best = (double[])x.Clone();
        int n = rank * (degree + 1);
        double[] gram = new double[n * n], rhs = new double[16 * n];
        // New orders can be almost unconstrained near regular embeddings.
        // Damp the first steps, then relax as the fit improves.
        double trust = 1e-3;
        for (int sweep = 0; sweep < sweeps && score.Loss > 0; sweep++)
        {
            int first = rng.Next(3);
            bool valid = true;
            for (int j = 0; j < 3; j++)
            {
                int axis = (first + j) % 3;
                if (!Solve(x, rank, degree, axis, trust, gram, rhs))
                {
                    valid = false;
                    break;
                }
            }
            if (!valid || !Balance(x, degree))
                break;
            var candidate = MeasureBalanced(x, degree);
            if (!double.IsFinite(candidate.Loss))
                break;
            if (candidate.Loss < score.Loss)
            {
                score = candidate;
                x.CopyTo(best, 0);
                trust = Math.Max(1e-8, trust * .6);
            }
            else
            {
                best.CopyTo(x, 0);
                trust = Math.Min(1, trust * 4);
            }
        }
        if (prior != null && score.Loss >= prior.Loss)
            return prior;
        var fit = new Fit(best, score.Errors[0], score.Errors[1]) { Degree = degree };
        Scores.Add(fit, score);
        return fit;
    }

    private static double[] Start(double[] source, int d, Random rng, bool tangent)
    {
        int stride = 48 * (d + 1), rank = source.Length / 48;
        var x = new double[source.Length * (d + 1)];
        for (int t = 0; t < source.Length / 48; t++)
        {
            int at = stride * t;
            Array.Copy(source, 48 * t, x, at, 32);
            Array.Copy(source, 48 * t + 32, x, at + 48 * d + 32, 16);
        }
        // Preserve an already exact regular embedding. Otherwise activate
        // every order so that ALS can leave the ordinary finite-factor family.
        if (Errors(x, d)[d] == 0)
            return x;
        if (!Balance(x, d))
            throw new ArithmeticException("Non-finite source gauge");
        if (tangent)
            SeedDifference(x, rank, d);
        for (int t = 0; t < rank; t++)
            for (int j = 32; j < stride - 16; j++)
                x[stride * t + j] += .002 * (rng.NextDouble() - .5);
        return x;
    }

    // Replace a near-cancelling pair by a centered difference. Its constant
    // vanishes, its evaluation at 1 preserves both terms, and the only
    // discrepancy at order d is cubic in the three leg differences.
    private static void SeedDifference(double[] x, int rank, int d)
    {
        int stride = 48 * (d + 1);
        int Leg(int t, int a) => stride * t + a + (a == 32 ? 48 * d : 0);
        int left = -1, right = -1;
        double best = -.7;
        for (int t = 0; t < rank; t++)
            for (int s = 0; s < t; s++)
            {
                double cosine = 1;
                for (int a = 0; a < 48; a += 16)
                {
                    int i = Leg(t, a), j = Leg(s, a);
                    double norm = Math.Sqrt(Dot(x, i, i, 16) * Dot(x, j, j, 16));
                    if (norm == 0)
                    {
                        cosine = 0;
                        break;
                    }
                    cosine *= Dot(x, i, j, 16) / norm;
                }
                if (cosine < best)
                    (best, left, right) = (cosine, t, s);
            }
        if (left < 0)
            return;
        for (int a = 0; a < 48; a += 16)
        {
            int i = Leg(left, a), j = Leg(right, a);
            int align = Math.Sign(Dot(x, i, j, 16)), sign = a == 32 ? -1 : 1;
            for (int p = 0; p < 16; p++)
            {
                double u = x[i + p], v = align * x[j + p];
                int l = left * stride + a + p, r = right * stride + a + p;
                x[l] = .5 * (u + v);
                x[r] = sign * x[l];
                x[l + 48 * d] = .5 * (u - v);
                x[r + 48 * d] = -sign * x[l + 48 * d];
            }
        }
    }

    // Column (t,h) of one leg's linear subproblem is the convolution of
    // the other two legs, shifted by h. Compute its Gram matrix through
    // <b tensor c, f tensor g> = <b,f><c,g>, avoiding a tall design matrix.
    private static bool Solve(double[] x, int rank, int d, int axis, double trust, double[] gram, double[] rhs)
    {
        int m = d + 1, n = rank * m, stride = 48 * m, width = 2 * d + 1;
        int left = 16 * ((axis + 1) % 3), right = 16 * ((axis + 2) % 3);
        Span<double> ab = stackalloc double[16], cd = stackalloc double[16];
        Span<double> pair = stackalloc double[49];
        for (int t = 0; t < rank; t++)
        {
            int b = stride * t + left, c = stride * t + right;
            for (int s = 0; s <= t; s++)
            {
                int f = stride * s + left, g = stride * s + right;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < m; j++)
                    {
                        ab[i * m + j] = Dot(x, b + 48 * i, f + 48 * j, 16);
                        cd[i * m + j] = Dot(x, c + 48 * i, g + 48 * j, 16);
                    }
                pair.Clear();
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < m; j++)
                        for (int p = 0; p < m; p++)
                            for (int q = 0; q < m; q++)
                                pair[(i + p) * width + j + q] += ab[i * m + j] * cd[p * m + q];

                for (int h = 0; h < m; h++)
                    for (int l = 0; l < m; l++)
                    {
                        double v = 0;
                        int end = Math.Min(h, l) + width;
                        for (int k = Math.Max(h, l); k < end; k++)
                            v += Weight(k, d) * pair[(k - h) * width + k - l];
                        gram[(m * t + h) * n + m * s + l] = v;
                    }
            }

            // Only order d has a nonzero target. For matrix unit (i,j),
            // the other two trace coordinates are (j,k) and (k,i).
            double energy = Norm2(x, b, d) * Norm2(x, c, d);
            for (int h = 0; h < m; h++)
            {
                int row = m * t + h;
                int diag = row * n + row;
                double damping = trust * Math.Max(1, gram[diag]);
                gram[diag] += EnergyWeight * energy + damping;
                for (int a = 0; a < 16; a++)
                {
                    double sum = damping * x[stride * t + 48 * h + 16 * axis + a];
                    for (int i = 0; i <= d - h; i++)
                        for (int k = 0; k < 4; k++)
                            sum += x[b + 48 * i + 4 * (a % 4) + k] * x[c + 48 * (d - h - i) + 4 * k + a / 4];
                    rhs[16 * row + a] = sum;
                }
            }
        }

        // In-place Cholesky. Each call overwrites the whole lower triangle.
        // A failed pivot discards the current sweep, preserving the best fit.
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double v = gram[i * n + j] - Dot(gram, i * n, j * n, j);
                if (i == j && !(v > 0 && double.IsFinite(v)))
                    return false;
                gram[i * n + j] = i == j ? Math.Sqrt(v) : v / gram[j * n + j];
            }
            for (int a = 0; a < 16; a++)
            {
                double v = rhs[16 * i + a];
                for (int j = 0; j < i; j++)
                    v -= gram[i * n + j] * rhs[16 * j + a];
                rhs[16 * i + a] = v / gram[i * n + i];
            }
        }
        for (int i = n - 1; i >= 0; i--)
            for (int a = 0; a < 16; a++)
            {
                double v = rhs[16 * i + a];
                for (int j = i + 1; j < n; j++)
                    v -= gram[j * n + i] * rhs[16 * j + a];
                x[48 * i + 16 * axis + a] = rhs[16 * i + a] = v / gram[i * n + i];
            }
        return true;
    }

    private static double Dot(double[] data, int a, int b, int length)
    {
        var sum = Vector<double>.Zero;
        int i = 0;
        for (; i <= length - Vector<double>.Count; i += Vector<double>.Count)
            sum += new Vector<double>(data, a + i) * new Vector<double>(data, b + i);
        double v = Vector.Sum(sum);
        for (; i < length; i++)
            v += data[a + i] * data[b + i];
        return v;
    }
}
