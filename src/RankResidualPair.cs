internal static partial class RankGpu
{
    // Project the unit residual onto a 2 x 2 x 2 tensor. Compute the two
    // leading eigenvectors of each unfolding Gram matrix by Jacobi rotations.
    private static bool PairBasis(double[] r, int stride, double[,] basis, double minimum)
    {
        double[,] gram = new double[16, 16], vectors = new double[16, 16];
        for (int i = 0; i < 16; i++)
        {
            vectors[i, i] = 1;
            for (int j = 0; j <= i; j++)
            {
                double sum = 0;
                for (int k = 0; k < 4096; k += 16 * stride)
                    sum += Inner(r.AsSpan(k + i * stride, stride), r.AsSpan(k + j * stride, stride));
                gram[i, j] = gram[j, i] = sum;
            }
        }
        for (int pass = 0; pass < 20; pass++)
        {
            bool changed = false;
            for (int i = 0; i < 16; i++)
                for (int j = i + 1; j < 16; j++)
                {
                    if (Math.Abs(gram[i, j]) < 1e-14)
                        continue;
                    changed = true;
                    var (s, c) = Math.SinCos(.5 * Math.Atan2(2 * gram[i, j], gram[i, i] - gram[j, j]));
                    for (int k = 0; k < 16; k++)
                    {
                        (vectors[k, i], vectors[k, j]) = (c * vectors[k, i] + s * vectors[k, j], c * vectors[k, j] - s * vectors[k, i]);
                        (gram[i, k], gram[j, k]) = (c * gram[i, k] + s * gram[j, k], c * gram[j, k] - s * gram[i, k]);
                    }
                    for (int k = 0; k < 16; k++)
                        (gram[k, i], gram[k, j]) = (c * gram[k, i] + s * gram[k, j], c * gram[k, j] - s * gram[k, i]);
                }
            if (!changed)
                break;
        }
        var order = Enumerable.Range(0, 16).OrderByDescending(i => gram[i, i]).Take(2).ToArray();
        if (gram[order[0], order[0]] + gram[order[1], order[1]] <= minimum)
            return false;
        for (int j = 0; j < 16; j++)
            for (int i = 0; i < 2; i++)
                basis[i, j] = vectors[j, order[i]];
        return true;
    }

    private static ErrorShape JointPair(ErrorShape prior, double norm)
    {
        var r = prior.Direction;
        double[,] x = new double[2, 16], y = new double[2, 16], z = new double[2, 16];
        if (!PairBasis(r, 256, x, prior.Share) || !PairBasis(r, 16, y, prior.Share) ||
            !PairBasis(r, 1, z, prior.Share))
            return prior;
        Span<double> t = stackalloc double[8];
        t.Clear();
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 4096; j++)
                t[i] += r[j] * x[i >> 2, j >> 8] * y[(i >> 1) & 1, (j >> 4) & 15] * z[i & 1, j & 15];
        // det(A + u B). Two distinct real roots yield two rank-one slices.
        // Shift B by h A to avoid dividing by a singular slice determinant.
        double a = t[0] * t[3] - t[1] * t[2], c = t[4] * t[7] - t[5] * t[6];
        double b = t[0] * t[7] + t[3] * t[4] - t[1] * t[6] - t[2] * t[5];
        double delta = b * b - 4 * a * c;
        if (!(delta > 1e-15))
            return prior;
        int h = new[] { 0, 1, -1 }.MaxBy(k => Math.Abs(c + k * b + k * k * a));
        double u = c + h * b + h * h * a, v = b + 2 * h * a;
        double[] roots = [(-v + Math.Sqrt(delta)) / (2 * u), (-v - Math.Sqrt(delta)) / (2 * u)];
        double[] pair = new double[2 * Width];
        var left = (double[])r.Clone();
        for (int l = 0; l < 2; l++)
        {
            double[] m = new double[4];
            for (int k = 0; k < 4; k++)
                m[k] = (1 + h * roots[l]) * t[k] + roots[l] * t[k + 4];
            int pivot = Enumerable.Range(0, 4).MaxBy(k => Math.Abs(m[k]));
            if (!(Math.Abs(m[pivot]) > 1e-12))
                return prior;
            double alpha = roots[1 - l] / (roots[1 - l] - roots[l]), beta = -1 / (roots[1 - l] - roots[l]) - h * alpha;
            int offset = l * Width;
            for (int j = 0; j < 16; j++)
            {
                pair[offset + j] = alpha * x[0, j] + beta * x[1, j];
                pair[offset + 16 + j] = m[pivot % 2] * y[0, j] + m[2 + pivot % 2] * y[1, j];
                pair[offset + 32 + j] = (m[pivot & 2] * z[0, j] + m[(pivot & 2) + 1] * z[1, j]) / m[pivot];
            }
            AccumulateTerm(left, pair.AsSpan(offset, Width), -1);
            for (int j = 0; j < 16; j++)
                pair[offset + j] *= norm;
        }
        // Only credit the actual reconstruction in all 4,096 coordinates.
        double share = 1 - Inner(left, left);
        if (!(share > prior.Share + 1e-12))
            return prior;
        return prior with { Products = BalanceOrbit(pair), Share = share };
    }
}
