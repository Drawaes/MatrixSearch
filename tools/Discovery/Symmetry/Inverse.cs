partial class Model
{
    public double Penalty;
    public double Condition, LogDet, TensorError, IdentityError, GramGap;
    static void Axpy(Span<double> y, ReadOnlySpan<double> x, double a)
    {
        int i = 0;
        for (; i <= x.Length - 4; i += 4)
        {
            y[i] += a * x[i];
            y[i + 1] += a * x[i + 1];
            y[i + 2] += a * x[i + 2];
            y[i + 3] += a * x[i + 3];
        }
        for (; i < x.Length; i++)
            y[i] += a * x[i];
    }
    bool Invert()
    {
        double norm = 0, invNorm = 0;
        LogDet = 0;
        Array.Clear(dual);
        matrix.CopyTo(work, 0);
        for (int k = 0; k < sectors; k++)
        {
            int off = k * size;
            for (int i = 0; i < dim; i++)
                dual[off + i * dim + i] = 1;
            for (int j = 0; j < dim; j++)
            {
                int p = off + j * dim;
                int pivot = p;
                for (int i = p + dim; i < off + size; i += dim)
                    if (Math.Abs(work[i + j]) > Math.Abs(work[pivot + j]))
                        pivot = i;
                if (pivot != p)
                    for (int i = 0; i < dim; i++)
                    {
                        (work[p + i], work[pivot + i]) = (work[pivot + i], work[p + i]);
                        (dual[p + i], dual[pivot + i]) = (dual[pivot + i], dual[p + i]);
                    }
                double d = work[p + j];
                if (!(Math.Abs(d) > 1e-14))
                    return false;
                LogDet += Math.Log(Math.Abs(d));
                d = 1 / d;
                for (int i = 0; i < dim; i++)
                { work[p + i] *= d; dual[p + i] *= d; }
                for (int i = off; i < off + size; i += dim)
                    if (i != p)
                    {
                        double s = -work[i + j];
                        Axpy(work.AsSpan(i + j, dim - j), work.AsSpan(p + j, dim - j), s);
                        Axpy(dual.AsSpan(i, dim), dual.AsSpan(p, dim), s);
                    }
            }
            for (int i = 0; i < dim; i++)
            {
                double a = 0;
                for (int j = 0; j < dim; j++)
                {
                    int x = off + i * dim + j;
                    a += Math.Abs(matrix[x]);
                    int y = off + j * dim + i;
                    if (i < j)
                        (dual[x], dual[y]) = (dual[y], dual[x]);
                }
                norm = Math.Max(norm, a);
            }
        }
        // The stored dual is transposed. Its column sums give the inverse infinity norm.
        invNorm = 0;
        for (int i = 0; i < dual.Length; i += dim)
        {
            double b = 0;
            for (int j = 0; j < dim; j++)
                b += Math.Abs(dual[i / size * size + (i % size) / dim + j * dim]);
            invNorm = Math.Max(invNorm, b);

        }
        Condition = norm * invNorm;
        return true;
    }
    // Dominant left singular vector by symmetric cyclic Jacobi.
    static double Tail(ReadOnlySpan<double> x, Span<double> g, int m, int p)
    {
        Span<double> a = stackalloc double[m * m], q = stackalloc double[m * m], v = stackalloc double[p];
        q.Clear();
        v.Clear();
        double f = 0;
        for (int i = 0; i < m; i++)
        {
            q[i * m + i] = 1;
            for (int j = 0; j <= i; j++)
            {
                double z = 0;
                for (int k = 0; k < p; k++)
                    z += x[i * p + k] * x[j * p + k];
                a[i * m + j] = a[j * m + i] = z;
            }
            f += a[i * m + i];
        }
        for (int sweep = 0; sweep < 18; sweep++)
        {
            bool changed = false;
            for (int i = 0; i < m; i++)
                for (int j = i + 1; j < m; j++)
                {
                    int l = i * m, r = j * m;
                    double b = a[l + j];
                    if (Math.Abs(b) < f * 1e-15)
                        continue;
                    changed = true;
                    double z = (a[r + j] - a[l + i]) / (2 * b);
                    double t = Math.CopySign(1, z) / (Math.Abs(z) + Math.Sqrt(1 + z * z));
                    double c = 1 / Math.Sqrt(1 + t * t), s = t * c;
                    a[l + i] -= t * b;
                    a[r + j] += t * b;
                    a[l + j] = a[r + i] = 0;
                    for (int k = 0; k < m; k++)
                    {
                        double u = q[l + k], w = q[r + k];
                        q[l + k] = c * u - s * w;
                        q[r + k] = s * u + c * w;
                        if (k == i || k == j)
                            continue;
                        u = a[l + k];
                        w = a[r + k];
                        a[l + k] = a[k * m + i] = c * u - s * w;
                        a[r + k] = a[k * m + j] = s * u + c * w;
                    }
                }
            if (!changed)
                break;
        }
        int top = 0;
        for (int i = 1; i < m; i++)
            if (a[i * m + i] > a[top * m + top])
                top = i;
        for (int i = 0; i < m; i++)
            Axpy(v, x.Slice(i * p, p), q[top * m + i]);
        double tail = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < p; j++)
            {
                int b = i * p + j;
                g[b] = x[b] - q[top * m + i] * v[j];
                tail += g[b] * g[b];
            }
        tail /= f;
        for (int i = 0; i < g.Length; i++)
            g[i] = 2 * (g[i] - tail * x[i]) / f;
        return tail;
    }
    double Inverse(bool check)
    {
        if (!Invert())
            return double.PositiveInfinity;
        foreach (var (i, t, s) in unpack)
            packed[t] = dual[i] * s;
        double loss = 0;
        foreach (var b in blocks)
        {
            int m = b.Ch.Length * n, len = m * n * n;
            loss += b.M * Tail(packed.AsSpan(b.Base, len), dp.AsSpan(b.Base, len), m, n * n);
            for (int i = b.Base; i < b.Base + len; i++)
                dp[i] *= b.M;
        }

        foreach (var (i, t, s) in unpack)
            work[i] = dp[t] * s;
        Array.Clear(deriv);
        Span<double> z = stackalloc double[dim];
        for (int off = 0; off < matrix.Length; off += size)
            for (int i = off; i < off + size; i += dim)
            {
                z.Clear();
                for (int j = 0; j < dim; j++)
                    for (int l = 0; l < dim; l++)
                        z[j] -= dual[i + l] * work[off + j * dim + l];
                for (int j = 0; j < dim; j++)
                    Axpy(deriv.AsSpan(i, dim), dual.AsSpan(off + j * dim, dim), z[j]);
            }
        if (check)
            CheckExpandedInverse();
        if (Penalty > 0)
            Axpy(deriv, dual, -Penalty);
        return loss - Penalty * LogDet;
    }
}



