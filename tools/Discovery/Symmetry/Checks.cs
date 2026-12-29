partial class Model
{
    IEnumerable<(int t, int g, int j)> OrbitRows()
    {
        for (int t = 0; t < blocks.Count; t++)
        {
            var b = blocks[t];
            for (int i = 0; i < b.M; i++)
                for (int j = 0; j < b.Ch.Length; j++)
                    yield return (t, b.M == 2 && b.H == 1 ? i * 2 : i, j);
        }
    }
    // Direct coefficient contraction from the projected column factors, including
    // all orbit mates. Check the unprojected cut separately against the identity.
    void CheckExpandedInverse()
    {
        int N = n * n * n;
        double[] approx = new double[N * N], exact = new double[N * N];
        foreach (var (t, g, j) in OrbitRows())
        {
            var z = blocks[t];
            int m = n * z.Ch.Length, len = m * n * n;
            double f = 0;
            for (int i = z.Base; i < z.Base + len; i++)
                f += packed[i] * packed[i];
            double e = Tail(packed.AsSpan(z.Base, len), dp.AsSpan(z.Base, len), m, n * n);
            for (int a = 0; a < n; a++)
                for (int b = 0; b < n; b++)
                    for (int c = 0; c < n; c++)
                    {
                        int i = z.Base + ((j * n + a) * n + b) * n + c;
                        double x = packed[i], y = (1 - e) * x - f * dp[i] / 2;

                        for (int l = 0; l < n; l++)
                            for (int r = 0; r < n; r++)
                                for (int s = 0; s < n; s++)
                                {
                                    double q = val[z.V[j * n + r]] * val[z.C[s * n + l]] * Sign(g, a ^ b ^ c ^ l ^ r ^ s);
                                    int dst = ((((a * n + b) * n + c) * n + l) * n + r) * n + s;
                                    approx[dst] += y * q;
                                    exact[dst] += x * q;
                                }
                    }
        }
        IdentityError = TensorError = 0;
        for (int i = 0; i < exact.Length; i++)
        {
            double d = i % (N + 1) == 0 ? 1 : 0;
            IdentityError = Math.Max(IdentityError, Math.Abs(exact[i] - d));
            TensorError += Math.Pow(approx[i] - d, 2);
        }
        TensorError = Math.Sqrt(TensorError / N);
    }
    void CheckExpandedGram(double loss)
    {
        var list = OrbitRows().ToArray();
        double[,] v = new double[60, 64], pi = new double[60, 60];
        for (int i = 0; i < 60; i++)
        {
            var (t, g, j) = list[i];
            var z = blocks[t];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++)
                    for (int c = 0; c < 4; c++)
                        v[i, 16 * a + 4 * b + c] = Sign(g, a ^ b ^ c) * val[z.V[4 * j + b]] * val[z.C[4 * c + a]];
            for (int r = 0; r < 60; r++)
            {
                var (u, h, l) = list[r];
                for (int k = 0; k < 4; k++)
                {
                    int x = rows[k, t, j], y = rows[k ^ shift, u, l];
                    if (x >= 0 && y >= 0)
                        pi[i, r] += Sign(g, k) * Sign(h, k ^ shift) * target[size * k + x * dim + y] / Math.Sqrt(z.M * blocks[u].M);
                }
            }
        }
        double sum = 0;
        for (int i = 0; i < 60; i++)
            for (int r = 0; r < 60; r++)
            {
                double d = -pi[i, r];
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        for (int c = 0; c < 4; c++)
                            d += v[i, 16 * a + 4 * b + c] * Twist(c) * v[r, 16 * b + 4 * a + (c ^ shift)];
                sum += d * d;
            }
        GramGap = Math.Abs(sum - loss) / (1 + sum);
        if (GramGap > 1e-10)
            throw new Exception("Gram expansion mismatch");
        // U^T = Pi^-1 Vhat J (I x S x I). Check the rank-one reshapes and
        // contract the actual A,B,C recovered from each block with the fixed term.
        double[,] dualRows = new double[60, 64];
        for (int i = 0; i < 60; i++)
        {
            int count = 0;
            for (int r = 0; r < 60; r++)
                if (Math.Abs(pi[i, r]) > 1e-10)
                {
                    count++;
                    for (int a = 0; a < 4; a++)
                        for (int b = 0; b < 4; b++)
                            for (int c = 0; c < 4; c++)
                                dualRows[i, 16 * a + 4 * b + c] = Twist(b) * Twist(c) * v[r, 16 * (b ^ shift) + 4 * a + (c ^ shift)] / pi[i, r];
                }
            if (count != 1)
                throw new Exception("nonmonomial target");
        }
        for (int first = 0; first < 60;)
        {
            int end = first + blocks[list[first].t].Ch.Length;
            int row = first, col = 0;
            for (int j = first; j < end; j++)
                for (int k = 0; k < 64; k++)
                    if (Math.Abs(dualRows[j, k]) > Math.Abs(dualRows[row, col]))
                    { row = j; col = k; }
            for (int j = first; j < end; j++)
                for (int k = 0; k < 64; k++)
                {
                    double u = dualRows[j, k] * dualRows[row, col];
                    double w = dualRows[j, k / 16 * 16 + col % 16] * dualRows[row, col / 16 * 16 + k % 16];
                    if (Math.Abs(u - w) > 1e-10 * (1 + Math.Abs(u)))
                        throw new Exception("Gram dual reshape");
                }
            first = end;
        }
        TensorError = 0;
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
                for (int c = 0; c < 4; c++)
                    for (int l = 0; l < 4; l++)
                        for (int r = 0; r < 4; r++)
                            for (int s = 0; s < 4; s++)
                            {
                                double d = a == r && b == c && l == s ? 1 : 0;
                                if (a == l && b == r && c == s)
                                    d--;
                                for (int i = 0; i < 60; i++)
                                    d += dualRows[i, 16 * a + 4 * b + c] * Twist(r) * v[i, 16 * l + 4 * (r ^ shift) + s];
                                TensorError += d * d;
                            }
        TensorError = Math.Sqrt(TensorError / 64);
    }
}

