partial class Model
{
    // Representatives of Strassen's seven products modulo simultaneous index reversal,
    // conjugated into the sign basis. V columns and C may be scaled independently.
    static readonly double[][] Vec = [[1, 0, 0, 1], [1, 0], [1, 1], [1, 1]];
    static readonly double[][] Output = [[1, 0, 0, 1], [0, 0, 1, -1], [1, 0, -1, 0], [1, -1, -1, 1]];
    void Strassen()
    {
        for (int u = 0; u < (n == 4 ? 4 : 1); u++)
            for (int v = 0; v < 4; v++)
            {
                int r = (n == 4 ? Vec[u].Length / 2 : 1) * Vec[v].Length / 2;
                if (gram && r == 4)
                    continue;
                int h = (u == 0 ? 2 : 0) | (v == 0 ? 1 : 0);
                int m = n / r;
                for (int g = 0; g < (sectors == 1 ? n : 1); g++)
                {
                    if ((g & h) != 0)
                        continue;
                    int[] ch = new int[r], w = new int[n * r], c = new int[n * n];
                    double[] W = new double[w.Length], C = new double[c.Length];
                    for (int j = 0; j < r; j++)
                        for (int i = 0; i < n; i++)
                        {
                            int b = i ^ shift;
                            W[n * j + i] = Sign(g, b) * Twist(i) * Vec[v][2 * (j % (Vec[v].Length / 2)) + b % 2] *
                                  (n == 4 ? Vec[u][2 * (j / (Vec[v].Length / 2)) + b / 2] : 1);
                            if (W[n * j + i] != 0)
                                ch[j] = i;
                        }
                    for (int i = 0; i < n; i++)
                        for (int a = 0; a < n; a++)
                            C[i * n + a] = Sign(g, i ^ a) * Output[v][2 * (i % 2) + a % 2] * (n == 4 ? Output[u][2 * (i / 2) + a / 2] : 1);
                    if (gram)
                    {
                        // Pivot rows have disjoint supports for these Kronecker products.
                        int[] p = ch;
                        int[] X = new int[n * r], D = new int[16];
                        for (int j = 0; j < r; j++)
                        {
                            int z = Param(W[n * j + p[j]]);
                            for (int i = 0; i < n; i++)
                                if (((p[j] ^ i) & h) == 0)
                                {
                                    X[n * j + i] = i == p[j] ? 1 : Param(W[n * j + i] / W[n * j + p[j]]);
                                    w[n * j + i] = Mul(X[n * j + i], z);
                                }
                        }
                        for (int i = 0; i < 4; i++)
                            if (!p.Contains(i))
                                for (int a = 0; a < 4; a++)
                                {
                                    if (((i ^ shift ^ a) & h) != 0)
                                        continue;
                                    int y = D[i * 4 + a] = Param(Twist(i) * C[(i ^ shift) * 4 + a]);
                                    for (int j = 0; j < r; j++)
                                        D[p[j] * 4 + a] = Add(D[p[j] * 4 + a], Neg(Mul(X[4 * j + i], y)));
                                }
                        for (int i = 0; i < 16; i++)
                            c[i] = Twist(i / 4) == 1 ? D[i ^ 12] : Neg(D[i ^ 12]);
                    }
                    else
                    {
                        for (int i = 0; i < w.Length; i++)
                            if (sectors == 1 || ((i % n ^ ch[i / n]) & h) == 0)
                                w[i] = Param(W[i]);
                        for (int i = 0; i < c.Length; i++)
                            if (sectors == 1 || ((i / n ^ i % n) & h) == 0)
                                c[i] = Param(C[i]);
                    }
                    BlockAdd(sectors == 1 ? 1 : m, ch, w, c, h);
                }
            }
    }
    // E_k reconstructs the omitted coordinate (a=k xor d,b=0) by W^T S C=0.
    // Store E_k J E_(k xor d)^T as signed entries.
    readonly List<(int k, int i, int j, int s)> form = [];
    static IEnumerable<(int col, int sign)> Expand(int k, int d, int a, int b)
    {
        int drop = 4 * (k ^ d), x = 4 * a + b;
        if (x == drop)
        {
            for (int y = 1; y < 4; y++)
                yield return (drop + y - 1, d == 0 ? -1 : -Sign(3, y));
        }
        else
            yield return (x > drop ? x - 1 : x, 1);
    }
    void InitGram()
    {
        for (int k = 0; k < 4; k++)
        {
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++)
                    foreach (var (i, s) in Expand(k, shift, a, b))
                        foreach (var (j, t) in Expand(k ^ shift, shift, b, a))
                            form.Add((k, i, j, s * t * Twist(k ^ a ^ b)));
            foreach (var (l, r, g, h) in pairs)
                for (int i = 0; i < blocks[l].Ch.Length; i++)
                    for (int j = 0; j < blocks[r].Ch.Length; j++)
                    {
                        int x = rows[k, l, i], y = rows[k ^ shift, r, j];
                        if (x < 0 || y < 0)
                            continue;
                        double z = Sign(k ^ shift, g) * h[i * blocks[r].Ch.Length + j];
                        target[k * size + x * dim + y] = target[(k ^ shift) * size + y * dim + x] = z;
                    }
        }
        if (Mode == "gram49")
        {
            Fill(Start);
            Gram(false);
            // Determine the paired row scales from the exact dyadic control.
            for (int i = 0; i < target.Length; i++)
            {
                target[i] = Math.Round(work[i]);
                if (Math.Abs(target[i] - work[i]) > 1e-9)
                    throw new Exception("control scale");
            }
        }
        for (int i = 0; i < target.Length; i += dim)
            if (target.AsSpan(i, dim).Count(0.0) != dim - 1)
                throw new Exception($"pairing {i}");
    }
    double Gram(bool check)
    {
        Array.Clear(dual);
        foreach (var (k, i, j, s) in form)
            for (int a = k * size; a < (k + 1) * size; a += dim)
                dual[a + j] += s * matrix[a + i];
        double loss = 0;
        Array.Clear(deriv);
        for (int k = 0; k < 4; k++)
            for (int a = k * size; a < (k + 1) * size; a += dim)
                for (int b = (k ^ shift) * size; b < ((k ^ shift) + 1) * size; b += dim)
                {
                    double e = 0;
                    for (int i = 0; i < dim; i++)
                        e += dual[a + i] * matrix[b + i];
                    int idx = a + (b % size) / dim;
                    e = work[idx] = e - target[idx];
                    loss += e * e;
                    for (int i = 0; i < dim; i++)
                        deriv[b + i] += 4 * e * dual[a + i];
                }
        if (check)
            CheckExpandedGram(loss);
        return loss;
    }
}
