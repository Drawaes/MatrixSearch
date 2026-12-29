using System.Numerics;

partial class Model
{
    // Reverse-mode graph for the small generators. Matrix operations have custom adjoints.
    readonly List<(int a, int b, char op)> ops = [];
    readonly List<double> init = [];
    readonly List<int> inputs = [];
    double[] val = [], adj = [];
    int Node(double x, int a = 0, int b = 0, char op = ' ')
    {
        ops.Add((a, b, op));
        init.Add(x);
        return init.Count - 1;
    }
    int Param(double x) { inputs.Add(init.Count); return Node(x); }
    int Mul(int a, int b) => a == 0 || b == 0 ? 0 : Node(0, a, b, '*');
    int Add(int a, int b) => a == 0 ? b : b == 0 ? a : Node(0, a, b, '+');
    int Neg(int a) => Mul(2, a);
    int Div(int a, int b) => a == 0 ? 0 : Node(0, a, b, '/');
    void Forward(double[] x)
    {
        adj.AsSpan().Clear();
        for (int i = 0; i < x.Length; i++)
            val[inputs[i]] = x[i];
        for (int i = 0; i < ops.Count; i++)
        {
            var (a, b, op) = ops[i];
            val[i] = op switch { '+' => val[a] + val[b], '*' => val[a] * val[b], '/' => val[a] / val[b], 's' => Math.Sqrt(val[a]), _ => val[i] };
        }
    }
    void Back(double[] grad)
    {
        for (int i = ops.Count - 1; i >= 0; i--)
        {
            var (a, b, op) = ops[i];
            double d = adj[i];
            switch (op)
            {
                case '+':
                    adj[a] += d;
                    adj[b] += d;
                    break;
                case '*':
                    adj[a] += val[b] * d;
                    adj[b] += val[a] * d;
                    break;
                case '/':
                    adj[a] += d / val[b];
                    adj[b] -= d * val[i] / val[b];
                    break;
                case 's':
                    adj[a] += d / (2 * val[i]);
                    break;
            }
        }
        for (int i = 0; i < grad.Length; i++)
            grad[i] = adj[inputs[i]];
    }
    public double[] Start => inputs.Select(i => init[i]).ToArray();
    public static int Sign(int g, int k) => 1 - 2 * ((int)BitOperations.PopCount((uint)(g & k)) & 1);
    int Twist(int i) => shift == 0 ? 1 : Sign(3, i);
    sealed record Block(int M, int[] Ch, int[] V, int[] C, int Base, int H);
    readonly List<Block> blocks = [];
    readonly List<(int i, int v, int c, double scale)> entries = [];
    readonly List<(int i, int t, double scale)> unpack = [];
    readonly List<(int l, int r, int g, double[] H)> pairs = [];
    readonly Random rng;
    readonly int n, dim, sectors, shift, size;
    readonly bool gram;
    int total;
    public readonly string Mode;
    double Rand() => 2 * rng.NextDouble() - 1;
    void BlockAdd(int m, int[] ch, int[] v, int[] c, int h = 2)
    {
        blocks.Add(new(m, ch, v, c, total, h));
        total += ch.Length * n * n * n;
    }
    void Raw(int r, int m, int h = 0, int first = 0)
    {
        int[] v = new int[r * n], c = new int[n * n], ch = new int[r];
        for (int j = 0; j < r; j++)
        {
            ch[j] = first + j;
            for (int a = 0; a < n; a++)
                if (m == sectors || (m == 1 ? a == ch[j] : Sign(h, a) == Sign(h, ch[j])))
                    v[j * n + a] = m == 1 && sectors > 1 ? 1 : Param(Rand());
            // Fix the row-basis gauge, so singular values are comparable across columns.
            for (int k = 0; k < j; k++)
            {
                int dot = 0;
                for (int a = 0; a < n; a++)
                    dot = Add(dot, Mul(v[k * n + a], v[j * n + a]));
                for (int a = 0; a < n; a++)
                    v[j * n + a] = Add(v[j * n + a], Neg(Mul(dot, v[k * n + a])));
            }
            Normalize(v, j * n, n);
        }
        for (int i = 0; i < c.Length; i++)
            if (m == sectors || (m == 1 ? i / n == i % n : Sign(h, i / n) == Sign(h, i % n)))
                c[i] = Param(Rand());
        Normalize(c, 0, c.Length);
        BlockAdd(m, ch, v, c);
    }
    void Normalize(int[] x, int j, int len)
    {
        int norm = 0;
        for (int i = j; i < j + len; i++)
            norm = Add(norm, Mul(x[i], x[i]));
        norm = Node(0, norm, 0, 's');
        for (int i = j; i < j + len; i++)
            x[i] = Div(x[i], norm);
    }
    // W=[I;X]R, C=S[-X^T;I]D, with pivot coordinates listed first.
    int Chart(int r, int m = 4, int h = 0, int parity = 1)
    {
        int[] p = h != 0 ? [0, 2, 1, 3] : Enumerable.Range(0, 4).OrderBy(_ => rng.Next()).ToArray();
        int[] w = new int[4 * r], c = new int[16], x = new int[4 * r], d = new int[16];
        for (int j = 0; j < r; j++)
        {
            x[4 * j + p[j]] = 1;
            for (int i = r; i < 4; i++)
                if (Sign(h, p[i]) == Sign(h, p[j]))
                    x[4 * j + p[i]] = Param(Rand());
        }
        for (int j = 0; j < r; j++)
            for (int t = 0; t < r; t++)
            {
                if (Sign(h, p[t]) != Sign(h, p[j]))
                    continue;
                int z = Param((j == t ? 1 : 0) + 0.2 * Rand());
                for (int i = 0; i < 4; i++)
                    w[4 * j + i] = Add(w[4 * j + i], Mul(x[4 * t + i], z));
            }
        if (Mode == "gramReal" && blocks.Count >= 2)
        {
            // Positive definiteness forces C W=0 on every swapped block.
            for (int i = r; i < 4; i++)
                for (int a = r; a < 4; a++)
                {
                    int z = Param(Rand() * 0.45);
                    for (int b = 0; b < 4; b++)
                        for (int l = 0; l < 4; l++)
                        {
                            int u = b < r ? Neg(x[4 * b + p[i]]) : b == i ? 1 : 0;
                            int v = l < r ? Neg(x[4 * l + p[a]]) : l == a ? 1 : 0;
                            int pos = p[b] * 4 + p[l];
                            d[pos] = Add(d[pos], Mul(z, Mul(u, v)));
                        }
                }
        }
        else
            for (int a = 0; a < 4; a++)
                for (int i = r; i < 4; i++)
                {
                    int b = p[i];
                    if (Sign(h, b ^ shift ^ a) != parity)
                        continue;
                    d[b * 4 + a] = Param(Rand() * 0.56);
                    for (int j = 0; j < r; j++)
                        d[p[j] * 4 + a] = Add(d[p[j] * 4 + a], Neg(Mul(x[4 * j + b], d[b * 4 + a])));
                }
        for (int i = 0; i < 16; i++)
            c[i] = Twist(i / 4) == 1 ? d[i ^ (4 * shift)] : Neg(d[i ^ (4 * shift)]);
        BlockAdd(m, p[..r].Select(b => b ^ (parity < 0 ? 2 : 0)).ToArray(), w, c);
        return blocks.Count - 1;
    }
    void GramPlan(bool negative)
    {
        double[] eye = [1, 0, 0, 1];
        int a = Chart(2, 2, 2, rng.Next(2) == 1 ? 1 : -1), b = Chart(2);
        if (shift == 0)
        {
            pairs.Add((a, a, 0, negative ? [-1, 0, 0, -1] : eye));
            pairs.Add((b, b, 0, eye));
        }
        else
        {
            pairs.Add((a, a, 1, [0, 1, -1, 0]));
            pairs.Add((b, b, 3, rng.Next(2) == 0 ? [1, 0, 0, -1] : eye));
        }
        if (Mode == "gramIntra")
        {
            for (int g = 1; g <= 2; g++)
            {
                int t = Chart(2);
                pairs.Add((t, t, g, [0, 1, -1, 0]));
            }
        }
        else
            pairs.Add((Chart(2), Chart(2), 0, eye));
        for (int i = 0; i < 4; i++)
            pairs.Add((Chart(1), Chart(1), 0, [1]));
    }
    readonly int[,] row = new int[64, 4];
    double[] matrix = [], target = [], work = [], dual = [], deriv = [], packed = [], dp = [];
    public Model(string mode, int seed)
    {
        Mode = mode;
        rng = new(seed);
        n = mode.StartsWith("two") ? 2 : 4;
        sectors = mode.StartsWith("red") || mode.StartsWith("gram") ? 4 : 1;
        gram = mode.StartsWith("gram");
        shift = mode is "gramIntra" or "gramB" or "gram49" ? 3 : 0;
        dim = n * n * n / sectors - (gram ? 1 : 0);
        size = dim * dim;
        Node(0);
        Node(1);
        Node(-1);
        switch (mode)
        {
            case "gram49":
            case "red49":
            case "full49":
            case "two7":
                Strassen();
                break;
            case "gramReal":
            case "gramIntra":
            case "gramA":
            case "gramB":
            case "gramNeg":
                GramPlan(mode == "gramNeg");
                break;
            case "red0":
                Raw(2, 1);
                Raw(1, 2, 2, 2);
                for (int i = 0; i < 11; i++)
                    Raw(i < 4 ? 2 : 1, 4);
                break;
            case "red4":
                Raw(4, 1);
                Raw(2, 2, 2, 1);
                for (int i = 0; i < 11; i++)
                    Raw(i < 3 ? 2 : 1, 4);
                break;
            case "two6":
                for (int i = 0; i < 6; i++)
                    Raw(i < 2 ? 2 : 1, 1);
                break;
            case "full0":
            case "full1":
            case "full4":
                int top = mode == "full0" ? 2 : mode == "full1" ? 3 : 4;
                for (int i = 0; i < 47; i++)
                    Raw(i == 0 ? top : i < 19 - top ? 2 : 1, 1);
                break;
            default:
                throw new ArgumentException(mode);
        }
        val = init.ToArray();
        adj = new double[val.Length];
        matrix = new double[size * sectors];
        target = new double[matrix.Length];
        work = new double[matrix.Length];
        dual = new double[matrix.Length];
        deriv = new double[matrix.Length];
        packed = new double[total];
        dp = new double[total];
        Index();
        if (gram)
            InitGram();
    }
    void Index()
    {
        for (int k = 0; k < sectors; k++)
        {
            int count = 0;
            for (int t = 0; t < blocks.Count; t++)
            {
                var z = blocks[t];
                for (int j = 0; j < z.Ch.Length; j++)
                {
                    if (sectors > 1 && (z.M == 1 && z.Ch[j] != k || z.M == 2 && Sign(z.H, z.Ch[j] ^ k) < 0))
                    { row[t, j] = -1; continue; }
                    row[t, j] = count;
                    int pos = k * size + (count++) * dim;
                    for (int a = 0; a < n; a++)
                        for (int b = 0; b < n; b++)
                            for (int c = 0; c < n; c++)
                            {
                                if (sectors > 1 && (a ^ b ^ c) != k)
                                    continue;
                                if (gram && a == (k ^ shift) && b == 0)
                                    continue;
                                entries.Add((pos, z.V[n * j + b], z.C[n * c + a], Math.Sqrt(z.M)));
                                unpack.Add((pos++, z.Base + ((j * n + a) * n + b) * n + c, 1 / Math.Sqrt(z.M)));
                            }
                }
            }
            if (count != dim)
                throw new Exception($"sector {k} has {count} rows");
            for (int t = 0; t < blocks.Count; t++)
                for (int j = 0; j < blocks[t].Ch.Length; j++)
                    rows[k, t, j] = row[t, j];
        }
    }
    readonly int[,,] rows = new int[4, 64, 4];
    void Fill(double[] x)
    {
        Forward(x);
        foreach (var (i, v, c, s) in entries)
            matrix[i] = s * val[v] * val[c];
    }
    public double Evaluate(double[] x, double[] grad, bool check = false)
    {
        Fill(x);
        double loss = gram ? Gram(check) : Inverse(check);
        foreach (var (i, v, c, s) in entries)
        {
            adj[v] += deriv[i] * s * val[c];
            adj[c] += deriv[i] * s * val[v];
        }
        Back(grad);
        return loss;
    }
}


