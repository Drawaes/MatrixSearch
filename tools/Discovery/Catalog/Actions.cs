// Matrices act on column vectors of coefficients. The output of a
// bilinear product has coefficient W[k,i] in the trace convention.
internal sealed partial class Group
{
    internal static readonly int[] Target = MakeTarget();

    static int[] MakeTarget()
    {
        int[] t = new int[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    t[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
        return t;
    }

    static int[,] Unit(int n)
    {
        var a = new int[n, n];
        for (int i = 0; i < n; i++)
            a[i, i] = 1;
        return a;
    }

    static int[,] Mul(int[,] a, int[,] b)
    {
        int n = a.GetLength(0);
        var c = new int[n, n];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < n; k++)
                if (a[i, k] != 0)
                    for (int j = 0; j < n; j++)
                        c[i, j] += a[i, k] * b[k, j];
        return c;
    }

    static int[,] Pow(int[,] a, int n)
    {
        var b = Unit(a.GetLength(0));
        while (n-- > 0)
            b = Mul(b, a);
        return b;
    }

    static int Trace(int[,] a) => Enumerable.Range(0, a.GetLength(0)).Sum(i => a[i, i]);

    // Signed one-based column images.
    static int[,] Perm(params int[] p)
    {
        var a = new int[4, 4];
        for (int i = 0; i < 4; i++)
            a[Math.Abs(p[i]) - 1, i] = Math.Sign(p[i]);
        return a;
    }

    static int[,] Sandwich(int[,] a, int[,] b, int[,] c)
    {
        var m = new int[48, 48];
        int[][,] u = [a, b, c];
        for (int l = 0; l < 3; l++)
        {
            var left = u[l];
            var right = Pow(u[(l + 1) % 3], 59); // Vertex orders divide 60.
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int x = 0; x < 4; x++)
                        for (int y = 0; y < 4; y++)
                            m[16 * l + 4 * i + j, 16 * l + 4 * x + y] = left[i, x] * right[y, j];
        }
        return m;
    }

    static int[,] Diag(int[,] a) => Sandwich(a, a, a);

    internal static IEnumerable<Group> All()
    {
        var cycle = new int[48, 48];
        var flip = new int[48, 48];
        for (int i = 0; i < 48; i++)
        {
            cycle[(i + 16) % 48, i] = 1;
            flip[(3 - i / 16) % 3 * 16 + i % 4 * 4 + i % 16 / 4, i] = 1;
        }
        var fifth = new int[,] { { 0, 0, 0, -1 }, { 1, 0, 0, -1 }, { 0, 1, 0, -1 }, { 0, 0, 1, -1 } };
        var f = Diag(fifth);
        var r = Diag(Perm(2, 3, 4, 1));
        var t = Diag(Perm(2, 3, 1, 4));
        var reflect = Diag(Perm(4, 3, 2, 1));
        var j = Perm(2, -1, 3, 4);
        var id = Unit(4);
        var q = Sandwich(j, Pow(j, 3), id);
        var s = Mul(Sandwich(id, Pow(j, 2), id), flip);
        var split = Mul(Diag(Perm(1, -2, -3, 4)), flip);
        var skew = Mul(Diag(Perm(-3, -4, 1, 2)), flip);
        yield return new("C5", 5, f);
        yield return new("C15", 15, Mul(f, cycle));
        yield return new("D5", 10, f, reflect);
        yield return new("A4", 12, t, Diag(Perm(2, 1, 4, 3)));
        yield return new("S4", 24, r, Diag(Perm(2, 1, 3, 4)));
        yield return new("Q8", 8, q, s);
        yield return new("D4", 8, r, Diag(Perm(1, 4, 3, 2)));
        yield return new("Z2^3", 8, Diag(Perm(-1, 2, 3, 4)), Diag(Perm(1, -2, 3, 4)), Diag(Perm(1, 2, -3, 4)));
        yield return new("Split", 2, split);
        yield return new("Skew", 2, skew);
        yield return new("SplitS3", 6, cycle, split);
        yield return new("SkewS3", 6, cycle, skew);
        yield return new("Cycle", 3, cycle);
        yield return new("Free", 1);
    }

    internal readonly string Name;
    readonly List<int[,]> actions = [Unit(48)];
    readonly List<string> words = ["e"];
    readonly int[,] products;
    readonly int[] inverses;
    readonly int[][,] generators;
    internal int Order => actions.Count;
    internal readonly int Equations;

    static string Key(int[,] a)
    {
        var chars = new char[a.Length];
        int i = 0;
        foreach (int x in a)
            chars[i++] = (char)(x + 100);
        return new(chars);
    }

    static int[] Apply(int[,] m, int[] v)
    {
        var w = new int[48];
        for (int i = 0; i < 48; i++)
            for (int j = 0; j < 48; j++)
                w[i] += m[i, j] * v[j];
        return w;
    }

    static long[] Tensor(int[] v)
    {
        var p = new long[4096];
        for (int i = 0; i < 4096; i++)
            p[i] = (long)v[i / 256] * v[16 + i / 16 % 16] * v[32 + i % 16];
        return p;
    }

    // Expand transformed schoolbook products, without assuming trace invariance.
    static void Verify(int[,] m)
    {
        long[] sum = new long[4096];
        for (int k = 0; k < 4096; k++)
        {
            if (Target[k] == 0)
                continue;
            int[] v = new int[48];
            v[k / 256] = v[16 + k / 16 % 16] = v[32 + k % 16] = 1;
            var p = Tensor(Apply(m, v));
            for (int i = 0; i < sum.Length; i++)
                sum[i] += p[i];
        }
        if (!sum.Select(x => (int)x).SequenceEqual(Target))
            throw new Exception("Target");
    }

    static int Source(int[,] m, int leg)
        => Enumerable.Range(0, 48).First(i => m[leg * 16, i] != 0) / 16;

    static int TensorTrace(int[,] m)
    {
        int result = 1;
        bool[] seen = new bool[3];
        for (int l = 0; l < 3; l++)
        {
            if (seen[l])
                continue;
            int a = l;
            var product = Unit(16);
            do
            {
                seen[a] = true;
                int b = Source(m, a);
                var block = new int[16, 16];
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        block[i, j] = m[a * 16 + i, b * 16 + j];
                product = Mul(product, block);
                a = b;
            } while (a != l);
            result *= Trace(product);
        }
        return result;
    }

    Group(string name, int expected, params int[][,] gens)
    {
        Name = name;
        generators = gens;
        var index = new Dictionary<string, int> { [Key(actions[0])] = 0 };
        for (int i = 0; i < Order; i++)
            for (int j = 0; j < gens.Length; j++)
            {
                var a = Mul(actions[i], gens[j]);
                if (!index.TryAdd(Key(a), Order))
                    continue;
                actions.Add(a);
                words.Add((i == 0 ? "" : words[i]) + (char)('a' + j));
                if (Order > expected)
                    throw new Exception(name);
            }
        if (Order != expected)
            throw new Exception(name);
        products = new int[Order, Order];
        inverses = new int[Order];
        var rng = new Random(126);
        var probe = Enumerable.Range(0, 48).Select(_ => rng.Next(-31, 32)).ToArray();
        List<long[]> images = [];
        for (int i = 0; i < Order; i++)
        {
            Verify(actions[i]);
            var p = Tensor(Apply(actions[i], probe));
            if (images.Any(q => q.SequenceEqual(p)))
                throw new Exception("Projective kernel");
            images.Add(p);
            for (int j = 0; j < Order; j++)
            {
                products[i, j] = index[Key(Mul(actions[i], actions[j]))];
                if (products[i, j] == 0)
                    inverses[i] = j;
            }
        }
        if (name == "Q8" && (products[1, 1] != products[2, 2] || products[1, 1] == 0 ||
            products[products[2, 1], inverses[2]] != inverses[1]))
            throw new Exception("Q8 relations");
        int trace = actions.Sum(TensorTrace);
        if (trace % Order != 0)
            throw new Exception("Reynolds trace");
        Equations = trace / Order;
    }
}

