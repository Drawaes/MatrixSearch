using System.Numerics;
using System.Text.Json;

// z^2 = -1 - E*z. Set E once per batch.
readonly record struct Q(int A, int B = 0)
{
    public static int E;
    public static readonly Q One = new(1), Z = new(0, 1);
    public static Q operator +(Q x, Q y) => new(x.A + y.A, x.B + y.B);
    public static Q operator -(Q x) => new(-x.A, -x.B);
    public static Q operator *(Q x, Q y) =>
        new(x.A * y.A - x.B * y.B, x.A * y.B + x.B * y.A - E * x.B * y.B);
    public Q Conj => new(A - E * B, -B);
    public int Norm => A * A + B * B - E * A * B;
    public int Eval(int root, int prime) => ((A + B * root) % prime + prime) % prime;
}

sealed class Leg
{
    public readonly Q[] V;
    public readonly Q Pivot;
    public readonly int Mask, Weight;
    public readonly bool NonReal;
    public readonly Q Projection;
    public Leg(Q[] values)
    {
        V = values;
        for (int i = 0; i < 16; i++)
        {
            Q x = V[i];
            if (x == default)
                continue;
            if (Mask == 0)
                Pivot = x;
            Mask |= 1 << i;
            Weight += 32 + x.Norm;
            NonReal |= (Pivot.Conj * x).B != 0;
            Projection += x * new Q(17 + i * 93 + i * i * 43, 71 + i * 11 + i * i * i);
        }
    }

    public bool Parallel(Leg y)
    {
        if (Mask != y.Mask)
            return false;
        for (int m = Mask; m != 0; m &= m - 1)
        {
            int i = BitOperations.TrailingZeroCount(m);
            if (Pivot * y.V[i] != y.Pivot * V[i])
                return false;
        }
        return true;
    }

    // x + (n/d)y, restricted to the integer lattice and a norm ball
    public Leg? Add(Leg y, Q n, Q d)
    {
        Q f = n * d.Conj;
        int k = d.Norm;
        Span<Q> tmp = stackalloc Q[16];
        for (int i = 0; i < 16; i++)
        {
            Q u = f * y.V[i];
            if (u.A % k != 0 || u.B % k != 0)
                return null;
            Q v = V[i] + new Q(u.A / k, u.B / k);
            if (Math.Abs(v.A) > 24 || Math.Abs(v.B) > 24 || v.Norm > 256)
                return null;
            tmp[i] = v;
        }
        return new Leg(tmp.ToArray());
    }
}

static class Tensor
{
    public static Leg[][] Family(Q s)
    {
        using var f = JsonDocument.Parse(File.ReadAllText("results/upgrade-85/rational-48.json"));
        int[] Get(string name) => f.RootElement.GetProperty(name).Deserialize<int[]>()!;
        var a = Get("Minus");
        var b = Get("Constant");
        var c = Get("Plus");
        return Pack(Enumerable.Range(0, a.Length).Select(i => new Q(a[i]) * s.Conj + new Q(b[i]) + new Q(c[i]) * s));
    }

    public static Leg[][] Pack(IEnumerable<Q> v) =>
        v.Chunk(16).Select(x => new Leg(x)).Chunk(3).ToArray();

    public static Leg[][] School() => Pack(
        from i in Enumerable.Range(0, 4)
        from j in Enumerable.Range(0, 4)
        from k in Enumerable.Range(0, 4)
        from index in new[] { 4 * i + j, 4 * j + k, 4 * k + i }
        from u in Enumerable.Range(0, 16)
        select new Q(index == u ? 4 : 0));

    public static Leg[][] Square()
    {
        int[][] s = [
            [1,0,0,1, 1,0,0,1, 1,0,0,1],
            [0,0,1,1, 1,0,0,0, 0,1,0,-1],
            [1,0,0,0, 0,1,0,-1, 0,0,1,1],
            [0,0,0,1, -1,0,1,0, 1,1,0,0],
            [1,1,0,0, 0,0,0,1, -1,0,1,0],
            [-1,0,1,0, 1,1,0,0, 0,0,0,1],
            [0,1,0,-1, 0,0,1,1, 1,0,0,0]];
        return Pack(from a in s
                    from b in s
                    from m in new[] { 0, 4, 8 }
                    from i in Enumerable.Range(0, 4)
                    from j in Enumerable.Range(0, 4)
                    select new Q(4 * a[m + i / 2 * 2 + j / 2] * b[m + i % 2 * 2 + j % 2]));
    }

    // Independent verifier: expand in Z[X] before reducing powers 2 and 3.
    public static bool Check(Leg[][] t)
    {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    long a = 0, b = 0, c = 0, d = 0;
                    foreach (var term in t)
                    {
                        Q x = term[0].V[i], y = term[1].V[j], z = term[2].V[k];
                        a += x.A * y.A * z.A;
                        b += x.B * y.A * z.A + x.A * y.B * z.A + x.A * y.A * z.B;
                        c += x.B * y.B * z.A + x.A * y.B * z.B + x.B * y.A * z.B;
                        d += x.B * y.B * z.B;
                    }
                    int expected = i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 64 : 0;
                    if (a - c + Q.E * d != expected || b - Q.E * c + (Q.E - 1) * d != 0)
                        return false;
                }
        return true;
    }

    public static void Require(Leg[][] t)
    {
        if (t.Any(term => term.Any(x => x.Mask == 0)) || !Check(t))
            throw new InvalidDataException("Invalid factorization");
    }
    public static void Save(string path, Leg[][] t)
    {
        Require(t);
        var v = t.SelectMany(a => a.SelectMany(b => b.V)).ToArray();
        File.WriteAllText(path, JsonSerializer.Serialize(new
        {
            E = Q.E,
            Denominator = 4,
            rank = t.Length,
            a = v.Select(x => x.A),
            b = v.Select(x => x.B)
        }));
    }
}
