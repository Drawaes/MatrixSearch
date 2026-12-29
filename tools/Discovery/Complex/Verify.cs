using System.Numerics;

static class Verify
{
    // Independent scalar contraction for every endpoint, deriving the expected
    // basis-matrix product directly from the row and column indices.
    public static double Error(Z[] x)
    {
        double total = 0;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    Z s = 0;
                    for (int a = x.Length - 48; a >= 0; a -= 48)
                        s += x[a + i] * (x[a + 16 + j] * x[a + 32 + k]);
                    if (i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4)
                        s -= Z.One;
                    total += Sq(s);
                }
        double error = Math.Sqrt(total) / 8;
        if (!double.IsFinite(error) || Math.Abs(error - Math.Sqrt(2 * Residual(x, new Z[4096])) / 8) > 1e-9)
            throw new Exception("Residual disagreement");
        return error;
    }

    public static Z Root(bool omega) => omega ? new(-0.5, Math.Sqrt(3) / 2) : Z.ImaginaryOne;

    readonly record struct Pair(BigInteger A, BigInteger B)
    {
        public Pair Times(Pair p, bool omega)
        {
            BigInteger b = B * p.B;
            return new(A * p.A - b, A * p.B + B * p.A - (omega ? b : 0));
        }
    }

    static Pair[] Round(Z[] x, bool omega, int denominator)
    {
        Z w = Root(omega);
        return x.Select(z =>
        {
            double b = z.Imaginary * denominator / w.Imaginary;
            return new Pair(new BigInteger(Math.Round(z.Real * denominator - w.Real * b)), new BigInteger(Math.Round(b)));
        }).ToArray();
    }

    public static bool Exact(Z[] x, bool omega, int denominator)
    {
        var q = Round(x, omega, denominator);
        BigInteger one = BigInteger.Pow(denominator, 3);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                BigInteger[] re = new BigInteger[16], im = new BigInteger[16];
                for (int a = 0; a < x.Length; a += 48)
                {
                    var ab = q[a + i].Times(q[a + 16 + j], omega);
                    if (ab == default)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        Pair term = ab.Times(q[a + 32 + k], omega);
                        re[k] += term.A;
                        im[k] += term.B;
                    }
                }
                for (int k = 0; k < 16; k++)
                    if (!im[k].IsZero || re[k] != ((i % 4 == j / 4 && k == 4 * (j % 4) + i / 4) ? one : 0))
                        return false;
            }
        return true;
    }

    // A -> S A, C -> C S^-1, S = I + (w/3) E01.
    public static Z[] Control(Z[] known, bool omega)
    {
        Z[] x = known.ToArray();
        Z s = Root(omega) / 3;
        for (int a = 0; a < x.Length; a += 48)
            for (int i = 0; i < 4; i++)
            {
                x[a + i] += s * x[a + 4 + i];
                x[a + 32 + 4 * i + 1] -= s * x[a + 32 + 4 * i];
            }
        return x;
    }

    public static void Tests(Z[] known)
    {
        if (!Exact(known, false, 4))
            throw new Exception("Source");
        foreach (bool omega in new[] { false, true })
        {
            var x = Control(known, omega);
            if (!Exact(x, omega, 12) || Exact(x, !omega, 12) || Error(x) > 1e-12)
                throw new Exception("Field");
            int a = Array.FindIndex(x, z => z.Imaginary != 0);
            x[a] += Root(omega) / 12;
            if (Exact(x, omega, 12) || Error(x) < 1e-6)
                throw new Exception("Corruption");
            x = Control(known, omega);
            for (int i = 32; i < x.Length; i += 48)
                Array.Clear(x, i, 16);
            if (!new Projection(48, 0).Solve(x) || Error(x) > 1e-12 || !Exact(x, omega, 12))
                throw new Exception("QR");
            Console.WriteLine($"omega={omega} exact and negative checks passed, rank 48 missing C QR error {Error(x):G6}");
        }
        var rng = new Random(45);
        Z[] Draw(int n) => Enumerable.Range(0, n).Select(_ => new Z(rng.NextDouble() - .5, rng.NextDouble() - .5)).ToArray();
        var f = Draw(47 * 48);
        var d = Draw(f.Length);
        var g = new Z[f.Length];
        var y = Draw(4096);
        var j = new Z[4096];
        Adjoint(f, y, g, true);
        Jacobian(f, d, j);
        if (Z.Abs(Inner(j, 0, y, 0, 4096) - Inner(d, 0, g, 0, g.Length)) > 1e-10)
            throw new Exception("Adjoint");
        foreach (double? ridge in new double?[] { null, 0, 0.01 })
        {
            Projection? qr = ridge is double r ? new(47, r) : null;
            double Cost(double delta)
            {
                Z[] x = f.ToArray();
                Axpy(x, d, delta);
                if (qr != null)
                    return qr.Evaluate(x, g);
                double cost = Residual(x, y);
                Adjoint(x, y, g, true);
                return cost;
            }
            double diff = (Cost(1e-5) - Cost(-1e-5)) / 2e-5;
            Cost(0);
            double discrepancy = Math.Abs(diff - Dot(g, d)) / Math.Max(1, Math.Abs(diff));
            Console.WriteLine($"Gradient ridge={ridge?.ToString() ?? "full"} discrepancy {discrepancy:G6}");
            if (!(discrepancy < 1e-7))
                throw new Exception("Gradient");
        }
    }
}
