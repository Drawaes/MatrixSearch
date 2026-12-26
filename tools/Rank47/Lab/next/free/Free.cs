using System.Text.Json;

partial class Joint
{
    static void Main(string[] args)
    {
        if (args.Length != 2)
            throw new ArgumentException("Expected BLAS directory and input JSON.");
        LabBlas.Load(args[0]);
        using var doc = JsonDocument.Parse(File.ReadAllText(args[1]));
        var x = doc.RootElement.GetProperty("corrected").Deserialize<double[]>()!;

        var r = Residual(x);
        var rr = Dot(r, r);
        var mass = Mass(x);
        var cap = mass / 8;
        var s = new Solver(x, true);
        int q = s.s.Count(z => z > Cut);
        if (q != 2162)
            throw new Exception("rank " + q);
        var w = s.Project(new double[L], Root)[..q];
        double ww = Dot(w, w);
        double[] Coord(double[] f, double m = 0)
        {
            var y = s.Project(f, m)[..q];
            return Add(y, w, (m / Root - Dot(w, y)) / ww);
        }
        var a = Coord(r);
        var p = (double[])r.Clone();
        for (int i = 0; i < L; i++)
            for (int j = 0; j < q; j++)
                p[i] -= s.u[i * N + j] * a[j];
        double lambda = -Dot(s.Project(r)[..q], w) / ww / Root;
        double energy = Dot(a, a) / rr;

        Console.WriteLine($"N={cap:G11} error={Norm(r) / 8:G13} scaled={Norm(r) * cap / 8:G11} tangent={energy:G7} sigma={s.s[q - 1]:G6} power={lambda * mass / rr:G10}");
        var f = Hess(x, p, lambda, s, q);
        var constraints = new List<double[]> { w };
        for (int ax = 0; ax < 3; ax++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < i; j++)
                    constraints.Add(s.Project(J(x, Spin(x, ax, i, j)))[..q]);
        var (ev, vec) = Modes(f, q, q, constraints);
        var vs = Enumerable.Range(0, ev.Length).Select(vec).ToArray();
        Console.WriteLine($"gap={1 + ev[0]:G10} gap2={1 + ev[1]:G10} gap3={1 + ev[2]:G8} N*gap={cap * (1 + ev[0]):G9}");


        double rho = Norm(r);
        var best = x;
        double low = 1;
        foreach (double angle in new[] { 0, 30, 60, 90, 120, 150 })
        {
            var u = Mul(Add(Mul(vs[0], Math.Cos(angle * Math.PI / 180)), vs[1], Math.Sin(angle * Math.PI / 180)), rho);
            var d = s.Solve(Mul(u, -1), Cut);
            var jd = J(x, d);
            var q2 = Q(x, d);
            double m2 = MassTerm([x, d]);
            var b = s.Solve(Coord(q2, m2), Cut);
            var normal = Add(q2, J(x, b));
            double lambda1 = 0;
            for (int i = 0; i < q; i++)
            {
                double hj = 0;
                for (int j = 0; j < q; j++)
                    hj += f[i * q + j] * u[j];
                lambda1 -= w[i] * hj / (Root * ww);
            }
            // Enforce fixed soft tensor coordinates with their first-order multipliers.
            var dual1 = jd;
            for (int i = 0; i < 2; i++)
                dual1 = Add(dual1, J(x, s.Solve(Mul(vs[i], -1), Cut)), -(1 + ev[i]) * Dot(u, vs[i]));
            var g = Grad([x, d, b], [p, dual1, normal], [lambda, lambda1, 0]);
            var rhs = new double[q];
            for (int i = 0; i < q; i++)
            {
                for (int j = 0; j < N; j++)
                    rhs[i] += s.vt[i * N + j] * g[j] * s.scale[j];
                rhs[i] /= s.s[i];
            }
            var z = new double[q];
            double drop = 0;
            for (int i = 2; i < vs.Length; i++)
            {
                double c = Dot(rhs, vs[i]);
                drop += c * c / (1 + ev[i]) / rr;
                for (int j = 0; j < q; j++)
                    z[j] += vs[i][j] * c / (1 + ev[i]);
            }
            double prev = 0;
            foreach (bool relax in new[] { false, true })
            {
                var path = new List<double[]> { x, d, relax ? Add(b, s.Solve(z, Cut)) : b };
                var coeff = new List<double[]> { r, jd, Add(q2, J(x, path[2])) };
                for (int k = 3; k <= 6; k++)
                {
                    var nl = Nonlinear(path);
                    var delta = s.Solve(Coord(nl, MassTerm(path)), Cut);
                    path.Add(delta);
                    coeff.Add(Add(nl, J(x, delta)));
                }
                double Value(int k) => Enumerable.Range(0, k + 1).Sum(i => Dot(coeff[i], coeff[k - i])) / rr;
                if (!relax)
                {
                    prev = Value(4);
                    continue;
                }
                double delta4 = prev - Value(4);
                Console.WriteLine($"angle={angle} c2={Value(2):G8} c3={Value(3):G9} c4raw={prev:G9} drop={drop:G9} c4={Value(4):G9} crossCheck={delta4 - drop:G6}");
                foreach (double sign in new[] { -1, 1 })
                {
                    foreach (double radius in new[] { .0005, .001, .002, .004, .008, .012, .016, .020, .025, .03, .04, .05, .065, .08, .1, .15, .2 })
                    {
                        var y = Normalize(Evaluate(path, sign * radius), mass - 1e-9);
                        double ratio = Norm(Residual(y)) / rho;
                        if (ratio < low)
                        {
                            low = ratio;
                            best = y;
                            Console.WriteLine($" gain={1 - ratio:G9} s={sign * radius}");
                        }
                    }
                }
            }
        }
        Console.WriteLine($"best ratio={low:G14}");
        if (low < 1)
            File.WriteAllText($"gain-{Math.Round(cap)}.json", JsonSerializer.Serialize(new
            {
                cap = (int)Math.Round(cap),
                original = x,
                corrected = best,
                error = low * rho / 8
            }));
    }
}
