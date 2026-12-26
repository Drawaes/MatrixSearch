using System.Text.Json;

partial class Joint
{
    static bool signed;
    static void Main(string[] args)
    {
        if (args.Length < 4 || args[2] is not ("2" or "-2"))
            throw new ArgumentException("Expected BLAS directory, input JSON, 2 or -2, and target norms (0 to refine).");
        LabBlas.Load(args[0]);
        using var doc = JsonDocument.Parse(File.ReadAllText(args[1]));
        var x = doc.RootElement.GetProperty("corrected").Deserialize<double[]>()!;
        signed = args[2].StartsWith("-");
        int deg = Math.Abs(int.Parse(args[2]));
        foreach (var goal in args.Skip(3))
        {
            int next = int.Parse(goal);
            for (int it = 0; it < 30; it++)
            {
                var (y, done) = Advance(x, next, deg);
                x = y;
                if (done)
                    break;
                if (it == 29)
                    throw new Exception("refinement incomplete");
            }
        }
    }
    static (double[], bool) Advance(double[] x, int next, int deg)
    {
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
        bool converged = energy < 1e-16;
        bool stop = next == 0 || Math.Abs(cap - next) < .01;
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
        double[] Invert(double[] rhs)
        {
            var z = new double[q];
            for (int i = 0; i < ev.Length; i++)
            {
                var v = vs[i];
                var val = Dot(rhs, v) / (signed ? 1 + ev[i] : Math.Max(1 + ev[i], .005));
                for (int j = 0; j < q; j++)
                    z[j] += v[j] * val;
            }
            return z;
        }
        if (!converged)
        {
            double[] best = x;
            double low = rr;
            foreach (var d in new[] { s.Solve(Invert(a), Cut), s.Solve(a, Cut) })
            {
                List<double[]> path = [x, d];
                if (signed && energy < .005)
                {
                    for (int k = 2; k <= 4; k++)
                        path.Add(s.Solve(Coord(Nonlinear(path), MassTerm(path)), Cut));
                    return (Normalize(Evaluate(path, 1), mass), false);
                }
                for (int k = 1; k <= 5; k++)
                {
                    if (k > 1)
                        path.Add(s.Solve(Coord(Nonlinear(path), MassTerm(path)), Cut));
                    for (double step = 1; step >= .01; step *= .5)
                    {
                        var y = Normalize(Evaluate(path, step), mass);
                        var test = Residual(y);
                        double val = Dot(test, test);
                        if (val < low)
                        {
                            best = y;
                            low = val;
                        }
                    }
                }
            }
            if (ReferenceEquals(best, x))
                throw new Exception("stationary threshold");
            return (best, false);
        }
        double gap = 1 + ev[0], power = lambda * mass / rr, error = Math.Sqrt(rr) / 8;
        File.WriteAllText($"point-{Math.Round(cap)}.json", JsonSerializer.Serialize(new
        {
            corrected = x,
            cap,
            gap,
            power,
            error,
            energy
        }));
        if (stop)
            return (x, true);
        // t = 1 - M0/M. Every positive-order mass coefficient equals M0.
        List<double[]> X = [x], R = [r];
        List<double> Lam = [lambda];
        double t = 1 - cap / (next - 1e-7);
        double[] candidate = x;
        for (int k = 1; k <= deg; k++)
        {
            var quad = Nonlinear(X);
            double m = MassTerm(X) - mass;
            var b = Coord(quad, m);
            var d = s.Solve(b, Cut);
            X.Add(d);
            R.Add(Add(quad, J(x, d)));
            Lam.Add(0);
            var g = Grad(X, R, Lam);
            for (int i = 0; i < N; i++)
                g[i] *= s.scale[i];
            var rhs = new double[q];
            for (int i = 0; i < q; i++)
            {
                for (int j = 0; j < N; j++)
                    rhs[i] += s.vt[i * N + j] * g[j];
                rhs[i] /= s.s[i];
            }
            var z = Invert(rhs);
            var corr = s.Solve(z, Cut);
            X[k] = Add(d, corr);
            R[k] = Add(R[k], J(x, corr));
            double other = 0;
            for (int i = 0; i < q; i++)
            {
                double fj = z[i];
                for (int j = 0; j < q; j++)
                    fj += f[i * q + j] * z[j];
                other += w[i] * (rhs[i] - fj);
            }
            Lam[k] = -other / (Root * ww);
            candidate = Normalize(Evaluate(X, t), 8 * (next - 1e-7));
            var check = Residual(candidate);
            var pred = R.AsEnumerable().Reverse().Aggregate(new double[L], (u, v) => Add(v, u, t));
            Console.WriteLine($" order={k} dx={Norm(X[k]) / Norm(x):G6} dR={Norm(R[k]) / Norm(r):G6} dLam={Lam[k] / lambda:G6} predicted={Norm(pred) / 8:G10} actual={Norm(check) / 8:G10}");
        }
        double h = Math.Cbrt((next - 1e-7) / cap) - 1;
        var curved = Step(Step(x, X[1], 3 * h - 6 * h * h), X[2], 9 * h * h);
        candidate = Normalize(curved, 8 * (next - 1e-7));
        foreach (double damp in new[] { .1, .01, .001, .0001, .00003, .00001 })
        {
            for (int j = 0; j < 4; j++)
            {
                var v = Residual(candidate);
                var delta = s.Solve(Coord(v), Cut, damp);
                var test = Normalize(Step(candidate, delta, .8), 8 * (next - 1e-7));
                if (Norm(Residual(test)) >= Norm(v))
                    break;
                candidate = test;
            }
        }
        Console.WriteLine($" predictedpoint={Norm(Residual(candidate)) / 8:G11}");
        if (Norm(Residual(candidate)) > 100 * Norm(r))
            throw new Exception("prediction failed");
        return (candidate, true);
    }
}
