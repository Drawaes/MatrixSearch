using System.Numerics;
using System.Text.Json;

partial class Joint
{
    static void Main(string[] args)
    {
        if (args.Length < 4 || args[2] is not ("solve" or "check"))
            throw new ArgumentException("Expected BLAS directory, next directory, solve or check, output directory and optional norms.");
        if (Environment.GetEnvironmentVariable("OPENBLAS_NUM_THREADS") != "2")
            throw new ArgumentException("Set OPENBLAS_NUM_THREADS=2 before starting.");
        LabBlas.Load(args[0]);
        string folder = args[3];
        bool solve = args[2] == "solve";
        if (solve)
            Directory.CreateDirectory(folder);
        int[] norms = args.Length == 4 ? [6400, 8000, 10000, 12500] : args.Skip(4).Select(int.Parse).ToArray();
        using var output = solve ? new StreamWriter(Path.Combine(folder, "results.csv")) : null;
        TextWriter csv = output ?? Console.Out;
        csv.WriteLine("N,equalError,saddleError,lowerError,tangentSquared,h1,h2,h3,finite1minus,finite1plus,finite2minus,finite2plus,spread,traceToEqual,traceToLower,equalToLower");
        foreach (int n in norms)
        {
            var equal = ReadPoint(Path.Combine(args[1], n == 6400 ? "branch" : "signed", $"point-{n}.json"));
            var lower = ReadPoint(Path.Combine(args[1], n == 6400 ? "escape" : "lower", $"point-{n}.json"));
            string file = Path.Combine(folder, $"saddle-{n}.json");

            var x = solve ? equal : ReadPoint(file);
            for (int it = 0; ; it++)
            {
                if (it > 7)
                    throw new InvalidOperationException($"N={n} did not converge");
                var (next, report) = Iterate(x, solve && it == 0, n, equal, lower);
                if (report != null)
                {
                    if (solve)
                        File.WriteAllText(file, JsonSerializer.Serialize(new
                        {
                            corrected = next,
                            cap = Mass(next) / 8,
                            gap = report.Gap,
                            error = Norm(Residual(next)) / 8,
                            energy = report.Energy
                        }));
                    csv.WriteLine(report.Row);
                    if (solve)
                        Console.WriteLine(report.Row);
                    break;
                }
                if (!solve)
                    throw new InvalidDataException($"Stationarity check failed for {file}");
                x = next;
            }
        }
    }

    static double[] ReadPoint(string file)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(file));
        var x = doc.RootElement.GetProperty("corrected").Deserialize<double[]>()!;
        if (x.Length != N || !x.All(double.IsFinite))
            throw new InvalidDataException(file);
        return x;
    }

    // All supplied binary64 entries are multiples of 2^-128. Verify the conversion.
    static BigInteger[] Traces(double[] x)
    {
        var z = x.Select(v => new BigInteger(Math.ScaleB(v, 128))).ToArray();
        if (!z.Select(v => Math.ScaleB((double)v, -128)).SequenceEqual(x))
            throw new InvalidDataException("Trace grid too coarse");
        BigInteger[] traces = new BigInteger[47];
        for (int t = 0; t < N; t += 48)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        traces[t / 48] += z[t + 4 * i + j] * z[t + 16 + 4 * j + k] * z[t + 32 + 4 * k + i];
        Array.Sort(traces);
        return traces;
    }

    static double Distance(BigInteger[] a, BigInteger[] b) =>
        Math.ScaleB((double)a.Zip(b, (u, v) => BigInteger.Abs(u - v)).Max(), -384);

    static double Spread(double[] x)
    {
        double Weight(int t) => Len(x, t) * Len(x, t + 16) * Len(x, t + 32);
        return Enumerable.Range(0, 15).Max(i =>
        {
            double[] w = [Weight(144 * i), Weight(144 * i + 48), Weight(144 * i + 96)];
            return (w.Max() - w.Min()) / w.Average();
        });
    }

    record Report(double Gap, double Energy, string Row);

    static (double[] next, Report? report) Iterate(double[] x, bool seed, int n, double[] equal, double[] lower)
    {
        var r = Residual(x);
        double rho = Norm(r), mass = Mass(x);
        if (Math.Abs(mass / 8 - n) > 1e-6)
            throw new InvalidDataException("Mass mismatch");
        var s = new Solver(x, true);
        int q = s.s.Count(z => z > Cut);
        if (q != 2162)
            throw new InvalidDataException($"rank {q}");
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
        var constraints = new List<double[]> { w };
        for (int ax = 0; ax < 3; ax++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < i; j++)
                    constraints.Add(s.Project(J(x, Spin(x, ax, i, j)))[..q]);
        var (ev, vec) = Modes(Hess(x, p, lambda, s, q), q, q, constraints);
        double H(int i) => 1 + ev[i];
        double energy = Dot(a, a) / Dot(r, r);
        Console.WriteLine($"N={n} tangentSquared={energy:G6} h1={H(0):G9} h2={H(1):G9}");
        List<double[]> PathAlong(double[] d, int degree)
        {
            List<double[]> path = [x, d];
            while (path.Count <= degree)
                path.Add(s.Solve(Coord(Nonlinear(path), MassTerm(path)), Cut));
            return path;
        }
        double[] At(List<double[]> path, double step) => Normalize(Evaluate(path, step), mass);
        var u = s.Solve(vec(0), Cut);
        var v = s.Solve(vec(1), Cut);
        if (seed)
        {
            // Locate a positive maximum of the threefold cubic in this eigenbasis.
            double[] Direction(double angle) => Mul(Add(Mul(u, Math.Cos(angle)), v, Math.Sin(angle)), rho);
            double Cubic(double angle)
            {
                var path = PathAlong(Direction(angle), 3);
                var r2 = Add(Q(x, path[1]), J(x, path[2]));
                var r3 = Add(Nonlinear(path[..3]), J(x, path[3]));
                return 2 * (Dot(r, r3) + Dot(J(x, path[1]), r2)) / (rho * rho);
            }
            double phase = Math.Atan2(-Cubic(Math.PI / 2), Cubic(0)) / 3;
            double b = Cubic(phase), step = -(H(0) + H(1)) / (3 * b);
            var y = At(PathAlong(Direction(phase), 6), step);
            Console.WriteLine($"B={b:G9} step={step:G9} seedRatio={Norm(Residual(y)) / rho:G13}");
            return (y, null);
        }
        if (energy >= 1e-16)
        {
            // Signed Newton correction in the orthogonal complement of mass and rotations.
            if (energy >= .005)
                throw new InvalidOperationException("Seed outside local refinement range");
            var z = new double[q];
            for (int i = 0; i < ev.Length; i++)
            {
                var mode = vec(i);
                double c = Dot(a, mode) / H(i);
                for (int j = 0; j < q; j++)
                    z[j] += mode[j] * c;
            }
            return (At(PathAlong(s.Solve(z, Cut), 4), 1), null);
        }
        double Finite(double[] d, double step)
        {
            var f = Residual(At(PathAlong(Mul(d, rho), 6), step));
            return (Dot(f, f) / Dot(r, r) - 1) / (step * step);
        }
        const double h = .0001;
        var t = Traces(x);
        var e = Traces(equal);
        var l = Traces(lower);
        string row = string.Join(",", n, Norm(Residual(equal)) / 8, rho / 8, Norm(Residual(lower)) / 8,
            energy, H(0), H(1), H(2), Finite(u, -h), Finite(u, h), Finite(v, -h), Finite(v, h),
            Spread(x), Distance(t, e), Distance(t, l), Distance(e, l));
        return (x, new Report(H(0), energy, row));
    }
}
