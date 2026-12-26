using System.Text.Json;

partial class Joint
{
    const int Degree = 4;
    const int Size = (Degree + 1) * (Degree + 2) / 2;
    const double Cut = 1e-11;

    // Index u^(n-j) v^j. Pairs[k] includes both orders of every split.
    static int Id(int n, int j) => n * (n + 1) / 2 + j;
    static readonly List<(int a, int b)>[] Pairs = Splits();

    static List<(int, int)>[] Splits()
    {
        var pairs = new List<(int, int)>[Size];
        for (int n = 0; n <= Degree; n++)
            for (int j = 0; j <= n; j++)
            {
                var list = pairs[Id(n, j)] = [];
                for (int u = 0; u <= n - j; u++)
                    for (int v = 0; v <= j; v++)
                        list.Add((Id(u + v, v), Id(n - u - v, j - v)));
            }
        return pairs;
    }

    // The unknown coefficient at k is still zero. Expand each leg length
    // by equating its square to the leg's inner product with itself.
    static double MassCoefficient(double[][] path, int k)
    {
        double sum = 0;
        double[][] len = [new double[Size], new double[Size], new double[Size]];
        for (int term = 0; term < N; term += 48)
        {
            for (int leg = 0; leg < 3; leg++)
            {
                int start = term + leg * 16;
                var h = len[leg];
                h[0] = Len(path[0], start);
                for (int m = 1; m <= k; m++)
                {
                    double val = 0;
                    foreach (var (a, b) in Pairs[m])
                    {
                        for (int i = start; i < start + 16; i++)
                            val += path[a][i] * path[b][i];
                        if (a * b != 0)
                            val -= h[a] * h[b];
                    }
                    h[m] = val / (2 * h[0]);
                }
            }
            foreach (var (ab, c) in Pairs[k])
                foreach (var (a, b) in Pairs[ab])
                    sum += len[0][a] * len[1][b] * len[2][c];
        }
        return sum;
    }

    static double[] TensorCoefficient(double[][] path, int k)
    {
        var f = new double[L];
        foreach (var (ab, c) in Pairs[k])
            foreach (var (a, b) in Pairs[ab])
            {
                if (a == k || b == k || c == k)
                    continue;
                var term = Tensor(path[a], path[b], path[c]);
                for (int i = 0; i < L; i++)
                    f[i] += term[i];
            }
        return f;
    }

    static double Weight(int n, int j, double u, double v) =>
        Math.Pow(u, n - j) * Math.Pow(v, j);

    static double Form(double[] poly, int n, double angle)
    {
        double value = 0;
        for (int j = 0; j <= n; j++)
            value += poly[Id(n, j)] * Weight(n, j, Math.Cos(angle), Math.Sin(angle));
        return value;
    }

    // On the unit circle each degree n contains harmonics n,n-2,... .
    // Bound all smaller terms by their amplitudes, including mixed terms.
    static (double angle, double radius) Bounds(double[] c)
    {
        double q = (c[3] + c[5]) / 2, dq = double.Hypot(c[3] - c[5], c[4]) / 2;
        double a = (c[6] - c[8]) / 4, b = (c[7] - c[9]) / 4;
        double amp = double.Hypot(a, b);
        double rem = double.Hypot(3 * c[6] + c[8], c[7] + 3 * c[9]) / 4;
        double k = (3 * c[10] + c[12] + 3 * c[14]) / 8;
        double dk = double.Hypot((c[10] - c[14]) / 2, (c[11] + c[13]) / 4)
                  + double.Hypot(c[10] - c[12] + c[14], c[11] - c[13]) / 8;
        double angle = (Math.Atan2(b, a) + Math.PI) * 60 / Math.PI;
        double radius = amp / (2 * k);
        double lower = q - dq - Math.Pow(amp + rem, 2) / (4 * (k - dk));
        Console.WriteLine($"C2 mean={q:G14} deviation<={dq:G8}");
        Console.WriteLine($"C3 cos3={a:G14} sin3={b:G14} amplitude={amp:G14} firstHarmonic={rem:G8} minDegrees={angle:F7} + 120j");
        Console.WriteLine($"C4 mean={k:G14} deviation<={dk:G8} lower={k - dk:G14} upper={k + dk:G14}");
        Console.WriteLine($"C2+s*C3+s^2*C4 >= {lower:G14} characteristicRadius={radius:G10}");
        if (!(k > dk && lower > 0))
            throw new InvalidOperationException("Check polynomial bounds");
        return (angle, radius);
    }

    static void Compute(string folder, int cap)
    {
        using var trial = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, $"trial-{cap}.json")));
        using var plane = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, $"plane-{cap}.json")));
        var x = trial.RootElement.GetProperty("corrected").Deserialize<double[]>()!;
        double[] Load(string key) => plane.RootElement.GetProperty(key).Deserialize<double[]>()!;
        var r = Residual(x);
        double rho = Norm(r), mass = Mass(x);
        var solver = new Solver(x, true);
        int rank = solver.s.Count(z => z > Cut);
        if (rank != 2162)
            throw new InvalidOperationException($"Unexpected rank {rank}");
        var root = Math.Sqrt(141);
        var w = solver.Project(new double[L], root)[..rank];
        double ww = Dot(w, w);
        double[] Coord(double[] f, double m)
        {
            var y = solver.Project(f, m)[..rank];
            return Add(y, w, (m / root - Dot(w, y)) / ww);
        }
        double[] Correct(double[] f, double m) => solver.Solve(Coord(f, m), Cut);

        var path = Enumerable.Range(0, Size).Select(_ => new double[N]).ToArray();
        path[0] = x;
        path[1] = Mul(Load("d"), rho);
        path[2] = Mul(Load("e"), rho);
        var residual = new double[Size][];
        residual[0] = r;
        double maxMass = 0, maxTan = 0;
        for (int k = 1; k < Size; k++)
        {
            var f = TensorCoefficient(path, k);
            if (k > 2)
                path[k] = Correct(f, MassCoefficient(path, k));
            residual[k] = Add(f, J(x, path[k]));
            maxMass = Math.Max(maxMass, Math.Abs(MassCoefficient(path, k)) / mass);
            if (k > 2)
                maxTan = Math.Max(maxTan, Norm(Coord(residual[k], 0)) / Norm(residual[k]));
        }
        var energy = new double[Size];
        for (int k = 0; k < Size; k++)
            foreach (var (a, b) in Pairs[k])
                energy[k] += Dot(residual[a], residual[b]) / (rho * rho);

        Console.WriteLine($"N={cap} M/8={mass / 8:G16} rho={rho:G16} rank={rank} maxMassCoeff/M={maxMass:G5} maxTangentFraction={maxTan:G5}");
        for (int n = 1; n <= Degree; n++)
        {
            var row = energy[Id(n, 0)..Id(n + 1, 0)];
            Console.WriteLine($"C{n} " + string.Join(" ", row.Select(z => z.ToString("G15"))));
            Console.WriteLine($"raw{n} " + string.Join(" ", row.Select(z => (z * Math.Pow(rho, 2 - n)).ToString("G15"))));
        }
        var (theta, radius) = Bounds(energy);
        foreach (var (key, index) in new[] { ("dd", 3), ("de", 4), ("ee", 5) })
        {
            double diff = Norm(Add(path[index], Load(key), -rho * rho)) / Norm(path[index]);
            Console.WriteLine($"relativeDiff({key})={diff:G5}");
        }
        double maxOdd = 0, maxEven = 0, maxMassStep = 0, minDelta = double.PositiveInfinity;
        foreach (double degrees in new[] { 0.0, 90, theta, theta + 120, theta + 240 })
        {
            double angle = degrees * Math.PI / 180, u = Math.Cos(angle), v = Math.Sin(angle);
            List<double[]> line = [x, Add(Mul(path[1], u), path[2], v)];
            double maxDiff = 0;
            for (int n = 2; n <= Degree; n++)
            {
                var z = Correct(Nonlinear(line), MassTerm(line));
                line.Add(z);
                var b = new double[N];
                for (int j = 0; j <= n; j++)
                    b = Add(b, path[Id(n, j)], Weight(n, j, u, v));
                maxDiff = Math.Max(maxDiff, Norm(Add(b, z, -1)) / Norm(z));
            }
            double c1 = Form(energy, 1, angle), c2 = Form(energy, 2, angle);
            double c3 = Form(energy, 3, angle), c4 = Form(energy, 4, angle);
            // Two additional corrections reduce the effect of truncation on the finite test.
            for (int n = 5; n <= 6; n++)
                line.Add(Correct(Nonlinear(line), MassTerm(line)));
            Console.WriteLine($"deg={degrees:F7} relativePathDiff={maxDiff:G4} C3={c3:G10} C4={c4:G10}");
            double Delta(double s)
            {
                var y = Normalize(Evaluate(line, s), mass);
                maxMassStep = Math.Max(maxMassStep, Math.Abs(Mass(y) / mass - 1));
                var ry = Residual(y);
                return Dot(ry, ry) / (rho * rho) - 1;
            }
            foreach (double h in new[] { radius, .005, .0025, .00125 })
            {
                double plus = Delta(h), minus = Delta(-h);
                minDelta = Math.Min(minDelta, Math.Min(plus, minus));
                double odd = ((plus - minus) / 2 - c1 * h) / Math.Pow(h, 3);
                double even = ((plus + minus) / 2 - c2 * h * h) / Math.Pow(h, 4);
                if (h == .0025)
                {
                    maxOdd = Math.Max(maxOdd, Math.Abs(odd - c3));
                    maxEven = Math.Max(maxEven, Math.Abs(even - c4));
                }
                double pred = h * (c1 + h * (c2 + h * (c3 + h * c4)));
                Console.WriteLine($" h={h:G10} plus={plus:G10} predPlus={pred:G10} minus={minus:G10} odd={odd:G9} even={even:G9}");
            }
            if (!(maxDiff < 1e-7))
                throw new InvalidOperationException("Path mismatch");
        }
        Console.WriteLine($"minDelta={minDelta:G10} maxRelativeMassError={maxMassStep:G4} at_h=0.0025 maxAbsOddError={maxOdd:G6} maxAbsEvenError={maxEven:G6}");
        if (!(maxMass < 1e-10 && maxTan < 1e-6 && maxMassStep < 1e-12 && maxOdd < .001 && maxEven < .01))
            throw new InvalidOperationException("Constraint or finite-step mismatch");
    }

    static void Main(string[] args)
    {
        if (Environment.GetEnvironmentVariable("OPENBLAS_NUM_THREADS") != "2")
            throw new InvalidOperationException("Set OPENBLAS_NUM_THREADS=2");
        if (args.Length != 2)
            throw new ArgumentException("Expected BLAS directory and curve directory.");
        LabBlas.Load(args[0]);
        foreach (int cap in new[] { 4096, 3300 })
            Compute(args[1], cap);
    }
}
