using System.Runtime.InteropServices;
using System.Text.Json;

partial class Joint
{
    static string curve = "../../curve";
    static double[] Read(string file, string field)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(curve, $"{file}-4096.json")));
        return doc.RootElement.GetProperty(field).Deserialize<double[]>()!;
    }
    static double Weight(double[] x, int t) => Len(x, t) * Len(x, t + 16) * Len(x, t + 32);
    static double Rate(double[] x, double[] v, int t)
    {
        double s = 0;
        for (int a = t; a < t + 48; a += 16)
            for (int i = a; i < a + 16; i++)
                s += x[i] * v[i] / Math.Pow(Len(x, a), 2);
        return s;
    }

    [DllImport("open", EntryPoint = "scipy_LAPACKE_dpotrf64_")]
    static extern long Factor(int order, byte tri, long n, [In, Out] double[] a, long lda);
    [DllImport("open", EntryPoint = "scipy_LAPACKE_dpotrs64_")]
    static extern long Apply(int order, byte tri, long n, long nrhs, [In] double[] a, long lda, [In, Out] double[] b, long ldb);
    static double[] Weights(double[] x) => Enumerable.Range(0, 47).Select(i => Weight(x, 48 * i)).ToArray();
    static double[] Center(double[] w)
    {
        var v = new double[47];
        for (int t = 0; t < 45; t += 3)
        {
            double m = (w[t] + w[t + 1] + w[t + 2]) / 3;
            for (int i = t; i < t + 3; i++)
                v[i] = w[i] - m;
        }
        return v;
    }
    static double[] Ortho(double[] v, List<double[]> basis)
    {
        foreach (var u in basis)
            v = Add(v, u, -Dot(u, v));
        return Mul(v, 1 / Norm(v));
    }
    static double[] Gradient(double[] g, double[] r)
    {
        var b = new double[N];
        for (int t = 0; t < N; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    double a = g[t + i], c = g[t + j + 16], sum = 0;
                    for (int k = 0; k < 16; k++)
                    {
                        double z = r[256 * i + 16 * j + k];
                        sum += z * g[t + 32 + k];
                        b[t + 32 + k] += z * (a * c);
                    }
                    b[t + i] += sum * c;
                    b[t + j + 16] += sum * a;
                }
        return b;
    }
    // Upper triangle of scaled J'J, plus a penalty for unequal radial steps
    // within each term (the two scaling freedoms).
    static void Gram(double[] g, double[] h)
    {
        var dot = new double[3];
        for (int t = 0; t < N; t += 48)
            for (int u = t; u < N; u += 48)
            {
                for (int a = 0; a < 3; a++)
                {
                    double s = 0;
                    for (int i = 16 * a; i < 16 * a + 16; i++)
                        s += g[t + i] * g[u + i];
                    dot[a] = s;
                }
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                    {
                        double f = a == b ? dot[(a + 1) % 3] * dot[(a + 2) % 3] : dot[3 - a - b];
                        for (int i = 0; i < 16; i++)
                        {
                            int p = (t + 16 * a + i) * N + u + 16 * b;
                            if (a == b)
                            {
                                Array.Clear(h, p, 16);
                                h[p + i] = f + 4e-14;
                                if (t == u)
                                    for (int j = 0; j < 16; j++)
                                        h[p + j] += 2 * g[t + 16 * a + i] * g[t + 16 * b + j];
                                else
                                    h[p + i] = f;
                            }
                            else
                            {
                                double z = t == u ? 0 : f * g[u + 16 * a + i];
                                for (int j = 0; j < 16; j++)
                                    h[p + j] = z * g[t + 16 * b + j];
                            }
                        }
                    }
            }
        long rc = Factor(102, (byte)'L', N, h, N);
        if (rc != 0)
            throw new Exception($"factor {rc}");
    }
    static readonly double[] H = new double[N * N];
    static double[] Refine(double[] x, List<double[]> rows, double[] goal, int count, string label)
    {
        double[] Defect(double[] y)
        {
            var w = Weights(y);
            return rows.Select((v, i) => Dot(v, w) - goal[i]).ToArray();
        }
        for (int it = 0; it < count; it++)
        {
            var g = Unit(x);
            var scale = Scale(x);
            Gram(g, H);
            var normals = new List<double[]>();
            var duals = new List<double[]>();
            var rhs = Defect(x);
            var transform = new List<double[]>();
            double[] Invert(double[] b)
            {
                if (Apply(102, (byte)'L', N, 1, H, N, b, N) != 0)
                    throw new Exception();
                return b;
            }
            // Orthogonalize the equality normals in the inverse Gram metric.
            // Track the row operations to reuse them for nonlinear defects.
            foreach (var row in rows)
            {
                var n = g.Select((v, i) => v * row[i / 48]).ToArray();
                int l = normals.Count;
                var tr = new double[rows.Count];
                tr[l] = 1;
                for (int j = 0; j < l; j++)
                {
                    double c = Dot(n, duals[j]);
                    n = Add(n, normals[j], -c);
                    rhs[l] -= c * rhs[j];
                    tr = Add(tr, transform[j], -c);
                }
                var z = Invert((double[])n.Clone());
                double s = 1 / Math.Sqrt(Dot(n, z));
                normals.Add(Mul(n, s));
                duals.Add(Mul(z, s));
                rhs[l] *= s;
                transform.Add(Mul(tr, s));
            }
            double[] Solve(double[] r, double[] defect)
            {
                var b = Invert(Gradient(g, r));
                for (int j = 0; j < rows.Count; j++)
                {
                    double c = Dot(normals[j], b) - defect[j];
                    for (int k = 0; k < N; k++)
                        b[k] -= c * duals[j][k];
                }
                for (int k = 0; k < N; k++)
                    b[k] *= -scale[k];
                return b;
            }
            var r = Residual(x);
            var d = Solve(r, rhs);
            var jd = J(x, d);

            bool push = rows.Count > 1 && Math.Abs(Defect(x)[^1]) > .001;
            double alpha = Math.Min(push ? 1 : .32, .12 * Norm(x) / Norm(d));
            double rr = Dot(r, r);
            for (; alpha >= .0001; alpha *= .5)
            {
                // Correct curvature with the same factorization, targeting the
                // linearized residual and the interpolated constraint values.
                var y = Step(x, d, alpha);
                var expect = Add(r, jd, alpha);
                double prev = double.MaxValue;
                for (int pass = 0; pass < 10; pass++)
                {
                    var v = Residual(y);
                    var err = Add(v, expect, -1);
                    var def = Defect(y);
                    var b = transform.Select((tr, j) => Dot(tr, def) - (1 - alpha) * rhs[j]).ToArray();
                    double dist = Norm(err);
                    if (dist < 1e-10 || dist >= prev * .995 || pass == 9)
                    {
                        bool ok = push ? dist < .08 * Norm(r) : Dot(v, v) < rr;
                        if (ok && Norm(b) < 1e-7)
                        {
                            x = Normalize(y, target);
                            Console.WriteLine($"{label} {it} step={alpha:G4} pass={pass} e={Norm(Residual(x)) / 8:G12} contrast={Dot(contrast, Weights(x)):G8} asym={Norm(Center(Weights(x))):G7}");
                            goto next;
                        }
                        break;
                    }
                    prev = dist;
                    y = Step(y, Solve(err, b));
                }
            }
            Console.WriteLine("stalled");
            break;
        next:
            ;
        }
        return x;
    }
    static double target;
    static double[] contrast = [];
    static void Main(string[] args)
    {
        System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
        if (args is ["verify"] or ["verify", _])
        {
            if (args.Length == 2)
                curve = args[1];
            Verify();
            return;
        }
        if (args.Length != 7)
            throw new ArgumentException("Expected blasDir curveDir tripleStart contrast pushSteps heldSteps releaseSteps or verify [curveDir]");
        LabBlas.Load(args[0]);
        curve = args[1];
        args = args[2..];
        var x = Read("trial", "corrected");
        target = Mass(x) - 1e-9;
        List<double[]> rows = [Enumerable.Repeat(1.0, 47).ToArray()];
        foreach (string key in new[] { "d", "e" })
        {
            var v = Read("plane", key);
            rows.Add(Ortho(Center(Weights(x).Select((w, i) => w * Rate(x, v, i * 48)).ToArray()), rows.Skip(1).ToList()));
        }
        int t = int.Parse(args[0]);
        double amount = double.Parse(args[1]);
        if (t < 0 || t > 42 || t % 3 != 0)
            throw new ArgumentOutOfRangeException(nameof(t));
        var c = new double[47];
        c[t] = 1;
        c[t + 1] = -1;
        contrast = Ortho(c, rows.Skip(1).ToList());
        rows.Add(contrast);
        string name = $"case-{t}-{amount}";
        void Save(string stage, double[] y)
        {
            var w = Weights(y);
            var a = Center(w);
            var e = Norm(Residual(y)) / 8;
            var stats = new
            {
                name,
                stage,
                error = e,
                ratio = e * 8 / Norm(Residual(x)),
                norm = Mass(y) / 8,
                contrast = Dot(contrast, w),
                asym = Norm(a),
                offPlane = Norm(Add(Add(a, rows[1], -Dot(a, rows[1])), rows[2], -Dot(a, rows[2]))),
                plane = Math.Sqrt(Math.Pow(Dot(a, rows[1]), 2) + Math.Pow(Dot(a, rows[2]), 2)),
                pair = new[] { w[t], w[t + 1], w[t + 2] },
                weightShift = Norm(Add(w, Weights(x), -1)) / Norm(Weights(x)),
                tensorShift = Norm(Add(Residual(y), Residual(x), -1)) / Norm(Residual(x))
            };
            Console.WriteLine(JsonSerializer.Serialize(stats));
            File.WriteAllText($"{name}-{stage}.json", JsonSerializer.Serialize(new
            {
                stats,
                corrected = y
            }));
        }
        Save("base", x);
        var seed = Refine(x, rows, [target, 0, 0, amount], int.Parse(args[2]), "push");
        Save("seed", seed);
        var y = Refine(seed, rows, [target, 0, 0, Dot(contrast, Weights(seed))], int.Parse(args[3]), "pin");
        Save("held", y);
        Save("free", Refine(y, [rows[0]], [target], int.Parse(args[4]), "release"));
    }
}
