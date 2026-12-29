using System.Text.Json;
using static System.Math;

internal static partial class Program
{
    static double Dot(double[] a, double[] b) => a.Zip(b, (x, y) => x * y).Sum();
    static double Norm(double[] x) => Sqrt(Dot(x, x));
    static double[] Scale(double[] x, double k) => x.Select(v => v * k).ToArray();
    static double[] Add(double[] x, double[] y, double k) => x.Zip(y, (a, b) => a + k * b).ToArray();
    static int[] Range(int count) => Enumerable.Range(0, count).ToArray();
    static double[][][] Read(string file, out double[][][] original)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(file));
        var x = doc.RootElement.GetProperty("corrected").Deserialize<double[]>()!;
        var f = Range(3).Select(m => Range(47).Select(i => x.Skip(i * 48 + m * 16).Take(16).ToArray()).ToArray()).ToArray();
        original = f.Select(rows => rows.ToArray()).ToArray();
        var w = Range(47).Select(i => Norm(f[0][i]) * Norm(f[1][i]) * Norm(f[2][i])).ToArray();
        var g = f.Select(rows => rows.Select(v => Scale(v, 1 / Norm(v))).ToArray()).ToArray();
        foreach (var (d, p, q, r, t) in new[] { (3, 26, 32, 40, 44), (4, 24, 30, 41, 42), (5, 25, 31, 39, 43) })
        {
            double Cosine(int m, int i, int j) => Dot(g[m][i], g[m][j]);
            int c = Range(3).MinBy(m => Abs(Cosine(m, p, r))), a = (c + 1) % 3, b = (c + 2) % 3;
            double u = Cosine(a, d, p), v = Cosine(a, d, q), y = Cosine(a, p, q);
            void Fold(int i, int j, int free, int shared, double coeff)
            {
                var h = Add(Scale(g[free][i], w[i]), g[free][j], w[j] * Cosine(a, i, j) * Cosine(shared, i, j));
                h = Add(h, g[free][d], w[d] * coeff * Cosine(shared, i, d));
                foreach (int m in Range(3))
                    f[m][i] = m == free ? h : g[m][i];
            }
            Fold(p, r, c, b, (u - y * v) / (1 - y * y));
            Fold(q, t, b, c, (v - y * u) / (1 - y * y));
        }
        return f.Select(z => z[6..39]).ToArray();
    }

    static double[][] Coordinates(double[][] rows, int[] pivots)
    {
        var v = rows.Select(x => Scale(x, 1 / Norm(x))).ToArray();
        var result = v.Select(_ => new double[11]).ToArray();

        for (int k = 0; k < 11; k++)
        {
            int i = pivots[k] < 0 ? Range(33).MaxBy(j => Norm(v[j])) : pivots[k];
            pivots[k] = i;
            var e = Scale(v[i], 1 / Norm(v[i]));
            var b = new double[11];
            b[k] = 1;
            b = Scale(Add(b, result[i], -1), 1 / Norm(v[i]));
            for (int j = 0; j < 33; j++)
            {
                double d = Dot(e, v[j]);
                result[j] = Add(result[j], b, d);
                v[j] = Add(v[j], e, -d);
            }
        }
        return result;
    }

    static void Main(string[] args)
    {
        Run(args);
    }
}
