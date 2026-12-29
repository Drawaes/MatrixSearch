using System.Numerics;
using System.Text.Json;

// Independent exact check: multiply polynomials of degree 1 three times and
// reduce coefficients of X^3 and X^2 only after summing over every term.
static class Replay
{
    static bool Identity(Z[] x, bool omega, int d)
    {
        BigInteger[] a = new BigInteger[x.Length], b = new BigInteger[x.Length];
        for (int t = 0; t < x.Length; t++)
        {
            double u = x[t].Real * d, v = x[t].Imaginary * d;
            a[t] = new BigInteger(Math.Round(omega ? u + v / Math.Sqrt(3) : u));
            b[t] = new BigInteger(Math.Round(omega ? 2 * v / Math.Sqrt(3) : v));
        }
        var p = new BigInteger[4096, 4];
        for (int t = 0; t < x.Length; t += 48)
            for (int i = t; i < t + 16; i++)
                for (int j = t + 16; j < t + 32; j++)
                {
                    BigInteger h = a[i] * a[j], l = b[i] * b[j], m = (a[i] + b[i]) * (a[j] + b[j]) - h - l;
                    if (h == 0 && l == 0 && m == 0)
                        continue;
                    for (int k = t + 32; k < t + 48; k++)
                    {
                        int index = 256 * (i - t) + 16 * (j - t - 16) + k - t - 32;
                        p[index, 0] += h * a[k];
                        p[index, 1] += h * b[k] + m * a[k];
                        p[index, 2] += m * b[k] + l * a[k];
                        p[index, 3] += l * b[k];
                    }
                }
        for (int i = 0; i < 4096; i++)
        {
            var re = p[i, 0] - p[i, 2] + (omega ? p[i, 3] : 0);
            var im = p[i, 1] - (omega ? p[i, 2] : p[i, 3]);
            if (im != 0 || re != (Target[i] == Z.One ? BigInteger.Pow(d, 3) : 0))
                return false;
        }
        return true;
    }

    public static void Check(Z[] x, Z[] scaled, string hit)
    {
        string[] parts = hit.Split('/');
        bool omega = parts[0] == "omega";
        int d = int.Parse(parts[1]);
        if (!Identity(x, omega, d) && !Identity(scaled, omega, d))
            throw new Exception("Exact replay failed");
    }

    public static Z[] Rescale(Z[] x, Z[] original)
    {
        var scaled = x.ToArray();
        for (int a = 0; a < x.Length; a += 48)
        {
            double u = Norm(original, a) / Norm(x, a), v = Norm(original, a + 16) / Norm(x, a + 16);
            for (int i = a; i < a + 16; i++)
            {
                scaled[i] *= u;
                scaled[i + 16] *= v;
                scaled[i + 32] /= u * v;
            }
        }
        return scaled;
    }

    public static void DirectoryCheck(string path)
    {
        int count = 0, total = 0;
        foreach (var file in Directory.EnumerateFiles(path, "*.json"))
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(file));
            var root = doc.RootElement;
            Z[] Read(string r, string i) => root.GetProperty(r).Deserialize<double[]>()!
                .Zip(root.GetProperty(i).Deserialize<double[]>()!, (a, b) => new Z(a, b)).ToArray();
            var x = Read("real", "imaginary");
            if (x.Length != 48 * root.GetProperty("rank").GetInt32() ||
                Math.Abs(Verify.Error(x) - root.GetProperty("final").GetDouble()) > 1e-10)
                throw new Exception(file);
            count++;
            var hits = root.GetProperty("hits").Deserialize<string[]>()!;
            if (hits.Length == 0)
                continue;
            var scaled = Rescale(x, Read("inputReal", "inputImag"));
            foreach (string hit in hits)
                Check(x, scaled, hit);
            total += hits.Length;
        }
        Console.WriteLine($"{path} checked {count} files and {total} exact field/denominator claims including duplicate snapshots");
    }
}
