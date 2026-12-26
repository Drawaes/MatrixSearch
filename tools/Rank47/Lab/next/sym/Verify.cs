using System.Text.Json;

partial class Joint
{
    // For fixed singletons the minimum within-triple sum of squares is
    // achieved by sorted consecutive triples (rearrangement inequality).
    static double Regroup(double[] w)
    {
        var sorted = w.Order().ToArray();
        double best = double.PositiveInfinity;
        for (int i = 0; i < 46; i++)
            for (int j = i + 1; j < 47; j++)
            {
                double cost = 0, a = 0, b = 0;
                int n = 0;
                for (int k = 0; k < 47; k++)
                {
                    if (k == i || k == j)
                        continue;
                    double v = sorted[k];
                    switch (n++ % 3)
                    {
                        case 0:
                            a = v;
                            break;
                        case 1:
                            b = v;
                            break;
                        default:
                            cost += ((a - b) * (a - b) + (a - v) * (a - v) + (b - v) * (b - v)) / 3;
                            break;
                    }
                }
                best = Math.Min(best, cost);
            }
        return Math.Sqrt(best);
    }

    static void Verify()
    {
        var x = Read("trial", "corrected");
        var w0 = Weights(x);
        var r0 = Residual(x);
        List<double[]> masses = [], tensors = [];
        foreach (var key in new[] { "d", "e" })
        {
            var d = Read("plane", key);
            masses.Add(Ortho(Center(w0.Select((w, i) => w * Rate(x, d, 48 * i)).ToArray()), masses));
            tensors.Add(Ortho(J(x, d), tensors));
        }
        static double Outside(double[] v, List<double[]> basis)
        {
            foreach (var q in basis)
                v = Add(v, q, -Dot(q, v));
            return Norm(v);
        }
        Console.WriteLine("file,norm,error,ratio,asym,offPlane,regroup,minWeight,maxWeight,relativeWeightChange,relativeTensorChange,tensorOutsideFraction");
        void Check(string name, double[] y)
        {
            var r = Residual(y);
            var w = Weights(y);
            var dr = Add(r, r0, -1);
            var a = Center(w);
            if (!(Math.Abs(Mass(y) - Mass(x)) < 1e-7 && Mass(y) <= 32768 && double.IsFinite(Norm(r))))
                throw new Exception(name);
            double frac = Norm(dr) > 0 ? Outside(dr, tensors) / Norm(dr) : 0;
            Console.WriteLine($"{name},{Mass(y) / 8:G16},{Norm(r) / 8:G15},{Norm(r) / Norm(r0):G13},{Norm(a):G10},{Outside(a, masses):G10},{Regroup(w):G10},{w.Min():G10},{w.Max():G10},{Norm(Add(w, w0, -1)) / Norm(w0):G10},{Norm(dr) / Norm(r0):G10},{frac:G10}");
        }
        Check("trial-4096", x);
        foreach (string file in Directory.GetFiles(".", "case-*.json").Order())
        {
            if (file.EndsWith("-base.json"))
                continue;
            using var doc = JsonDocument.Parse(File.ReadAllText(file));
            var y = doc.RootElement.GetProperty("corrected").Deserialize<double[]>()!;
            Check(Path.GetFileNameWithoutExtension(file), y);
            if (Math.Abs(Norm(Residual(y)) / 8 - doc.RootElement.GetProperty("stats").GetProperty("error").GetDouble()) > 1e-15)
                throw new Exception(file);
        }
    }
}
