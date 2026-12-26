using System.Text.Json;

internal static partial class Program
{
    // Undo the fold as a polynomial in t. Each large product carries t^-2,
    // each medium product t^-1. Only one leg per large product has a t term.
    static void Export(Model m, string path = "factors.json")
    {
        var y = m.X.Select(_ => new double[16]).ToArray();
        var w = m.V.ToArray();
        double[][] medium = new double[27][], slope = new double[27][];
        var z = Z(m);
        foreach (var (d, p, q, _, _) in Groups)
        {
            int u = 12 * (d - 3), v = 9 * (d - 3);
            var (a, f, l, r, t) = m.Blocks[d - 3];
            int b = (a + 1) % 3, c = (a + 2) % 3;
            Array.Copy(z, u, medium, v, 9);
            Array.Copy(m.D, u, slope, v, 9);
            medium[v + a] = Add(z[u + a], z[u + 9 + a]);
            slope[v + c] = m.D[u + 9 + c];
            y[Big(p, c)] = Scale(Add(r, z[u + c], f), -1);
            y[Big(q, b)] = Scale(Add(t, z[u + b], l), -1);
            w[Big(p, c)] = Add(w[Big(p, c)], slope[v + c], -f);
            w[Big(q, b)] = Add(w[Big(q, b)], slope[v + b], -l);
        }
        var remainder = Products(z, m.D, 1);
        var constant = Add(Add(J(m.X, w), J(medium, slope)), Sum(m.S));
        var gap = Add(constant, Target(), -1);
        double simple = Norm(Add(J(m.X, y), Sum(medium)));
        double check = Norm(Add(gap, Gap(m), -1));
        Console.WriteLine($"47 products: double pole {Norm(Sum(m.X)):G9} simple pole {simple:G9} constant gap {Norm(gap):G9} max {gap.Max(System.Math.Abs):G9} cross-check {check:G4}");
        if (!(simple < 1e-10 && check < 1e-10 && Norm(Sum(Products(m.X, y, 2))) == 0))
            throw new Exception("Unfold check failed");
        var data = new { m.N, m.X, Y = y, W = w, M = medium, D = slope, m.S, m.V, remainder };
        File.WriteAllText(path, JsonSerializer.Serialize(data) + "\n");
    }
}
