using System.Numerics;
using System.Text.Json;

internal record Product(int[] Coeff, BigInteger P, BigInteger Q);
internal record Certificate(Product[] Terms)
{
    public static Certificate FromGrid(int[] grid) =>
        new(grid.Chunk(48).Select(chunk => new Product(chunk, 1, BigInteger.Pow(720720, 3))).ToArray());

    // Compare rank-one summands in the coordinates used for recovery.
    // Independent of the two free scalings per term.
    public double Distance(double[] x)
    {
        double worst = 0;
        for (int r = 0; r < Terms.Length; r++)
        {
            var (v, p, q) = Terms[r];
            double factor = (double)p / (double)q;
            double error = 0, norm = 0;
            for (int i = 0; i < 16; i++)
                for (int j = 16; j < 32; j++)
                    for (int k = 32; k < 48; k++)
                    {
                        double a = x[48 * r + i] * x[48 * r + j] * x[48 * r + k];
                        double b = factor * v[i] * v[j] * v[k];
                        norm += a * a;
                        error += (a - b) * (a - b);
                    }
            worst = Math.Max(worst, Math.Sqrt(error / norm));
        }
        return worst;
    }

    public bool Exact()
    {
        var tensor = new BigInteger[4096];
        BigInteger common = 1;
        foreach (var term in Terms)
            common = common / BigInteger.GreatestCommonDivisor(common, term.Q) * term.Q;
        foreach (var (v, p, q) in Terms)
        {
            BigInteger scale = common / q * p;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    if (v[i] == 0 || v[16 + j] == 0)
                        continue;
                    BigInteger w = scale * v[i] * v[16 + j];
                    for (int k = 0; k < 16; k++)
                        tensor[256 * i + 16 * j + k] += w * v[32 + k];
                }
        }
        return tensor.SequenceEqual(Formulas.Target(4).Select(z => z * common));
    }

    public string Serialize()
    {
        static string Format(BigInteger p, BigInteger q)
        {
            var gcd = BigInteger.GreatestCommonDivisor(p, q);
            return q == gcd ? (p / gcd).ToString() : $"{p / gcd}/{q / gcd}";
        }
        return JsonSerializer.Serialize(new
        {
            Side = 4,
            Terms = Terms.Select(t => new
            {
                U = t.Coeff[..16].Select(v => Format(v, 1)),
                V = t.Coeff[16..32].Select(v => Format(v, 1)),
                W = t.Coeff[32..].Select(v => Format(v * t.P, t.Q))
            })
        });
    }
}

// Separate path for the serialized artifact. Multiply each matrix-unit
// pair and compare each output against ordinary 4x4 multiplication.
internal static class Verify
{
    public static bool Check(string json, int rank)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        var terms = root.GetProperty("Terms");
        if (root.GetProperty("Side").GetInt32() != 4 || terms.GetArrayLength() != rank)
            return false;
        var data = new List<(BigInteger[] U, BigInteger[] V, BigInteger[] W)>();
        BigInteger scale = 1;
        foreach (var term in terms.EnumerateArray())
            foreach (var leg in new[] { "U", "V", "W" })
                foreach (var entry in term.GetProperty(leg).EnumerateArray())
                {
                    string[] parts = entry.GetString()!.Split('/');
                    if (parts.Length == 1)
                        continue;
                    BigInteger d = BigInteger.Parse(parts[1]);
                    if (parts.Length != 2 || d.Sign <= 0)
                        return false;
                    scale *= d / BigInteger.GreatestCommonDivisor(d, scale);
                }
        foreach (var t in terms.EnumerateArray())
        {
            BigInteger[] Read(string key) => t.GetProperty(key).EnumerateArray().Select(e =>
            {
                string[] parts = e.GetString()!.Split('/');
                return BigInteger.Parse(parts[0]) * scale / (parts.Length == 1 ? 1 : BigInteger.Parse(parts[1]));
            }).ToArray();
            var term = (Read("U"), Read("V"), Read("W"));
            if (new[] { term.Item1, term.Item2, term.Item3 }.Any(a => a.Length != 16 || a.All(z => z == 0)))
                return false;
            data.Add(term);
        }
        BigInteger unit = scale * scale * scale;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                var output = new BigInteger[4, 4];
                foreach (var (u, v, w) in data)
                {
                    BigInteger product = u[a] * v[b];
                    if (product.IsZero)
                        continue;
                    for (int row = 0; row < 4; row++)
                        for (int col = 0; col < 4; col++)
                            output[row, col] += product * w[4 * col + row];
                }
                for (int row = 0; row < 4; row++)
                    for (int col = 0; col < 4; col++)
                    {
                        bool one = row == a / 4 && a % 4 == b / 4 && col == b % 4;
                        if (output[row, col] != (one ? unit : 0))
                            return false;
                    }
            }
        return true;
    }
}
