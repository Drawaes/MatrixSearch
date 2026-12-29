using System.Globalization;
using System.Numerics;
using System.Text.Json;

// Parse the certificate independently, expand its polynomials through
// degree three, and evaluate every matrix-unit pair in output coordinates.
internal static class Replay
{
    private static (BigInteger P, BigInteger Q) Parse(string text)
    {
        string[] parts = text.Split('/');
        if (parts.Length is < 1 or > 2)
            throw new InvalidDataException(text);
        BigInteger p = BigInteger.Parse(parts[0], CultureInfo.InvariantCulture);
        BigInteger q = parts.Length == 2 ? BigInteger.Parse(parts[1], CultureInfo.InvariantCulture) : 1;
        if (q <= 0 || BigInteger.GreatestCommonDivisor(p, q) != 1)
            throw new InvalidDataException(text);
        return (p, q);
    }

    internal static bool Check(string json, int rank, int d, int denominator = 1)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        string field = d == 0 ? "Q" : d == -1 ? "Q(i)" : $"Q(sqrt({d}))";
        if (root.GetProperty("Field").GetString() != field || root.GetProperty("Side").GetInt32() != 4 ||
            string.IsNullOrEmpty(root.GetProperty("Origin").GetString()) ||
            root.GetProperty("Terms").GetArrayLength() != rank ||
            (d == 0 ? root.TryGetProperty("Radicand", out _) : root.GetProperty("Radicand").GetInt32() != d))
            return false;

        BigInteger scale = 1;
        bool hasDenominator = false;
        var values = new List<(BigInteger P, BigInteger Q)>();
        void Add(string text)
        {
            var v = Parse(text);
            if (v.Q == denominator)
                hasDenominator = true;
            scale = scale / BigInteger.GreatestCommonDivisor(scale, v.Q) * v.Q;
            values.Add(v);
        }
        foreach (var term in root.GetProperty("Terms").EnumerateArray())
            foreach (string leg in new[] { "U", "V", "W" })
            {
                if (term.GetProperty(leg).GetArrayLength() != 16)
                    return false;
                foreach (var z in term.GetProperty(leg).EnumerateArray())
                {
                    if (d == 0)
                    {
                        Add(z.GetString()!);
                        Add("0");
                    }
                    else
                    {
                        if (z.GetArrayLength() != 2)
                            return false;
                        Add(z[0].GetString()!);
                        Add(z[1].GetString()!);
                    }
                }
            }
        var f = values.Select(v => v.P * (scale / v.Q)).ToArray();
        if (!hasDenominator || f.Chunk(32).Any(leg => leg.All(x => x == 0)) ||
            (d != 0 && !f.Where((_, i) => i % 2 == 1).Any(x => x != 0)))
            return false;

        BigInteger cube = scale * scale * scale;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    BigInteger[] poly = new BigInteger[4];
                    for (int t = 0; t < f.Length; t += 96)
                    {
                        int a = t + 2 * i, b = t + 32 + 2 * j, c = t + 64 + 2 * (k % 4 * 4 + k / 4);
                        if (f[a] == 0 && f[a + 1] == 0 || f[b] == 0 && f[b + 1] == 0)
                            continue;
                        for (int u = 0; u <= 1; u++)
                            for (int v = 0; v <= 1; v++)
                                for (int w = 0; w <= 1; w++)
                                    poly[u + v + w] += f[a + u] * f[b + v] * f[c + w];
                    }
                    bool one = i % 4 == j / 4 && k == i / 4 * 4 + j % 4;
                    if (poly[0] + d * poly[2] != (one ? cube : 0) || poly[1] + d * poly[3] != 0)
                        return false;
                }
        return true;
    }
}
