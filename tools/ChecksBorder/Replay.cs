using System.Globalization;
using System.Numerics;
using System.Text.Json.Nodes;

// Independent interpolation at 0,...,3d. Evaluate the JSON legs as written
// and multiply each pair of matrix units in ordinary output coordinates.
internal static class Replay
{
    private static long[] Weights(int n, int sample)
    {
        long[] w = new long[n + 1];
        w[0] = 1;
        for (int k = 0; k <= n; k++)
        {
            if (k == sample)
                continue;
            for (int j = n; j >= 1; j--)
                w[j] = w[j - 1] - k * w[j];
            w[0] *= -k;
        }
        // Lagrange basis times n!, leaving all coefficients integral.
        int choose = 1;
        for (int j = 1; j <= sample; j++)
            choose = choose * (n + 1 - j) / j;
        return w.Select(x => (n - sample) % 2 == 0 ? choose * x : -choose * x).ToArray();
    }

    internal static bool Check(JsonNode root, int d)
    {
        if (root["Side"]!.GetValue<int>() != 4 || root["Field"]!.GetValue<string>() != "Q")
            return false;
        if (d > 0 && (root["Kind"]!.GetValue<string>() != "FormalBorder" ||
            root["TargetOrder"]!.GetValue<int>() != d || root["Degree"]!.GetValue<int>() != d))
            return false;
        var terms = root["Terms"]!.AsArray();
        var x = new (BigInteger P, BigInteger Q)[terms.Count * 48 * (1 + d)];
        BigInteger den = 1;
        int index = 0;
        foreach (var term in terms)
            foreach (string leg in new[] { "U", "V", "W" })
            {
                var data = term![leg]!.AsArray();
                if (d > 0 && data.Count != d + 1)
                    return false;
                for (int i = 0; i <= d; i++)
                {
                    var row = d == 0 ? data : data[i]!.AsArray();
                    if (row.Count != 16)
                        return false;
                    foreach (var item in row)
                    {
                        string[] parts = item!.GetValue<string>().Split('/');
                        var p = BigInteger.Parse(parts[0], CultureInfo.InvariantCulture);
                        var q = parts.Length == 1 ? 1 : BigInteger.Parse(parts[1], CultureInfo.InvariantCulture);
                        if (q <= 0 || BigInteger.GreatestCommonDivisor(p, q) != 1)
                            return false;
                        den = den / BigInteger.GreatestCommonDivisor(den, q) * q;
                        x[index++] = (p, q);
                    }
                }
            }

        int n = 3 * d;
        var coeff = new BigInteger[d + 1, 4096];
        BigInteger factor = den * den * den;
        for (int sample = 0; sample <= n; sample++)
        {
            if (sample > 0)
                factor *= sample;
            long[] w = Weights(n, sample);
            var values = new BigInteger[terms.Count * 48];
            for (int leg = 0; leg < terms.Count * 3; leg++)
                for (int j = 0; j < 16; j++)
                    for (int k = d; k >= 0; k--)
                    {
                        var frac = x[(leg * (d + 1) + k) * 16 + j];
                        ref var v = ref values[leg * 16 + j];
                        v = sample * v + frac.P * (den / frac.Q);
                    }
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        BigInteger sum = 0;
                        for (int t = 0; t < values.Length; t += 48)
                            sum += values[t + i] * values[t + 16 + j] * values[t + 32 + k % 4 * 4 + k / 4];
                        for (int a = 0; a <= d; a++)
                            coeff[a, i * 256 + j * 16 + k] += w[a] * sum;
                    }
        }
        for (int a = 0; a <= d; a++)
            for (int h = 0; h < 4096; h++)
            {
                int i = h / 256, j = h / 16 % 16, k = h % 16;
                bool one = a == d && i % 4 == j / 4 && k == i / 4 * 4 + j % 4;
                if (coeff[a, h] != (one ? factor : 0))
                    return false;
            }
        return true;
    }
}
