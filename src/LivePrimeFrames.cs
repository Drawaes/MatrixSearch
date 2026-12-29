using System.Numerics;

internal static partial class RankGpu
{
    // Matrices on consecutive legs share a space. Conjugate by compatible
    // frames so all changes cancel when evaluating the trace tensor.
    internal static BigInteger[] PrimeFrame(BigInteger[] x, int p, BigInteger m)
    {
        var left = new BigInteger[3][];
        var right = new BigInteger[3][];
        for (int axis = 0; axis < 3; axis++)
        {
            var columns = new List<BigInteger[]>();
            for (int t = 16 * axis; t < x.Length; t += Width)
            {
                int pivot = Array.FindIndex(x, t, 16, v => v % p != 0) - t;
                if (pivot < 0)
                    continue;
                bool line = true;
                for (int k = 0; k < 16; k++)
                    if ((x[t + k] * x[t + pivot] - x[t + 4 * (k / 4) + pivot % 4] * x[t + 4 * (pivot / 4) + k % 4]) % p != 0)
                    {
                        line = false;
                        break;
                    }
                if (line)
                    columns.Add(Enumerable.Range(0, 4).Select(j => x[t + 4 * j + pivot % 4]).ToArray());
            }
            for (int i = 0; i < 4; i++)
            {
                var e = new BigInteger[4];
                e[i] = 1;
                columns.Add(e);
            }
            var inv = left[axis] = new BigInteger[16];
            var basis = right[axis] = new BigInteger[16];
            for (int j = 0; j < 4; j++)
                inv[5 * j] = 1;
            int r = 0;
            foreach (var col in columns)
            {
                var y = Apply(inv, col, 1);
                if (r == 4)
                {
                    if (y.Any(v => v % p == 0))
                        continue;
                    // A fifth line fixes the four independent column scales.
                    for (int i = 0; i < 4; i++)
                    {
                        var unit = UnitInverse(y[i], m, p);
                        for (int j = 0; j < 4; j++)
                        {
                            basis[j * 4 + i] = Canon(basis[j * 4 + i] * y[i], m);
                            inv[i * 4 + j] = Canon(inv[i * 4 + j] * unit, m);
                        }
                    }
                    break;
                }
                int row = Array.FindIndex(y, r, v => v % p != 0);
                if (row < 0)
                    continue;
                (y[r], y[row]) = (y[row], y[r]);
                var scale = UnitInverse(y[r], m, p);
                for (int j = 0; j < 4; j++)
                {
                    basis[j * 4 + r] = col[j];
                    (inv[r * 4 + j], inv[row * 4 + j]) = (inv[row * 4 + j], inv[r * 4 + j]);
                    inv[r * 4 + j] = Canon(inv[r * 4 + j] * scale, m);
                    for (int h = 0; h < 4; h++)
                        if (h != r)
                            inv[4 * h + j] = Canon(inv[4 * h + j] - y[h] * inv[r * 4 + j], m);
                }
                r++;
            }
            if (r != 4 || Apply(inv, basis, 4).Where((z, i) => z != (i % 5 == 0 ? 1 : 0)).Any())
                throw new InvalidDataException("Invalid prime-power frame");
        }
        var result = new BigInteger[x.Length];
        for (int t = 0; t < x.Length; t += 16)
        {
            int a = t / 16 % 3;
            Apply(Apply(left[a], x[t..(t + 16)], 4), right[(a + 1) % 3], 4).CopyTo(result, t);
        }
        return result;

        BigInteger[] Apply(BigInteger[] f, BigInteger[] g, int width)
        {
            var z = new BigInteger[width * 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < width; j++)
                {
                    for (int k = 0; k < 4; k++)
                        z[i * width + j] += f[4 * i + k] * g[k * width + j];
                    z[i * width + j] = Canon(z[i * width + j], m);
                }
            return z;
        }
    }

    internal static string? RecoverPrime(BigInteger[] x, int p, BigInteger m)
    {
        var input = new double[x.Length];
        for (int t = 0; t < x.Length; t += Width)
        {
            BigInteger weight = 1;
            for (int a = 0; a < 3; a++)
            {
                var leg = ShortLeg(x.AsSpan(t + 16 * a, 16).ToArray(), m, p, out var s);
                if (leg == null)
                    return null;
                weight = Canon(weight * s, m);
                for (int j = 0; j < 16; j++)
                    input[t + 16 * a + j] = (double)leg[j];
            }
            BigInteger num = weight, den = 1, r = m, q = 0;
            while (2 * num * num > m)
            {
                var step = r / num;
                (r, num) = (num, r - step * num);
                (q, den) = (den, q - step * den);
            }
            if (num == 0 || den % p == 0 || Canon(num - weight * den, m) != 0)
                return null;
            for (int j = 0; j < 16; j++)
                input[t + 32 + j] *= (double)num / (double)den;
        }
        // Floating coefficients only propose a candidate. Publication requires
        // exact replay over all 4096 coordinates and a separate rational check.
        return LiveReconstruction.Recover(input, null);
    }
}
