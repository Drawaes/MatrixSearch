using System.Numerics;
using System.Text.Json;

internal static class Verify
{
    internal static void CheckError(double[][] x, Metrics result)
    {
        var reconstructed = new double[4096];
        for (int p = 0; p < x[0].Length; p += 16)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        reconstructed[256 * i + 16 * j + k] += x[0][p + i] * x[1][p + j] * x[2][p + k];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    reconstructed[256 * (i * 4 + j) + 16 * (j * 4 + k) + k * 4 + i]--;
        double error = Math.Sqrt(reconstructed.Sum(v => v * v)) / 8;
        if (!(Math.Abs(error - result.Error) < 1e-10))
            throw new InvalidDataException("Residual mismatch");
    }

    // Ordered by tensor entry, early exit on first failed equation.
    internal static bool Tensor(int[][] x, int d)
    {
        checked
        {
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        long sum = 0;
                        for (int t = 0; t < x[0].Length; t += 16)
                            sum += (long)x[0][t + i] * x[1][t + j] * x[2][t + k];
                        if (sum != (i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? d * d * d : 0))
                            return false;
                    }
        }
        return true;
    }

    // Independently execute the formula and ordinary multiplication on all matrix unit pairs.
    internal static bool Multiply(int[][] x, int d)
    {
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                var left = new BigInteger[4, 4];
                var right = new BigInteger[4, 4];
                var actual = new BigInteger[4, 4];
                left[a / 4, a % 4] = right[b / 4, b % 4] = 1;
                for (int t = 0; t < x[0].Length; t += 16)
                {
                    BigInteger u = 0, v = 0;
                    for (int r = 0; r < 4; r++)
                        for (int c = 0; c < 4; c++)
                        {
                            u += left[r, c] * x[0][t + r * 4 + c];
                            v += right[r, c] * x[1][t + r * 4 + c];
                        }
                    for (int r = 0; r < 4; r++)
                        for (int c = 0; c < 4; c++)
                            actual[r, c] += u * v * x[2][t + c * 4 + r];
                }
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < 4; c++)
                    {
                        BigInteger expected = 0;
                        for (int k = 0; k < 4; k++)
                            expected += left[r, k] * right[k, c];
                        if (actual[r, c] != expected * d * d * d)
                            return false;
                    }
            }
        return true;
    }

    internal static bool TryRecover(double[][] x, string? folder)
    {
        int n = x[0].Length;
        double[][] normalized = [new double[n], new double[n], new double[n]];
        int[][] rounded = [new int[n], new int[n], new int[n]];
        for (int t = 0; t < n; t += 16)
        {
            double u = 0, v = 0;
            for (int j = t; j < t + 16; j++)
            {
                u = Math.Max(u, Math.Abs(x[0][j]));
                v = Math.Max(v, Math.Abs(x[1][j]));
            }
            if (u * v == 0)
                continue;
            for (int j = t; j < t + 16; j++)
            {
                normalized[0][j] = x[0][j] / u;
                normalized[1][j] = x[1][j] / v;
                normalized[2][j] = x[2][j] * u * v;
            }
        }
        for (int d = 1; d <= 16; d *= 2)
        {
            for (int m = 0; m < 3; m++)
                for (int j = 0; j < n; j++)
                    rounded[m][j] = checked((int)Math.Round(normalized[m][j] * d));
            if (!Tensor(rounded, d))
                continue;
            if (!Multiply(rounded, d))
                throw new InvalidDataException("Exact verifiers disagree");
            if (folder != null)
            {
                string path = Path.Combine(folder, $"hit-{n / 16}-{Guid.NewGuid():N}.json");
                File.WriteAllText(path, JsonSerializer.Serialize(new { denominator = d, numerators = rounded }));
                Console.WriteLine($"Verified exact formula saved in {path}");
            }
            return true;
        }
        return false;
    }

    internal static void Controls()
    {
        foreach (var (x, d) in new[] { (Start.Rational, 4), (Start.Square, 1) })
        {
            int[][] grid = x.Select(row => row.Select(v => (int)(v * d)).ToArray()).ToArray();
            var s = new Solver(x);
            if (s.Measure().Error != 0 || !Tensor(grid, d) || !Multiply(grid, d))
                throw new Exception("Bad fixture");
            grid[0][0]++;
            if (Tensor(grid, d) || Multiply(grid, d))
                throw new Exception("Corruption accepted");
        }
        var perturbed = new Solver(Start.Square);
        var rng = new Random(331);
        foreach (var mode in perturbed.X)
            for (int j = 0; j < mode.Length; j++)
                mode[j] += .002 * rng.NextDouble() - .001;
        double before = perturbed.Measure().Error;
        perturbed.Balance();
        for (int i = 0; i < 5; i++)
            perturbed.Sweep(Step.Menu[0]);
        double after = perturbed.Measure().Error;
        if (after >= before || !TryRecover(perturbed.X, null))
            throw new Exception("Recovery control failed");
        Console.WriteLine($"Exact 48/49 and damaged controls passed. Noisy 49 {before:G7} -> {after:G7}, exact recovery passed.");
    }
}
