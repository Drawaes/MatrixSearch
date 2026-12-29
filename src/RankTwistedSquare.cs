internal static class TwistedSquare
{
    private static readonly int[][] maps = Enumerable.Range(0, 81).Select(n =>
        new[] { n % 3 - 1, n / 3 % 3 - 1, n / 9 % 3 - 1, n / 27 - 1 })
        .Where(a => a.FirstOrDefault(v => v != 0) == 1 && a[0] * a[3] != a[1] * a[2]).ToArray();
    private static readonly int[] identity = [1, 0, 0, 1];
    private static readonly int[] square = BorderSubsets.TensorSquare(7).Select(v => v > 3 ? v - 7 : v).ToArray();
    private static int[] InverseTwice(int[] g)
    {
        int t = 2 / (g[0] * g[3] - g[1] * g[2]);
        return [t * g[3], -t * g[1], -t * g[2], t * g[0]];
    }
    // All factors use denominator two in integer mode. One independent
    // basis change on each internal wire cancels around the trace.
    public static int[] Seed(int p, int mode, Random rng)
    {
        if (maps.Length != 24)
            throw new InvalidOperationException();
        int[] result = new int[square.Length];
        for (int i = 0; i < 7; i++)
        {
            int aligned = i switch { 2 or 3 => 2, 1 or 4 => 0, _ => 1 };
            int[][] g = Enumerable.Range(0, 3).Select(a => i == 0 || mode == 0 ||
                mode == 1 && a != aligned ? identity : maps[rng.Next(maps.Length)]).ToArray();
            for (int a = 0; a < 3; a++)
            {
                int[] x = g[a], y = InverseTwice(g[(a + 1) % 3]);
                for (int j = 0; j < 7; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        int offset = 48 * (7 * i + j) + 16 * a;
                        int start = offset + (k & 10);
                        int row = (k & 4) >> 1, col = k & 1;
                        int v = x[row] * (square[start] * y[col] + square[start + 1] * y[col + 2]) +
                            x[row + 1] * (square[start + 4] * y[col] + square[start + 5] * y[col + 2]);
                        result[offset + k] = p == 0 ? v : (v * ((p + 1) / 2) % p + p) % p;
                    }
            }
        }
        return result;
    }

    public static int[] SelectSubset(int[] data, int k, FiniteBorder f, Random rng, int drop = 0)
    {
        int[] best = [];
        int score = int.MinValue;
        for (int pass = 0; pass < 8; pass++)
        {
            int[] draw = BorderSubsets.Pick(data, k, f, pass % 2, rng);
            int[] corank = Enumerable.Range(0, 3).Select(a => k - f.Rank(
                FiniteBorder.New(16, k, (i, j) => data[48 * draw[j] + 16 * a + i]))).Order().ToArray();
            // Solve needs min corank >= drop and median corank <= drop + 2.
            // Favor a square control or one extra column for a reduction.
            int median = drop == 0 ? 0 : drop + 1;
            int value = -16 * Math.Abs(corank[0] - drop) - 8 * Math.Abs(corank[1] - median) - corank[2];
            if (value > score)
            {
                score = value;
                best = draw;
            }
        }
        return best;
    }
}
