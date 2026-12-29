internal static partial class RankGpu
{
    // Signed one-based indices in row-major order. W uses the trace convention.
    private static readonly (int[] U, int[] V, int[] W)[] TwoByTwo =
    [
        ([1,4],[1,4],[1,4]), ([3,4],[1],[2,-4]), ([1],[2,-4],[3,4]),
        ([4],[-1,3],[1,2]), ([1,2],[4],[-1,3]), ([-1,3],[1,2],[4]), ([2,-4],[3,4],[1])
    ];

    private static double[] TensorSeed(bool mixed)
    {
        var inner = mixed ? Enumerable.Range(0, 8).Select(t =>
        {
            int i = t / 4, j = t / 2 % 2, k = t % 2;
            return (U: new[] { 1 + 2 * i + j }, V: new[] { 1 + 2 * j + k }, W: new[] { 1 + 2 * k + i });
        }).ToArray() : TwoByTwo;
        double[] f = new double[TwoByTwo.Length * inner.Length * Width];
        int offset = 0;
        void Product(int[] outer, int[] sub)
        {
            foreach (int a in outer)
                foreach (int b in sub)
                {
                    int u = Math.Abs(a) - 1, v = Math.Abs(b) - 1;
                    int row = 2 * (u / 2) + v / 2, column = 2 * (u % 2) + v % 2;
                    f[offset + row * 4 + column] = Math.Sign(a * b);
                }
            offset += 16;
        }
        foreach (var outer in TwoByTwo)
            foreach (var sub in inner)
            {
                Product(outer.U, sub.U);
                Product(outer.V, sub.V);
                Product(outer.W, sub.W);
            }
        return f;
    }

    private static readonly double[] RecursiveSeed = TensorSeed(false), MixedSeed = TensorSeed(true);

    private static void SeedTensorProduct(Span<double> values, bool mixed, Random random)
    {
        double[] original = mixed ? MixedSeed : RecursiveSeed;
        int[] rows = [0, 1, 2, 3], inner = [0, 1, 2, 3], columns = [0, 1, 2, 3];
        random.Shuffle(rows);
        random.Shuffle(inner);
        random.Shuffle(columns);
        Span<double> reduced = stackalloc double[values.Length];
        DeleteTerms(original, reduced, random.NextInt64(long.MaxValue), random.Next(2) == 0);
        for (int t = 0; t < values.Length; t += Width)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    values[t + 4 * rows[i] + inner[j]] = reduced[t + 4 * i + j];
                    values[t + 16 + 4 * inner[i] + columns[j]] = reduced[t + 16 + 4 * i + j];
                    values[t + 32 + 4 * columns[i] + rows[j]] = reduced[t + 32 + 4 * i + j];
                }
    }
}
