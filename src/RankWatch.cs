using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_watch47")]
    private static unsafe partial int WatchKernel(byte* parent, int* unit, byte* target, byte* starts, int count,
        int* selected, int* scores, uint seed, int strength, int steps);

    private static unsafe int[] WatchedScores(int[] parent, byte[] target, byte[] starts, uint seed, int strength,
        int[] bad, out int[] penalties, bool validate = false)
    {
        int n = starts.Length / 2256;
        if (parent.Length != 2256 || parent.Any(x => x < 0 || x > 2) || target.Length != 4096 || n * 2256 != starts.Length ||
            bad.Length != n || n < 2 || n % 2 != 0)
            throw new InvalidDataException("Watch inputs");
        var bytes = Array.ConvertAll(parent, x => (byte)x);
        var list = new int[384];
        var packed = new int[2 * n];
        fixed (byte* a = bytes, t = target, b = starts)
        fixed (int* unit = Projective8, d = list, r = packed)
        {
            int rc = WatchKernel(a, unit, t, b, n, d, r, seed, strength, 282);
            if (rc != 0)
                throw new Exception("Ternary watch CUDA error " + rc);
        }
        var scores = new int[n];
        penalties = new int[n];
        for (int i = 0; i < n; i++)
        {
            scores[i] = packed[2 * i] % 4097;
            bad[i] = packed[2 * i] / 4097;
            penalties[i] = packed[2 * i + 1];
            if (bad[i] is < 0 or > 48 || scores[i] < 0 || penalties[i] is < 0 or > 6144)
                throw new InvalidDataException("Watch score");
            if (!validate)
                continue;
            var terms = Array.ConvertAll(starts[(2256 * i)..(2256 * i + 2256)], x => (int)x);
            var err = FieldResidual(terms, 3);
            int sum = 0;
            for (int j = 0; j < 384; j++)
            {
                var v = Contraction(list[j]);
                int rank = 0;
                var span = new ModularRows(4, 3);
                for (int k = 0; k < 4; k++)
                    if (span.Add(v[(k * 4)..(k * 4 + 4)]))
                        rank++;
                sum += Math.Max(0, 4 * rank - Word(terms, j / 128, v).Count(z => z != 0));
            }
            if (sum != penalties[i] || scores[i] != err.Count(x => x != 0) || bad[i] != SingularCorners(err, 3))
                throw new Exception("Watch CPU discrepancy");
        }
        return scores;
    }
    private static void TestWatch(int[] point, byte[] target)
    {
        var f = point[..2256];
        var data = Array.ConvertAll(f, v => (byte)v);
        foreach (int strength in new[] { 0, -4 })
        {
            byte[] starts = [.. data, .. data, .. data, .. data];
            starts[0] = starts[2256] = (byte)((starts[0] + 1) % 3);
            WatchedScores(f, target, starts, 71, strength, new int[4], out _, true);
            if (strength == 0 && (!starts.AsSpan(0, 2256).SequenceEqual(starts.AsSpan(2256, 2256)) ||
                !starts.AsSpan(4512, 2256).SequenceEqual(starts.AsSpan(6768, 2256))))
                throw new Exception("Unequal watch controls");
        }
        Console.WriteLine("Verified CUDA ternary watch penalties, residuals, projected blocks and paired controls.");
    }
}
