// For a one-dimensional residual slice image, a nonzero simple
// representative modulo the current pair span completes it in one term.
internal static class RankSliceExtension
{
    private sealed class Space(int p)
    {
        private readonly int[]?[] basis = new int[256][];
        private readonly List<int> pivots = [];
        internal void Reduce(int[] row)
        {
            foreach (int i in pivots)
            {
                int v = row[i];
                if (v == 0)
                    continue;
                var b = basis[i]!;
                for (int j = i; j < 256; j++)
                    row[j] = (row[j] + p * p - v * b[j]) % p;
            }
        }
        internal void Insert(int[] row)
        {
            Reduce(row);
            int i = Array.FindIndex(row, x => x != 0);
            if (i < 0)
                return;
            int inv = 1;
            while (row[i] * inv % p != 1)
                inv++;
            for (int j = i; j < 256; j++)
                row[j] = row[j] * inv % p;
            basis[i] = row;
            pivots.Insert(~pivots.BinarySearch(i), i);
        }
    }
    internal static bool Extends(int[][] pairs, int[] residual, int p, IEnumerable<int[]> archived)
    {
        var span = new Space(p);
        foreach (var pair in pairs)
            span.Insert(pair.ToArray());
        int[] m = residual.ToArray();
        span.Reduce(m);
        int k = Array.FindIndex(m, v => v != 0);
        if (k < 0)
            return false;
        // A representative supported on one row or one column is simple.
        for (int a = 0; a < 2; a++)
            for (int i = 0; i < 16; i++)
            {
                int At(int j) => a == 0 ? 16 * i + j : 16 * j + i;
                int t = 0;
                while (t < 16 && residual[At(t)] == 0)
                    t++;
                if (t == 16)
                    continue;
                var projected = new Space(p);
                for (int j = 0; j < 16; j++)
                {
                    var unit = new int[256];
                    unit[At(j)] = 1;
                    span.Reduce(unit);
                    projected.Insert(unit);
                }
                int[] probe = m.ToArray();
                projected.Reduce(probe);
                if (probe.All(x => x == 0))
                    return true;
            }
        foreach (var candidate in archived)
        {
            var v = candidate.ToArray();
            span.Reduce(v);
            if (v[k] == 0)
                continue;
            int j = 0;
            while (j < 256 && (m[k] * v[j] - m[j] * v[k]) % p == 0)
                j++;
            if (j == 256)
                return true;
        }
        return false;
    }
}
