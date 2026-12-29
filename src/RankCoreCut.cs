using System.Numerics;

internal static class RankCoreCut
{
    static readonly int[] triples = Enumerable.Range(0, 256).Where(m => BitOperations.PopCount((uint)m) == 3).ToArray();
    static readonly int[] quads = Enumerable.Range(0, 256).Where(m => BitOperations.PopCount((uint)m) == 4).ToArray();
    static readonly (int q, int v, int t, int s)[] entries = (from q in Enumerable.Range(0, 70)
                                                              from v in Enumerable.Range(0, 8)
                                                              where (quads[q] & (1 << v)) != 0
                                                              let below = quads[q] & ((1 << v) - 1)
                                                              select (q, v, t: Array.IndexOf(triples, quads[q] ^ (1 << v)),
                                                                      s: 1 - 2 * ((int)BitOperations.PopCount((uint)below) % 2))).ToArray();

    // K maps exterior triples times the dual U space to exterior quadruples times W,
    // using exterior multiplication by V. A nonzero simple tensor contributes rank
    // C(7,3)=35. Twelve terms therefore give rank at most 420.
    // At equality the images of all twelve maps form a direct sum. Every vector in
    // ker K must be killed by EACH summand. For each hypothetical V x U pair this
    // imposes linear constraints. If fewer than twelve dimensions remain, the
    // twelve pairs must be dependent. Absorbing one into the other W factors then
    // gives at most eleven summands, contradicting rank 420.
    // The control bound also holds over Q: if rank over Q is exactly 420 and rank
    // mod p is 420, a nonzero pivot minor mod p lets a rational kernel basis reduce
    // to a full mod-p basis. The constraint rank over Q is at least the mod-p rank.
    // Use field-specific leaders only for tests over that field.
    internal static (int Rank, int Space) Test(int[] x, int p)
    {
        int[][] mat = Enumerable.Range(0, 560).Select(_ => new int[448]).ToArray();
        foreach (var (q, v, t, s) in entries)
            for (int u = 0; u < 8; u++)
                for (int w = 0; w < 8; w++)
                    mat[8 * q + w][8 * t + u] = s * x[64 * u + 8 * v + w];
        int rank = Reduce(mat, p, 421, out var pivots);
        if (rank != 420)
            return (rank, -1);
        var constraints = new List<int[]>();
        foreach (int free in Enumerable.Range(0, 448).Except(pivots))
        {
            var z = new int[448];
            z[free] = 1;
            for (int i = rank - 1; i >= 0; i--)
            {
                int col = pivots[i], sum = 0;
                for (int j = col + 1; j < 448; j++)
                    sum += mat[i][j] * z[j];
                z[col] = (-sum % p + p) % p;
            }
            int[][] rows = Enumerable.Range(0, 70).Select(_ => new int[64]).ToArray();
            foreach (var (q, v, t, s) in entries)
                for (int u = 0; u < 8; u++)
                    rows[q][8 * v + u] = s * z[8 * t + u];
            constraints.AddRange(rows);
        }
        return (rank, 64 - Reduce(constraints.ToArray(), p, 64, out _));
    }

    static int Reduce(int[][] m, int p, int stop, out List<int> pivots)
    {
        pivots = [];
        int height = m.Length, width = m[0].Length;
        var mod = Enumerable.Range(0, 64).Select(x => (x - 32 + p * 32) % p).ToArray();
        foreach (var row in m)
            for (int j = 0; j < width; j++)
                row[j] = (row[j] % p + p) % p;
        for (int c = 0; c < width && pivots.Count < stop; c++)
        {
            int r = pivots.Count, h = r;
            while (h < height && m[h][c] == 0)
                h++;
            if (h == height)
                continue;
            (m[r], m[h]) = (m[h], m[r]);
            var pivot = m[r];
            int inv = 1;
            while (inv * pivot[c] % p != 1)
                inv++;
            for (int j = c; j < width; j++)
                pivot[j] = pivot[j] * inv % p;
            for (int i = r + 1; i < height; i++)
            {
                var row = m[i];
                int a = row[c];
                if (a == 0)
                    continue;
                for (int j = c; j < width; j++)
                    row[j] = mod[32 + row[j] - a * pivot[j]];
            }
            pivots.Add(c);
        }
        return pivots.Count;
    }
}
