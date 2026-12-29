// Projective contractions x y^T of a multiplication axis have matrix
// rank 4. A representation needs at least four nonzero summands there.
// This cheap test is necessary only. Even a large support can cancel.
internal static class RankDirection
{
    internal sealed record Witness(int Axis, int[] X, int[] Y, int Support);

    private static int[][] Directions(int p)
    {
        var list = new List<int[]>();
        for (int i = 1; i < p * p * p * p; i++)
        {
            int[] d = [i % p, i / p % p, i / p / p % p, i / p / p / p];
            if (d.First(x => x != 0) == 1)
                list.Add(d);
        }
        return list.OrderBy(d => d.Count(t => t != 0)).ToArray();
    }
    private static readonly int[][] Three = Directions(3), Five = Directions(5);

    private static ulong[] DotTable(int[][] points, int p)
    {
        var table = new ulong[p * p * p * p * 3];
        for (int z = 0; z < p * p * p * p; z++)
            for (int j = 0; j < points.Length; j++)
            {
                var y = points[j];
                if (((z % p) * y[0] + (z / p % p) * y[1] + (z / p / p % p) * y[2] + z / p / p / p * y[3]) % p != 0)
                    table[3 * z + j / 64] |= 1UL << (j % 64);
            }
        return table;
    }
    private static readonly ulong[] Dot3 = DotTable(Three, 3), Dot5 = DotTable(Five, 5);
    internal static Witness? Find(int[] terms, int p, int first = 0)
    {
        var points = p == 3 ? Three : p == 5 ? Five : throw new ArgumentException("Unsupported field");
        int count = terms.Length / 48;
        var table = p == 3 ? Dot3 : Dot5;
        int blocks = (points.Length + 63) / 64;
        Span<ulong> ranks = stackalloc ulong[12];
        ulong last = (1UL << (points.Length % 64)) - 1;
        for (int a = 0; a < 3; a++)
        {
            int axis = (first + a) % 3;
            foreach (var x in points)
            {
                ranks.Clear();
                for (int i = 0; i < count; i++)
                {
                    int off = 48 * i + 16 * axis;
                    int code = 0;
                    for (int j = 3; j >= 0; j--)
                        code = code * p + (x[0] * terms[off + j] + x[1] * terms[off + 4 + j] +
                        x[2] * terms[off + 8 + j] + x[3] * terms[off + 12 + j]) % p;
                    if (code == 0)
                        continue;
                    // Bit j in ranks[4*h+k] means support >= k+1 for y[64*h+j].
                    bool complete = true;
                    for (int h = 0; h < blocks; h++)
                    {
                        ulong nz = table[3 * code + h];
                        int q = 4 * h;
                        ranks[q + 3] |= ranks[q + 2] & nz;
                        ranks[q + 2] |= ranks[q + 1] & nz;
                        ranks[q + 1] |= ranks[q] & nz;
                        ranks[q] |= nz;
                        complete &= ranks[q + 3] == (h == blocks - 1 ? last : ulong.MaxValue);
                    }
                    if (complete)
                        break;
                }
                for (int h = 0; h < blocks; h++)
                {
                    ulong missing = (h == blocks - 1 ? last : ulong.MaxValue) & ~ranks[4 * h + 3];
                    if (missing == 0)
                        continue;
                    int j = System.Numerics.BitOperations.TrailingZeroCount(missing), weight = 0;
                    while (weight < 3 && (ranks[4 * h + weight] & (1UL << j)) != 0)
                        weight++;
                    return new(axis, x, points[64 * h + j], weight);
                }
            }
        }
        return null;
    }

    // Embed the low-support direction in one coordinate of U. Apply the
    // inverse transpose on the contracted leg of each neighbor so that
    // sum Eij x Ejk x Eki is invariant. The same operations with opposite
    // signs undo the change because the two families act on different legs.
    internal static int Expose(int[] terms, int p, Witness hit, bool undo = false)
    {
        int a = hit.Axis, b = (a + 1) % 3, c = (a + 2) % 3;
        int row = Array.FindIndex(hit.X, t => t != 0), col = Array.FindIndex(hit.Y, t => t != 0);
        int sign = undo ? -1 : 1;
        for (int k = 0; k < terms.Length; k += 48)
        {
            int u = k + 16 * a, v = k + 16 * b, w = k + 16 * c;
            for (int i = 0; i < 4; i++)
                if (i != row && hit.X[i] != 0)
                    for (int j = 0; j < 4; j++)
                    {
                        int t = sign * hit.X[i];
                        terms[u + 4 * row + j] = (terms[u + 4 * row + j] + p * p + t * terms[u + 4 * i + j]) % p;
                        terms[w + 4 * j + i] = (terms[w + 4 * j + i] + p * p - t * terms[w + 4 * j + row]) % p;
                    }
            for (int i = 0; i < 4; i++)
                if (i != col && hit.Y[i] != 0)
                    for (int j = 0; j < 4; j++)
                    {
                        int t = sign * hit.Y[i];
                        terms[u + 4 * j + col] = (terms[u + 4 * j + col] + p * p + t * terms[u + 4 * j + i]) % p;
                        terms[v + 4 * i + j] = (terms[v + 4 * i + j] + p * p - t * terms[v + 4 * col + j]) % p;
                    }
        }
        return a * 16 + 4 * row + col;
    }
}
