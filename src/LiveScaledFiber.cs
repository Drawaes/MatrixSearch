using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Generate all one-leg directions preserving m, projected onto the
        // failed parities at 2m. The same paired-factor matrix acts on each
        // of the 16 coordinates of the leg. Work over Z/(2m), where a pivot
        // of minimum valuation divides every entry in the remaining columns.
        internal static int[]? FiberRepair(Obstruction failure, int q, int axis, Random rng)
        {
            int m = failure.Modulus;
            var x = Array.ConvertAll(failure.Data, b => (int)b);
            int[][] rows = failure.Supports.ToArray();
            rng.Shuffle(rows);
            ulong rhs = (1UL << rows.Length) - 1;
            // At this precision two steps divisible by 2^ceil(log2(2m)/2)
            // have zero cross term modulo 2m, even on the same product.
            // This permits an exact joint solve across all three modes.
            if (ProjectFiber(x, rows, m, axis, rng, rhs, true) is { } joint && HasProducts(joint))
            {
                var residual = Residual(joint, q, 2 * m);
                if (residual.Any(v => v % m != 0) || !ClearsAll(residual, failure))
                    throw new InvalidDataException("Joint fibre replay failed");
                return joint;
            }
            // A single mode may only clear part of the bundle. Rebuild the
            // paired matrix on the edited factors to include all cross terms.
            for (int j = 0; j < 3; j++)
            {
                var y = ProjectFiber(x, rows, m, (axis + j) % 3, rng, rhs);
                if (y == null || !HasProducts(y))
                    continue;
                var r = Residual(y, q, 2 * m);
                if (r.Any(v => v % m != 0))
                    throw new InvalidDataException("Lost fibre precision");
                ulong next = 0;
                for (int k = 0; k < rows.Length; k++)
                    foreach (int h in rows[k])
                        if (r[h] != 0)
                            next ^= 1UL << k;
                if (next == 0)
                    return y;
                if (BitOperations.PopCount(next) > BitOperations.PopCount(rhs))
                    continue;
                x = y;
                rhs = next;
            }
            return null;
        }

        internal static int[]? ProjectFiber(int[] x, int[][] rows, int m, int axis, Random rng, ulong rhs, bool joint = false)
        {
            int mask = 2 * m - 1, n = x.Length / 48;
            ulong[] pivots = new ulong[rows.Length], paths = new ulong[rows.Length];
            var moves = new List<(int Offset, int[] Direction)>();
            for (int mode = 0; mode < (joint ? 3 : 1); mode++, axis = (axis + 1) % 3)
            {
                var columns = new int[n][];
                int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
                for (int t = 0; t < n; t++)
                {
                    var col = columns[t] = new int[256 + n];
                    for (int h = 0; h < 256; h++)
                        col[h] = x[48 * t + b + h / 16] * x[48 * t + c + h % 16] & mask;
                    col[256 + t] = 1;
                }
                rng.Shuffle(columns);
                for (int t = 0; t < n; t++)
                {
                    int divisor = 2 * m, lead = -1, source = -1;
                    for (int j = t; j < n && divisor > 1; j++)
                        for (int h = 0; h < 256; h++)
                        {
                            int v = columns[j][h], d = v & -v;
                            if (d == 0 || d >= divisor)
                                continue;
                            (divisor, lead, source) = (d, h, j);
                            if (d == 1)
                                break;
                        }
                    if (lead < 0)
                        break;
                    (columns[t], columns[source]) = (columns[source], columns[t]);
                    var col = columns[t];
                    int inv = 1;
                    while ((inv * col[lead] & mask) != divisor)
                        inv += 2;
                    for (int j = t + 1; j < n; j++)
                    {
                        var next = columns[j];
                        int scale = next[lead] / divisor * inv & mask;
                        if (scale == 0)
                            continue;
                        for (int h = 0; h < next.Length; h++)
                            next[h] = (next[h] - scale * col[h]) & mask;
                    }

                    // A multiple of m/divisor kills this column modulo m. The
                    // surviving bit of each image entry is its divisor bit.
                    if (joint && (m / divisor) * (m / divisor) < 2 * m)
                        continue;
                    var effects = new ulong[16];
                    for (int k = 0; k < rows.Length; k++)
                        foreach (int id in rows[k])
                        {
                            int i = id >> (8 - 4 * axis) & 15;
                            int h = ((id >> (8 - b / 4) & 15) << 4) | (id >> (8 - c / 4) & 15);
                            if ((col[h] & divisor) != 0)
                                effects[i] ^= 1UL << k;
                        }
                    for (int i = 0; i < 16; i++)
                    {
                        ulong effect = effects[i], path = 1UL << moves.Count;
                        while (effect != 0)
                        {
                            int k = BitOperations.TrailingZeroCount(effect);
                            if (pivots[k] == 0)
                            {
                                pivots[k] = effect;
                                paths[k] = path;
                                moves.Add((16 * axis + i, Array.ConvertAll(col[256..], v => v * (m / divisor) & mask)));
                                break;
                            }
                            effect ^= pivots[k];
                            path ^= paths[k];
                        }
                    }
                }
            }
            ulong solution = 0;
            while (rhs != 0)
            {
                int k = BitOperations.TrailingZeroCount(rhs);
                if (pivots[k] == 0)
                {
                    if (joint)
                        return null;
                    rhs &= rhs - 1;
                    continue;
                }
                rhs ^= pivots[k];
                solution ^= paths[k];
            }
            if (solution == 0)
                return null;
            x = x.ToArray();
            for (; solution != 0; solution &= solution - 1)
            {
                var (offset, direction) = moves[BitOperations.TrailingZeroCount(solution)];
                for (int j = 0; j < n; j++)
                    x[48 * j + offset] = (x[48 * j + offset] + direction[j]) & mask;
            }
            return x;
        }
    }
}
