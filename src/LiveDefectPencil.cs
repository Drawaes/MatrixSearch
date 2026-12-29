using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        private static readonly ConditionalWeakTable<byte[], Lazy<bool>> Singles = new();
        internal static bool OneAway(Entry e, int p) => e.Errors is >= 2 and <= 6 &&
            e.ResidualRanks.All(r => r <= 3) &&
            Singles.GetValue(e.Factors, _ => new(() => TestSingle(e, p))).Value;

        // If R + P has rank at most two, one replacement leaves a
        // rank-one residual. No stored deletion parent is needed.
        private static bool TestSingle(Entry e, int p)
        {
            Span<int> masks = stackalloc int[3];
            masks.Clear();
            foreach (int h in e.Support)
                for (int a = 0; a < 3; a++)
                    masks[a] |= 1 << ((h >> (16 - 4 * a)) & 15);
            var goal = new int[4096];
            byte[] x = e.Factors;
            for (int t = 0; t < x.Length; t += Width)
            {
                // A leg outside the residual span increases the flattening
                // rank unless the opposite pair belongs to the row span.
                // In that case both opposite legs lie in their mode spans.
                int outside = 0;
                for (int a = 0; a < 3; a++)
                    if (e.ResidualRanks[a] >= 2)
                        for (int j = 0; j < 16; j++)
                            if (x[t + 16 * a + j] != 0 && (masks[a] & (1 << j)) == 0)
                            {
                                outside++;
                                break;
                            }
                if (outside >= 2)
                    continue;
                Array.Clear(goal);
                foreach (int h in e.Support)
                    goal[h >> 8] = h & 255;
                for (int i = 0; i < 16; i++)
                    if (x[t + i] != 0)
                        for (int j = 0; j < 16; j++)
                            if (x[t + 16 + j] != 0)
                                for (int k = 0; k < 16; k++)
                                {
                                    int id = 256 * i + 16 * j + k;
                                    goal[id] = (goal[id] + x[t + i] * x[t + 16 + j] * x[t + 32 + k]) % p;
                                }
                if (RankTwo(goal, p))
                    return true;
            }
            return false;
        }

        // Reduce up to two independent rows in place. Return 3 for overflow.
        private static int Basis(Span<int> data, int width, int p)
        {
            int r = 0;
            Span<int> pivots = stackalloc int[2];
            for (int h = 0; h < data.Length; h += width)
            {
                var row = data.Slice(h, width);
                for (int i = 0; i < r; i++)
                {
                    int v = row[pivots[i]];
                    if (v == 0)
                        continue;
                    for (int j = 0; j < width; j++)
                        row[j] = (row[j] + (p - v) * data[width * i + j]) % p;
                }
                int k = row.IndexOfAnyExcept(0);
                if (k < 0)
                    continue;
                if (r == 2)
                    return 3;
                pivots[r] = k;
                int inv = InverseFor(p)[row[k]];
                for (int j = 0; j < width; j++)
                    data[r * width + j] = row[j] * inv % p;
                r++;
            }
            return r;
        }

        internal static bool RankTwo(int[] goal, int p)
        {
            int r = Basis(goal, 256, p);
            if (r != 2)
                return r == 0 || r == 1 && Basis(goal.AsSpan(0, 256), 16, p) <= 2;
            // A two-dimensional slice space has tensor rank two iff
            // it contains two distinct projective rank-one matrices.
            Span<int> matrix = stackalloc int[256];
            int simple = 0;
            for (int v = 0; v <= p; v++)
            {
                for (int j = 0; j < 256; j++)
                    matrix[j] = v == p ? goal[256 + j] : (goal[j] + v * goal[256 + j]) % p;
                if (Basis(matrix, 16, p) == 1 && ++simple == 2)
                    return true;
            }
            return false;
        }

        // A nonzero slice S=b*c allows eliminating a summand from
        // any length-k decomposition by subtracting x*S for some x.
        // Quotient by b or c to kill x*S for EVERY x. A lower bound
        // above k-1 on either quotient rules out the original window.
        internal static bool Substitute(int[] goal, int p, int limit)
        {
            if (limit is < 2 or > 24)
                return false;
            Span<int> slice = stackalloc int[256];
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 16; i++)
                {
                    for (int h = 0; h < 256; h++)
                        slice[h] = goal[Index47(a, i, h)];
                    int pivot = slice.IndexOfAnyExcept(0);
                    if (pivot < 0 || Basis(slice, 16, p) != 1)
                        continue;
                    for (int side = 0; side < 2; side++)
                    {
                        int b = (a + 1 + side) % 3;
                        int k = side == 0 ? pivot / 16 : pivot % 16;
                        int inverse = InverseFor(p)[goal[Index47(a, i, pivot)]];
                        var quotient = new int[4096];
                        for (int j = 0; j < 16; j++)
                        {
                            int cell = side == 0 ? 16 * j + pivot % 16 : pivot / 16 * 16 + j;
                            int scale = p - goal[Index47(a, i, cell)] * inverse % p;
                            for (int h = 0; h < 256; h++)
                            {
                                int id = Index47(b, j, h);
                                quotient[id] = (goal[id] + scale * goal[Index47(b, k, h)]) % p;
                            }
                        }
                        int subTrials = limit >= 22 ? 1 : 3;
                        if (RankLineCover.Koszul(quotient, p, limit - 1, 3) ||
                            RankLineCover.KoszulFive(quotient, p, limit - 1, subTrials))
                            return true;
                    }
                    break;
                }
            return false;
        }
    }
}
