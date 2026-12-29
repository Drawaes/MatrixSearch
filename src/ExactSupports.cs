using System.Numerics;

internal static partial class RankGpu
{
    internal static class ExactSupports
    {
        internal static bool One(ulong[] words, int axis, ulong mask)
        {
            int u = (axis + 1) % 3 * 16, v = (axis + 2) % 3 * 16, first = 0;
            for (int j = 0; j < 16; j++)
            {
                int row = 0;
                for (ulong m = mask; m != 0; m &= m - 1)
                {
                    ulong x = words[BitOperations.TrailingZeroCount(m)];
                    if (((x >> (u + j)) & 1) != 0)
                        row ^= (ushort)(x >> v);
                }
                if (row == 0)
                    continue;
                if (first != 0 && row != first)
                    return false;
                first = row;
            }
            return first != 0;
        }

        // A fixed prefix of left-factor bits forces every matrix row in
        // that prefix to be zero or equal to the first nonzero row. Branch
        // on those choices, inserting the 16 equations into a binary echelon
        // basis. The trail restores the parent basis between siblings.
        internal static ulong[] Find(ulong[] w, int axis)
        {
            if (w.Length is < 1 or > 54 || (uint)axis >= 3)
                throw new ArgumentOutOfRangeException();
            int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
            var keep = new HashSet<ulong>();
            // packed binary row linear equations
            ulong[,] rows = new ulong[17, 16];
            for (int t = 0; t < w.Length; t++)
                for (int i = 0; i < 16; i++)
                    if (((w[t] >> (b + i)) & 1) != 0)
                        for (int j = 0; j < 16; j++)
                            if (((w[t] >> (c + j)) & 1) != 0)
                                rows[i, j] |= 1UL << t;
            ulong[] basis = new ulong[w.Length];
            int[] trail = new int[w.Length];
            int rank = 0;
            void Rec(int i, int first)
            {
                if (rank == w.Length)
                    return;
                // With at most five free bits, directly checking every
                // remaining assignment is cheaper than further branching.
                if (i == 16 || w.Length - rank <= 5)
                {
                    ulong free = 0;
                    for (int k = 0; k < w.Length; k++)
                        if (basis[k] == 0)
                            free |= 1UL << k;
                    for (ulong x = free; x != 0; x = (x - 1) & free)
                    {
                        ulong val = x;
                        for (int k = w.Length - 1; k >= 0; k--)
                            if ((BitOperations.PopCount(val & basis[k]) & 1) != 0)
                                val |= 1UL << k;
                        if ((val & (val - 1)) != 0 && One(w, axis, val))
                            keep.Add(val);
                    }
                    return;
                }
                int old = rank;
                for (int branch = 0; branch < 2; branch++)
                {
                    int refrow = branch == 0 ? 16 : first;
                    if (branch == 0 || first != 16)
                        for (int j = 0; j < 16; j++)
                        {
                            ulong x = rows[i, j] ^ rows[refrow, j];
                            while (x != 0)
                            {
                                int k = BitOperations.TrailingZeroCount(x);
                                if (basis[k] == 0)
                                {
                                    trail[rank++] = k;
                                    basis[k] = x;
                                    break;
                                }
                                x ^= basis[k];
                            }
                        }
                    // If every entry of the designated row is already
                    // forced to zero, the branch cannot represent rank one.
                    int f = branch == 1 && first == 16 ? i : first;
                    bool valid = f == 16;
                    for (int j = 0; j < 16 && !valid; j++)
                    {
                        ulong x = rows[f, j];
                        while (x != 0)
                        {
                            var pivot = basis[BitOperations.TrailingZeroCount(x)];
                            if (pivot == 0)
                            {
                                valid = true;
                                break;
                            }
                            x ^= pivot;
                        }
                    }
                    if (valid)
                        Rec(i + 1, f);
                    while (rank > old)
                        basis[trail[--rank]] = 0;
                }
            }
            Rec(0, 16);
            return keep.ToArray();
        }
    }
}
