// A one-cell residual completes the scheme with a 48th matrix-unit product.
// Delete a different product whose three 4x4 matrices have rank one. A
// simultaneous change of bases turns that product back into a single cell.
internal static class Deletion
{
    internal static List<int[]> Neighbors(int[] x, int[] residual, int p, Random rng)
    {
        int cell = Array.FindIndex(residual, v => v != 0);
        int[] full = new int[x.Length + 48];
        x.CopyTo(full, 0);
        full[x.Length + (cell >> 8)] = residual[cell];
        full[x.Length + 16 + (cell >> 4 & 15)] = full[x.Length + 32 + (cell & 15)] = 1;

        // Count zero matrix products between adjacent legs. Changing the
        // histogram rules out simply rescaling, reordering or changing bases.
        int n = full.Length / 16;
        bool[,] zero = new bool[n, n];
        for (int i = 0; i < n; i++)
            for (int j = (i + 1) % 3; j < n; j += 3)
                zero[i, j] = ZeroProduct(full, 16 * i, 16 * j, p);
        int[] Profile(int omit)
        {
            int[] histogram = new int[48];
            for (int i = 0; i < n; i++)
            {
                if (i / 3 == omit)
                    continue;
                int count = 0;
                for (int j = (i + 1) % 3; j < n; j += 3)
                    if (j / 3 != omit && zero[i, j])
                        count++;
                histogram[count]++;
            }
            return histogram;
        }

        var original = Profile(x.Length / 48);
        List<int[]> neighbors = [];
        var support = Supports(x);
        for (int t = 0; t < x.Length; t += 48)
        {
            if (!RankOne(full, t, p) || !RankOne(full, t + 16, p) || !RankOne(full, t + 32, p)
                || Profile(t / 48).AsSpan().SequenceEqual(original))
                continue;
            int[] y = (int[])full.Clone();
            for (int axis = 0; axis < 3; axis++)
                ReduceEdge(y, t, axis, p, rng);
            for (int a = t; a < t + 48; a += 16)
                if (y.AsSpan(a, 16).Count(0) != 15)
                    throw new InvalidDataException("Deletion reduction failed");
            Array.Copy(y, x.Length, y, t, 48);
            var next = y[..x.Length];
            if (Supports(next).AsSpan().SequenceEqual(support))
                continue;
            neighbors.Add(next);
        }
        rng.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(neighbors));
        return neighbors;
    }

    private static ulong[] Supports(int[] x)
    {
        ulong[] masks = new ulong[x.Length / 48];
        for (int i = 0; i < x.Length; i++)
            if (x[i] != 0)
                masks[i / 48] |= 1UL << (i % 48);
        Array.Sort(masks);
        return masks;
    }

    private static bool RankOne(int[] x, int offset, int p)
    {
        var v = x.AsSpan(offset, 16);
        int h = v.IndexOfAnyExcept(0);
        if (h < 0)
            return false;
        for (int i = 0; i < 16; i++)
            if ((v[i] * v[h] - v[(i & 12) + h % 4] * v[(h & 12) + i % 4]) % p != 0)
                return false;
        return true;
    }

    private static bool ZeroProduct(int[] x, int a, int b, int p)
    {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
            {
                int d = 0;
                for (int k = 0; k < 4; k++)
                    d += x[a + i * 4 + k] * x[b + k * 4 + j];
                if (d % p != 0)
                    return false;
            }
        return true;
    }

    private static void ReduceEdge(int[] y, int t, int axis, int p, Random rng)
    {
        int left = 16 * axis, right = 16 * ((axis + 1) % 3);
        // L <- L S^-1, R <- S R. First clear all but one row of R.
        // Clearing columns of L then uses only zero source rows of R.
        void Shear(int dst, int src, int scale)
        {
            for (int term = 0; term < y.Length; term += 48)
                for (int k = 0; k < 4; k++)
                {
                    int a = term + left + 4 * k, b = term + right + k;
                    y[b + 4 * dst] = (y[b + 4 * dst] + scale * y[b + 4 * src]) % p;
                    y[a + src] = (y[a + src] + (p - scale) * y[a + dst]) % p;
                }
        }

        int Pick(int start)
        {
            int chosen = -1, seen = 0;
            for (int i = 0; i < 16; i++)
                if (y[start + i] != 0 && rng.Next(++seen) == 0)
                    chosen = i;
            return chosen;
        }
        int b = t + right, a = t + left;
        int h = Pick(b), row = h / 4;
        for (int i = 0; i < 4; i++)
        {
            int value = y[b + 4 * i + h % 4];
            if (i == row || value == 0)
                continue;
            int scale = 1;
            while ((value + scale * y[b + h]) % p != 0)
                scale++;
            Shear(i, row, scale);
        }
        h = Pick(a);
        int r = h & 12;
        int col = y[a + r + row] != 0 ? row : h % 4;
        for (int i = 0; i < 4; i++)
        {
            int value = y[a + r + i];
            if (i == col || value == 0)
                continue;
            int scale = 1;
            while ((value - scale * y[a + r + col]) % p != 0)
                scale++;
            Shear(col, i, scale);
        }
    }
}
