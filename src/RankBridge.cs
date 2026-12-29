internal static partial class RankGpu
{
    private static byte[] ExpandLocks(byte[] locks)
    {
        var expanded = new byte[2256];
        for (int i = 0; i < locks.Length; i++)
            if (locks[i] != 0)
                Array.Fill(expanded, (byte)1, i * 16, 16);
        return expanded;
    }

    // The cyclic target slice i contains a 4 x 4 identity. Choose four
    // columns on the first leg, set the second to the inverse transpose,
    // and protect exactly those coordinates, including the output row.
    private static bool SeedBridge(int[] f, int p, Random rng, byte[] locked, out int axis, out int row)
    {
        int[] err = FieldResidual(f, p);
        int first = Array.FindIndex(err, z => z != 0);
        axis = 0;
        row = 0;
        if (first < 0)
            return false;
        // Prefer the narrowest defect mode, including a lost output row.
        int size = 17;
        for (int a = 0; a < 3; a++)
        {
            var active = new HashSet<int>();
            for (int k = 0; k < 4096; k++)
                if (err[k] != 0)
                    active.Add(k >> (8 - 4 * a) & 15);
            if (active.Count < size)
            {
                axis = a;
                size = active.Count;
                row = active.ElementAt(rng.Next(size));
            }
        }
        int b = (axis + 1) % 3, c = (axis + 2) % 3, offset = (row % 4) * 4, rem = row / 4;
        int[] order = Enumerable.Range(0, 47).ToArray();
        rng.Shuffle(order);
        var span = new ModularRows(4, p);
        var chosen = new List<int>();
        var columns = new List<int[]>();
        foreach (int t in order)
        {
            int[] col = f.AsSpan(48 * t + b * 16 + offset, 4).ToArray();
            if (!span.Add(col.ToArray()))
                continue;
            chosen.Add(t);
            columns.Add(col);
            if (chosen.Count == 4)
                break;
        }
        if (chosen.Count != 4)
            return false;
        var basis = new ModularRows(4, p);
        for (int j = 0; j < 4; j++)
        {
            int[] v = new int[8];
            columns[j].CopyTo(v, 0);
            v[4 + j] = 1;
            basis.Add(v);
        }
        for (int j = 0; j < 4; j++)
        {
            var v = new int[8];
            v[j] = 1;
            basis.Add(v, false);
            for (int h = 0; h < 4; h++)
                f[chosen[h] * 48 + c * 16 + 4 * j + rem] = Mod(-v[4 + h], p);
        }
        // Favor direct injectors and one-hop neighbors, leaving every
        // other coefficient of the output mode available to all 47 terms.
        var involved = new bool[48];
        for (int j = 0; j < 4; j++)
        {
            involved[16 * b + offset + j] = true;
            involved[16 * c + 4 * j + rem] = true;
        }
        var neighbor = new bool[48];
        foreach (int t in chosen)
            for (int j = 0; j < 48; j++)
                if (f[t * 48 + j] != 0)
                    neighbor[j] = true;
        int Priority(int t)
        {
            int score = 0;
            int used = 0;
            for (int j = 0; j < 48; j++)
                if (f[t * 48 + j] != 0)
                {
                    if (involved[j])
                        used |= 1 << (j / 16);
                    if (neighbor[j])
                        score++;
                }
            return (used == (1 << b | 1 << c) ? 100 : 0) + score;
        }
        var mobile = chosen.Concat(order.Where(t => !chosen.Contains(t)).OrderByDescending(Priority)).Take(rng.Next(17, 25)).ToHashSet();
        for (int t = 0; t < 47; t++)
        {
            int off = t * 48;
            if (!mobile.Contains(t))
            {
                Array.Fill(locked, (byte)1, off + 16 * b, 16);
                Array.Fill(locked, (byte)1, off + 16 * c, 16);
            }
            bool use = chosen.Contains(t);
            f[off + 16 * axis + row] = use ? 1 : 0;
            locked[off + 16 * axis + row] = 1;
            if (use)
                for (int j = 0; j < 4; j++)
                {
                    locked[off + 16 * b + offset + j] = 1;
                    locked[off + 16 * c + 4 * j + rem] = 1;
                }
        }
        return true;
    }

    private static int BridgeLeak(int[] residual, int a, int i)
    {
        int count = 0;
        for (int j = 0; j < 256; j++)
            if (residual[Index47(a, i, j)] != 0)
            {
                if ((j >> 6) == i % 4 && (j & 3) == i / 4)
                    throw new InvalidDataException("Bridge identity lost");
                count++;
            }
        return count;
    }

    // The extra dimension needed to put every target slice in the
    // product span equals the deficit after quotienting by fixed pairs.
    private static int SliceDeficit(int[] f, int p, int a)
    {
        var span = new ModularRows(256, p);
        for (int j = 0; j < 47; j++)
            span.Add(ProductMatrix(f, j, a, p));
        int before = span.Count;
        var target = Formulas.Target(4);
        for (int i = 0; i < 16; i++)
        {
            var row = new int[256];
            for (int j = 0; j < 256; j++)
                row[j] = target[Index47(a, i, j)];
            span.Add(row);
        }
        return span.Count - before;
    }
}
