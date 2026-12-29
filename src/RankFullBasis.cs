internal static partial class RankGpu
{
    // Store normalized pivots by first occupied coordinate. Attached columns
    // record row operations but never form pivots.
    internal sealed class ModularRows(int width, int p)
    {
        private readonly int[]?[] rows = new int[width][];
        internal int Count { get; private set; }
        // Return a canonical representative of the projective quotient.
        // Keep reducing past nonpivot columns to eliminate later pivots.
        internal bool Direction(int[] v)
        {
            int scale = 0;
            for (int i = 0; i < width; i++)
            {
                int c = v[i];
                if (c == 0)
                    continue;
                if (rows[i] is { } basis)
                {
                    for (int j = i; j < width; j++)
                        v[j] = Mod(v[j] - c * basis[j], p);
                }
                else
                {
                    if (scale == 0)
                        scale = Reciprocal(c, p);
                    v[i] = v[i] * scale % p;
                }
            }
            return scale != 0;
        }

        internal bool Add(int[] v, bool insert = true)
        {
            for (int i = 0; i < width; i++)
            {
                int c = v[i];
                if (c == 0)
                    continue;
                if (rows[i] is { } basis)
                {
                    for (int j = i; j < v.Length; j++)
                        v[j] = Mod(v[j] - c * basis[j], p);
                }
                else
                {
                    if (!insert)
                        return true;
                    int inv = Reciprocal(c, p);
                    for (int j = i; j < v.Length; j++)
                        v[j] = v[j] * inv % p;
                    rows[i] = v;
                    Count++;
                    return true;
                }
            }
            return false;
        }
    }

    internal static int Index47(int a, int i, int j) =>
        (i << (8 - 4 * a)) + ((j >> 4) << (8 - 4 * ((a + 1) % 3))) + ((j & 15) << (8 - 4 * ((a + 2) % 3)));

    // This measures the tensor itself, not the (possibly larger) leg spans.
    private static bool FullImage(int[] error, int p)
    {
        var target = Formulas.Target(4);
        for (int a = 0; a < 3; a++)
        {
            var basis = new ModularRows(256, p);
            for (int i = 0; i < 16; i++)
            {
                var row = new int[256];
                for (int j = 0; j < 256; j++)
                {
                    int k = Index47(a, i, j);
                    row[j] = Mod(target[k] - error[k], p);
                }
                if (!basis.Add(row))
                    return false;
            }
        }
        return true;
    }

    // Solve all sixteen right-hand sides on one axis against the same
    // 47 flattened pair products. No residual tolerance is used.
    private static int[]? CompleteAxis(int[] f, int[] error, int p, int a)
    {
        int b = (a + 1) % 3, c = (a + 2) % 3;
        var basis = new ModularRows(256, p);
        for (int t = 0; t < 47; t++)
        {
            int off = t * 48;
            var row = new int[303];
            row[256 + t] = 1;
            for (int k = 0; k < 256; k++)
                row[k] = f[off + b * 16 + (k >> 4)] * f[off + c * 16 + (k & 15)] % p;
            basis.Add(row);
        }
        var result = f.ToArray();
        for (int i = 0; i < 16; i++)
        {
            var row = new int[303];
            for (int j = 0; j < 256; j++)
                row[j] = error[Index47(a, i, j)];
            if (basis.Add(row, false))
                return null;
            for (int t = 0; t < 47; t++)
            {
                int index = t * 48 + a * 16 + i;
                result[index] = Mod(result[index] - row[256 + t], p);
            }
        }
        if (FieldResidual(result, p).Any(x => x != 0))
            throw new InvalidDataException("Incorrect modular back-substitution");
        return result;
    }

    // If a zero product occurs in a modular identity, use a split before
    // lifting. The two nonzero copies have coefficients -1 and 2.
    private static int[] FillProducts(int[] f, int p)
    {
        var result = f.ToArray();
        int good = -1;
        for (int i = 0; i < f.Length; i += 48)
            if (HasProducts(f[i..(i + 48)]))
            {
                good = i;
                break;
            }
        if (good < 0)
            throw new InvalidDataException("Empty identity");
        for (int j = 0; j < result.Length; j += 48)
            if (!HasProducts(result[j..(j + 48)]))
            {
                result.AsSpan(good, 48).CopyTo(result.AsSpan(j, 48));
                for (int k = 0; k < 16; k++)
                {
                    result[j + k] = 2 * result[j + k] % p;
                    result[good + k] = Mod(-result[good + k], p);
                }
            }
        return result;
    }

    private static byte[] LockBases(int[] seed, int p, Random rng, out int filled)
    {
        int[] order = Enumerable.Range(0, 47).ToArray();
        var locks = new byte[141];
        filled = 0;
        for (int a = 0; a < 3; a++)
        {
            rng.Shuffle(order);
            var rows = new ModularRows(16, p);
            foreach (int t in order)
            {
                int i = t * 48 + 16 * a;
                if (rows.Add(seed[i..(i + 16)]))
                    locks[3 * t + a] = 1;
                if (rows.Count == 16)
                    break;
            }
            // Missing directions are assigned to redundant terms. Prefer
            // products with sparse other legs to limit collateral changes.
            if (rows.Count == 16)
                continue;
            int Cost(int t)
            {
                int n = 1;
                for (int j = 0; j < 3; j++)
                    if (j != a)
                    {
                        int off = t * 48 + 16 * j;
                        n *= seed[off..(off + 16)].Count(v => v != 0);
                    }
                return n;
            }
            var spare = order.Where(t => locks[3 * t + a] == 0).OrderBy(Cost).ToArray();
            int z = 0;
            for (int k = 0; k < 16 && rows.Count < 16; k++)
            {
                int[] unit = new int[16];
                unit[k] = 1;
                if (!rows.Add(unit))
                    continue;
                int t = spare[z++], i = t * 48 + 16 * a + k;
                seed[i] = (seed[i] + rng.Next(1, p)) % p;
                locks[3 * t + a] = 1;
                filled++;
            }
        }
        return locks;
    }
}
