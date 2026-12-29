// Keep one scalar outside the three factors. This also allows arbitrary
// orbit amplitudes when the stabilizer permutes legs transitively.
internal sealed record Block(int Id, int[] Factors, int Weight);
internal sealed record Snapshot(string Name, int P, int Rank, int Errors, bool Fifth, Block[] Blocks);

internal sealed partial class Group
{
    internal int[] Images(Orbit o, int[] rep, int p)
    {
        int[] f = new int[o.Size * 48];
        for (int i = 0; i < o.Size; i++)
        {
            var image = Apply(actions[o.Reps[i]], rep);
            for (int j = 0; j < 48; j++)
                f[i * 48 + j] = (image[j] % p + p) % p;
        }
        return f;
    }

    // Verify the declared signed sector, actual product orbit and the
    // complete matrix-unit multiplication table independently of scoring.
    internal int Check(Block[] blocks, int rank, int p, int[]? plant = null, Coordinates? basis = null)
    {
        if (blocks.Sum(b => b.Factors.Length) != 48 * rank)
            throw new Exception("Rank");
        long[] sums = new long[4096];
        foreach (var b in blocks)
        {
            var o = Types[b.Id];
            if (b.Weight < 0 || b.Weight >= p || b.Factors.Length != 48 * o.Size ||
                b.Factors.Any(x => x < 0 || x >= p))
                throw new Exception("Shape");
            int[] v = basis?.Convert(b.Factors[..48], true) ?? b.Factors[..48];
            for (int i = 0; i < Order; i++)
            {
                int s = o.Signs[i];
                if (s < 0)
                    continue;
                int[] w = Apply(actions[i], v);
                for (int j = 0; j < 48; j++)
                    if ((w[j] - ((s >> (j / 16) & 1) == 0 ? v[j] : -v[j])) % p != 0)
                        throw new Exception("Sector");
            }
            var keys = new HashSet<string>();
            for (int t = 0; t < o.Size; t++)
            {
                int[] f = Apply(actions[o.Reps[t]], v);
                for (int i = 0; i < 48; i++)
                    f[i] = (f[i] % p + p) % p;
                if (basis != null)
                    f = basis.Convert(f, false);
                int scale = 1;
                for (int i = 0; i < 48; i++)
                {
                    if (f[i] != b.Factors[48 * t + i])
                        throw new Exception("Image");
                }
                int[] key = new int[49];
                for (int j = 0; j < 48; j += 16)
                {
                    int a = f[j..(j + 16)].First(x => x != 0);
                    int inv = Enumerable.Range(1, p - 1).First(x => x * a % p == 1);
                    scale = scale * a % p;
                    for (int i = j; i < j + 16; i++)
                        key[i] = f[i] * inv % p;
                }
                key[48] = scale;
                if (!keys.Add(string.Join(',', key)))
                    throw new Exception("Short orbit");
                for (int a = 0; a < 16; a++)
                    for (int c = 0; c < 16; c++)
                        for (int d = 0; d < 16; d++)
                            sums[a * 256 + c * 16 + d] += (long)b.Weight * f[a] * f[c + 16] * f[d + 32];
            }
        }
        int errors = 0;
        for (int i = 0; i < 4096; i++)
        {
            int a = i >> 8, b = i >> 4 & 15, c = i & 15;
            int want = plant?[i] ?? (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4 ? 1 : 0);
            if ((sums[i] - want) % p != 0)
                errors++;
        }
        if (basis != null && plant == null)
        {
            var original = blocks.Select(b => b with { Factors = basis.Convert(b.Factors, true) }).ToArray();
            if ((Check(original, rank, p) == 0) != (errors == 0))
                throw new Exception("Change of basis");
        }
        return errors;
    }
}

internal sealed class Field(Group g, int p, Coordinates? basis)
{
    internal readonly Coordinates? Basis = basis;
    internal readonly int P = p;
    internal readonly Group G = g;
    internal readonly int[] Inv = Enumerable.Range(0, p).Select(i => i == 0 ? 0 :
        Enumerable.Range(1, p - 1).First(x => x * i % p == 1)).ToArray();

    // Each signed projector is a scalar multiple of an idempotent.
    // Keep its 48 columns indexed by input matrix units for residual moves.
    internal readonly int[][][] Maps = g.Types.Select(o =>
        Enumerable.Range(0, 48).Select(i =>
        {
            int[] u = new int[48];
            u[i] = 1;
            if (basis != null)
                u = basis.Convert(u, true);
            int[] v = new int[48];
            for (int j = 0; j < 48; j++)
                for (int k = 0; k < 48; k++)
                    v[j] += o.Sum[j, k] * u[k];
            int[] f = g.Images(o, v, p);
            return basis?.Convert(f, false) ?? f;
        }).ToArray()).ToArray();

    internal bool Valid(int[] f)
    {
        Span<int> piv = stackalloc int[3];
        for (int j = 0; j < 3; j++)
        {
            int i = j * 16;
            while (i < 16 * (j + 1) && f[i] == 0)
                i++;
            if (i == 16 * (j + 1))
                return false;
            piv[j] = i;
        }
        // Any coset collision also gives a collision with the identity.
        for (int t = 48; t < f.Length; t += 48)
        {
            int scale = 1;
            for (int j = 0; j < 3; j++)
            {
                int d = f[t + piv[j]] * Inv[f[piv[j]]] % P;
                if (d == 0)
                    goto different;
                scale = scale * d % P;
                for (int i = j * 16; i < (j + 1) * 16; i++)
                    if (f[t + i] != f[i] * d % P)
                        goto different;
            }
            if (scale == 1)
                return false;
        different:
            ;
        }
        return true;
    }

    internal Block Draw(int id, Random rng, int pivot = -1)
    {
        int[][] cols = Maps[id];
        int[] f = new int[cols[0].Length];
        for (int attempt = 0; attempt < 64; attempt++)
        {
            if (attempt >= 12)
            {
                Array.Clear(f);
                foreach (int[] col in cols)
                {
                    int k = rng.Next(P);
                    for (int n = 0; n < f.Length; n++)
                        f[n] = (f[n] + k * col[n]) % P;
                }
                if (Valid(f))
                    return new(id, f, 1);
                continue;
            }
            if (attempt < 6)
                Array.Clear(f);
            for (int j = 0; j < 3; j++)
            {
                int i = pivot >= 0 && attempt == 0 ? pivot >> (8 - 4 * j) & 15 : rng.Next(16);
                int[] col = cols[j * 16 + i];
                int k = attempt == 0 ? 1 : rng.Next(1, P);
                for (int n = 0; n < f.Length; n++)
                    f[n] = (f[n] + k * col[n]) % P;
            }
            if (Valid(f))
                return new(id, f, 1);
        }
        throw new Exception($"Failed to sample {G.Name} {id} {P}");
    }
}
