internal sealed partial class Search(Field field, Block[] blocks, Random rng)
{
    readonly int p = field.P;
    readonly int[] residual = new int[4096], sum = new int[4096], keys = new int[4096];
    readonly int[] votes = new int[field.P];
    int count;
    internal int Errors, Tested, Moves, Rewrites, Solves, Joint;
    internal readonly Block[] B = blocks;

    // Accumulate only touched entries. All factor residues are nonnegative.
    void Expand(int[] f)
    {
        for (int i = 0; i < count; i++)
            sum[keys[i]] = 0;
        count = 0;
        for (int t = 0; t < f.Length; t += 48)
            for (int a = 0; a < 16; a++)
            {
                if (f[t + a] == 0)
                    continue;
                for (int b = 0; b < 16; b++)
                {
                    int ab = f[t + a] * f[t + 16 + b];
                    if (ab == 0)
                        continue;
                    for (int c = 0; c < 16; c++)
                    {
                        int z = f[t + 32 + c];
                        if (z == 0)
                            continue;
                        int i = a * 256 + b * 16 + c;
                        if (sum[i] == 0)
                            keys[count++] = i;
                        sum[i] += ab * z;
                    }
                }
            }
    }

    void Change(Block b, bool remove)
    {
        Expand(b.Factors);
        int w = remove ? b.Weight : p - b.Weight;
        for (int n = 0; n < count; n++)
        {
            int i = keys[n];
            if (residual[i] != 0)
                Errors--;
            residual[i] = (residual[i] + sum[i] % p * w) % p;
            if (residual[i] != 0)
                Errors++;
        }
    }

    internal int[] Product()
    {
        Array.Clear(residual);
        Errors = 0;
        foreach (var b in B)
            Change(b, true);
        return [.. residual];
    }

    internal void Start(int[] target)
    {
        target.CopyTo(residual, 0);
        Errors = target.Count(x => x != 0);
        foreach (var b in B)
            Change(b, false);
    }

    internal void Verify(int[]? plant = null)
    {
        int e = field.G.Check(B, B.Sum(b => b.Factors.Length) / 48, p, plant, field.Basis);
        if (e != Errors)
            throw new Exception($"Residual {Errors} vs {e}");
    }

    // Fit all nonzero orbit amplitudes by voting for the unique multiplier
    // that cancels each touched equation. The score counts all 4096 entries.
    (int score, int w) Score(int[] f)
    {
        Tested++;
        Expand(f);
        Array.Clear(votes);
        int cost = Errors, best = 1;
        for (int n = 0; n < count; n++)
        {
            int i = keys[n], a = sum[i] % p;
            if (a == 0)
                continue;
            if (residual[i] == 0)
                cost++;
            else
            {
                int w = residual[i] * field.Inv[a] % p;
                if (++votes[w] > votes[best])
                    best = w;
            }
        }
        return (cost - votes[best], best);
    }

    internal void Move(int slot, int column, bool full = false)
    {
        Block old = B[slot], next = old;
        int best = Errors;
        Change(old, true);
        void Try(int[] f)
        {
            var (e, w) = Score(f);
            if (e > best || e == best && (full || rng.Next(8) != 0))
                return;
            best = e;
            next = new(old.Id, [.. f], w);
        }
        Try(old.Factors);
        if (column < 0)
        {
            for (int j = 0; j < 6 && Errors > 0; j++)
            {
                int r = rng.Next(Errors), i = 0;
                while (residual[i] == 0 || r-- > 0)
                    i++;
                Try(field.Draw(old.Id, rng, i).Factors);
            }
        }
        else
        {
            int[] d = field.Maps[old.Id][column], f = new int[d.Length];
            if (d.Any(x => x != 0))
            {
                int steps = full || p <= 11 ? p - 1 : 4;
                for (int k = 1; k <= steps && best != 0; k++)
                {
                    int a = steps == p - 1 ? k : k == 1 ? 1 : k == 2 ? p - 1 : rng.Next(1, p);
                    for (int j = 0; j < d.Length; j++)
                        f[j] = (old.Factors[j] + a * d[j]) % p;
                    if (field.Valid(f))
                        Try(f);
                }
            }
        }
        if (next.Weight != old.Weight || !next.Factors.SequenceEqual(old.Factors))
        {
            Moves++;
            if (column < 0)
                Rewrites++;
        }
        B[slot] = next;
        Change(next, false);
        if (best != Errors)
            throw new Exception("Score");
    }

    // Solve for corrections to all weights simultaneously. Keep a maximal
    // independent row set in shuffled order. Free corrections default to 0.
    internal void Solve()
    {
        Solves++;
        int m = B.Length;
        int[] rows = new int[4096 * (m + 1)];
        for (int j = 0; j < m; j++)
        {
            Expand(B[j].Factors);
            for (int k = 0; k < count; k++)
                rows[keys[k] * (m + 1) + j] = sum[keys[k]] % p;
        }
        int[] delta = Eliminate(rows, m);
        int before = Errors;
        for (int j = 0; j < m; j++)
            if (delta[j] != 0)
                Change(B[j] with { Weight = delta[j] }, false);
        bool zero = B.Where((b, j) => (b.Weight + delta[j]) % p == 0).Any();
        if (Errors < before && (!zero || Errors == 0))
        {
            Joint++;
            for (int j = 0; j < m; j++)
                B[j] = B[j] with { Weight = (B[j].Weight + delta[j]) % p };
        }
        else
            for (int j = 0; j < m; j++)
                if (delta[j] != 0)
                    Change(B[j] with { Weight = delta[j] }, true);
    }

    int[] Eliminate(int[] rows, int m)
    {
        int[] order = Enumerable.Range(0, 4096).ToArray();
        rng.Shuffle(order);
        int[] pivots = Enumerable.Repeat(-1, m).ToArray();
        int rank = 0;
        foreach (int i in order)
        {
            int h = i * (m + 1);
            rows[h + m] = residual[i];
            for (int j = 0; j < m; j++)
            {
                int a = rows[h + j];
                if (a == 0)
                    continue;
                int u = pivots[j];
                if (u < 0)
                {
                    for (int k = j; k <= m; k++)
                        rows[h + k] = rows[h + k] * field.Inv[a] % p;
                    pivots[j] = h;
                    rank++;
                    break;
                }
                for (int k = j; k <= m; k++)
                    rows[h + k] = (rows[h + k] + (p - a) * rows[u + k]) % p;
            }
            if (rank == m)
                break;
        }
        int[] delta = new int[m];
        for (int j = m - 1; j >= 0; j--)
        {
            int h = pivots[j];
            if (h < 0)
                continue;
            int a = rows[h + m];
            for (int k = j + 1; k < m; k++)
                a += (p - rows[h + k]) * delta[k];
            delta[j] = a % p;
        }
        return delta;
    }

    internal void Run(int rounds)
    {
        int[] slots = Enumerable.Range(0, B.Length).ToArray();
        for (int r = 0; r < rounds && Errors > 0; r++)
        {
            rng.Shuffle(slots);
            foreach (int j in slots)
            {
                if (Errors == 0)
                    break;
                Move(j, -1);
                for (int k = 0; k < 6 && Errors > 0; k++)
                    Move(j, rng.Next(48));
            }
            if (Errors != 0)
                Solve();
        }
    }
}
