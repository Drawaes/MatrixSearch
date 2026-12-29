internal static partial class RankGpu
{
    private sealed record PivotRow(int[] Indices, int[] Values, int Right);

    // Factor once, then back-substitute with several free-coordinate assignments.
    internal static int[][]? LiftCorrections(int[] x, int p, int m, bool sparse = false, int[]? supplied = null, bool[]? locked = null, int directions = 2)
    {
        int[] residual = supplied ?? FieldResidual(x, m * p);
        bool[] pinned = locked ?? new bool[x.Length];
        if (sparse)
        {
            for (int k = 0; k < x.Length; k++)
                pinned[k] = x[k] % p == 0;
            for (int i = 0; i < x.Length; i += Width)
                for (int axis = 0; axis < 2; axis++)
                {
                    int j = Array.FindIndex(x, i + 16 * axis, 16, t => t % p != 0);
                    if (j < 0)
                        return null;
                    pinned[j] = true;
                }
        }
        PivotRow?[] pivots = new PivotRow?[x.Length];
        int[] row = new int[x.Length];
        for (int coordinate = 0; coordinate < 4096; coordinate++)
        {
            if (residual[coordinate] % m != 0)
                return null;
            int right = residual[coordinate] / m;
            Array.Clear(row);
            for (int offset = 0; offset < x.Length; offset += Width)
            {
                int a = offset + coordinate / 256;
                int b = offset + 16 + coordinate / 16 % 16;
                int c = offset + 32 + coordinate % 16;
                if (!pinned[a])
                    row[a] = x[b] % p * (x[c] % p) % p;
                if (!pinned[b])
                    row[b] = x[a] % p * (x[c] % p) % p;
                if (!pinned[c])
                    row[c] = x[a] % p * (x[b] % p) % p;
            }
            for (int column = 0; column < row.Length; column++)
            {
                int value = row[column];
                if (value == 0)
                    continue;
                if (pivots[column] is PivotRow existing)
                {
                    for (int i = 0; i < existing.Indices.Length; i++)
                    {
                        int j = existing.Indices[i];
                        row[j] = Mod(row[j] - value * existing.Values[i], p);
                    }
                    right = Mod(right - value * existing.Right, p);
                    continue;
                }
                int inv = Reciprocal(value, p);
                List<int> indices = [], entries = [];
                for (int i = column + 1; i < row.Length; i++)
                {
                    if (row[i] == 0)
                        continue;
                    indices.Add(i);
                    entries.Add(row[i] * inv % p);
                }
                pivots[column] = new(indices.ToArray(), entries.ToArray(), right * inv % p);
                right = 0;
                break;
            }
            if (right != 0)
                return null;
        }
        int[] free = Enumerable.Range(0, x.Length).Where(i => !pinned[i] && pivots[i] == null).ToArray();
        int[][] branches = new int[1 + Math.Min(directions, free.Length)][];
        for (int trial = 0; trial < branches.Length; trial++)
        {
            int[] correction = branches[trial] = new int[x.Length];
            if (trial != 0)
            {
                int offset = (m + trial - 1) % free.Length;
                correction[free[offset]] = trial == 1 ? 1 : p - 1;
            }
            for (int column = x.Length - 1; column >= 0; column--)
            {
                if (pivots[column] is not PivotRow pivot)
                    continue;
                int value = pivot.Right;
                for (int i = 0; i < pivot.Indices.Length; i++)
                    value -= correction[pivot.Indices[i]] * pivot.Values[i];
                correction[column] = Mod(value, p);
            }
        }
        return branches;
    }

    private static int[]? RationalResidues(int[] x, int p, int modulus, int numeratorWeight = 1)
    {
        int[] result = new int[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            int cost = int.MaxValue;
            for (int d = 1; d <= 16; d++)
            {
                if (d % p == 0)
                    continue;
                int n = x[i] * d % modulus;
                if (n > modulus / 2)
                    n -= modulus;
                int complexity = numeratorWeight * Math.Abs(n) + d;
                if (Math.Abs(n) > 64 * d || complexity >= cost)
                    continue;
                cost = complexity;
                result[i] = n * (Scale / d);
            }
            if (cost == int.MaxValue)
                return null;
        }
        return HasProducts(result) && Exact(result) ? result : null;
    }

    private static int[] NormalizeLift(int[] x, int p, int modulus, int carry) =>
        TryNormalizeLift(x, p, modulus, carry, out var y) ? y : throw new InvalidDataException("Missing modular unit");

    private static bool TryNormalizeLift(int[] x, int p, int modulus, int carry, out int[] y)
    {
        y = x.ToArray();
        for (int i = 0; i < x.Length; i += Width)
            for (int axis = 0; axis < 3; axis++)
            {
                if (axis == carry)
                    continue;
                int at = Array.FindIndex(x, i + 16 * axis, 16, z => Mod(z, p) != 0);
                if (at < 0)
                {
                    y = [];
                    return false;
                }
                int a = Mod(x[at], modulus), inv = Reciprocal(a % p, p);
                // Newton's unit inverse doubles the available p-adic precision.
                for (long q = p; q < modulus; q *= q)
                    inv = Mod((long)inv * (2L - (long)a * inv), modulus);
                for (int j = 0; j < 16; j++)
                {
                    int k = i + 16 * axis + j, h = i + 16 * carry + j;
                    y[k] = Mod((long)y[k] * inv, modulus);
                    y[h] = Mod((long)y[h] * a, modulus);
                }
            }
        return true;
    }

    internal static int[]? LiftField(int[] residues, int p, out int power, ConstraintPool? pool = null, bool fromMod4 = false,
        Action<string>? publish = null)
    {
        power = 0;
        if (fromMod4 && p != 2)
            throw new ArgumentException("Expected a binary lift");
        int initial = fromMod4 ? 4 : p;
        if (!HasProducts(residues) || FieldResidual(residues, initial).Any(error => error != 0))
            return null;
        power = fromMod4 ? 2 : 1;
        if (RationalResidues(residues, p, initial) is { } direct0)
            return direct0;
        if (RationalResidues(residues, p, initial, 2) is { } direct1)
            return direct1;
        if (TryWittJetAndWeightedSamplesLift(residues, p, ref power, pool, fromMod4, publish) is { } wittExact)
            return wittExact;

        // Try the zero-free-variable path first. Then revisit early choices before deep ones.
        Queue<(int[] X, int M, int Depth)> pending = new();
        pending.Enqueue((residues, initial, fromMod4 ? 2 : 1));
        int left = 48;
        (int[] X, int M, int Depth)? deep = null;
        while (pending.TryDequeue(out var branch) && left > 0)
        {
            var (x, modulus, depth) = branch;
            while (left-- > 0)
            {
                if (FieldResidual(x, modulus).Any(error => error != 0))
                    throw new InvalidOperationException("Invalid modular correction");
                power = Math.Max(power, depth);
                if (pool != null)
                    pool.LiftNodes++;
                int[]? exact = RationalResidues(x, p, modulus) ?? RationalResidues(x, p, modulus, 2);
                if (exact == null && depth > 1)
                    for (int carry = 0; carry < 3 && exact == null; carry++)
                        if (TryNormalizeLift(x, p, modulus, carry, out var normalized))
                            exact = RationalResidues(normalized, p, modulus) ?? RationalResidues(normalized, p, modulus, 2);
                if (exact != null)
                    return exact;
                if (modulus > 2 * 1024 * 16)
                {
                    deep ??= (x, modulus, depth);
                    break;
                }
                int[][]? deltas = LiftCorrections(x, p, modulus);
                if (deltas == null)
                    break;
                int[] Extend(int[] delta)
                {
                    int[] y = new int[x.Length];
                    for (int i = 0; i < y.Length; i++)
                        y[i] = x[i] + modulus * delta[i];
                    return y;
                }
                if (depth == 1 && LiftCorrections(x, p, modulus, true) is { } sparse && !sparse[0].SequenceEqual(deltas[0]))
                    pending.Enqueue((Extend(sparse[0]), modulus * p, depth + 1));
                for (int i = 1; i < deltas.Length; i++)
                    pending.Enqueue((Extend(deltas[i]), modulus * p, depth + 1));
                x = Extend(deltas[0]);
                modulus *= p;
                depth++;
            }
        }
        return deep is { } d ? DeepLift(d.X, p, d.M, d.Depth, ref power, publish) : null;
    }
}
