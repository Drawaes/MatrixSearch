internal static partial class RankGpu
{
    internal sealed record ConstraintPool
    {
        public int[]? Best { get; set; }
        public int Errors { get; set; } = 4097;
        public long Searches { get; set; }
        public long Branches { get; set; }
        public long Improvements { get; set; }
        public long Matches { get; set; }
        public long Stale { get; set; }
        public long Propagations { get; set; }
        public long Replacements { get; set; }
        public long SingleTraps { get; set; }
        public long Escapes { get; set; }
        public long LiftNodes { get; set; }
        public int Unlocked { get; set; }
        public object Report() => new
        {
            Searches,
            Branches,
            Improvements,
            Matches,
            Unlocked,
            Stale,
            Propagations,
            Replacements,
            SingleTraps,
            Escapes,
            LiftNodes,
            errors = Best == null ? (int?)null : Errors
        };
    }

    // Once the other two factors are fixed, all 16 coordinates of one leg
    // share a 256 x k constraint matrix. Solve increments for 16 RHS at once.
    // An inconsistent column is left untouched. Free increments stay zero.
    private static int SolveSlices(int[] factors, int p, int leg, int[] terms)
    {
        int[] residual = FieldResidual(factors, p);
        int k = terms.Length, width = k + 16;
        int[] matrix = new int[256 * width], pivots = new int[k];
        Array.Fill(pivots, -1);
        int b = (leg + 1) % 3, c = (leg + 2) % 3;
        int sa = 8 - 4 * leg, sb = 8 - 4 * b, sc = 8 - 4 * c;
        int inconsistent = 0;
        for (int row = 0; row < 256; row++)
        {
            int offset = row * width, j = row / 16, z = row % 16;
            for (int col = 0; col < k; col++)
            {
                int t = terms[col] * Width;
                matrix[offset + col] = factors[t + b * 16 + j] * factors[t + c * 16 + z] % p;
            }
            int address = (j << sb) | (z << sc);
            for (int i = 0; i < 16; i++)
                matrix[offset + k + i] = residual[address | (i << sa)];
            bool independent = false;
            for (int col = 0; col < k; col++)
            {
                int value = matrix[offset + col];
                if (value == 0)
                    continue;
                int pivot = pivots[col];
                if (pivot < 0)
                {
                    int inv = Reciprocal(value, p);
                    for (int h = col; h < width; h++)
                        matrix[offset + h] = matrix[offset + h] * inv % p;
                    pivots[col] = offset;
                    independent = true;
                    break;
                }
                for (int h = col; h < width; h++)
                    matrix[offset + h] = Mod(matrix[offset + h] - value * matrix[pivot + h], p);
            }
            if (!independent)
                for (int i = 0; i < 16; i++)
                    if (matrix[offset + k + i] != 0)
                        inconsistent |= 1 << i;
        }
        Span<int> delta = stackalloc int[k];
        for (int i = 0; i < 16; i++)
        {
            if ((inconsistent & (1 << i)) != 0)
                continue;
            delta.Clear();
            for (int col = k - 1; col >= 0; col--)
            {
                int row = pivots[col];
                if (row < 0)
                    continue;
                int change = matrix[row + k + i];
                for (int h = col + 1; h < k; h++)
                    change -= matrix[row + h] * delta[h];
                delta[col] = Mod(change, p);
                int pos = terms[col] * Width + leg * 16 + i;
                factors[pos] = (factors[pos] + delta[col]) % p;
            }
        }
        if (!HasProducts(factors))
            return 4097;
        return CountFieldErrors(factors, p);
    }

    // Refit a connected group after removing two or three complete products.
    // When the residual is rank one, insert it before fitting the displaced terms.
    private static int[]? RebuildField(int[] seed, int p, int[] terms, int[] residual, bool single, Random random)
    {
        int[] trial = (int[])seed.Clone();
        int count = Math.Min(terms.Length, random.Next(2, 4));
        foreach (int term in terms.Take(count))
            Array.Clear(trial, term * Width, Width);
        for (int i = 0; i < count; i++)
        {
            int[] target = single && i == 0 ? residual : FieldResidual(trial, p);
            int pivot = -1, seen = 0;
            for (int j = 0; j < target.Length; j++)
                if (target[j] != 0 && random.Next(++seen) == 0)
                    pivot = j;
            if (pivot < 0)
                return null;
            int inv = Reciprocal(target[pivot], p), offset = terms[i] * Width;
            for (int j = 0; j < 16; j++)
            {
                trial[offset + j] = target[(pivot & 255) | (j << 8)];
                trial[offset + 16 + j] = target[(pivot & 3855) | (j << 4)] * inv % p;
                trial[offset + 32 + j] = target[(pivot & 4080) | j] * inv % p;
            }
        }
        return trial;
    }

    // Each solve can change coefficients shared by many equations. Rebuild the
    // linear system for the next factor and keep only non-increasing residuals.
    private static int PropagateField(int[] values, int p, int[] terms, int leg, Random random, ConstraintPool pool)
    {
        int errors = FieldSweep(values, p, random, terms);
        for (int pass = 0; pass < 6 && errors != 0; pass++)
        {
            int[] trial = (int[])values.Clone();
            int score = SolveSlices(trial, p, (leg + pass) % 3, terms);
            pool.Propagations++;
            if (score <= errors)
            {
                trial.CopyTo(values, 0);
                errors = score;
            }
            if (pass == 2)
                errors = FieldSweep(values, p, random, terms);
        }
        return errors;
    }

    // Branch on two coordinates outside the linear leg, then solve that leg
    // jointly in the selected products. Every other coefficient stays frozen.
    private static int[]? RepairField(FieldState state, Random random)
    {
        ConstraintPool pool = state.Repair;
        int p = state.Modulus;
        long trial = pool.Searches++;
        int[] seed = (trial % 3) switch
        {
            1 => state.Alternate ?? state.Best!,
            2 => pool.Best ?? state.Best!,
            _ => state.Best!
        };
        int[] residual = FieldResidual(seed, p);
        int errors = 0, pivot = -1;
        int rank = seed.Length / Width;
        int[] impact = new int[rank], order = Enumerable.Range(0, rank).ToArray();
        random.Shuffle(order);
        for (int i = 0; i < residual.Length; i++)
        {
            if (residual[i] == 0)
                continue;
            if (random.Next(++errors) == 0)
                pivot = i;
            for (int t = 0; t < rank; t++)
            {
                int hits = (seed[t * Width + i / 256] != 0 ? 1 : 0) +
                    (seed[t * Width + 16 + i / 16 % 16] != 0 ? 1 : 0) +
                    (seed[t * Width + 32 + i % 16] != 0 ? 1 : 0);
                impact[t] += hits * hits;
            }
        }
        if (pivot < 0)
            return null;
        int leg = (int)((trial / 3 + trial) % 3), b = (leg + 1) % 3, c = (leg + 2) % 3;
        int j = (pivot >> (8 - 4 * b)) & 15, z = (pivot >> (8 - 4 * c)) & 15;
        bool single = SingleFieldProduct(residual, p);
        if (single)
            pool.SingleTraps++;
        int count = Math.Min(rank, 2 << (int)(trial / 3 % 5));
        if (pool.Stale >= 6)
            count = Math.Max(count, Math.Min(rank, 8 + (int)Math.Min(40, pool.Stale / 2)));
        if (pool.Stale >= 12 && trial % 5 == 0)
            count = rank;
        pool.Unlocked = count;
        int[] terms = order.OrderByDescending(t => impact[t] +
            (seed[t * Width + b * 16 + j] != 0 ? errors : 0) +
            (seed[t * Width + c * 16 + z] != 0 ? errors : 0)).Take(count).ToArray();
        int x = terms[random.Next(Math.Min(count, 4))];
        int y = trial % 2 == 0 ? x : terms[random.Next(count)];
        int first = x * Width + b * 16 + j;
        int second = y * Width + c * 16 + z;
        int[] best = seed;
        int minimum = errors;
        for (int branch = 0; branch < p * p; branch++)
        {
            int[] candidate = (int[])seed.Clone();
            candidate[first] = (candidate[first] + branch / p) % p;
            candidate[second] = (candidate[second] + branch % p) % p;
            if (!HasProducts(candidate))
                continue;
            pool.Branches++;
            int wrong = SolveSlices(candidate, p, leg, terms);
            if (wrong > minimum)
                continue;
            minimum = wrong;
            best = candidate;
            if (wrong == 0)
                break;
        }
        if (minimum > 0)
        {
            // Start from a copy even when the best assignment is the original seed.
            int[] propagated = (int[])best.Clone();
            int wrong = PropagateField(propagated, p, terms, (leg + 1) % 3, random, pool);
            if (wrong <= minimum)
                (minimum, best) = (wrong, propagated);
        }
        if (minimum > 0 && (single || pool.Stale >= 3))
        {
            // Include a product sharing a nonzero coordinate with the first term.
            int firstTerm = terms[0];
            int overlap = terms.Skip(1).MaxBy(t => Enumerable.Range(0, Width)
                .Count(i => seed[firstTerm * Width + i] != 0 && seed[t * Width + i] != 0));
            int other = Array.IndexOf(terms, overlap);
            (terms[1], terms[other]) = (terms[other], terms[1]);
            int[]? rebuilt = RebuildField(seed, p, terms, residual, single, random);
            if (rebuilt != null)
            {
                pool.Replacements++;
                int score = PropagateField(rebuilt, p, terms, leg, random, pool);
                if (single && !HasSingleFieldResidual(rebuilt, p))
                    pool.Escapes++;
                KeepField(state, rebuilt, score);
                if (score <= minimum)
                    (minimum, best) = (score, rebuilt);
            }
        }
        pool.Stale = minimum < state.Errors || minimum < pool.Errors ? 0 : pool.Stale + 1;
        if (minimum < errors)
            pool.Improvements++;
        if (minimum <= pool.Errors)
        {
            pool.Errors = minimum;
            pool.Best = best;
        }
        KeepField(state, best, minimum);
        if (minimum != 0)
            return null;
        pool.Matches++;
        return best;
    }
}
