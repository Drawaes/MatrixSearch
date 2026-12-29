using System.Numerics;

internal static partial class RankGpu
{
    // On binary support, a nonzero factor coefficient becomes (-1)^s.
    // Each tensor cell needs exactly (active products - target)/2 negatives.
    // The parity equations are linear. Branch only on remaining product signs.
    private static int[]? SignLift(int[] support)
    {
        int n = support.Length, words = n / 64 + 1;
        var rows = new ulong[]?[n];
        var trail = new List<int>();
        ulong bit = 1UL << (n % 64);
        var temp = new ulong[words];
        void Toggle(int i) => temp[i / 64] ^= 1UL << (i % 64);
        int Reduce()
        {
            for (int w = 0; w < words; w++)
                while (temp[w] != 0)
                {
                    int i = 64 * w + BitOperations.TrailingZeroCount(temp[w]);
                    if (i == n)
                        return -2; // determined negative sign
                    if (rows[i] is not { } row)
                        return i;
                    for (int j = w; j < words; j++)
                        temp[j] ^= row[j];
                }
            return -1;
        }
        bool Add(bool negative)
        {
            if (negative)
                temp[^1] ^= bit;
            int i = Reduce();
            if (i < 0)
                return i == -1;
            rows[i] = (ulong[])temp.Clone();
            trail.Add(i);
            return true;
        }
        for (int start = 0; start < n; start += Width)
            for (int leg = 0; leg < 2; leg++)
            {
                int first = Array.IndexOf(support, 1, start + 16 * leg, 16);
                if (first < 0)
                    return null;
                Array.Clear(temp);
                Toggle(first);
                Add(false);
            }
        var target = Formulas.Target(4);
        List<(int Count, (int A, int B, int C)[] Terms)> cells = [];
        void Product((int A, int B, int C) t)
        {
            Toggle(t.A);
            Toggle(t.B);
            Toggle(t.C);
        }
        for (int cell = 0; cell < 4096; cell++)
        {
            List<(int, int, int)> terms = [];
            Array.Clear(temp);
            for (int pos = 0; pos < n; pos += Width)
            {
                int a = pos + (cell >> 8), b = pos + 16 + (cell >> 4 & 15), c = pos + 32 + (cell & 15);
                if ((support[a] & support[b] & support[c]) == 0)
                    continue;
                Product((a, b, c));
                terms.Add((a, b, c));
            }
            int delta = terms.Count - target[cell];
            if (delta < 0 || delta % 2 != 0 || !Add((delta / 2 & 1) != 0))
                return null;
            // With at most two contributions, parity alone is sufficient.
            if (terms.Count > 2)
                cells.Add((delta / 2, terms.ToArray()));
        }
        int budget = 2048;
        long work = 0;
        bool Search()
        {
            if (--budget < 0)
                return false;
            int changes;
            (int, int, int) choice = default;
            do
            {
                int fewest = int.MaxValue;
                changes = trail.Count;
                foreach (var cell in cells)
                {
                    if ((work += cell.Terms.Length) > 4_000_000)
                        return false;
                    int need = cell.Count, free = 0;
                    (int, int, int) first = default;
                    foreach (var term in cell.Terms)
                    {
                        Array.Clear(temp);
                        Product(term);
                        int pivot = Reduce();
                        if (pivot == -2)
                            need--;
                        if (pivot >= 0 && free++ == 0)
                            first = term;
                    }
                    if (need < 0 || need > free)
                        return false;
                    if (free == 0)
                        continue;
                    if (need == 0 || need == free)
                    {
                        // Freeze exactly the unassigned signs as a group.
                        List<(int, int, int)> pending = [];
                        foreach (var term in cell.Terms)
                        {
                            Array.Clear(temp);
                            Product(term);
                            if (Reduce() >= 0)
                                pending.Add(term);
                        }
                        foreach (var term in pending)
                        {
                            Array.Clear(temp);
                            Product(term);
                            if (!Add(need != 0))
                                return false;
                        }
                    }
                    else if (free < fewest)
                    {
                        fewest = free;
                        choice = first;
                    }
                }
                if (changes == trail.Count && fewest == int.MaxValue)
                    return true;
            } while (changes != trail.Count);
            foreach (bool sign in new[] { false, true })
            {
                Array.Clear(temp);
                Product(choice);
                if (Add(sign) && Search())
                    return true;
                while (trail.Count > changes)
                {
                    rows[trail[^1]] = null;
                    trail.RemoveAt(trail.Count - 1);
                }
            }
            return false;
        }
        if (!Search())
            return null;
        int[] result = new int[n];
        for (int i = n - 1; i >= 0; i--)
        {
            if (support[i] == 0)
                continue;
            int sign = 1;
            if (rows[i] is { } row)
            {
                if ((row[^1] & bit) != 0)
                    sign = -1;
                for (int j = i + 1; j < n; j++)
                    if (result[j] < 0 && (row[j / 64] & (1UL << (j % 64))) != 0)
                        sign = -sign;
            }
            result[i] = sign * Scale;
        }
        return Exact(result) ? result : null;
    }
}
