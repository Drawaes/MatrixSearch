using Move = RankCrossChange.Move;

internal static class RankSecondLeg
{
    // The two disjoint moves have already modified one leg in each of four terms.
    // Sample unlocked coordinates on other legs without changing just the scale.
    internal static bool Apply(Span<byte> x, Move m, Move n, ReadOnlySpan<int> wrong,
        ReadOnlySpan<byte> locks, int p, Random rng)
    {
        Span<int> active = stackalloc int[3];
        active.Clear();
        foreach (int e in wrong)
            for (int a = 0; a < 3; a++)
                active[a] |= 1 << ((e >> (8 - 4 * a)) & 15);
        Span<int> chosen = stackalloc int[2];
        for (int i = 0; i < 2; i++)
        {
            int count = 0;
            for (int j = 0; j < 4; j++)
            {
                Move q = j < 2 ? m : n;
                int term = (j & 1) == 0 ? q.Left : q.Right;
                if (i == 1 && term / 48 == chosen[0] / 48)
                    continue;
                int edited = (q.Axis + 1 - (j & 1)) % 3;
                for (int a = 0; a < 3; a++)
                {
                    if (a == edited)
                        continue;
                    int off = term + 16 * a;
                    int support = 0;
                    for (int k = 0; k < 16; k++)
                        if (x[off + k] != 0)
                            support |= 1 << k;
                    if (support == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        int bit = 1 << k;
                        if ((active[a] & bit) == 0 || support == bit || locks[off + k] != 0)
                            continue;
                        if (rng.Next(++count) == 0)
                            chosen[i] = off + k;
                    }
                }
            }
            if (count == 0)
                return false;
        }
        foreach (int z in chosen)
            x[z] = (byte)((x[z] + rng.Next(1, p)) % p);
        return true;
    }

    // For full paired ranks, every leg is nonzero. Test projective equality by minors.
    internal static bool ChangedTwice(ReadOnlySpan<byte> parent, ReadOnlySpan<byte> candidate, int p)
    {
        int count = 0;
        for (int t = 0; t < parent.Length; t += 48)
        {
            int changed = 0;
            for (int j = t; j < t + 48; j += 16)
            {
                int pivot = j;
                while (pivot < j + 16 && parent[pivot] == 0)
                    pivot++;
                if (pivot == j + 16)
                    continue;
                for (int k = j; k < j + 16; k++)
                {
                    if ((parent[pivot] * candidate[k] - candidate[pivot] * parent[k]) % p == 0)
                        continue;
                    changed++;
                    break;
                }
            }
            if (changed >= 2 && ++count >= 2)
                return true;
        }
        return false;
    }
}
