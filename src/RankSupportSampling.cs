internal static partial class RankGpu
{
    // Count pairs of independent output coordinates on which at most seven
    // of the 16 terms remain visible. This is a sampling preference only.
    // Divide each leg by its prime content to keep all directions nonzero.
    static (int Pairs, int Axes, int Volume) SupportScore(int[] f, ulong mask, int p)
    {
        var words = new int[16, 16];
        var slots = CoreSlots(mask);
        int pairs = 0, axes = 0, volume = 1;
        for (int leg = 0; leg < 3; leg++)
        {
            for (int j = 0; j < 16; j++)
            {
                int start = slots[j] * Width + leg * 16;
                long divisor = 1;
                for (int e = 0; e < 32; e++)
                {
                    bool divided = true;
                    for (int i = 0; i < 16; i++)
                        if (f[start + i] / divisor % p != 0)
                        {
                            divided = false;
                            break;
                        }
                    if (!divided)
                        break;
                    if (divisor > int.MaxValue)
                        throw new InvalidDataException("Empty product direction");
                    divisor *= p;
                }
                for (int i = 0; i < 16; i++)
                    words[i, j] = (int)((f[start + i] / divisor % p + p) % p);
            }
            int d = 0;
            for (int j = 0; j < 16; j++)
            {
                int t = d;
                while (t < 16 && words[t, j] == 0)
                    t++;
                if (t == 16)
                    continue;
                int inv = words[t, j]; // nonzero residues are self-inverse for 2 and 3
                if (t != d)
                    for (int k = 0; k < 16; k++)
                        (words[d, k], words[t, k]) = (words[t, k], words[d, k]);
                if (inv == 2)
                    for (int k = 0; k < 16; k++)
                        words[d, k] = words[d, k] * 2 % p;
                for (int i = 0; i < 16; i++)
                    if (i != d && words[i, j] != 0)
                    {
                        int factor = p - words[i, j];
                        for (int k = 0; k < 16; k++)
                            words[i, k] = (words[i, k] + factor * words[d, k]) % p;
                    }
                d++;
            }
            volume *= d;
            int before = pairs;
            for (int i = 0; i < d; i++)
                for (int j = 0; j < i; j++)
                {
                    int visible = 0;
                    for (int k = 0; k < 16; k++)
                        if (words[i, k] != 0 || words[j, k] != 0)
                            visible++;
                    if (visible <= 7)
                        pairs++;
                }
            if (pairs > before)
                axes++;
        }
        return (pairs, axes, volume);
    }

    static ulong SupportMask(int[] f, ulong first, Random rng, out int found)
    {
        int best = int.MinValue;
        found = 0;
        ulong chosen = first;
        for (int i = 0; i < 5; i++)
        {
            ulong mask = i switch { 0 => first, 1 => CompactMask(f, rng), _ => chosen };
            if (i > 1)
            {
                int drop = CoreSlots(mask)[rng.Next(16)], add = rng.Next(48);
                while ((mask & (1UL << add)) != 0)
                    add = rng.Next(48);
                mask ^= (1UL << drop) | (1UL << add);
            }
            var a = SupportScore(f, mask, 2);
            var b = SupportScore(f, mask, 3);
            // Normalize by support volume so large random masks do not win
            // simply because they have more pairs of coordinate axes.
            int score = 80 * Math.Min(a.Axes, b.Axes) + Math.Min(a.Pairs, b.Pairs) - Math.Max(a.Volume, b.Volume) / 8;
            if (score > best)
            {
                best = score;
                chosen = mask;
                found = Math.Min(a.Pairs, b.Pairs);
            }
        }
        return chosen;
    }
}
