internal static partial class RankGpu
{
    // For one leg, the 16 slices are disjoint. Enumerate all p^k changes to a
    // coordinate in k products, caching the induced change on the other two legs.
    private static int FieldBlock(int[] values, int p, Random random, FieldState stats)
    {
        int[] residual = FieldResidual(values, p);
        int errors = 0, pivot = -1;
        for (int i = 0; i < residual.Length; i++)
            if (residual[i] != 0 && random.Next(++errors) == 0)
                pivot = i;
        if (pivot < 0)
            return 0;
        int firstLeg = random.Next(3), rank = values.Length / Width;
        int[] order = Enumerable.Range(0, rank).ToArray();
        random.Shuffle(order);
        for (int attempt = 0; attempt < 3; attempt++)
        {
            int leg = (firstLeg + attempt) % 3, a = 16 * leg;
            int b = 16 * ((leg + 1) % 3), c = 16 * ((leg + 2) % 3);
            int sa = 8 - a / 4, sb = 8 - b / 4, sc = 8 - c / 4;
            int u = pivot >> sb & 15, v = pivot >> sc & 15;
            int Weight(int t, int i, int j) => values[t * Width + b + i] * values[t * Width + c + j] % p;
            int anchor = Array.FindIndex(order, t => Weight(t, u, v) != 0);
            if (anchor < 0)
                continue;
            int k = Math.Min(rank, p == 2 ? 9 : p == 3 ? 6 : 4);
            int[] terms = order.OrderByDescending(t => (Weight(t, u, v) != 0 ? 2 : 0) +
                (values[t * Width + b + u] != 0 || values[t * Width + c + v] != 0 ? 1 : 0)).Take(k).ToArray();
            int combinations = 1;
            for (int i = 0; i < k; i++)
                combinations *= p;
            int[] digits = new int[combinations * k];
            for (int code = 1; code < combinations; code++)
            {
                int z = code;
                for (int i = 0; i < k; i++, z /= p)
                    digits[code * k + i] = z % p;
            }
            int[] sites = new int[256], weight = new int[k];
            byte[] effect = new byte[combinations * 256];
            int count = 0;
            for (int j = 0; j < 256; j++)
            {
                for (int i = 0; i < k; i++)
                    weight[i] = Weight(terms[i], j / 16, j % 16);
                if (!weight.AsSpan().ContainsAnyExcept(0))
                    continue;
                sites[count] = ((j / 16) << sb) | ((j % 16) << sc);
                for (int code = 1; code < combinations; code++)
                {
                    int delta = 0;
                    for (int i = 0; i < k; i++)
                        delta += digits[code * k + i] * weight[i];
                    effect[code * 256 + count] = (byte)(delta % p);
                }
                count++;
            }

            int remaining = errors;
            int[] target = new int[count], forbidden = new int[k];
            for (int row = 0; row < 16; row++)
            {
                int coord = (row + (pivot >> sa)) & 15, before = 0;
                for (int j = 0; j < count; j++)
                    if ((target[j] = residual[sites[j] | (coord << sa)]) != 0)
                        before++;
                if (before == 0)
                    continue;
                for (int i = 0; i < k; i++)
                {
                    ReadOnlySpan<int> vec = values.AsSpan(terms[i] * Width + a, 16);
                    forbidden[i] = vec[..coord].ContainsAnyExcept(0) || vec[(coord + 1)..].ContainsAnyExcept(0)
                        ? -1 : p - vec[coord];
                }
                int best = before, choice = 0, ties = 1;
                for (int code = 1; code < combinations; code++)
                {
                    int missed = 0;
                    for (int j = 0; j < count && missed <= best; j++)
                        if (effect[code * 256 + j] != target[j])
                            missed++;
                    if (missed > best)
                        continue;
                    bool valid = true;
                    for (int i = 0; i < k; i++)
                        if (digits[code * k + i] == forbidden[i])
                        {
                            valid = false;
                            break;
                        }
                    if (!valid)
                        continue;
                    if (missed < best)
                        ties = 0;
                    if (random.Next(++ties) != 0)
                        continue;
                    best = missed;
                    choice = code;
                }
                if (choice == 0)
                    continue;
                remaining -= before - best;
                for (int i = 0; i < k; i++)
                {
                    int index = terms[i] * Width + a + coord;
                    values[index] = (values[index] + digits[choice * k + i]) % p;
                }
            }
            stats.Blocks++;
            stats.BlockGain += errors - remaining;
            return remaining;
        }
        return errors;
    }
}
