internal static partial class RankGpu
{
    private static bool HasSingleFieldResidual(ReadOnlySpan<int> factors, int p)
    {
        Span<int> residual = stackalloc int[4096];
        FieldResidual(factors, p, residual);
        return SingleFieldProduct(residual, p);
    }

    private static bool SingleFieldProduct(ReadOnlySpan<int> residual, int p)
    {
        int pivot = residual.IndexOfAnyExcept(0);
        if (pivot < 0)
            return false;
        int square = residual[pivot] * residual[pivot] % p;
        for (int index = 0; index < residual.Length; index++)
        {
            int a = residual[(pivot & 255) | (index & 3840)];
            int b = residual[(pivot & 3855) | (index & 240)];
            int c = residual[(pivot & 4080) | (index & 15)];
            if (a * b * c % p != residual[index] * square % p)
                return false;
        }
        return true;
    }

    // Choose one incorrect equation. For each leg, change the same coordinate
    // in two different products. The change is linear and affects just one slice.
    private static bool FieldPair(int[] factors, int[] residual, int p, Random random)
    {
        int pivot = -1, count = 0;
        for (int i = 0; i < residual.Length; i++)
            if (residual[i] != 0 && random.Next(++count) == 0)
                pivot = i;
        if (pivot < 0)
            return false;
        int rank = factors.Length / Width;
        int[] weights = new int[rank * 256];
        Span<int> slice = stackalloc int[256], forbidden = stackalloc int[rank], inverse = stackalloc int[p];
        for (int i = 1; i < p; i++)
            inverse[i] = Reciprocal(i, p);
        int best = int.MaxValue, ties = 0, left = -1, right = -1, dx = 0, dy = 0;
        for (int leg = 0; leg < 3; leg++)
        {
            int shift = 8 - 4 * leg, coord = (pivot >> shift) & 15, hit = 0, before = 0;
            int entry = leg * 16 + coord;
            for (int i = 0; i < 256; i++)
            {
                int address = (coord << shift) | (leg switch { 0 => i, 1 => (i & 15) << 8 | i >> 4, _ => i << 4 });
                if (address == pivot)
                    hit = i;
                slice[i] = residual[address];
                if (slice[i] != 0)
                    before++;
            }
            for (int t = 0; t < rank; t++)
            {
                int a = t * Width + 16 * ((leg + 1) % 3), b = t * Width + 16 * ((leg + 2) % 3);
                for (int i = 0; i < 256; i++)
                    weights[t * 256 + i] = factors[a + i / 16] * factors[b + i % 16] % p;
                ReadOnlySpan<int> row = factors.AsSpan(t * Width + 16 * leg, 16);
                forbidden[t] = row[..coord].ContainsAnyExcept(0) || row[(coord + 1)..].ContainsAnyExcept(0)
                    ? -1 : p - row[coord];
            }
            for (int y = 0; y < rank; y++)
            {
                int wy = weights[y * 256 + hit];
                if (wy == 0)
                    continue;
                for (int x = 0; x < rank; x++)
                {
                    int wx = weights[x * 256 + hit];
                    if (x == y || wx != 0 && x > y)
                        continue;
                    for (int u = 1; u < p; u++)
                    {
                        int v = Mod((residual[pivot] - wx * u) * inverse[wy], p);
                        if (v == 0 || u == forbidden[x] || v == forbidden[y])
                            continue;
                        int change = -before;
                        for (int i = 0; i < 256 && change <= best; i++)
                            if ((slice[i] - u * weights[x * 256 + i] - v * weights[y * 256 + i]) % p != 0)
                                change++;
                        if (change > best)
                            continue;
                        if (change < best)
                            ties = 0;
                        if (random.Next(++ties) != 0)
                            continue;
                        best = change;
                        left = x * Width + entry;
                        right = y * Width + entry;
                        dx = u;
                        dy = v;
                    }
                }
            }
        }
        if (left < 0)
            return FieldCross(factors, residual, p, pivot, random);
        factors[left] = (factors[left] + dx) % p;
        factors[right] = (factors[right] + dy) % p;
        return true;
    }

    // A pivot can be invisible to all first derivatives. Activate two zero
    // coordinates of one product so their cross term fixes that equation.
    private static bool FieldCross(int[] factors, int[] residual, int p, int pivot, Random random)
    {
        int best = int.MaxValue, ties = 0, left = -1, right = -1, dx = 0, dy = 0;
        for (int leg = 0; leg < 3; leg++)
        {
            int a = 16 * leg, b = 16 * ((leg + 1) % 3), c = 16 * ((leg + 2) % 3);
            int sa = 8 - a / 4, sb = 8 - b / 4, sc = 8 - c / 4;
            int x = pivot >> sa & 15, y = pivot >> sb & 15, z = pivot >> sc & 15;
            for (int t = 0; t < factors.Length; t += Width)
            {
                int fixedValue = factors[t + c + z];
                if (fixedValue == 0 || factors[t + a + x] != 0 || factors[t + b + y] != 0)
                    continue;
                for (int u = 1; u < p; u++)
                {
                    int v = residual[pivot] * Reciprocal(u * fixedValue % p, p) % p;
                    int change = 0;
                    for (int k = 0; k < 16; k++)
                    {
                        int w = factors[t + c + k];
                        if (w == 0)
                            continue;
                        for (int i = 0; i < 16; i++)
                        {
                            int old = residual[(x << sa) | (i << sb) | (k << sc)];
                            int delta = u * (i == y ? v : factors[t + b + i]) * w;
                            change += ((old - delta) % p == 0 ? 0 : 1) - (old == 0 ? 0 : 1);
                            if (i == x)
                                continue;
                            old = residual[(i << sa) | (y << sb) | (k << sc)];
                            delta = factors[t + a + i] * v * w;
                            change += ((old - delta) % p == 0 ? 0 : 1) - (old == 0 ? 0 : 1);
                        }
                    }
                    if (change > best)
                        continue;
                    if (change < best)
                        ties = 0;
                    if (random.Next(++ties) != 0)
                        continue;
                    best = change;
                    left = t + a + x;
                    right = t + b + y;
                    dx = u;
                    dy = v;
                }
            }
        }
        if (left < 0)
            return false;
        factors[left] = dx;
        factors[right] = dy;
        return true;
    }

    private static void KeepField(FieldState state, int[] current, int errors)
    {
        if (errors < state.Errors)
        {
            state.Errors = errors;
            state.Best = (int[])current.Clone();
        }
        if (errors > 0 && errors <= state.AlternateErrors && !HasSingleFieldResidual(current, state.Modulus))
        {
            state.AlternateErrors = errors;
            state.Alternate = (int[])current.Clone();
        }
    }
}
