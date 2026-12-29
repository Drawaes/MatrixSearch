internal static class SupportExchange
{
    // Pair change. Its exact tensor increment is k * a_j (x) b_i (x) (c_i - q c_j).
    internal static int[] Move(int[] state, Random random, int penalty, int noise, int onlyAxis = -1,
        ReadOnlySpan<ulong> first = default, ReadOnlySpan<ulong> second = default)
    {
        if (state.Length != 2256 || state.Any(z => (uint)z > 2))
            throw new InvalidDataException("Expected 47 ternary terms");
        int[] r = RankGauge47.Error(state, 3);
        int[] weights = new int[141];
        for (int i = 0; i < state.Length; i++)
            if (state[i] != 0)
                weights[i / 16]++;
        int best = int.MaxValue, change = 0, a0 = -1, b0 = 0, u0 = 0, v0 = 0, k0 = 0, q0 = 0;
        int old = r.Count(z => z != 0);
        for (int axis = 0; axis < 3; axis++)
        {
            if (onlyAxis >= 0 && onlyAxis != axis)
                continue;
            int a = axis * 16, b = (a + 16) % 48, c = (b + 16) % 48;
            int sa = 1 << (8 - a / 4), sb = 1 << (8 - b / 4), sc = 1 << (8 - c / 4);
            for (int i = 0; i < 2256; i += 48)
                for (int j = 0; j < 2256; j += 48)
                    if (i != j)
                    {
                        int w = weights[(j + a) / 16] * weights[(i + b) / 16];
                        if (w == 0 || w > penalty + old * 2)
                            continue;
                        for (int q = 1; q <= 2; q++)
                        {
                            int h = 0;
                            for (int m = 0; m < 16; m++)
                                if ((state[i + c + m] + (3 - q) * state[j + c + m]) % 3 != 0)
                                    h++;
                            if (h * w > penalty + old * 2)
                                continue;
                            int d1 = w * h, d2 = d1;
                            for (int m = 0; m < 16; m++)
                                if (state[j + a + m] != 0)
                                    for (int n = 0; n < 16; n++)
                                        if (state[i + b + n] != 0)
                                        {
                                            int scalar = state[j + a + m] * state[i + b + n];
                                            int start = m * sa + n * sb;
                                            for (int l = 0; l < 16; l++)
                                            {
                                                int t = r[start + l * sc];
                                                if (t == 0)
                                                    continue;
                                                int val = scalar * (state[i + c + l] + (3 - q) * state[j + c + l]) % 3;
                                                if (val == 0)
                                                    continue;
                                                d1 -= val == t ? 2 : 1;
                                                d2 -= val == t ? 1 : 2;
                                            }
                                        }
                            for (int k = 1; k <= 2; k++)
                            {
                                int delta = k == 1 ? d1 : d2;
                                if (delta > penalty)
                                    continue;
                                // First leg adds k times the partner, second subtracts q*k.
                                // A set bit means that a tight direction loses an active term.
                                if (onlyAxis >= 0 && (((first[2 * (i / 48) + 2 - k] >> (j / 48)) & 1) != 0 ||
                                    ((second[2 * (j / 48) + q * k % 3 - 1] >> (i / 48)) & 1) != 0))
                                    continue;
                                int price = delta * 100 + random.Next(100 * (1 + noise));
                                if (price >= best)
                                    continue;
                                bool ok1 = false, ok2 = false;
                                for (int m = 0; m < 16; m++)
                                {
                                    if ((state[i + a + m] + k * state[j + a + m]) % 3 != 0)
                                        ok1 = true;
                                    if ((state[j + b + m] + (3 - q) * k * state[i + b + m]) % 3 != 0)
                                        ok2 = true;
                                }
                                if (!ok1 || !ok2)
                                    continue;
                                best = price;
                                change = delta;
                                a0 = i + a;
                                b0 = j + b;
                                u0 = j + a;
                                v0 = i + b;
                                k0 = k;
                                q0 = q;
                            }
                        }
                    }
        }
        if (a0 < 0)
            return state;
        var ans = state.ToArray();
        for (int m = 0; m < 16; m++)
        {
            ans[a0 + m] = (state[a0 + m] + k0 * state[u0 + m]) % 3;
            ans[b0 + m] = (state[b0 + m] + (3 - q0) * k0 * state[v0 + m]) % 3;
        }
        if (RankGauge47.Error(ans, 3).Count(z => z != 0) != old + change)
            throw new InvalidDataException("Pair exchange tensor delta");
        return ans;
    }

    internal static void Validate(int[] seed)
    {
        var random = new Random(391846);
        int altered = 0;
        for (int i = 0; i < 48; i++)
        {
            var x = seed[..(48 * i)].Concat(seed[(48 * i + 48)..]).ToArray();
            var before = x.ToArray();
            var y = Move(x, random, 24, 40);
            if (!before.AsSpan().SequenceEqual(x))
                throw new InvalidDataException("Pair exchange mutated input");
            if (x.AsSpan().SequenceEqual(y))
                continue;
            altered++;
            var changed = Enumerable.Range(0, 141).Where(j => !x.AsSpan(16 * j, 16).SequenceEqual(y.AsSpan(16 * j, 16))).ToArray();
            if (changed.Length != 2 || changed[0] / 3 == changed[1] / 3 || changed[0] % 3 == changed[1] % 3 ||
                y.Chunk(16).Any(t => t.All(z => z == 0)))
                throw new InvalidDataException("Pair exchange shape");
            // Compare every coefficient with the predicted rank-one update.
            int u = changed[0], v = changed[1];
            if ((u + 1) % 3 != v % 3)
                (u, v) = (v, u);
            int a = u % 3, b = v % 3, c = (b + 1) % 3, i0 = u / 3 * 48, j0 = v / 3 * 48;
            int Scalar(int off, int source)
            {
                for (int m = 0; m < 16; m++)
                    if (x[source + m] != 0)
                        return (3 + y[off + m] - x[off + m]) * x[source + m] % 3;
                throw new InvalidDataException("Missing factor");
            }
            int lambda = Scalar(16 * u, j0 + 16 * a), mu = Scalar(16 * v, i0 + 16 * b);
            var e = RankGauge47.Error(x, 3);
            var f = RankGauge47.Error(y, 3);
            for (int m = 0; m < 4096; m++)
            {
                int p = m >> (8 - 4 * a) & 15, q = m >> (8 - 4 * b) & 15, r = m >> (8 - 4 * c) & 15;
                int d = x[j0 + 16 * a + p] * x[i0 + 16 * b + q] * (lambda * x[i0 + 16 * c + r] + mu * x[j0 + 16 * c + r]);
                if ((e[m] - f[m] - d) % 3 != 0)
                    throw new InvalidDataException("Pair exchange coefficient mismatch");
            }
        }
        if (altered == 0)
            throw new InvalidDataException("No pair exchange tested");
        var bad = seed[..2256];
        bad[19] = 3;
        try
        { Move(bad, random, 24, 40); }
        catch (InvalidDataException) { return; }
        throw new InvalidDataException("Invalid ternary coefficient accepted");
    }
}
