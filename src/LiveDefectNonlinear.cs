internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        // Eliminate columns of the full derivative, in a rotated tensor order.
        // A free row where the reduced residual is nonzero gives a left-null
        // witness by reverse substitution. Never infer global nonexistence.
        private static int[]? Witness(Entry e, int p, int rotation, out int rank)
        {
            var basis = new int[4096][];
            var column = new byte[4096];
            int[] inverse = InverseFor(p);
            int Reduce()
            {
                int i = 0;
                while (i < column.Length)
                {
                    int skip = column.AsSpan(i).IndexOfAnyExcept((byte)0);
                    if (skip < 0) break;
                    i += skip;
                    if (basis[i] is not { } row) return i;
                    int m = p - column[i];
                    foreach (int cell in row)
                    {
                        int j = cell >> 8;
                        column[j] = (byte)((column[j] + m * (cell & 255)) % p);
                    }
                    i++;
                }
                return -1;
            }
            rank = 0;
            var packed = new List<int>();
            for (int t = 0; t < e.Factors.Length; t += Width)
            for (int a = 0; a < 3; a++)
            {
                var b = e.Factors.AsSpan(t + 16 * ((a + 1) % 3), 16);
                var c = e.Factors.AsSpan(t + 16 * ((a + 2) % 3), 16);
                for (int i = 0; i < 16; i++)
                {
                    for (int j = 0; j < 16; j++)
                    {
                        if (b[j] == 0) continue;
                        for (int k = 0; k < 16; k++)
                            if (c[k] != 0) column[(Index47(a, i, 16*j+k) + rotation) & 4095] = (byte)(b[j]*c[k]%p);
                    }
                    int lead = Reduce();
                    if (lead < 0) continue;
                    int scale = inverse[column[lead]];
                    packed.Clear();
                    for (int h = lead; h < 4096; h++)
                    {
                        int skip = column.AsSpan(h).IndexOfAnyExcept((byte)0);
                        if (skip < 0) break;
                        h += skip;
                        packed.Add((h << 8) | (column[h] * scale % p));
                        column[h] = 0;
                    }
                    basis[lead] = packed.ToArray();
                    rank++;
                }
            }
            foreach (int item in e.Support) column[((item >> 8) + rotation) & 4095] = (byte)(item & 255);
            int free = Reduce();
            if (free < 0) return null;
            var w = new int[4096];
            w[(free - rotation) & 4095] = 1;
            for (int i = free - 1; i >= 0; i--)
            {
                if (basis[i] is not { } row) continue;
                int v = 0;
                foreach (int h in row) v -= (h & 255) * w[((h >> 8) - rotation) & 4095];
                w[(i - rotation) & 4095] = Mod(v, p);
            }
            return w;
        }

        private static int Pairing(ReadOnlySpan<int> support, int[] w, int p)
        {
            int total = 0;
            foreach (int h in support) total += (h & 255) * w[h >> 8];
            return total % p;
        }

        // Edit two or three legs of one term sequentially (including all
        // cross terms). Solve the last scalar from the obstructing equation.
        // Other terms remain linear, so cannot change that pairing.
        private static Entry? Nonlinear(Population s, Entry parent, Random rng)
        {
            int p = s.P;
            var w = Witness(parent, p, rng.Next(4096), out _);
            if (w == null) return null;
            s.Witnesses++;
            if (Pairing(parent.Support, w, p) == 0) throw new InvalidDataException("Empty obstruction");
            int[] active = Enumerable.Range(0, w.Length).Where(i => w[i] != 0).ToArray();
            Span<int> support = stackalloc int[SupportLimit + 3 * 256];
            Span<int> legs = stackalloc int[WindowSize];
            Span<byte> initial = stackalloc byte[parent.Factors.Length];
            var dst = new byte[initial.Length];
            Entry? best = null;
            for (int attempt = 0; attempt < 48; attempt++)
            {
                s.NonlinearTrials++;
                int cell = active[rng.Next(active.Length)];
                int a = rng.Next(3), b = (a + 1) % 3, c = (a + 2) % 3;
                int termId = rng.Next(s.Rank);
                static int Pos(int h, int axis) => 16 * axis + (h >> (8-4*axis) & 15);
                // Also try removing an existing contribution at a bad
                // coordinate. Cycle through the free legs of the term.
                bool remove = attempt % 4 == 0;
                if (remove)
                {
                    cell = parent.Support[attempt / 12 % parent.Errors] >> 8;
                    a = attempt / 4 % 3;
                    b = (a + 1) % 3;
                    c = (a + 2) % 3;
                    int count = 0;
                    for (int t = 0; t < parent.Factors.Length; t += Width)
                        if (parent.Factors[t+Pos(cell,a)] != 0 && parent.Factors[t+Pos(cell,b)] != 0 &&
                            parent.Factors[t+Pos(cell,c)] != 0 && rng.Next(++count) == 0) termId = t / Width;
                    if (count == 0) continue;
                }
                int offset = termId * Width;
                parent.Factors.CopyTo(initial);
                var term = initial.Slice(offset, Width);
                parent.Support.CopyTo(support);
                int n = parent.Errors;
                int db = remove ? p - term[Pos(cell,b)] : rng.Next(1,p);
                if (!Change(term, Pos(cell,b), db, support, ref n,p)) continue;
                if ((attempt & 1) != 0 && !Change(term, Pos(cell,c), rng.Next(1,p), support, ref n,p)) continue;
                int slope = 0;
                for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                    slope += term[16*b+j] * term[16*c+k] * w[Index47(a, Pos(cell,a)%16, 16*j+k)];
                int need = Pairing(support[..n], w, p);
                if (slope % p == 0 || need == 0) continue;
                int delta = need * InverseFor(p)[slope % p] % p;
                if (!Change(term, Pos(cell,a), delta, support, ref n,p)) continue;
                if (Pairing(support[..n], w, p) != 0) throw new InvalidDataException("Witness still active");
                s.WitnessCleared++;
                ulong used = 1UL << termId;
                for (int i = 0; i < legs.Length && n > 0; i++)
                {
                    int leg = WindowLeg(initial, support[rng.Next(n)] >> 8, used, false, rng);
                    if (leg < 0)
                    {
                        int t = rng.Next(s.Rank);
                        while ((used & (1UL << t)) != 0) t = (t + 1) % s.Rank;
                        leg = t * Width + 16 * rng.Next(3);
                    }
                    used |= 1UL << (leg / Width);
                    legs[i] = leg;
                }
                if (n == 0) return Inspect(initial.ToArray(), 0, [], p);
                if (!SolveWindow(initial, support[..n], [], legs, p, dst, rng, out var residual)) continue;
                if (residual.Length > parent.Errors + 16 || residual.Length >= (best?.Errors ?? 4097)) continue;
                best = Inspect((byte[])dst.Clone(), residual.Length, [], p);
                if (!best.Support.AsSpan().SequenceEqual(residual)) throw new InvalidDataException("Nonlinear replay");
                if (best.Errors == 0) break;
            }
            return best;
        }
    }
}
