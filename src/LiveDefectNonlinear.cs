internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        internal sealed record Sketch(int Rank, int[][] Rows);
        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Entry, Lazy<Sketch>> Sketches = new();
        internal static Lazy<Sketch> Cached(Entry e) =>
            Sketches.GetValue(e, parent => new(() => BuildSketch(parent, 7, 0)));

        internal static int[]? Witness(Entry e, int p, int rotation, out int rank)
        {
            var sketch = p == 7 && rotation == 0 ? Cached(e).Value : BuildSketch(e, p, rotation);
            rank = sketch.Rank;
            return sketch.Rows.FirstOrDefault();
        }

        // Eliminate columns of the full derivative, in a rotated tensor order.
        // A free row where the reduced residual is nonzero gives a left-null
        // witness by reverse substitution. Never infer global nonexistence.
        private static Sketch BuildSketch(Entry e, int p, int rotation)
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
                    if (skip < 0)
                        break;
                    i += skip;
                    if (basis[i] is not { } row)
                        return i;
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
            int rank = 0;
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
                            if (b[j] == 0)
                                continue;
                            for (int k = 0; k < 16; k++)
                                if (c[k] != 0)
                                    column[(Index47(a, i, 16 * j + k) + rotation) & 4095] = (byte)(b[j] * c[k] % p);
                        }
                        int lead = Reduce();
                        if (lead < 0)
                            continue;
                        int scale = inverse[column[lead]];
                        packed.Clear();
                        for (int h = lead; h < 4096; h++)
                        {
                            int skip = column.AsSpan(h).IndexOfAnyExcept((byte)0);
                            if (skip < 0)
                                break;
                            h += skip;
                            packed.Add((h << 8) | (column[h] * scale % p));
                            column[h] = 0;
                        }
                        basis[lead] = packed.ToArray();
                        rank++;
                    }
                }
            foreach (int item in e.Support)
                column[((item >> 8) + rotation) & 4095] = (byte)(item & 255);
            int free = Reduce();
            if (free < 0)
                return new(rank, []);
            // Use distinct free coordinates for independence. Include one
            // obstructing row first, then sample the rest of the cokernel.
            var ids = Enumerable.Range(0, 4096).Where(i => basis[i] == null && i != free).ToArray();
            var rng = new Random(4767);
            rng.Shuffle(ids);
            int count = Math.Min(32, ids.Length + 1);
            var rows = new int[count][];
            for (int h = 0; h < count; h++)
            {
                var w = rows[h] = new int[4096];
                w[((h == 0 ? free : ids[h - 1]) - rotation) & 4095] = 1;
                if (h > 0)
                    for (int j = count - 1; j < ids.Length; j++)
                        w[(ids[j] - rotation) & 4095] = rng.Next(p);
                for (int i = 4095; i >= 0; i--)
                {
                    if (basis[i] is not { } row)
                        continue;
                    int v = 0;
                    foreach (int item in row)
                        v -= (item & 255) * w[((item >> 8) - rotation) & 4095];
                    w[(i - rotation) & 4095] = Mod(v, p);
                }
            }
            return new(rank, rows);
        }

        internal static int Pairing(ReadOnlySpan<int> support, int[] w, int p)
        {
            int total = 0;
            foreach (int h in support)
                total += (h & 255) * w[h >> 8];
            return total % p;
        }

        // After editing one or two factors per chosen term, the remaining
        // factors enter linearly, including every cross term of the edits.
        // Solve W A d = W r jointly using up to 64 free coefficients.
        private static bool ProjectedSolve(Span<byte> f, Span<int> support, ref int n,
            ReadOnlySpan<int> legs, int[][] rows, int count, int p)
        {
            int size = legs.Length * 16, stride = size + 1;
            Span<int> mat = stackalloc int[32 * 65], pivots = stackalloc int[32], delta = stackalloc int[64];
            mat.Clear();
            delta.Clear();
            for (int h = 0; h < count; h++)
                mat[h * stride + size] = Pairing(support[..n], rows[h], p);
            for (int t = 0; t < legs.Length; t++)
            {
                int axis = legs[t] % Width / 16;
                var term = f.Slice(legs[t] / Width * Width, Width);
                var b = term.Slice(16 * ((axis + 1) % 3), 16);
                var c = term.Slice(16 * ((axis + 2) % 3), 16);
                for (int j = 0; j < 16; j++)
                    if (b[j] != 0)
                        for (int k = 0; k < 16; k++)
                            if (c[k] != 0)
                                for (int i = 0; i < 16; i++)
                                {
                                    int cell = Index47(axis, i, 16 * j + k), v = b[j] * c[k] % p;
                                    for (int h = 0; h < count; h++)
                                        mat[h * stride + t * 16 + i] += v * rows[h][cell];
                                }
            }
            int rank = 0;
            for (int j = 0; j < size && rank < count; j++)
            {
                int pivot = rank;
                while (pivot < count && mat[pivot * stride + j] % p == 0)
                    pivot++;
                if (pivot == count)
                    continue;
                var a = mat.Slice(rank * stride, stride);
                var b = mat.Slice(pivot * stride, stride);
                int scale = InverseFor(p)[b[j] % p];
                for (int k = j; k <= size; k++)
                {
                    int v = b[k];
                    b[k] = a[k];
                    a[k] = v * scale % p;
                }
                for (int h = rank + 1; h < count; h++)
                {
                    var row = mat.Slice(h * stride, stride);
                    int d = p - row[j] % p;
                    for (int k = j; k <= size; k++)
                        row[k] = (row[k] + a[k] * d) % p;
                }
                pivots[rank++] = j;
            }
            for (int i = rank; i < count; i++)
                if (mat[i * stride + size] % p != 0)
                    return false;
            for (int h = rank - 1; h >= 0; h--)
            {
                int v = mat[h * stride + size];
                for (int j = pivots[h] + 1; j < size; j++)
                    v -= mat[h * stride + j] * delta[j];
                delta[pivots[h]] = Mod(v, p);
            }
            for (int j = 0; j < size; j++)
                if (delta[j] != 0)
                {
                    int leg = legs[j / 16];
                    if (!Change(f.Slice(leg / Width * Width, Width), leg % Width + j % 16, delta[j], support, ref n, p))
                        return false;
                }
            for (int h = 0; h < count; h++)
                if (Pairing(support[..n], rows[h], p) != 0)
                    throw new InvalidDataException("Projected repair mismatch");
            return true;
        }

        internal static Entry? Nonlinear(Population s, Entry parent, Random rng)
        {
            int p = s.P;
            if (p != 7)
                throw new ArgumentOutOfRangeException(nameof(s));
            var cached = Cached(parent);
            if (cached.IsValueCreated)
                s.SketchHits++;
            var rows = cached.Value.Rows;
            if (rows.Length == 0)
                return null;
            s.Witnesses++;
            Span<int> support = stackalloc int[4096], free = stackalloc int[4], helpers = stackalloc int[MaxWindow];
            Span<byte> f = stackalloc byte[parent.Factors.Length];
            var dst = new byte[f.Length];
            Entry? best = null;
            for (int attempt = 0; attempt < 32; attempt++)
            {
                int tier = attempt / 8, count = Math.Min(4 << tier, rows.Length);
                s.NonlinearTrials++;
                s.BundleTrials[tier]++;
                parent.Factors.CopyTo(f);
                parent.Support.CopyTo(support);
                int n = parent.Errors;
                ulong used = 0;
                int m = 3 + (attempt & 1);
                bool valid = true;
                for (int h = 0; h < m; h++)
                {
                    int id = parent.Support[(attempt / 3 + h) % parent.Errors] >> 8;
                    int a = (attempt + h) % 3, b = (a + 1) % 3, c = (a + 2) % 3;
                    static int At(int id, int axis) => 16 * axis + ((id >> (8 - 4 * axis)) & 15);
                    int t = -1, choices = 0;
                    if (h == 0)
                        for (int j = 0; j < s.Rank; j++)
                            if (f[j * Width + At(id, a)] != 0 && f[j * Width + At(id, b)] != 0 &&
                               f[j * Width + At(id, c)] != 0 && rng.Next(++choices) == 0)
                                t = j;
                    if (t < 0)
                        do
                            t = rng.Next(s.Rank);
                        while ((used & (1UL << t)) != 0);
                    used |= 1UL << t;
                    free[h] = t * Width + 16 * a;
                    // Allow sparse solutions when helper legs need no change.
                    if (h > 0 && attempt % 4 == 0)
                        continue;
                    var term = f.Slice(t * Width, Width);
                    int pos = At(id, b);
                    int delta = h == 0 && term[pos] != 0 ? p - term[pos] : rng.Next(1, p);
                    // Preserve sparse two-coordinate closures. If removing
                    // both selected coefficients closes the entire tensor,
                    // a dense underdetermined sketch need not rediscover it.
                    if (h == 0 && choices != 0 && attempt % 4 == 0)
                    {
                        int other = At(id, a);
                        if (!Change(term, pos, delta, support, ref n, p) ||
                            !Change(term, other, p - term[other], support, ref n, p))
                        {
                            valid = false;
                            break;
                        }
                        if (n == 0)
                        {
                            s.WitnessCleared++;
                            s.BundleClears[tier]++;
                            return Inspect(f.ToArray(), 0, [], p);
                        }
                        continue;
                    }
                    if (!Change(term, pos, delta, support, ref n, p) ||
                       (attempt % 4 == 3 && !Change(term, At(id, c), rng.Next(1, p), support, ref n, p)))
                    {
                        valid = false;
                        break;
                    }
                }
                if (!valid || !ProjectedSolve(f, support, ref n, free[..m], rows, count, p))
                    continue;
                s.WitnessCleared++;
                s.BundleClears[tier]++;
                if (n == 0)
                    return Inspect(f.ToArray(), 0, [], p);
                // Select helpers touching the actual remaining errors.
                var legs = helpers[..Widths[attempt % 4]];
                for (int i = 0; i < legs.Length; i++)
                {
                    int leg = WindowLeg(f, support[rng.Next(n)] >> 8, used, false, rng);
                    if (leg < 0)
                    {
                        int t = rng.Next(s.Rank);
                        while ((used & (1UL << t)) != 0)
                            t = (t + 1) % s.Rank;
                        leg = t * Width + 16 * rng.Next(3);
                    }
                    used |= 1UL << (leg / Width);
                    legs[i] = leg;
                }
                if (!SolveWindow(f, support[..n], [], legs, p, dst, rng, out var residual) ||
                    residual.Length > parent.Errors + 16 || residual.Length >= (best?.Errors ?? 4097))
                    continue;
                best = Inspect((byte[])dst.Clone(), residual.Length, [], p);
                if (!best.Support.AsSpan().SequenceEqual(residual))
                    throw new InvalidDataException("Nonlinear replay");
                if (best.Errors == 0)
                    break;
            }
            return best;
        }
    }
}
