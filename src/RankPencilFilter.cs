using System.Numerics;

internal static partial class RankGpu
{
    private static partial class Pencils
    {
        private sealed class Screens
        {
            public int Partial, Cached, Pruned, Full, Rejected, Controls, Solved;

            public int? FreeValue;
        }

        // A block's normalized V lines uniquely determine its dual W and
        // constrained coefficients for the fixed annihilator pair. Keep the
        // complete key. A hash collision must never exclude a candidate.
        private static readonly HashSet<(Chart Chart, int A, int B, string Lines)> deadBlocks = [];

        static bool PartialPossible(Chart c, (int A, int B) match, Term[] basis, int first, int end, Screens counters)
        {
            string lines = new(basis[first..end].Select(t => (char)t.V).Order().ToArray());
            var key = (c, match.A, match.B, lines);
            if (deadBlocks.Contains(key))
            {
                counters.Cached++;
                return false;
            }
            counters.Partial++;
            int free = 0;
            for (int i = first; i < end; i++)
                if (basis[i].Free)
                    free |= 1 << i;
            if (TestSide(false) && TestSide(true))
                return true;
            if (deadBlocks.Count >= 262144)
                deadBlocks.Clear();
            deadBlocks.Add(key);
            counters.Pruned++;
            return false;

            bool TestSide(bool transpose)
            {
                int b = transpose ? match.A : match.B;
                int[] rows = unit.ToArray();
                for (int i = first; i < end; i++)
                    rows[i] = transpose ? basis[i].V : basis[i].W;
                int[][] m = new int[6][];
                for (int k = 0; k < 6; k++)
                {
                    var s = transpose ? Transpose(c.Slices[k + 1]) : c.Slices[k + 1];
                    var r = m[k] = new int[8];
                    for (int i = 0; i < 8; i++)
                    {
                        int w = Mul(rows[i], s);
                        for (int j = first; j < end; j++)
                        {
                            int z = (Dot(w, transpose ? basis[j].W : basis[j].V) + 3 - (i == j ? At(basis[i].Lambda, k + 2) : 0)) % 3;
                            if (z != 0)
                                r[i] |= 1 << (j + 8 * (z - 1));
                        }
                        // On an unchosen block with projector P the hidden
                        // residual R satisfies R P b = S P b - P S b.
                        for (int j = 0; j < 8;)
                        {
                            int col = j, mask = 0;
                            while (j < 8 && c.Labels[j] == c.Labels[col])
                                mask |= 257 << j++;
                            if (col == first)
                                continue;
                            int z = (Dot(w, b & mask) + 3 - Dot(Mul(rows[i] & mask, s), b)) % 3;
                            if (z != 0)
                                r[i] |= 1 << (col + 8 * (z - 1));
                        }
                    }
                }
                return Filter(m, free).Pass;
            }
        }

        static int[][] DiagonalResidual(Chart c, Term[] terms)
        {
            var result = new int[6][];
            for (int k = 0; k < 6; k++)
            {
                var m = result[k] = new int[8];
                for (int i = 0; i < 8; i++)
                {
                    int w = Mul(terms[i].W, c.Slices[k + 1]);
                    for (int j = 0; j < 8; j++)
                    {
                        int z = (Dot(w, terms[j].V) + 3 - (i == j ? At(terms[i].Lambda, k + 2) : 0)) % 3;
                        if (z != 0)
                            m[i] |= 1 << (j + 8 * (z - 1));
                    }
                }
            }
            return result;
        }

        // Contract rows. Deleting free columns yields a lower bound r on
        // the dimension of the coefficient code for seven hidden terms.
        // Its systematic generators each have weight at most 1+(7-r).
        // The preimage of such words, including the kernel, spans F3^8.
        // Precompute the two four-coordinate contributions to every
        // contraction. Most contractions fail after the first two rows.
        static readonly int[] small = Enumerable.Range(0, 81).Select(i => Encode([i % 3, i / 3 % 3, i / 9 % 3, i / 27])).ToArray();
        private static class Coordinates
        {
            internal static readonly (int Low, int High)[] Halves = points.Select(p =>
                (Array.IndexOf(small, p & 0x0f0f), Array.IndexOf(small, (p >> 4) & 0x0f0f))).ToArray();
        }

        static (int Rank, int Best, bool Pass) Filter(int[][] m, int free, HashSet<int>? feasible = null)
        {
            Span<int> piv = stackalloc int[8];
            var rows = m.SelectMany(x => Transpose(x).Where((z, i) => (free & (1 << i)) == 0)).ToArray();
            int r = Reduce(rows, piv);
            if (r > 7)
                return (r, 0, false);
            if (r <= 2)
                return (r, 0, true);
            Span<int> good = stackalloc int[3280];
            Span<int> lo = stackalloc int[81 * 6], hi = stackalloc int[81 * 6];
            for (int i = 0; i < 81; i++)
                for (int k = 0; k < 6; k++)
                {
                    lo[i * 6 + k] = Mul(small[i], m[k]);
                    hi[i * 6 + k] = Mul(small[i] << 4, m[k]);
                }
            var parts = Coordinates.Halves;
            int used = 0, threshold = 8 - r;
            for (int i = 0; i < points.Length; i++)
            {
                int p = points[i], active = free & ((p & 255) | (p >> 8));
                int mask = 65535 ^ (257 * active);
                var (l, h) = parts[i];
                int rank = 0;
                piv.Clear();
                for (int k = 0; k < 6; k++)
                {
                    int z = Plus(lo[l * 6 + k], hi[h * 6 + k]) & mask;
                    while (z != 0)
                    {
                        int j = BitOperations.TrailingZeroCount((uint)((z & 255) | (z >> 8)));
                        if (piv[j] == 0)
                        {
                            piv[j] = Normalize(z);
                            rank++;
                            break;
                        }
                        z = Plus(z, At(z, j) == 1 ? Neg(piv[j]) : piv[j]);
                    }
                    if (rank > threshold)
                        break;
                }
                if (rank <= threshold)
                    good[used++] = p;
            }
            int span = Reduce(good[..used], piv);
            if (span == 8 && r == 7 && feasible != null)
                RefineFree(m, free, good[..used], feasible);
            return (r, span, span == 8 && feasible?.Count != 0);
        }

        // At dimension seven a systematic codeword has weight one.
        // With one unresolved six-vector, each nonzero observed contraction
        // restricts it to an affine line of three values. Zero observations
        // impose no constraint. Keep exactly the values admitting a spanning
        // set of rank-at-most-one contractions on both sides.
        static void RefineFree(int[][] m, int free, ReadOnlySpan<int> good, HashSet<int> feasible)
        {
            int j = BitOperations.TrailingZeroCount((uint)free);
            var unconditional = new List<int>();
            var conditional = new Dictionary<int, List<int>>();
            Span<int> cols = stackalloc int[8];
            foreach (int p in good)
            {
                int scale = At(p, j);
                if (scale == 0)
                {
                    unconditional.Add(p);
                    continue;
                }
                cols.Clear();
                for (int k = 0; k < 6; k++)
                {
                    int row = Mul(p, m[k]);
                    for (int b = 0; b < 8; b++)
                    {
                        int z = At(row, b);
                        if (z != 0)
                            cols[b] |= 1 << (k + 8 * (z - 1));
                    }
                }
                int line = 0;
                for (int b = 0; b < 8; b++)
                    if (b != j && cols[b] != 0)
                    {
                        line = cols[b];
                        break;
                    }
                if (line == 0)
                {
                    unconditional.Add(p);
                    continue;
                }
                int value = scale == 1 ? cols[j] : Neg(cols[j]);
                for (int t = 0; t < 3; t++, value = Plus(value, line))
                {
                    if (!conditional.TryGetValue(value, out var list))
                        conditional[value] = list = [];
                    list.Add(p);
                }
            }
            var piv = new int[8];
            if (Reduce(unconditional.ToArray(), piv) == 8)
                return;
            feasible.RemoveWhere(x => !conditional.TryGetValue(x, out var list) ||
                Reduce([.. unconditional, .. list], piv) < 8);
        }

        static void TestFilter()
        {
            var rng = new Random(501);
            for (int test = 0; test < 512; test++)
            {
                int j = test % 8, free = 1 << j;
                var m = Enumerable.Range(0, 6).Select(_ => new int[8]).ToArray();
                for (int t = 0; t < 7; t++)
                {
                    int b = points[rng.Next(points.Length)], c = points[rng.Next(points.Length)];
                    foreach (var matrix in m)
                    {
                        int a = rng.Next(3);
                        for (int i = 0; i < 8; i++)
                        {
                            int z = a * At(b, i) % 3;
                            if (z != 0)
                                matrix[i] = Plus(matrix[i], z == 1 ? c : Neg(c));
                        }
                    }
                }
                int value = small[rng.Next(81)] | (small[rng.Next(9)] << 4);
                for (int k = 0; k < 6; k++)
                {
                    int z = At(value, k);
                    if (z != 0)
                        m[k][j] = Plus(m[k][j], 1 << (j + 8 * (z - 1)));
                }
                HashSet<int> feasible = [value];
                if (!Projected(m, free) || !Filter(m, free, feasible).Pass || !Filter(m.Select(Transpose).ToArray(), free, feasible).Pass ||
                    !feasible.Contains(value))
                    throw new InvalidOperationException("Lost planted pencil coefficient");
            }
            Console.WriteLine("Retained 512 planted completions through both pencil screens.");
        }

        static bool FamilyPossible(Chart c, Term[] basis, Screens counters, Random rng)
        {
            int free = 0;
            for (int i = 0; i < 8; i++)
                if (basis[i].Free)
                    free |= 1 << i;
            var m = DiagonalResidual(c, basis);
            counters.Full++;
            HashSet<int>? feasible = BitOperations.PopCount((uint)free) == 1 ?
                Enumerable.Range(0, 729).Select(x => small[x % 81] | (small[x / 81] << 4)).ToHashSet() : null;
            counters.FreeValue = null;
            if (Filter(m, free, feasible).Pass && Filter(m.Select(Transpose).ToArray(), free, feasible).Pass)
            {
                if (feasible is { Count: < 729 })
                {
                    counters.Solved++;
                    counters.FreeValue = feasible.ElementAt(rng.Next(feasible.Count));
                }
                return true;
            }
            counters.Rejected++;
            return false;
        }
    }
}
