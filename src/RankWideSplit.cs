using System.Numerics;

internal static partial class RankGpu
{
    private static partial class Wide
    {
        static int Baseline(Problem p, PairSpan space, IEnumerable<int[]> genes)
        {
            var known = new PairSpan(3, 256);
            foreach (var g in genes)
                known.Add(Product(g));
            foreach (var g in p.Pairs)
            {
                var x = Product(g);
                if (space.ContainsDirection(x))
                    known.Add(x);
            }
            return known.Rows.Count;
        }

        // A certified parent can still supply hyperplanes for mutations.
        // The bound applies to that one space only.
        internal static CorePlan CertifyParents(CorePlan plan)
        {
            if (plan.Wide?.Pool is not { } pool)
                return plan;
            var stats = plan.Wide;
            var updated = new List<WideParent>();
            foreach (var old in pool)
            {
                if (old.Bound != 0 && old.Known != null && old.Coverage >= 0)
                {
                    updated.Add(old);
                    continue;
                }
                var p = problems.Value[old.Axis];
                var space = new PairSpan(3, 256);
                var genes = old.Pairs.Chunk(32).ToArray();
                foreach (var row in p.Slices)
                    space.Add(row);
                foreach (var g in genes)
                    space.Add(Product(g));
                if (space.Rows.Count != 47)
                    throw new InvalidDataException("Dependent wide parent");
                int baseline = Baseline(p, space, genes);
                int bound = old.Bound != 0 ? old.Bound : MinorBound(space.Rows.ToArray(), old.Rank);
                var known = old.Known ?? Scan(space, segre.Concat(p.Pairs.Concat(genes).Select(g => Pack(g)))
                    .Distinct().ToArray()).SelectMany(x => x).ToArray();
                Solve(p, known.Chunk(32).ToList(), out _, out _, out int coverage);
                stats = stats with { BestCoverage = Math.Max(stats.BestCoverage, coverage) };
                updated.Add(old with { Coverage = coverage, Baseline = old.Baseline == 0 ? baseline : old.Baseline, Bound = bound, Known = known });
                if (old.Bound == 0)
                    stats = stats with { Certified = stats.Certified + 1, Exhausted = stats.Exhausted + (bound == old.Rank ? 1 : 0) };
            }
            return plan with { Wide = stats with { Pool = updated.ToArray() } };
        }

        // Drop one generator, retaining all target slices. Two omitted
        // control products with proportional images modulo this hyperplane
        // give a rank-two matrix in it. Split it along a new pair of lines.
        static int[][]? Split(Problem p, WideParent parent, Random rng, out int[]? sibling)
        {
            sibling = null;
            var genes = parent.Pairs.Chunk(32).ToArray();
            if (parent.Known is { } known)
            {
                var candidates = known.Chunk(32).Concat(genes).ToArray();
                rng.Shuffle(candidates);
                var span = new PairSpan(3, 256);
                foreach (var row in p.Slices)
                    span.Add(row);
                genes = candidates.Where(g => span.Add(Product(g))).Take(31).ToArray();
            }
            rng.Shuffle(genes);
            // Perturb a retained generator to explore outside the parent.
            if (rng.Next(2) == 0)
                genes[0] = Enumerable.Range(0, 32).Select(_ => rng.Next(3)).ToArray();
            var h = new PairSpan(3, 256);
            var retained = new PairSpan(3, 256);
            foreach (var s in p.Slices)
                h.Add(s);
            foreach (var g in genes[..30])
            {
                h.Add(Product(g));
                retained.Add(Product(g));
            }
            if (h.Rows.Count != 46)
                return null;
            var dropped = Product(genes[30]);
            h.Reduce(dropped);
            var classes = new Dictionary<string, List<(int[] G, int Scale)>>();
            foreach (var g in p.Pairs)
            {
                var x = Product(g);
                var r = x.ToArray();
                h.Reduce(r);
                int first = Array.Find(r, v => v != 0);
                if (first == 0)
                {
                    retained.Add(x);
                    continue;
                }
                string key = new(r.Select(v => (char)(v * first % 3)).ToArray());
                if (!classes.TryGetValue(key, out var group))
                    classes[key] = group = [];
                group.Add((g, first));
            }
            foreach (var group in classes.Values.Where(g => g.Count > 1).OrderBy(_ => rng.Next()))
                for (int i = 1; i < group.Count; i++)
                    for (int j = 0; j < i; j++)
                    {
                        var (a, u) = group[i];
                        var (b, v) = group[j];
                        int sign = 3 - u * v % 3;
                        int[] m = Product(a).Zip(Product(b), (x, y) => (x + sign * y) % 3).ToArray();
                        if (retained.ContainsDirection(m))
                            continue;
                        int t = rng.Next(1, 3);
                        var left = a.ToArray();
                        var right = b.ToArray();
                        for (int k = 0; k < 16; k++)
                        {
                            left[k] = (a[k] + t * b[k]) % 3;
                            right[16 + k] = Mod(sign * b[16 + k] - t * a[16 + k], 3);
                        }
                        var z = Product(left);
                        h.Reduce(z);
                        if (!z.Any(x => x != 0) || z.SequenceEqual(dropped) ||
                            z.Zip(dropped, (a, b) => (a + b) % 3).All(x => x == 0))
                            continue;
                        if (!Product(left).Zip(Product(right), (x, y) => (x + y) % 3).SequenceEqual(m))
                            throw new InvalidOperationException("Invalid split");
                        sibling = right;
                        return [.. genes[..30], left];
                    }
            return null;
        }

        static int MinorBound(int[][] basis, int reported)
        {
            int n = basis.Length, dim = n * (n + 1) / 2;
            var check = new Eliminate(256);
            foreach (var x in basis)
                check.Add(x);
            if (check.Rank != n)
                throw new InvalidDataException("Basis dependent");
            var equations = new Eliminate(dim);
            int[] entries = new int[dim];
            // If the matrix sum_i v_i B_i has rank 1, then v v^T is in the
            // kernel of these linearized minors. Contract this kernel against
            // every coordinate to bound the entire span of possible v.
            for (int i = 0; i < 16; i++)
                for (int k = i + 1; k < 16; k++)
                    for (int j = 0; j < 16; j++)
                        for (int l = j + 1; l < 16; l++)
                        {
                            int a = 16 * i + j, b = 16 * i + l, c = 16 * k + j, d = 16 * k + l;
                            int h = 0;
                            for (int u = 0; u < n; u++)
                            {
                                var x = basis[u];
                                for (int v = 0; v <= u; v++)
                                {
                                    var y = basis[v];
                                    int q = x[a] * y[d] - x[b] * y[c];
                                    if (u != v)
                                        q += y[a] * x[d] - y[b] * x[c];
                                    entries[h++] = (q + 9) % 3;
                                }
                            }
                            equations.Add(entries);
                        }
            var support = new Eliminate(n);
            var squares = new Eliminate(dim);
            foreach (var vector in equations.Kernel())
            {
                squares.Add(vector);
                for (int i = 0; i < n; i++)
                {
                    int[] col = new int[n];
                    for (int j = 0; j < n; j++)
                    {
                        int u = Math.Max(i, j);
                        col[j] = vector[u * (u + 1) / 2 + Math.Min(i, j)];
                    }
                    support.Add(col);
                }
            }
            if (squares.Rank != dim - equations.Rank || support.Rank < reported)
                throw new InvalidDataException("Invalid upper bound");
            return support.Rank;
        }

        sealed class Eliminate(int width)
        {
            readonly int words = (width + 63) / 64;
            readonly (ulong[] One, ulong[] Two)[] rows = new (ulong[], ulong[])[width];
            public int Rank { get; private set; }
            public void Add(int[] values)
            {
                ulong[] x = new ulong[words], y = new ulong[words];
                for (int i = 0; i < width; i++)
                    if (values[i] != 0)
                        (values[i] == 1 ? x : y)[i / 64] |= 1UL << (i % 64);
                for (int k = 0; k < words; k++)
                    while ((x[k] | y[k]) != 0)
                    {
                        int bit = BitOperations.TrailingZeroCount(x[k] | y[k]), pos = 64 * k + bit;
                        bool one = (x[k] & (1UL << bit)) != 0;
                        var (a, b) = rows[pos];
                        if (a == null)
                        {
                            rows[pos] = one ? (x, y) : (y, x);
                            Rank++;
                            return;
                        }
                        if (one)
                            (a, b) = (b, a);
                        for (int q = k; q < words; q++)
                        {
                            ulong z = ~(x[q] | y[q]), w = ~(a[q] | b[q]);
                            ulong u = (x[q] & w) | (a[q] & z) | (y[q] & b[q]);
                            y[q] = (y[q] & w) | (b[q] & z) | (x[q] & a[q]);
                            x[q] = u;
                        }
                    }
            }
            public IEnumerable<int[]> Kernel()
            {
                for (int j = 0; j < width; j++)
                    if (rows[j].One == null)
                    {
                        int[] v = new int[width];
                        v[j] = 1;
                        for (int i = width - 1; i >= 0; i--)
                        {
                            var (x, y) = rows[i];
                            if (x == null)
                                continue;
                            int sum = 0;
                            for (int k = i + 1; k < width; k++)
                                if (v[k] != 0)
                                {
                                    int a = (int)((x[k / 64] >> (k % 64)) & 1) + 2 * (int)((y[k / 64] >> (k % 64)) & 1);
                                    sum += v[k] * a;
                                }
                            v[i] = (3 - sum % 3) % 3;
                        }
                        yield return v;
                    }
            }
        }
    }
}
