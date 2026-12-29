using static FiniteBorder;

// Recover small, overcomplete subexpressions by intersecting linear constraints
// on the three paired spans. The field check at the end is mandatory.
internal sealed class SpanRecovery(FiniteBorder field, Random rng)
{
    private readonly int prime = field.P;
    private int Mod(long x) => field.Mod(x);
    private sealed class RowSpace(int width, int prime)
    {
        private readonly int[]?[] rows = new int[width][];
        public int Count { get; private set; }

        public bool Add(int[] v)
        {
            for (int j = 0; j < width; j++)
            {
                if (v[j] == 0)
                    continue;
                if (rows[j] is { } row)
                {
                    int c = prime - v[j];
                    for (int h = j; h < width; h++)
                        v[h] = (v[h] + c * row[h]) % prime;
                }
                else
                {
                    int t = 1;
                    while (t * v[j] % prime != 1)
                        t++;
                    for (int h = j; h < width; h++)
                        v[h] = v[h] * t % prime;
                    rows[j] = v;
                    Count++;
                    return true;
                }
            }
            return false;
        }
        public int[,] Null()
        {
            var ans = new int[width, width - Count];
            int col = 0;
            for (int j = 0; j < width; j++)
                if (rows[j] == null)
                {
                    ans[j, col] = 1;
                    for (int i = j - 1; i >= 0; i--)
                        if (rows[i] is { } row)
                        {
                            long sum = 0;
                            for (int k = i + 1; k <= j; k++)
                                sum += (long)row[k] * ans[k, col];
                            ans[i, col] = (int)((prime - sum % prime) % prime);
                        }
                    col++;
                }
            return ans;
        }
    }

    private static int[,] Block(int[][,] m, int[,] coeff, int p)
    {
        int n = H(m[0]), k = W(m[0]);
        var ans = new int[n * 3, k * 3];
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < n; i++)
                for (int j = 0; j < k; j++)
                {
                    long s = 0;
                    for (int h = 0; h < m.Length; h++)
                        s += (long)coeff[a, h] * m[h][i, j];
                    int v = (int)(s % p), b = (a + 1) % 3, c = (a + 2) % 3;
                    ans[b * n + i, c * k + j] = v;
                    ans[c * n + i, b * k + j] = v == 0 ? 0 : p - v;
                }
        return ans;
    }

    private int[,]? SplitLines(int[,] basis, int a, int b, out int dim)
    {
        int r = W(basis);
        int d = r * (r + 1) / 2;
        var q = new RowSpace(d, prime);
        dim = d;
        // Only independent minors matter. Mix the coordinates in the two
        // factors so the first rectangles are informative for sparse inputs.
        var left = New(a, a, (i, j) => rng.Next(prime));
        var right = New(b, b, (i, j) => rng.Next(prime));
        var mix = Enumerable.Range(0, r).Select(i => field.Mul(field.Mul(left, New(a, b, (u, v) => basis[u * b + v, i])), right)).ToArray();
        int[,] z = New(a * b, r, (i, j) => mix[j][i / b, i % b]);
        for (int attempt = 0; attempt < 4 * d && q.Count < d - r; attempt++)
        {
            int i = rng.Next(a), j = rng.Next(a), k = rng.Next(b), l = rng.Next(b);
            if (i == j || k == l)
                continue;
            int x = i * b + k, y = j * b + l, u = i * b + l, v = j * b + k;
            int[] row = new int[d];
            for (int h = 0, n = 0; h < r; h++)
                for (int w = h; w < r; w++)
                {
                    long s = (long)z[x, h] * z[y, w] - (long)z[u, h] * z[v, w];
                    if (h != w)
                        s += (long)z[x, w] * z[y, h] - (long)z[u, w] * z[v, h];
                    row[n++] = Mod(s);
                }
            q.Add(row);
        }
        dim = d - q.Count;
        if (dim != r)
            return null;
        var cols = q.Null();
        var matrices = Enumerable.Range(0, r).Select(j =>
        {
            var z = new int[r, r];
            for (int h = 0, n = 0; h < r; h++)
                for (int w = h; w < r; w++)
                    z[h, w] = z[w, h] = cols[n++, j];
            return z;
        }).ToArray();
        // If H = X D X^t is singular, the columns of all H_i ker H
        // span exactly the missing columns of X. Fill those independently.
        var h0 = field.Mixed(matrices, rng);
        for (int missing = r + 1; ;)
        {
            var n = field.Null(h0);
            int w = W(n);
            if (w == 0)
                break;
            if (w >= missing)
                return null;
            missing = w;
            var images = matrices.Select(m => field.Mul(m, n)).ToArray();
            var all = New(r, r * w, (i, j) => images[j / w][i, j % w]);
            var ids = field.Reduce((int[,])all.Clone(), W(all));
            if (ids.Length != w)
                return null;
            var u = New(r, w, (i, j) => all[i, ids[j]]);
            var back = field.Left(field.Mul(Trans(n), u));
            if (back == null)
                return null;
            int best = Enumerable.Range(0, r).MaxBy(i => field.Rank(images[i]));
            var update = field.Mul(field.Mul(u, back), Trans(images[best]));
            h0 = New(r, r, (i, j) => Mod(h0[i, j] + update[i, j]));
        }
        var inv = field.Left(h0)!;
        var maps = Enumerable.Range(0, 3).Select(_ => field.Mixed(matrices, rng))
            .Concat(matrices).Select(m => field.Mul(m, inv)).ToArray();
        var factors = field.Split(maps);
        return factors == null ? null : field.Mul(basis, factors);
    }

    // With projection rank 2r each kernel vector annihilates all r summands.
    // Cross products between the three projections of A and the three kernel
    // dot products with B therefore give linear equations in A tensor B.
    public int[][,]? Combined(int[][,] legs, int r, int limit, out int stage, out int steps)
    {
        stage = 0;
        steps = 0;
        int[] len = new int[3];
        var back = new int[3][,];
        var reduced = new int[3][,];
        for (int i = 0; i < 3; i++)
        {
            int[] ids = field.Reduce(Trans(legs[i]), H(legs[i]));
            len[i] = ids.Length;
            reduced[i] = New(len[i], W(legs[i]), (h, j) => legs[i][ids[h], j]);
            back[i] = field.Mul(legs[i], Trans(field.Left(Trans(reduced[i]))!));
        }
        int[] order = Enumerable.Range(0, 3).OrderBy(i => len[i]).ToArray();
        var sides = new RowSpace[3];
        var slices = new int[3][][,];
        for (int i = 0; i < 3; i++)
        {
            sides[i] = new RowSpace(len[i] * len[(i + 1) % 3], prime);
            slices[i] = field.Slices(reduced[i], reduced[(i + 1) % 3], reduced[(i + 2) % 3]);
        }
        var active = new bool[3];
        var stale = new int[3];
        for (int q = 0; q < limit; q++)
            foreach (int x in order)
            {
                int y = (x + 1) % 3, z = (x + 2) % 3;
                if (3 * Math.Min(len[y], len[z]) < 2 * r)
                    continue;
                if (stale[x] >= 5 || (!active[x] && q >= (prime >= 23 ? 2 : 8)))
                    continue;
                stage = Math.Max(1, stage);
                steps++;
                int[,] coef = New(3, len[x], (i, j) => rng.Next(prime));
                int[,] block = Block(slices[x], coef, prime);
                int[,] rel = field.Null(Trans(block));
                int rank = H(block) - W(rel);
                if (rank > 2 * r)
                {
                    stage = -1;
                    return null;
                }
                if (rank < 2 * r)
                    continue;
                active[x] = true;
                stage = 2;
                bool gain = false;
                for (int dir = 0; dir < 2; dir++)
                {
                    int pair = dir == 0 ? x : z;
                    int b = dir == 0 ? y : z;
                    var kernel = dir == 0 ? rel : field.Null(block);
                    var cut = sides[pair];
                    int width = len[x] * len[b];
                    for (int h = 0; h < W(kernel); h++)
                        for (int l = 0; l < 3; l++)
                        {
                            int v = (l + 1) % 3;
                            var row = new int[width];
                            for (int i = 0; i < len[x]; i++)
                                for (int j = 0; j < len[b]; j++)
                                    row[dir == 0 ? i * len[b] + j : j * len[x] + i] = Mod((long)coef[l, i] * kernel[v * len[b] + j, h] - (long)coef[v, i] * kernel[l * len[b] + j, h]);
                            gain |= cut.Add(row);
                        }
                    int dim = width - cut.Count;
                    if (dim > r)
                        continue;
                    if (dim < r)
                    {
                        stage = -2;
                        return null;
                    }
                    var basis = cut.Null();
                    var found = RecoverLines(slices[pair], r, basis, out int quad);
                    if (found == null)
                    {
                        stage = quad == r ? -3 : -4;
                        return null;
                    }
                    var result = new int[3][,];
                    for (int i = 0; i < 3; i++)
                        result[(pair + i) % 3] = field.Mul(back[(pair + i) % 3], found[i]);
                    if (!field.Same(field.Slices(legs[0], legs[1], legs[2]), field.Slices(result[0], result[1], result[2])))
                        throw new InvalidOperationException("bad restoration");
                    stage = 3;
                    return result;
                }
                stale[x] = gain ? 0 : stale[x] + 1;
            }
        return null;
    }

    private int[][,]? RecoverLines(int[][,] m, int r, int[,] basis, out int quad)
    {
        int a = m.Length, b = H(m[0]), c = W(m[0]);
        var lines = SplitLines(basis, a, b, out quad);
        if (lines == null)
            return null;
        var left = field.Left(lines);
        if (left == null)
            return null;
        var C = Trans(field.Mul(left, New(a * b, c, (i, j) => m[i / b][i % b, j])));
        int[,] A = new int[a, r], B = new int[b, r];
        for (int k = 0; k < r; k++)
        {
            int i = 0;
            while (i < a * b && lines[i, k] == 0)
                i++;
            if (i >= a * b)
                return null;
            int inv = 1;
            while (inv * lines[i, k] % prime != 1)
                inv++;
            for (int h = 0; h < a; h++)
                A[h, k] = lines[h * b + i % b, k];
            for (int h = 0; h < b; h++)
                B[h, k] = lines[i / b * b + h, k] * inv % prime;
            for (int h = 0; h < a * b; h++)
                if (A[h / b, k] * B[h % b, k] % prime != lines[h, k])
                    return null;
        }
        if (!field.Same(m, field.Slices(A, B, C)))
            return null;
        return [A, B, C];
    }
}
internal static partial class RankGpu
{
    private static partial class Borders
    {
        // The two policies share the same base samples. The second biases
        // towards subsets with four first-mode relations, without assuming
        // that an arbitrary parent satisfies the rational seed's theorem.
        private static int[] FavorRelations(int[] data, int[] sample, int p, Random rng, out bool complete)
        {
            int count = data.Length / 48;
            ulong Key(int i, int j, int scale)
            {
                ulong key = 0;
                int inv = 0;
                for (int h = 0; h < 16; h++)
                {
                    int v = (data[48 * i + h] + scale * data[48 * j + h]) % p;
                    if (v != 0 && inv == 0)
                        inv = Reciprocal(v, p);
                    key = (key << 3) | (uint)(v * inv % p);
                }
                return key;
            }
            var lines = new Dictionary<ulong, int>();
            for (int i = 0; i < count; i++)
                lines.TryAdd(Key(i, i, 0), i);
            var order = Enumerable.Range(0, count).ToArray();
            rng.Shuffle(order);
            var picked = new List<int>();
            complete = false;
            for (int step = 0; step < 4; step++)
            {
                bool found = false;
                foreach (int i in order)
                {
                    if (picked.Contains(i))
                        continue;
                    foreach (int j in order)
                    {
                        if (j == i || picked.Contains(j))
                            continue;
                        for (int scale = 1; scale < p; scale++)
                        {
                            ulong v = Key(i, j, scale);
                            if (v == 0 || !lines.TryGetValue(v, out int k) || i == k || j == k || picked.Contains(k))
                                continue;
                            picked.AddRange([i, j, k]);
                            found = true;
                            break;
                        }
                        if (found)
                            break;
                    }
                    if (found)
                        break;
                }
                if (!found)
                    break;
            }
            complete = picked.Count == 12;
            return picked.Concat(sample).Distinct().Take(sample.Length).ToArray();
        }

        private static int[] WideParent(PivotRun pivots, List<PivotPoint> pool, BorderStats stat, Random rng)
        {
            int p = stat.P;
            if (stat.Source == 0)
                return FieldPoint(ExpansionControl.Value, WalkGrid, p, out _)!;
            int length = (stat.Source == 1 ? 48 : 49) * 48;
            var parents = pool.Concat(pivots.Pool).Where(t => t.P == p && t.Terms.Length == length).Select(t => t.Terms)
                .Concat(pivots.Motion.Pool.Where(t => t.P == p && t.Terms.Length == length).Select(t => t.Terms)).ToArray();
            if (parents.Length != 0)
                return parents[rng.Next(parents.Length)];
            return stat.Source == 1 ? FieldPoint(ExpansionControl.Value, WalkGrid, p, out _)! : ExpansionSeed(p, stat.Visits, true);
        }

        private static int[]? RecoverSubset(int[] data, int[] ids, int target, FiniteBorder f, Random rng, out int stage, out int projections)
        {
            var legs = Enumerable.Range(0, 3).Select(a => New(16, ids.Length, (i, j) => data[48 * ids[j] + 16 * a + i])).ToArray();
            var result = new SpanRecovery(f, rng).Combined(legs, target, 64, out stage, out projections);
            if (result == null)
                return null;
            var terms = new int[target * 48];
            for (int i = 0; i < target; i++)
                for (int j = 0; j < 48; j++)
                    terms[48 * i + j] = result[j / 16][j % 16, i];
            return terms;
        }

        private static void TestWide()
        {
            foreach (int p in new[] { 3, 5, 7 })
            {
                var f = new FiniteBorder(p);
                var rng = new Random(19652 + p);
                var data = FieldPoint(ExpansionControl.Value, WalkGrid, p, out _)!;
                var baseIds = BorderSubsets.Pick(data, 18, f, 0, rng);
                var ids = FavorRelations(data, baseIds, p, rng, out bool four);
                if (!four || ids.Distinct().Count() != 18 || f.Rank(New(16, 18, (i, j) => data[48 * ids[j] + i])) > 14)
                    throw new Exception("Paired sampling");
                for (int r = 17; r <= 23; r += 2)
                {
                    var legs = Enumerable.Range(0, 3).Select(_ => New(16, r, (i, j) => rng.Next(p))).ToArray();
                    var solver = new SpanRecovery(f, rng);
                    int[][,]? ok = solver.Combined(legs, r, 256, out _, out _);
                    if (ok == null || !f.Same(f.Slices(legs[0], legs[1], legs[2]), f.Slices(ok[0], ok[1], ok[2])))
                        throw new Exception($"Paired recovery F{p} r{r}");
                    var corrupted = legs.Select(m => Join(m, New(16, 1, (i, j) => i == 0 ? 1 : 0))).ToArray();
                    if (solver.Combined(corrupted, r, 8, out _, out _) != null)
                        throw new Exception("Paired negative control");
                }
            }
        }
    }
}
