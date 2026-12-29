using static FiniteBorder;
internal static class BorderSubsets
{
    public static int[] TensorSquare(int p)
    {
        int[][] a = [[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1]];
        int[][] b = [[1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]];
        int[][] c = [[1, 0, 0, 1], [0, 1, 0, -1], [0, 0, 1, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]];
        var ans = new int[49 * 48];
        int z = 0;
        for (int i = 0; i < 7; i++)
            for (int j = 0; j < 7; j++)
                foreach (var t in new[] { a, b, c })
                {
                    for (int r = 0; r < 4; r++)
                        for (int k = 0; k < 4; k++)
                            ans[z++] = (p + t[i][r / 2 * 2 + k / 2] * t[j][r % 2 * 2 + k % 2]) % p;
                }
        return ans;
    }
    private static int[,] Legs(int[] data, int[] ix, int a, FiniteBorder f) => New(16, ix.Length, (i, j) => f.Mod(data[48 * ix[j] + 16 * a + i]));
    public static int[] Pick(int[] data, int k, FiniteBorder f, int policy, Random rng)
    {
        int[] all = Enumerable.Range(0, data.Length / 48).ToArray();
        rng.Shuffle(all);
        if (policy == 0)
            return all[..k];
        // Build short relations on the three modes and greedily union their supports.
        int axis = rng.Next(3);
        ulong support = 0;
        for (int j = 0; j < 3; j++)
        {
            int a = (axis + j) % 3;
            var nulls = f.Null(Legs(data, all, a, f));
            int best = int.MaxValue;
            ulong take = 0;
            for (int col = 0; col < W(nulls); col++)
            {
                ulong mask = 0;
                for (int i = 0; i < all.Length; i++)
                    if (nulls[i, col] != 0)
                        mask |= 1UL << i;
                int size = (int)ulong.PopCount(mask | support);
                if (size > k)
                    continue;
                int score = 4 * size - (int)ulong.PopCount(mask & support) + rng.Next(5);
                if (score < best)
                {
                    best = score;
                    take = mask;
                }
            }
            support |= take;
        }
        for (int i = 0; ulong.PopCount(support) < (ulong)k; i++)
            support |= 1UL << i;
        return all.Where((_, i) => (support >> i & 1) != 0).ToArray();
    }
    public static int[]? Solve(int[] data, int[] ids, int target, FiniteBorder f, Random rng, out int stage, out int q, bool pivot = false)
    {
        stage = -1;
        q = -1;
        var legs = Enumerable.Range(0, 3).Select(i => Legs(data, ids, i, f)).ToArray();
        var dims = legs.Select(f.Rank).ToArray();
        if (dims.Max() > target)
            return null;
        int front = Array.IndexOf(dims, dims.Min());
        int d = Math.Min(dims[(front + 1) % 3], dims[(front + 2) % 3]);
        q = target - d;
        if (q < 0 || q > 2)
            return null;
        var m = f.Slices(legs[front], legs[(front + 1) % 3], legs[(front + 2) % 3]);
        var factors = f.Recover(m, d, q, rng, out stage, false, legs[front], pivot);
        if (factors.Length == 0)
            return null;
        var result = new int[target * 48];
        for (int i = 0; i < target; i++)
            for (int a = 0; a < 3; a++)
                for (int j = 0; j < 16; j++)
                    result[48 * i + 16 * ((a + front) % 3) + j] = factors[a]![j, i];
        return result;
    }
}
internal sealed class FiniteBorder(int p)
{
    public int P => p;
    public int Mod(long z) => (int)((z % p + p) % p);
    private int Inv(int a)
    {
        long r = 1, x = a;
        for (int i = p - 2; i > 0; i >>= 1)
        {
            if ((i & 1) != 0)
                r = r * x % p;
            x = x * x % p;
        }
        return (int)r;
    }
    public static int H(int[,] a) => a.GetLength(0);
    public static int W(int[,] a) => a.GetLength(1);
    public static int[,] New(int m, int n, Func<int, int, int> f)
    {
        var a = new int[m, n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                a[i, j] = f(i, j);
        return a;
    }
    public static int[,] Trans(int[,] a) => New(W(a), H(a), (i, j) => a[j, i]);
    public static int[,] Eye(int n) => New(n, n, (i, j) => i == j ? 1 : 0);
    public static int[,] Rows(int[,] a, int offset, int count) => New(count, W(a), (i, j) => a[i + offset, j]);
    public static int[,] Join(int[,] a, int[,] b) => H(a) != H(b) ? throw new ArgumentException() : New(H(a), W(a) + W(b), (i, j) => j < W(a) ? a[i, j] : b[i, j - W(a)]);
    public static int[,] Stack(int[,] a, int[,] b) => W(a) != W(b) ? throw new ArgumentException() : New(H(a) + H(b), W(a), (i, j) => i < H(a) ? a[i, j] : b[i - H(a), j]);
    public int[,] Mul(int[,] a, int[,] b)
    {
        if (W(a) != H(b))
            throw new ArgumentException();
        var c = new int[H(a), W(b)];
        for (int i = 0; i < H(a); i++)
            for (int j = 0; j < W(b); j++)
            {
                long r = 0;
                for (int h = 0; h < W(a); h++)
                {
                    r += (long)a[i, h] * b[h, j];
                    if (p > 100000000)
                        r %= p;
                }
                c[i, j] = (int)(r % p);
            }
        return c;
    }
    public int[,] Sub(int[,] a, int[,] b) => New(H(a), W(a), (i, j) => Mod((long)a[i, j] - b[i, j]));
    public int[,] Comm(int[,] a, int[,] b) => Sub(Mul(a, b), Mul(b, a));
    public static bool Zero(int[,] a)
    {
        foreach (int x in a)
            if (x != 0)
                return false;
        return true;
    }
    public int[] Reduce(int[,] a, int n)
    {
        int r = 0;
        var lead = new int[Math.Min(H(a), n)];
        for (int j = 0; j < n && r < H(a); j++)
        {
            int k = r;
            while (k < H(a) && a[k, j] == 0)
                k++;
            if (k == H(a))
                continue;
            if (k != r)
                for (int h = j; h < W(a); h++)
                    (a[k, h], a[r, h]) = (a[r, h], a[k, h]);
            int scale = Inv(a[r, j]);
            for (int h = j; h < W(a); h++)
                a[r, h] = (int)((long)a[r, h] * scale % p);
            for (int i = 0; i < H(a); i++)
                if (i != r && a[i, j] != 0)
                {
                    int f = p - a[i, j];
                    for (int h = j; h < W(a); h++)
                        a[i, h] = (int)((a[i, h] + (long)f * a[r, h]) % p);
                }
            lead[r++] = j;
        }
        return lead[..r];
    }
    public int Rank(int[,] a) => Reduce((int[,])a.Clone(), W(a)).Length;
    public int[,] Null(int[,] a)
    {
        var t = (int[,])a.Clone();
        int[] lead = Reduce(t, W(a)), free = Enumerable.Range(0, W(a)).Except(lead).ToArray();
        int[,] v = new int[W(a), free.Length];
        for (int j = 0; j < free.Length; j++)
        {
            v[free[j], j] = 1;
            for (int k = 0; k < lead.Length; k++)
                v[lead[k], j] = Mod(-t[k, free[j]]);
        }
        return v;
    }
    public int[,]? Left(int[,] a)
    {
        var ix = Reduce(Trans(a), H(a));
        if (ix.Length != W(a))
            return null;
        var b = New(W(a), 2 * W(a), (i, j) => j < W(a) ? a[ix[i], j] : j - W(a) == i ? 1 : 0);
        if (Reduce(b, W(a)).Length != W(a))
            throw new Exception("pivot");
        var l = new int[W(a), H(a)];
        for (int i = 0; i < W(a); i++)
            for (int j = 0; j < W(a); j++)
                l[i, ix[j]] = b[i, W(a) + j];
        return l;
    }
    int[,]? Right(int[,] v) => Left(Trans(v)) is { } l ? Trans(l) : null;
    int[,] Image(int[,] a)
    {
        int[] piv = Reduce((int[,])a.Clone(), W(a));
        return New(H(a), piv.Length, (i, j) => a[i, piv[j]]);
    }
    int[,] Meet(int[,] a, int[,] b) => Mul(a, Rows(Null(Join(a, b)), 0, W(a)));
    public int[,] Mixed(int[][,] m, Random rng)
    {
        var x = new int[H(m[0]), W(m[0])];
        foreach (var v in m)
        {
            int z = rng.Next(p);
            for (int i = 0; i < H(x); i++)
                for (int j = 0; j < W(x); j++)
                    x[i, j] = (int)((x[i, j] + (long)z * v[i, j]) % p);
        }
        return x;
    }
    // A full 3q-dimensional column and row frame identifies the border
    // up to a common change of basis in the missing coordinates.
    public int[][,]? Complete(int[][,] slices, int q, Random rng, out int stage)
    {
        stage = 0;
        int d = H(slices[0]);
        if (q == 0)
        {
            for (int i = 0; i < slices.Length; i++)
                for (int j = 0; j < i; j++)
                    if (!Zero(Comm(slices[i], slices[j])))
                    {
                        stage = 4;
                        return null;
                    }
            stage = 8;
            return slices;
        }
        for (int trial = 0; trial < 8; trial++)
        {
            var a = Mixed(slices, rng);
            var b = Mixed(slices, rng);
            var c = Mixed(slices, rng);
            var ab = Comm(a, b);
            var ac = Comm(a, c);
            var bc = Comm(b, c);
            var x = Image(ab);
            var y = Image(ac);
            var z = Image(bc);
            if (W(x) > 2 * q || W(y) > 2 * q || W(z) > 2 * q)
            {
                stage = 1;
                return null;
            }
            if (W(x) < 2 * q || W(y) < 2 * q || W(z) < 2 * q)
            {
                stage = 2;
                continue;
            }
            var u = Meet(x, y);
            var v = Meet(x, z);
            var w = Meet(y, z);
            stage = 3;
            if (W(u) != q || W(v) != q || W(w) != q || Rank(Join(Join(u, v), w)) != 3 * q)
                continue;
            var lv = Left(Join(v, u));
            var lw = Left(Join(w, u));
            if (lv == null || lw == null)
                continue;
            var vb = Rows(Mul(lv, ab), q, q);
            var vc = Rows(Mul(lw, ac), q, q);
            // vb,vc are minus the lower blocks of b,c. Recover their
            // upper blocks in the same gauge from [b,c] = Ub vc - Uc vb.
            var right = Right(Stack(vc, vb));
            if (right == null)
                continue;
            var pair = Mul(bc, right);
            var ub = New(d, q, (i, j) => pair[i, j]);
            var l = Left(Join(u, ub));
            if (l == null)
                continue;
            var va = Rows(Mul(l, ab), q, q);
            var ra = Right(va);
            var rb = Right(vb);
            if (ra == null || rb == null)
                continue;
            var lu = Rows(l, 0, q);
            var wa = Rows(Mul(l, Sub(Mul(a, ub), Mul(b, u))), q, q);
            int[,] Extend(int[,] x0)
            {
                var ax = Comm(a, x0);
                var d1 = Mul(ax, ra);
                var d2 = Mul(Comm(x0, b), rb);
                var ux = Sub(d1, Mul(u, Mul(lu, Sub(d1, d2))));
                var vx = Mul(lu, Sub(Mul(ux, va), ax));
                var wx = Mul(lu, Sub(Mul(x0, u), Sub(Mul(a, ux), Mul(ux, wa))));
                return Stack(Join(x0, ux), Join(vx, wx));
            }
            var lifted = slices.Select(Extend).ToArray();
            stage = 4;
            for (int i = 0; i < lifted.Length; i++)
                for (int j = 0; j < i; j++)
                    if (!Zero(Comm(lifted[i], lifted[j])))
                        return null;
            stage = 8;
            return lifted;
        }
        return null;
    }
    public int[,]? Split(int[][,] matrices)
    {
        if (p > 4096)
            throw new ArgumentException("small prime splitting");
        int n = H(matrices[0]);
        var groups = new List<int[,]> { Eye(n) };
        foreach (var a in matrices)
        {
            var next = new List<int[,]>();
            foreach (var g in groups)
            {
                var ag = Mul(a, g);
                int need = W(g);
                for (int h = 0; h < p && need > 0; h++)
                {
                    var k = Null(New(n, W(g), (i, j) => Mod(ag[i, j] - (long)h * g[i, j])));
                    if (W(k) == 0)
                        continue;
                    next.Add(Mul(g, k));
                    need -= W(k);
                }
                if (need != 0)
                    return null;
            }
            groups = next;
            if (groups.Count == n)
                break;
        }
        var columns = groups.Aggregate(Join);
        var inv = Left(columns);
        if (inv == null)
            return null;
        foreach (var x in matrices)
        {
            var test = Mul(inv, Mul(x, columns));
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    if (i != j && test[i, j] != 0)
                        return null;
        }
        return columns;
    }
    public int[][,] Slices(int[,] a, int[,] b, int[,] c)
    {
        var right = Trans(c);
        return Enumerable.Range(0, H(a)).Select(k => Mul(New(H(b), W(b), (i, j) => (int)((long)b[i, j] * a[k, j] % p)), right)).ToArray();
    }
    public bool Same(int[][,] m, int[][,] y) => m.Length == y.Length && m.Zip(y, (u, v) => Zero(Sub(u, v))).All(v => v);
    public int[,]?[] Recover(int[][,] m, int d, int q, Random rng, out int stage, bool planted = false, int[,]? source = null, bool pivot = false)
    {
        int r = d + q;
        stage = 0;
        int[,]? echelon = null;
        if (source != null)
        {
            echelon = Join(source, Eye(H(source)));
            Reduce(echelon, W(source));
        }
        var L = planted ? Eye(d) : New(d, H(m[0]), (i, j) => rng.Next(p));
        var R = planted ? Eye(d) : New(d, W(m[0]), (i, j) => rng.Next(p));
        pivot &= !planted && source != null;
        var s = pivot ? m : m.Select(t => Mul(Mul(L, t), Trans(R))).ToArray();
        for (int iter = 0; iter < (planted ? 1 : 4); iter++)
        {
            int[,] h;
            if (echelon != null && iter < 3)
            {
                int[] v = new int[W(echelon)];
                for (int j = 0; j < 32; j++)
                {
                    Array.Clear(v);
                    for (int k = 0; k < H(echelon); k++)
                    {
                        int t = rng.Next(1, p);
                        for (int i = 0; i < v.Length; i++)
                            v[i] = Mod(v[i] + (long)t * echelon[k, i]);
                    }
                    if (v.AsSpan(0, W(source!)).IndexOf(0) < 0)
                        break;
                }
                int height = H(s[0]), width = W(s[0]);
                h = new int[height, width];
                for (int k = 0; k < m.Length; k++)
                    for (int i = 0; i < height; i++)
                        for (int j = 0; j < width; j++)
                            h[i, j] = Mod(h[i, j] + (long)v[W(source!) + k] * s[k][i, j]);
            }
            else
                h = planted ? s[0] : Mixed(s, rng);
            var active = s;
            if (pivot)
            {
                // Form a full minor of the contracted matrix before choosing projections.
                int[] cols = Reduce((int[,])h.Clone(), W(h));
                if (cols.Length < d)
                    continue;
                int[] rows = Reduce(New(d, H(h), (i, j) => h[j, cols[i]]), H(h));
                if (rows.Length != d)
                    throw new InvalidOperationException("Singular pivot block");
                L = New(d, H(h), (i, j) => rows[i] == j ? 1 : 0);
                R = New(d, W(h), (i, j) => cols[i] == j ? 1 : 0);
                int[,] Restrict(int[,] v) => New(d, d, (i, j) => v[rows[i], cols[j]]);
                active = m.Select(Restrict).ToArray();
                h = Restrict(h);
            }
            var inv = Left(h);
            if (inv == null)
                continue;
            var x = Complete(active.Select(t => Mul(inv, t)).ToArray(), q, rng, out stage);
            if (x == null)
                return [];
            var e = Split(x);
            if (e == null)
            {
                stage = 5;
                return [];
            }
            stage = 6;
            var ei = Left(e)!;
            var coeff = new int[x.Length, r];
            for (int k = 0; k < x.Length; k++)
            {
                var z = Mul(ei, Mul(x[k], e));
                for (int j = 0; j < r; j++)
                    coeff[k, j] = z[j, j];
            }
            var c0 = Rows(Trans(ei), 0, d);
            var b0 = Mul(h, Rows(e, 0, d));
            int[,]? Restore(int[,] factor, int[,] projection, bool transpose)
            {
                var kr = New(x.Length * d, r, (i, j) => (int)((long)coeff[i / d, j] * factor[i % d, j] % p));
                var back = Left(kr);
                if (back == null)
                    return null;
                var list = m.Select(a => Mul(projection, transpose ? Trans(a) : a)).ToArray();
                return Trans(Mul(back, New(x.Length * d, W(list[0]), (i, j) => list[i / d][i % d, j])));
            }
            stage = 6;
            var b = Restore(c0, R, true);
            var c = Restore(b0, L, false);
            if (b == null || c == null || !Same(m, Slices(coeff, b, c)))
                return [];
            stage = 7;
            return [coeff, b, c];
        }
        return [];
    }
}
internal static partial class RankGpu
{
    internal sealed record BorderStats(int P, int Source, int Policy, long Visits = 0, long Profiles = 0, long Regular = 0, long Completed = 0,
      long Restored = 0, long Changed = 0, long Shorter = 0, long Hits = 0, long Lifts = 0, double Ms = 0, long Repeat = 0, long Repeat48 = 0, long Unseen48 = 0, long Profile48 = 0, long FourRelations = 0, long Projections = 0, long Excess = 0, long Narrow = 0, long SplitFailures = 0,
      long ControlTests = 0, long ControlRestored = 0, long ReductionTests = 0, long ReductionRegular = 0,
      long NonCommuting = 0, long NoSplit = 0, long RestoreFailures = 0, long ReductionSolved = 0);
    internal sealed record BorderRun
    {
        public BorderStats[] Stats { get; init; } = Enumerable.Range(0, 24).Select(i => new BorderStats(3 + 2 * (i / 2 % 3), i / 6, i % 2)).ToArray();
        public BorderStats[] Wide { get; init; } = Enumerable.Range(0, 18).Select(i => new BorderStats(3 + 2 * (i / 2 % 3), i / 6, i % 2)).ToArray();
        public long WideVisits { get; init; }
        public double WideOrigin { get; init; } = -1;
        public long Visits { get; init; }
        public PivotPoint[] Pool { get; init; } = [];
        public string[] Recorded { get; init; } = [];
        public string[] Profiles48 { get; init; } = [];
        public double LastGain { get; init; } = -1;
        public PivotPoint[] Solutions { get; init; } = [];
    }
    private static partial class Borders
    {
        private static string Digest(string key, int p) =>
            p + "-" + Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(key.AsSpan())));

        private static string Profile(int[] point, int p) => p + "-" + RankRationalCurve.Profile(point, p);

        private static BorderRun StartLedger(BorderRun run, PivotRun pivots)
        {
            if (run.Recorded.Length != 0)
                return run;
            var initial = new[] { 3, 5, 7 }.Select(p => new PivotPoint(p, FieldPoint(ExpansionControl.Value, WalkGrid, p, out _)!));
            var points = initial.Concat(run.Pool).Concat(pivots.Pool)
                .Concat(pivots.Motion.Pool.Select(v => new PivotPoint(v.P, v.Terms))).ToArray();
            return run with
            {
                Recorded = points.Select(v => Digest(PivotKey(v.Terms, v.P), v.P)).Distinct().ToArray(),
                Profiles48 = points.Where(v => v.Terms.Length == 2304).Select(v => Profile(v.Terms, v.P))
                    .Concat(pivots.Motion.Seen).Distinct().ToArray()
            };
        }

        private static bool Known(string key, int p, BorderRun run, PivotRun pivots) =>
            run.Recorded.Contains(Digest(key, p), StringComparer.Ordinal) ||
            pivots.Pool.Any(v => v.P == p && PivotKey(v.Terms, p) == key) ||
            pivots.Motion.Pool.Any(v => v.P == p && PivotKey(v.Terms, p) == key);

        // Keep both sizes active even when legacy elapsed times differ.
        // Count only Schur visits, excluding historical space-search work.
        private static bool WideDue(BorderRun run)
        {
            long phase = (run.WideVisits + run.Visits) % 4;
            bool wideGain = run.Wide.Any(t => t.Hits > 0);
            bool narrowGain = run.Stats.Any(t => t.Hits > 0);
            return wideGain == narrowGain ? phase % 2 == 0 : wideGain ? phase < 3 : phase == 0;
        }
        public static int[]? Round(ref CorePlan plan, ref CoreArm arm)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var run = StartLedger(plan.Border, plan.Pivots);
            bool wide = WideDue(run);
            if (run.WideOrigin < 0)
                run = run with { WideOrigin = arm.Ms };
            var stats = (wide ? run.Wide : run.Stats).ToArray();
            int slot = (int)((wide ? run.WideVisits : run.Visits) % stats.Length);
            var t = stats[slot];
            int p = t.P;
            var f = new FiniteBorder(p);
            var pool = run.Pool.ToList();
            int[]? proof = null;
            int batch = wide ? 4 : 12;
            for (int i = 0; i < batch; i++)
            {
                long j = t.Visits;
                int seed = unchecked((int)j * 127217 + 449 * t.Source + p * 113 + (wide ? 13071939 : 0));
                var rng = new Random(seed);
                int[] data;
                if (wide)
                    data = WideParent(plan.Pivots, pool, t, rng);
                else if (t.Source == 3)
                {
                    var options = pool.Concat(plan.Pivots.Pool).Where(v => v.P == p && v.Terms.Length <= 49 * 48).ToArray();
                    data = options.Length == 0 ? ExpansionSeed(p, j, false) : options[rng.Next(options.Length)].Terms;
                }
                else
                    data = t.Source switch
                    {
                        0 => FieldPoint(ExpansionControl.Value, WalkGrid, p, out _)!,
                        1 => ExpansionSeed(p, j, true),
                        _ => t.Policy == 0 ? BorderSubsets.TensorSquare(p) :
                            TwistedSquare.Seed(p, 2, new Random(unchecked(seed * 313 + 37)))
                    };
                int k = wide ? 18 + (int)(j % 6) : t.Source switch
                {
                    0 => 16 + (int)(j % 4),
                    2 => 15 + (int)(j % 3),
                    _ => 13 + (int)(j % 5)
                };
                long cycle = j / (t.Source == 0 ? 4 : 5);
                int narrowDrop = cycle % 8 == 0 ? 0 : data.Length == 49 * 48 && cycle % 2 == 1 ? 2 : 1;
                var ids = !wide && t.Source == 2 ? TwistedSquare.SelectSubset(data, k, f, rng, narrowDrop) :
                    BorderSubsets.Pick(data, k, f, wide ? (int)(j / 6 % 2) : t.Policy, rng);
                var solve = new Random(unchecked(seed * 971));
                int[]? replacement;
                if (wide)
                {
                    bool four = false;
                    if (t.Policy == 1)
                        ids = FavorRelations(data, ids, p, rng, out four);
                    int drop = data.Length == 49 * 48 && j / 12 % 4 != 0 ? 2 : 1;
                    replacement = RecoverSubset(data, ids, k - drop, f, solve, out int stage, out int projections);
                    t = t with
                    {
                        Visits = j + 1,
                        FourRelations = t.FourRelations + (four ? 1 : 0),
                        Projections = t.Projections + projections,
                        Excess = t.Excess + (stage == -1 ? 1 : 0),
                        Narrow = t.Narrow + (stage == -2 ? 1 : 0),
                        SplitFailures = t.SplitFailures + (stage < -2 ? 1 : 0),
                        Profiles = t.Profiles + (stage != 0 ? 1 : 0),
                        Regular = t.Regular + (stage is not (0 or 1 or -1) ? 1 : 0),
                        Completed = t.Completed + (replacement != null ? 1 : 0)
                    };
                }
                else
                {
                    replacement = BorderSubsets.Solve(data, ids, k - narrowDrop, f, solve, out int stage, out _, pivot: true);
                    bool control = narrowDrop == 0;
                    bool solved = replacement != null;
                    t = t with
                    {
                        Visits = j + 1,
                        Profiles = t.Profiles + (stage >= 0 ? 1 : 0),
                        Regular = t.Regular + (stage > 0 ? 1 : 0),
                        Completed = t.Completed + (solved ? 1 : 0),
                        ControlTests = t.ControlTests + (control ? 1 : 0),
                        ControlRestored = t.ControlRestored + (control && solved ? 1 : 0),
                        ReductionTests = t.ReductionTests + (!control ? 1 : 0),
                        ReductionRegular = t.ReductionRegular + (!control && stage > 0 ? 1 : 0),
                        NonCommuting = t.NonCommuting + (!control && stage == 4 ? 1 : 0),
                        NoSplit = t.NoSplit + (!control && stage == 5 ? 1 : 0),
                        RestoreFailures = t.RestoreFailures + (!control && stage == 6 ? 1 : 0),
                        ReductionSolved = t.ReductionSolved + (!control && solved ? 1 : 0)
                    };
                }
                if (replacement == null)
                    continue;
                var point = data.Chunk(48).Where((_, index) => !ids.Contains(index)).Concat(replacement.Chunk(48)).Where(HasProducts).SelectMany(v => v).ToArray();
                if (FieldResidual(point, p).Any(x => x != 0))
                    throw new InvalidDataException("Failed full border check");
                var key = PivotKey(point, p);
                if (data.Length == point.Length && PivotKey(data, p) == key)
                {
                    t = t with { Restored = t.Restored + 1 };
                    continue;
                }
                bool shorter = point.Length < data.Length;
                if (point.Length > 47 * 48)
                {
                    if (Known(key, p, run, plan.Pivots))
                    {
                        t = t with { Repeat = t.Repeat + 1, Repeat48 = t.Repeat48 + (point.Length == 2304 ? 1 : 0) };
                        continue;
                    }
                    run = run with { Recorded = [.. run.Recorded, Digest(key, p)] };
                    if (point.Length == 2304)
                    {
                        var profile = Profile(point, p);
                        bool fresh = !run.Profiles48.Contains(profile) && !plan.Pivots.Motion.Seen.Contains(profile);
                        t = t with { Unseen48 = t.Unseen48 + 1, Profile48 = t.Profile48 + (fresh ? 1 : 0) };
                        if (fresh)
                            run = run with { Profiles48 = [.. run.Profiles48, profile], LastGain = wide ? run.LastGain : run.Stats.Sum(x => x.Ms) };
                    }
                    if (pool.Count(v => v.P == p) >= 8)
                        pool.RemoveAt(pool.FindIndex(v => v.P == p));
                    pool.Add(new PivotPoint(p, point));
                    t = t with { Changed = t.Changed + 1, Shorter = t.Shorter + (shorter ? 1 : 0) };
                    continue;
                }
                if (run.Solutions.Any(v => v.P == p && PivotKey(v.Terms, p) == key))
                    continue;
                run = run with { Solutions = [.. run.Solutions, new PivotPoint(p, point)] };
                Array.Resize(ref point, 47 * 48);
                var lift = LiftField(FillProducts(point, p), p, out _);
                t = t with { Shorter = t.Shorter + 1, Hits = t.Hits + 1, Lifts = t.Lifts + (lift != null ? 1 : 0) };
                proof ??= lift;
            }
            stats[slot] = t with { Ms = t.Ms + clock.Elapsed.TotalMilliseconds };
            plan = plan with
            {
                Border = wide
                ? run with { Wide = stats, WideVisits = run.WideVisits + 1, Pool = pool.ToArray() }
                : run with { Stats = stats, Visits = run.Visits + 1, Pool = pool.ToArray() }
            };
            arm = arm with { Starts = arm.Starts + batch };
            return proof;
        }
        public static void Validate(BorderRun run)
        {
            if (run.Recorded.Distinct().Count() != run.Recorded.Length || run.Recorded.Any(x => x.Length != 66 || x[1] != '-') ||
               run.Profiles48.Distinct().Count() != run.Profiles48.Length || !double.IsFinite(run.LastGain) || run.LastGain < -1 ||
               run.Stats.Length != 24 || run.Visits < 0 || run.Stats.Sum(v => v.Visits) != 12 * run.Visits ||
               run.Wide.Length != 18 || run.WideVisits < 0 || run.Wide.Sum(t => t.Visits) != 4 * run.WideVisits ||
               run.WideOrigin < -1 || !double.IsFinite(run.WideOrigin) || (run.WideVisits > 0 && run.WideOrigin < 0) ||
               run.Wide.Any(t => t.FourRelations > t.Visits || t.Projections < t.Profiles || t.Excess + t.Regular > t.Profiles ||
                   t.Narrow + t.SplitFailures + t.Completed > t.Regular) ||
               run.Stats.Concat(run.Wide).Where((v, i) => v.P != 3 + 2 * (i / 2 % 3) || v.Source != i % 24 / 6 || v.Policy != i % 2 || v.Visits < v.Profiles || v.Profiles < v.Regular ||
                v.Regular < v.Completed || v.Hits < v.Lifts || v.Repeat < v.Repeat48 || v.Profile48 > v.Unseen48 || v.Unseen48 > v.Changed || v.Ms < 0 || !double.IsFinite(v.Ms)).Any() ||
               run.Pool.GroupBy(v => v.P).Any(g => g.Count() > 8) || run.Pool.Any(v => v.Terms.Length / 48 is < 48 or > 49) ||
               run.Solutions.Any(v => v.Terms.Length > 47 * 48) || run.Pool.Concat(run.Solutions).Any(v => v.P is not (3 or 5 or 7) ||
                 v.Terms.Length % 48 != 0 || v.Terms.Any(x => (uint)x >= v.P) || !HasProducts(v.Terms) || FieldResidual(v.Terms, v.P).Any(x => x != 0)))
                throw new InvalidDataException("Border checkpoint");
        }
        public static void Test()
        {
            TestWide();
            foreach (int prime in new[] { 3, 5, 7 })
            {
                var random = new Random(103 + prime);
                var twisted = TwistedSquare.Seed(prime, 2, random);
                var sample = TwistedSquare.SelectSubset(twisted, 17, new FiniteBorder(prime), random);
                if (sample.Distinct().Count() != 17 || !HasProducts(twisted) ||
                    FieldResidual(twisted, prime).Any(x => x != 0) ||
                    !TwistedSquare.Seed(prime, 0, random).SequenceEqual(BorderSubsets.TensorSquare(prime)))
                    throw new Exception("Twisted rank-49 seed");
                twisted[0] = (twisted[0] + 1) % prime;
                if (FieldResidual(twisted, prime).All(x => x == 0))
                    throw new Exception("Twisted corruption");
            }
            var rng = new Random(197);
            var record = StartLedger(new BorderRun(), new PivotRun());
            if (!WideDue(record) || WideDue(record with { WideVisits = 1 }) ||
                !WideDue(record with { WideVisits = 1, Visits = 1 }))
                throw new Exception("Schur size selection");
            Validate(record);
            var archived = FieldPoint(ExpansionControl.Value, WalkGrid, 7, out _)!;
            var terms = archived.Chunk(48).Reverse().SelectMany(v => v).ToArray();
            if (!Known(PivotKey(terms, 7), 7, record, new PivotRun()) ||
                !Known(PivotKey(terms, 7), 7, new BorderRun(), new PivotRun { Motion = new MotionRun { Pool = [new MotionSeed(7, archived, "")] } }) ||
                Known(PivotKey(terms, 7), 5, record, new PivotRun()))
                throw new Exception("Schur history credit");
            foreach (int p in new[] { 3, 5, 7 })
            {
                var m = new FiniteBorder(p);
                if (FieldResidual(BorderSubsets.TensorSquare(p), p).Any(x => x != 0))
                    throw new Exception("Tensor square");
                for (int q = 0; q <= 2; q++)
                {
                    int d = 13 - q, good = 0;
                    for (int j = 0; j < 6; j++)
                    {
                        var a = New(12, 13, (i, k) => i == 0 ? 1 : rng.Next(p));
                        var b = New(d, 13, (i, k) => rng.Next(p));
                        var c = New(d, 13, (i, k) => rng.Next(p));
                        var x = m.Slices(a, b, c);
                        if (m.Rank(x[0]) < d)
                        {
                            j--;
                            continue;
                        }
                        var sol = m.Recover(x, d, q, rng, out _, true);
                        if (sol.Length > 0 && m.Same(x, m.Slices(sol[0]!, sol[1]!, sol[2]!)))
                            good++;
                        x[1][0, 0] = (x[1][0, 0] + 1) % p;
                        if (m.Recover(x, d, q, rng, out _, true).Length != 0)
                            throw new Exception("Border corruption");
                    }
                    if (good < 4)
                        throw new Exception("Border recovery");
                }
            }
        }
    }
}
