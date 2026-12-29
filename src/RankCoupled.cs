using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "coupled_fit")]
    private static unsafe partial int CoupledFit(uint* samples, uint* goal, int* costs, int count, int rank, int passes, int force, int tie);
    [LibraryImport("matrix_core", EntryPoint = "coupled_stats")]
    private static unsafe partial int CoupledStats(uint* samples, uint* goal, int* grades, int count, int rank);

    private sealed record PairChart(uint[] Products, int[][][] Basis, uint[] Packed, int[] Target, int[] Outside, int[][] Triples, uint[] Masks);
    internal sealed record PairTrial(int Chart, int Policy, long Visits = 0, long Tested = 0, long Full = 0, long Broad = 0,
        long Eligible = 0, long Four = 0, long Three = 0, long Two = 0, int MinDefect = 17, int MinErrors = 2305, int BestGap = 25, long Modular = 0,
        long Lifted = 0, int Power = 0, double Ms = 0);
    internal sealed record CoupledRun
    {
        public PairTrial[] Trials { get; init; } = Enumerable.Range(0, 16).Select(i => new PairTrial(i % 4, i / 4)).ToArray();
        public int[][] Identities { get; init; } = [];
        public int Visits { get; init; }
        public double Ms { get; init; }
        public double Origin { get; init; }
    }

    private static class Coupled
    {
        private static readonly int[][] seed = ExpansionControl.Value.Chunk(Width).ToArray();
        private static readonly int[][] groups = [
            [0,5,7,11,26,29,30,31,32,37,41,47],
            [1,3,14,16,19,23,24,25,33,35,45,46],
            [2,4,15,17,18,20,21,22,34,36,43,44],
            [6,8,9,10,12,13,27,28,38,39,40,42]];
        public static readonly Lazy<PairChart[]> Charts = new(() => Enumerable.Range(0, 4).Select(i => Create(i / 2, 2 + i % 2)).ToArray());
        private static int Val(uint z, int i) => (int)(z >> i & 1) - (int)(z >> (i + 16) & 1);
        private static uint Bit(int v, int i) => v == 0 ? 0 : 1u << (v > 0 ? i : i + 16);
        private static int R(int x) => Mod(x + 1, 3) - 1;
        private static uint Pack(int[] t) => t.Select((v, i) => Bit(R(v), i)).Aggregate(0u, (a, b) => a | b);
        private static int[][] Echelon(IEnumerable<int[]> list)
        {
            var basis = new int[16][];
            foreach (var v in list)
            {
                var w = v.Select(R).ToArray();
                for (int i = 0; i < 16; i++)
                    if (w[i] != 0)
                    {
                        int x = w[i];
                        if (basis[i] != null)
                        { for (int j = i; j < w.Length; j++) w[j] = R(w[j] - x * basis[i][j]); }
                        else
                        {
                            basis[i] = w.Select(y => y * x).ToArray();
                            break;
                        }
                    }
            }
            for (int i = 15; i >= 0; i--)
                if (basis[i] != null)
                    for (int j = 0; j < i; j++)
                        if (basis[j] != null && basis[j][i] != 0)
                        {
                            int x = basis[j][i];
                            for (int k = i; k < basis[j].Length; k++)
                                basis[j][k] = R(basis[j][k] - x * basis[i][k]);
                        }
            return basis;
        }
        private static int[][] Kernel(IEnumerable<int[]> list)
        {
            var b = Echelon(list);
            return Enumerable.Range(0, 16).Where(i => b[i] == null).Select(i => Enumerable.Range(0, 16).Select(j => i == j ? 1 : b[j] == null ? 0 : -b[j][i]).ToArray()).ToArray();
        }
        private static int Rank(IEnumerable<int[]> list) => Echelon(list).Count(v => v != null);
        private static (uint[] f, int[][][] map) Compress(int s, int t)
        {
            int[][][] map = new int[3][][];
            uint[] f = new uint[72];
            for (int a = 0; a < 3; a++)
            {
                int[][] Legs(int g) => groups[g].Select(i => seed[i][(16 * a)..(16 * a + 16)].Select(R).ToArray()).ToArray();
                var u = Legs(s);
                var v = Legs(t);
                var shared = Kernel(Kernel(u).Concat(Kernel(v))).ToList();
                if (shared.Count != (a == 0 ? 0 : 4))
                    throw new Exception("span");
                var selected = shared.ToList();
                foreach (var row in u.Concat(v))
                    if (Rank(selected.Append(row)) > selected.Count)
                        selected.Add(row);
                int count = selected.Count;
                if (count != (a == 0 ? 16 : 12))
                    throw new Exception("joint span");
                var m = map[a] = selected.ToArray();
                var b = Echelon(m.Select((row, i) => row.Concat(Enumerable.Range(0, count).Select(j => i == j ? 1 : 0)).ToArray()));
                int j = 0;
                foreach (var row in u.Concat(v))
                {
                    var z = new int[count];
                    for (int k = 0; k < 16; k++)
                        if (b[k] != null)
                            for (int l = 0; l < count; l++)
                                z[l] = R(z[l] + b[k][16 + l] * row[k]);
                    for (int k = 0; k < 16; k++)
                        if (R(z.Select((w, l) => m[l][k] * w).Sum()) != row[k])
                            throw new Exception("coordinate");
                    f[3 * j + a] = Pack(z);
                    j++;
                }
            }
            return (f, map);
        }
        private static int[] Tensor(uint[] f)
        {
            int[] r = new int[4096];
            for (int i = 0; i < f.Length; i += 3)
            {
                for (int a = 0; a < 16; a++)
                    if (Val(f[i], a) != 0)
                        for (int b = 0; b < 16; b++)
                            if (Val(f[i + 1], b) != 0)
                            {
                                int k = Val(f[i], a) * Val(f[i + 1], b);
                                for (int c = 0; c < 16; c++)
                                    r[a * 256 + b * 16 + c] += k * Val(f[i + 2], c);
                            }
            }
            return r.Select(R).ToArray();
        }
        private static uint[] Target(int[] t)
        {
            uint[] dst = new uint[768];
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                    for (int c = 0; c < 16; c++)
                    {
                        int v = t[256 * a + 16 * b + c];
                        void Place(int d, int i, int j, int k) => dst[256 * d + 32 * (j % 8) + 16 * (j / 8) + i] |= Bit(v, k);
                        Place(0, a, b, c);
                        Place(1, b, c, a);
                        Place(2, c, a, b);
                    }
            return dst;
        }
        private static int Error(uint[] f, int[] target) => Tensor(f).Zip(target, (x, y) => x != y ? 1 : 0).Sum();
        private static int Mixed(uint[] f) => Enumerable.Range(0, f.Length / 3).Count(i => (f[3 * i] & 0xff00ffu) != 0 && (f[3 * i] & 0xff00ff00u) != 0);
        private static uint Flip(uint v) => (v >> 16) | (v << 16);
        private static (int newPairs, int newTerms, int left, int right, uint mask) Stats(uint[] f, uint[] sample, int index)
        {
            int a = 0, b = 0, x = 0, y = 0;
            uint mask = 0;
            for (int j = 0; j < 23; j++)
            {
                int offset = index * 69 + 3 * j;
                uint x0 = sample[offset], x1 = sample[offset + 1], x2 = sample[offset + 2];
                if ((x0 & 0xff00ffu) != 0)
                    x++;
                if ((x0 & 0xff00ff00u) != 0)
                    y++;
                bool pair = false, term = false;
                for (int t = 0; t < 72; t += 3)
                {
                    if ((x1 != f[t + 1] && Flip(x1) != f[t + 1]) || (x2 != f[t + 2] && Flip(x2) != f[t + 2]))
                        continue;
                    pair = true;
                    mask |= 1u << (t / 3);
                    if (((x1 == f[t + 1]) == (x2 == f[t + 2]) ? x0 : Flip(x0)) == f[t])
                        term = true;
                }
                if (!pair)
                    a++;
                if (!term)
                    b++;
            }
            return (a, b, x, y, mask);
        }
        private static uint Sum(uint x, uint y) => (x & ~(y | Flip(y))) | (y & ~(x | Flip(x))) | Flip(x & y);
        private static PairChart Create(int s, int t)
        {
            var (f, map) = Compress(s, t);
            var target = Tensor(f);
            var outside = Enumerable.Range(0, 48).Except(groups[s]).Except(groups[t]).SelectMany(i => seed[i]).Select(x => Mod(x, 3)).ToArray();
            var triples = new List<int[]>();
            for (int i = 0; i < 24; i++)
                for (int j = 0; j < i; j++)
                    for (int k = 0; k < j; k++)
                    {
                        if ((i < 12) != (k < 12))
                            continue;
                        if (Rank(new[] { i, j, k }.Select(a => Enumerable.Range(0, 16).Select(b => Val(f[3 * a], b)).ToArray())) == 2)
                            triples.Add([i, j, k]);
                    }
            if (triples.Count != 8 || triples.SelectMany(a => a).Distinct().Count() != 24)
                throw new Exception("triples");
            var masks = triples.Select(v => v.Aggregate(0u, (m, i) => m | (1u << i))).ToArray();
            var chart = new PairChart(f, map, Target(target).Concat(f).ToArray(), target, outside, triples.ToArray(), masks);
            if (FieldResidual(Expand(chart, f), 3).Any(x => x != 0))
                throw new InvalidDataException("Paired chart");
            return chart;
        }
        // Correlated BC edits share an off-diagonal outer product between two slots.
        // The orientations vary, and the signs follow the relation in each A triple.
        private static uint[] Cross(PairChart chart, int n, Random rand, int spread, bool pencil)
        {
            var f = chart.Products;
            var triples = chart.Triples;
            var data = new uint[n * 69];
            var active = new int[8][];
            int[] ids = new int[24];
            for (int lane = 0; lane < n; lane++)
            {
                triples.CopyTo(active, 0);
                rand.Shuffle(active);
                var opposite = Array.FindIndex(active, 1, q => (q[0] < 12) != (active[0][0] < 12));
                (active[1], active[opposite]) = (active[opposite], active[1]);
                int offset = lane * 69;
                for (int u = 0; u < 8; u++)
                    active[u].CopyTo(ids, 3 * u);
                for (int j = 0; j < 15; j += 3)
                    rand.Shuffle(ids.AsSpan(j, 3));
                rand.Shuffle(ids.AsSpan(15));
                for (int k = 0; k < 23; k++)
                {
                    int id = ids[k + 1];
                    Array.Copy(f, 3 * id, data, offset + 3 * k, 3);
                    if (k >= 14 && k < 14 + spread)
                    {
                        int extra = rand.Next(12) + (id < 12 ? 12 : 0);
                        data[offset + 3 * k] |= f[3 * extra];
                    }
                }
                if (pencil)
                {
                    // Choose 7 independent two-term slices across five triples. The two
                    // products of each slice change by a random invertible basis on B.
                    int at = offset;
                    for (int l = 0; l < 5; l++)
                    {
                        int g = 3 * l;
                        for (int v = 0; v < (l < 2 ? 2 : 1); v++)
                        {
                            int i = ids[g], j = ids[g + 1 + v], k = ids[g + 2 - v];
                            uint a = f[i * 3], b = f[j * 3], c = f[k * 3];
                            uint other = Sum(a, b);
                            bool plus = other == c || Flip(other) == c;
                            // c = +/- (a +/- b), so a and b coefficients have opposite sign for plus.
                            uint p = f[3 * i + 1], q = f[3 * j + 1], r = f[3 * i + 2], z = plus ? Flip(f[3 * j + 2]) : f[3 * j + 2];
                            int rule = rand.Next(5);
                            if (rule < 2)
                            {
                                if (rule == 1)
                                {
                                    q = Flip(q);
                                    z = Flip(z);
                                }
                                data[at + 1] = Sum(p, q);
                                data[at + 2] = Flip(Sum(r, z));
                                data[at + 4] = Sum(p, Flip(q));
                                data[at + 5] = Flip(Sum(r, Flip(z)));
                            }
                            else
                            {
                                if (rule == 3)
                                    (p, q, r, z) = (q, p, z, r);
                                if (rand.Next(2) == 0)
                                {
                                    q = Flip(q);
                                    z = Flip(z);
                                }
                                data[at + 1] = Sum(p, q);
                                data[at + 2] = r;
                                data[at + 4] = q;
                                data[at + 5] = Sum(z, Flip(r));
                            }
                            data[at] = data[at + 3] = plus ? Flip(b) : b;
                            at += 6;
                        }
                    }
                }
                else
                {
                    int Sign(int block, int j)
                    {
                        uint x = f[3 * ids[block]], y = f[3 * ids[block + 1]], w = f[3 * ids[block + 2]];
                        int a = Sum(x, y) == w || Sum(x, y) == Flip(w) ? 1 : -1;
                        if (j == 0)
                            return 1;
                        if (j == 1)
                            return a;
                        return Sum(x, a == 1 ? y : Flip(y)) == w ? -1 : 1;
                    }
                    uint Times(uint w, int a) => a == 1 ? w : Flip(w);
                    void Mix(int i, int j, int a, int b)
                    {
                        if (rand.Next(2) == 0)
                            (i, j, a, b) = (j, i, b, a);
                        int u = offset + 3 * (i - 1), v = offset + 3 * (j - 1);
                        data[u + 1] = Sum(data[u + 1], Times(data[v + 1], a));
                        data[v + 2] = Sum(data[v + 2], Times(data[u + 2], b));
                    }
                    int x = rand.Next(2) * 2 - 1, y = rand.Next(2) * 2 - 1;
                    Mix(1, 2, x * Sign(0, 1), x * Sign(0, 2));
                    for (int j = 0; j < 3; j++)
                        Mix(3 + j, 6 + j, x * Sign(3, j), y * Sign(6, j));
                    int u = rand.Next(2) * 2 - 1, v = rand.Next(2) * 2 - 1;
                    for (int j = 0; j < 3; j++)
                        Mix(9 + j, 12 + j, u * Sign(9, j), v * Sign(12, j));
                    for (int j = 0; j < lane % 8; j++)
                    {
                        int h = offset + rand.Next(23) * 3;
                        data[h] = Sum(data[h], Times(f[3 * ids[0]], rand.Next(2) * 2 - 1));
                    }
                }
            }
            return data;
        }

        public static int[] Expand(PairChart chart, uint[] sample)
        {
            int[] values = new int[chart.Outside.Length + 16 * sample.Length];
            chart.Outside.CopyTo(values, 16 * sample.Length);
            for (int i = 0; i < sample.Length; i++)
            {
                var map = chart.Basis[i % 3];
                for (int j = 0; j < 16; j++)
                {
                    int v = 0;
                    for (int k = 0; k < map.Length; k++)
                        v += map[k][j] * Val(sample[i], k);
                    values[16 * i + j] = Mod(v, 3);
                }
            }
            return values;
        }

        // With fixed paired columns, all coordinates on the opposite leg
        // solve the same linear system. Keep the 16 right sides together.
        public static uint[] Solve(PairChart chart, uint[] sample, int a)
        {
            int rank = sample.Length / 3;
            int[][] basis = new int[rank][];
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    int[] row = new int[rank + 16];
                    for (int i = 0; i < rank; i++)
                        row[i] = Val(sample[3 * i + (a + 1) % 3], j) * Val(sample[3 * i + (a + 2) % 3], k);
                    for (int i = 0; i < 16; i++)
                        row[rank + i] = chart.Target[a == 0 ? 256 * i + 16 * j + k : a == 1 ? 256 * k + 16 * i + j : 256 * j + 16 * k + i];
                    for (int i = 0; i < rank; i++)
                        if (row[i] != 0)
                        {
                            int p = row[i];
                            if (basis[i] == null)
                            {
                                basis[i] = row.Select(v => v * p).ToArray();
                                row = [];
                                break;
                            }
                            for (int l = i; l < row.Length; l++)
                                row[l] = R(row[l] - p * basis[i][l]);
                        }
                    if (row.Any(x => x != 0))
                        throw new InvalidDataException("False zero span deficit");
                }
            uint[] result = sample.ToArray();
            for (int i = rank - 1; i >= 0; i--)
            {
                uint bits = 0;
                if (basis[i] != null)
                    for (int j = 0; j < 16; j++)
                    {
                        int val = basis[i][rank + j];
                        for (int l = i + 1; l < rank; l++)
                            val -= basis[i][l] * Val(result[3 * l + a], j);
                        bits |= Bit(R(val), j);
                    }
                result[3 * i + a] = bits;
            }
            if (Error(result, chart.Target) != 0)
                throw new InvalidDataException("Invalid paired solve");
            return result;
        }

        private static unsafe (int[] costs, int[] ranks) Evaluate(PairChart c, uint[] x, int n, int rank, int force, int tie)
        {
            if (n < 1 || x.Length != 3 * n * rank || c.Packed.Length != 840)
                throw new InvalidDataException("Paired input size");
            int[] costs = new int[3 * n], ranks = new int[4 * n];
            fixed (uint* samples = x, goal = c.Packed)
            fixed (int* scores = costs, stats = ranks)
            {
                int rc = CoupledFit(samples, goal, scores, n, rank, 8, force, tie);
                if (rc == 0)
                    rc = CoupledStats(samples, goal, stats, n, rank);
                if (rc != 0)
                    throw new InvalidOperationException($"Paired CUDA {rc}");
            }
            return (costs, ranks);
        }

        public static bool Due(CoupledRun run, CoreArm arm)
        {
            if (arm.Visits == 0)
                return false;
            double share = run.Trials.Any(x => x.Modular > 0) ? .35 :
                run.Trials.Any(x => x.Two > 0) ? .15 : .03;
            double elapsed = Math.Max(0, arm.Ms - run.Origin);
            const double warmup = 30000 / .18;
            return run.Visits == 0 || run.Ms < .18 * Math.Min(warmup, elapsed) + share * Math.Max(0, elapsed - warmup);
        }

        public static void Validate(CoupledRun run)
        {
            if (run.Trials.Length != 16 || run.Trials.Sum(t => t.Visits) != run.Visits ||
               run.Ms < 0 || run.Origin < 0 || !double.IsFinite(run.Origin + run.Ms) ||
               run.Trials.Where((t, i) => t.Chart != i % 4 || t.Policy != i / 4 || t.Visits < 0 || t.Ms < 0 || !double.IsFinite(t.Ms) ||
                  t.Tested < t.Full || t.Full < t.Broad || t.Broad < t.Eligible || t.Eligible < 0 || t.Broad < t.Four || t.Four < t.Three || t.Three < t.Two || t.Two < 0 ||
                  t.MinDefect is < 0 or > 17 || t.MinErrors is < 0 or > 2305 || t.BestGap is < 0 or > 25 ||
                  t.Modular < t.Lifted || t.Lifted < 0).Any() ||
               run.Identities.Any(v => v.Length != 47 * 48 || v.Any(x => (uint)x > 2) || !HasProducts(v) || FieldResidual(v, 3).Any(x => x != 0)))
                throw new InvalidDataException("Paired checkpoint");
        }

        public static int[]? Round(ref CorePlan plan, ref CoreArm arm, int count)
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();
            var run = plan.Coupled;
            var trials = run.Trials.ToArray();
            int slot = run.Visits % trials.Length;
            var t = trials[slot];
            int n = Math.Min(count, 2048);
            var chart = Charts.Value[t.Chart];
            var start = new Random(unchecked(0x2752ab + 104729 * (int)t.Visits + 3191 * t.Chart));
            var data = Cross(chart, n, start, 4, t.Policy != 0);
            int tie = start.Next(100000);
            // Policies 0 and 2 share the one-pair release schedule. Policy 1
            // edits freely and policy 3 releases eight pairs after warmup.
            int force = t.Policy switch { 1 => 44, 3 => 212, _ => 156 };
            var (costs, ranks) = Evaluate(chart, data, n, 23, force, tie);
            int[]? proof = null;
            long eligible = 0, broad = 0, full = 0, four = 0, three = 0, two = 0;
            int best = t.MinDefect, low = t.MinErrors, gap = t.BestGap;
            for (int i = 0; i < n; i++)
            {
                int errors = costs[3 * i + 1];
                if (errors < 0 || errors > 2304)
                    throw new InvalidDataException("Paired score");
                int d0 = ranks[i], d1 = ranks[i + n], d2 = ranks[i + 2 * n];
                int d = Math.Min(d0 % 32, Math.Min(d1 % 32, d2 % 32));
                if (i == 0 || errors == 0 || d == 0)
                {
                    var sample = data.AsSpan(69 * i, 69).ToArray();
                    if (Error(sample, chart.Target) != errors || Mixed(sample) != costs[3 * i + 2] || errors == 0 && d != 0)
                        throw new InvalidDataException("Paired audit");
                    for (int a = 0; a < 3; a++)
                        if (ranks[i + a * n] % 32 == 0)
                        {
                            var solved = Solve(chart, sample, a);
                            var point = Expand(chart, solved);
                            if (!HasProducts(point))
                                point = FillProducts(point, 3);
                            if (FieldResidual(point, 3).Any(v => v != 0))
                                throw new InvalidDataException("Paired reconstruction");
                            if (run.Identities.Any(p => p.SequenceEqual(point)))
                                continue;
                            run = run with { Identities = [.. run.Identities, point] };
                            var lift = LiftField(point, 3, out int power);
                            proof ??= lift;
                            t = t with { Modular = t.Modular + 1, Lifted = t.Lifted + (lift == null ? 0 : 1), Power = Math.Max(t.Power, power) };
                        }
                }
                // All modular hits are processed before applying research filters.
                if (d0 / 32 != 23 || d1 / 32 != 23 || d2 / 32 != 23)
                    continue;
                full++;
                if (costs[3 * i + 2] < 4)
                    continue;
                var z = Stats(chart.Products, data, i);
                if (z.left < 13 || z.right < 13 || z.newPairs < 14 || z.newTerms < 12)
                    continue;
                int missing = 0;
                foreach (uint m in chart.Masks)
                    if ((m & z.mask) == 0)
                        missing++;
                int extra = ranks[3 * n + i];
                int debt = Math.Max(0, extra + 1 - missing);
                if (d0 % 32 < debt)
                    throw new InvalidDataException("Paired dimension inequality");
                if (missing < 5 || extra < 4 || extra > 7)
                    continue;
                broad++;
                if (debt == 0)
                    eligible++;
                if (d <= 4)
                    four++;
                if (d <= 3)
                    three++;
                if (d <= 2)
                    two++;
                best = Math.Min(best, d);
                low = Math.Min(low, errors);
                gap = Math.Min(gap, debt);
            }
            double ms = timer.Elapsed.TotalMilliseconds;
            trials[slot] = t with
            {
                Visits = t.Visits + 1,
                Tested = t.Tested + n,
                Full = t.Full + full,
                Broad = t.Broad + broad,
                Eligible = t.Eligible + eligible,
                Four = t.Four + four,
                Three = t.Three + three,
                Two = t.Two + two,
                MinDefect = best,
                MinErrors = low,
                BestGap = gap,
                Ms = t.Ms + ms
            };
            plan = plan with { Coupled = run with { Visits = run.Visits + 1, Origin = run.Visits == 0 ? arm.Ms : run.Origin, Trials = trials, Ms = run.Ms + ms } };
            arm = arm with { Starts = arm.Starts + n };
            return proof;
        }

        public static void Test()
        {
            var spent = new CoupledRun { Ms = 30000, Visits = 1, Origin = 1000 };
            if (Due(spent, new CoreArm("test", Visits: 1, Ms: 167000)) ||
                !Due(spent, new CoreArm("test", Visits: 1, Ms: 168000)) ||
                Due(spent with { Ms = 30100 }, new CoreArm("test", Visits: 1, Ms: 168000)))
                throw new Exception("Coupled allocation threshold");
            foreach (var c in Charts.Value)
            {
                var f = c.Products;
                for (int a = 0; a < 3; a++)
                {
                    var x = f.ToArray();
                    x[a] = 0;
                    if (Error(x, c.Target) == 0 || !Solve(c, x, a).SequenceEqual(f))
                        throw new Exception("Paired recovery");
                }
                var pair = f.Concat(f).ToArray();
                pair[72] = 0;
                var (costs, ranks) = Evaluate(c, pair, 2, 24, 0, 9);
                if (costs[0] != 0 || costs[1] != 0 || costs[3] <= 0 || costs[4] != 0 ||
                   !ranks.SequenceEqual(new[] { 768, 768, 768, 768, 768, 768, 0, 0 }) || !pair[..72].SequenceEqual(f))
                    throw new Exception("Paired controls");
                var shortOne = f[..69];
                if (Error(shortOne, c.Target) == 0 || Evaluate(c, shortOne, 1, 23, 0, 1).ranks.Take(3).Any(v => v % 32 == 0))
                    throw new Exception("Paired negative control");
            }
            var plan = new CorePlan();
            var arm = plan.Arms[5];
            for (int j = 0; j < 16; j++)
                Round(ref plan, ref arm, 65);
            Validate(System.Text.Json.JsonSerializer.Deserialize<CoupledRun>(System.Text.Json.JsonSerializer.Serialize(plan.Coupled))!);
        }
    }
}
