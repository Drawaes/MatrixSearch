using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "section_scan")]
    private static unsafe partial int SectionScan(uint* projection, uint* codes, int count, int batches, uint* dst, int stride);
    internal sealed record SectionStats(int Chart, int Kind, long Batches = 0, long Spaces = 0, long Lines = 0, long Novel = 0,
        long Covered = 0, long Modular = 0, long Lifted = 0, int Best = 17, int Surplus = -32, double Ms = 0, double KernelMs = 0);
    internal sealed record SectionCase(int Chart, int S, int Mask, uint[][] Pairs);
    internal sealed record SectionRun
    {
        public ParentRun Parents { get; init; } = new();
        public SectionStats[] Stats { get; init; } = Enumerable.Range(0, 16).Select(i => new SectionStats(i % 4, i / 4)).ToArray();
        public int Visits { get; init; }
        public SectionCase[] Open { get; init; } = [];
        public int[][] Solutions { get; init; } = [];
    }
    private static partial class Section
    {
        private static readonly int[][][] Circuits = [[[30, 249, 311, 334], [122, 203, 311, 334], [7, 272, 357, 380], [76, 226, 357, 380], [99, 249, 405, 428], [168, 203, 405, 428], [53, 272, 454, 479], [145, 226, 454, 479], [11, 81, 379, 503], [106, 176, 420, 503], [11, 81, 354, 526], [106, 176, 397, 526], [34, 128, 328, 549], [59, 153, 446, 549], [34, 128, 305, 572], [59, 153, 471, 572]], [[197, 266, 427, 501], [222, 241, 446, 501], [199, 264, 473, 524], [219, 244, 354, 524], [29, 248, 523, 541], [146, 227, 523, 541], [54, 273, 518, 544], [121, 202, 518, 544], [199, 264, 324, 551], [219, 244, 399, 551], [72, 227, 497, 564], [103, 248, 497, 564], [3, 273, 498, 567], [172, 202, 498, 567], [197, 266, 301, 574], [222, 241, 376, 574]], [[198, 264, 374, 501], [220, 241, 424, 501], [197, 267, 351, 524], [223, 242, 401, 524], [4, 273, 520, 541], [145, 202, 520, 541], [30, 248, 518, 546], [96, 227, 518, 546], [197, 267, 451, 551], [223, 242, 324, 551], [79, 273, 497, 564], [122, 202, 497, 564], [53, 248, 495, 571], [171, 227, 495, 571], [198, 264, 474, 574], [220, 241, 301, 574]], [[55, 249, 311, 334], [123, 203, 311, 334], [77, 272, 383, 406], [170, 226, 383, 406], [6, 272, 357, 452], [97, 226, 357, 452], [28, 249, 428, 477], [144, 203, 428, 477], [11, 105, 447, 503], [34, 152, 420, 503], [11, 105, 352, 526], [34, 152, 469, 526], [58, 128, 331, 549], [83, 177, 398, 549], [58, 128, 305, 572], [83, 177, 378, 572]]];
        private static uint Neg(uint x) => (x >> 16) | (x << 16);
        private static uint Plus(uint x, uint y) => (x & ~(y | Neg(y))) | (y & ~(x | Neg(x))) | Neg(x & y);
        private static uint Mul(uint x, uint y, int i) => (y >> i & 1) != 0 ? x : (y >> (16 + i) & 1) != 0 ? Neg(x) : 0;
        private static uint Dec(int code)
        {
            uint x = 0;
            for (int i = 0; code != 0; i++, code /= 3)
                if (code % 3 != 0)
                    x |= 1u << (code % 3 == 1 ? i : i + 16);
            return x;
        }
        private static uint[] Lines(int dim)
        {
            var a = new List<uint>();
            for (int p = 1; p < (int)Math.Pow(3, dim); p *= 3)
                for (int j = 0; j < p; j++)
                    a.Add((uint)(p + j));
            return a.ToArray();
        }
        private static readonly uint[] codes = Lines(12);
        private static uint[] Outer(uint a, uint b)
        {
            var row = new uint[15];
            for (int j = 0; j < 12; j++)
                row[j] = Mul(b, a, j);
            return row;
        }
        private static uint[]?[] Basis(IEnumerable<uint[]> matrices)
        {
            var piv = new uint[144][];
            int k = 0;
            foreach (var row in matrices)
            {
                var v = row.ToArray();
                v[12 + k / 16] = 1u << (k % 16);
                k++;
                if (!Insert(v, piv))
                    throw new Exception("dependent input");
            }
            return piv;
        }
        private static bool Insert(uint[] x, uint[]?[] piv)
        {
            for (int i = 0; i < 12; i++)
                while (x[i] != 0)
                {
                    int j = BitOperations.TrailingZeroCount(x[i] | (x[i] >> 16));
                    int p = 12 * i + j;
                    bool pos = (x[i] >> j & 1) != 0;
                    if (piv[p] is not { } row)
                    {
                        if (!pos)
                            for (int h = i; h < 15; h++)
                                x[h] = Neg(x[h]);
                        piv[p] = x;
                        return true;
                    }
                    for (int h = i; h < 15; h++)
                        x[h] = Plus(x[h], pos ? Neg(row[h]) : row[h]);
                }
            return false;
        }
        private static uint[] Project(uint[]?[] piv, Random rng)
        {
            // 32 random linear forms vanishing on the input rows, in two groups of sixteen.
            uint[] result = new uint[288];
            for (int h = 0; h < 2; h++)
            {
                var r = new uint[144];
                for (int j = 143; j >= 0; j--)
                {
                    if (piv[j] is not { } v)
                    {
                        r[j] = Dec(rng.Next(43046721));
                        continue;
                    }
                    uint x = 0;
                    for (int k = j + 1; k < 144; k++)
                        x = Plus(x, Mul(r[k], v[k / 12], k % 12));
                    r[j] = Neg(x);
                }
                for (int k = 0; k < 144; k++)
                {
                    result[2 * k] |= (r[k] & 65535) << (16 * h);
                    result[2 * k + 1] |= (r[k] >> 16) << (16 * h);
                }
            }
            return result;
        }
        private static List<(uint b, uint c, uint lo, uint hi)> Close(uint[]?[] piv, IEnumerable<uint> selected)
        {
            var result = new List<(uint, uint, uint, uint)>();
            foreach (var code in selected)
            {
                uint b = Dec((int)code);
                var p = piv.ToArray();
                var nulls = new List<uint[]>();
                for (int k = 0; k < 12; k++)
                {
                    var v = Outer(b, 1u << k);
                    v[14] = 1u << k;
                    if (!Insert(v, p))
                        nulls.Add(v);
                }
                foreach (var id in Lines(nulls.Count))
                {
                    uint z = Dec((int)id), c = 0, x = 0, y = 0;
                    for (int i = 0; i < nulls.Count; i++)
                    {
                        c = Plus(c, Mul(nulls[i][14], z, i));
                        x = Plus(x, Mul(nulls[i][12], z, i));
                        y = Plus(y, Mul(nulls[i][13], z, i));
                    }
                    result.Add((b, c, Neg(x), Neg(y)));
                }
            }
            return result;
        }
        private static int R(IEnumerable<(uint b, uint c, uint lo, uint hi)> found)
        {
            uint[] u = new uint[32], v = new uint[32];
            int n = 0;
            foreach (var f in found)
            {
                uint x = f.lo, y = f.hi;
                while ((x | y) != 0)
                {
                    uint a = x != 0 ? x : y;
                    int p = BitOperations.TrailingZeroCount(a | (a >> 16));
                    bool pos = (a >> p & 1) != 0;
                    if (x == 0)
                        p += 16;
                    if ((u[p] | v[p]) == 0)
                    {
                        u[p] = pos ? x : Neg(x);
                        v[p] = pos ? y : Neg(y);
                        n++;
                        break;
                    }
                    x = Plus(x, pos ? Neg(u[p]) : u[p]);
                    y = Plus(y, pos ? Neg(v[p]) : v[p]);
                }
            }
            return n;
        }
        private static void Verify(uint[][] m, List<(uint b, uint c, uint lo, uint hi)> vals)
        {
            foreach (var e in vals)
            {
                var x = Outer(e.b, e.c);
                for (int i = 0; i < m.Length; i++)
                    for (int j = 0; j < 12; j++)
                        x[j] = Plus(x[j], Neg(Mul(m[i][j], i < 16 ? e.lo : e.hi, i % 16)));
                if (x.Take(12).Any(t => t != 0) || e.b == 0 || e.c == 0)
                    throw new Exception("reconstruct");
            }
        }

        private static unsafe List<(uint b, uint c, uint lo, uint hi)>[] Batch(uint[][][] sets, uint[] atlas, Random rng, out double gpu)
        {
            var piv = sets.Select(a => Basis(a)).ToArray();
            var q = piv.SelectMany(x => Project(x, rng)).ToArray();
            int stride = 513;
            uint[] result;
            int rc;
            var clock = System.Diagnostics.Stopwatch.StartNew();
            do
            {
                result = new uint[sets.Length * stride];
                fixed (uint* q0 = q, atlas0 = atlas, result0 = result)
                    rc = SectionScan(q0, atlas0, atlas.Length, sets.Length, result0, stride);
                if (rc != 0)
                    throw new Exception($"CUDA {rc}");
                if (Enumerable.Range(0, sets.Length).All(i => result[stride * i] < stride))
                    break;
                if (stride == atlas.Length + 1)
                    throw new Exception("impossible count");
                stride = atlas.Length + 1;
            } while (true);
            gpu = clock.Elapsed.TotalMilliseconds;
            var a = new List<(uint b, uint c, uint lo, uint hi)>[sets.Length];
            for (int i = 0; i < sets.Length; i++)
            {
                a[i] = Close(piv[i], result.AsSpan(i * stride + 1, (int)result[i * stride]).ToArray());
                Verify(sets[i], a[i]);
            }
            return a;
        }


        // Each of the first sixteen columns is a target slice combination.
        // Columns 16..23 select the original triple directions modulo the target.
        private static uint[][] Original(PairChart chart)
        {
            var f = chart.Products;
            var p = Enumerable.Range(0, 24).Select(i => Outer(f[3 * i + 1], f[3 * i + 2])).ToArray();
            var result = new List<uint[]>();
            foreach (var tri in chart.Triples)
            {
                int i = tri[0], j = tri[1], k = tri[2];
                uint x = f[3 * i], y = f[3 * j], z = f[3 * k];
                foreach (uint u in new[] { y, Neg(y) })
                    foreach (uint v in new[] { z, Neg(z) })
                        if (Plus(Plus(x, u), v) == 0)
                        {
                            result.Add(p[i].Zip(p[j], (a, b) => Plus(a, u == y ? Neg(b) : b)).ToArray());
                            result.Add(p[i].Zip(p[k], (a, b) => Plus(a, v == z ? Neg(b) : b)).ToArray());
                        }
            }
            if (result.Count != 16)
                throw new InvalidDataException("Expected eight independent planes");
            return result.Concat(chart.Triples.Select(t => p[t[0]])).ToArray();
        }

        private static uint[][] Draw(int chart, int kind, uint[] f, uint[][] basis, int s, Random rng)
        {
            var result = basis.ToList();
            var piv = Basis(basis);
            int used = 0;
            void Edge(int a, int b, bool polar = false)
            {
                if (result.Count >= 24 + s || a == b)
                    return;
                uint x = f[3 * a + 1], y = f[3 * b + 2];
                if (polar)
                {
                    x = Plus(x, rng.Next(2) == 0 ? f[3 * b + 1] : Neg(f[3 * b + 1]));
                    y = Plus(y, rng.Next(2) == 0 ? f[3 * a + 2] : Neg(f[3 * a + 2]));
                }
                var h = Outer(x, y);
                if (Insert(h.ToArray(), piv))
                {
                    used |= 1 << a | 1 << b;
                    result.Add(h);
                }
            }
            if (kind != 0)
            {
                var circuits = Circuits[chart];
                int first = rng.Next(circuits.Length);
                foreach (int e in circuits[first])
                    Edge(e / 24, e % 24);
                if (kind == 2 || kind == 3 && rng.Next(2) == 0)
                {
                    var second = circuits[(first + rng.Next(1, circuits.Length)) % circuits.Length].ToArray();
                    rng.Shuffle(second);
                    foreach (int e in second)
                        Edge(e / 24, e % 24, kind == 3 && rng.Next(4) == 0);
                }
            }
            for (int h = 0; result.Count < 24 + s && h < 60; h++)
            {
                int[] ids = Enumerable.Range(0, 24).Where(i => h >= 20 || (used >> i & 1) == 0).ToArray();
                if (ids.Length < 2)
                {
                    used = 0;
                    continue;
                }
                rng.Shuffle(ids);
                if (kind == 1 && h == 0)
                {
                    var order = new int[24];
                    foreach (var tri in Coupled.Charts.Value[chart].Triples)
                        foreach (int i in tri)
                            order[i] = tri.Count(k => (used >> k & 1) != 0);
                    ids = ids.OrderByDescending(i => order[i]).ToArray();
                }
                Edge(ids[0], ids[1], kind == 3 && h < 12);
            }
            if (result.Count != 24 + s)
                throw new InvalidDataException("Unable to extend the column space");
            return result.ToArray();
        }

        private static int RankTarget(List<(uint b, uint c, uint lo, uint hi)> vals)
            => R(vals.Concat(Enumerable.Range(0, 16).Select(h => (0u, 0u, 1u << h, 0u))));

        private static int[]? Recover(PairChart chart, List<(uint b, uint c, uint lo, uint hi)> vals, Random rng)
        {
            // Any 23 independent pairs whose span contains the target can
            // be completed by solving for all sixteen A coordinates together.
            var available = vals.ToArray();
            for (int attempt = 0; attempt < 32; attempt++)
            {
                if (attempt > 0)
                    rng.Shuffle(available);
                var subset = new List<(uint b, uint c, uint lo, uint hi)>();
                foreach (var v in available)
                {
                    subset.Add(v);
                    if (R(subset) != subset.Count)
                        subset.RemoveAt(subset.Count - 1);
                    if (subset.Count == 23)
                        break;
                }
                if (subset.Count != 23 || RankTarget(subset) != 23)
                    continue;
                var sample = subset.SelectMany(v => new[] { 0u, v.b, v.c }).ToArray();
                int[] point = Coupled.Expand(chart, Coupled.Solve(chart, sample, 0));
                if (!HasProducts(point))
                    point = FillProducts(point, 3);
                if (FieldResidual(point, 3).Any(v => v != 0))
                    throw new InvalidDataException("Invalid exact section");
                return point;
            }
            return null;
        }

        public static int[]? Round(ref CorePlan plan, ref CoreArm arm, int count)
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();
            var run = plan.Sections;
            int slot = run.Visits % 16;
            var stats = run.Stats.ToArray();
            var t = stats[slot];
            var chart = Coupled.Charts.Value[t.Chart];
            int n = Math.Min(count, 24), s = 4 + (int)(t.Batches % 4);
            var basis = Original(chart);
            var rng = new Random(unchecked(5053 * t.Chart + 104729 * (int)t.Batches + 9391 * t.Kind + 47));
            var sets = Enumerable.Range(0, n).Select(j => Draw(t.Chart, t.Kind, chart.Products, basis, s, rng)).ToArray();
            var samples = Batch(sets, codes, rng, out double gpu);
            int[]? proof = null;
            int min = t.Best, surplus = t.Surplus;
            long novel = 0, cover = 0, lines = 0;
            var masks = Enumerable.Range(0, 256).Where(x => int.PopCount(x) == 7 - s).ToArray();
            for (int k = 0; k < n; k++)
            {
                var vals = samples[k];
                var fresh = vals.Where(q => (q.hi & 0xff00ff00u) != 0).ToArray();
                if (vals.Count - fresh.Length != 24)
                    throw new InvalidDataException("Missing original line");
                lines += fresh.Length;
                int rank = R(fresh);
                surplus = Math.Max(surplus, rank - 3 * s - 2);
                if (rank < 3 * s + 2)
                    continue;
                novel++;
                foreach (int mask in masks)
                {
                    var possible = vals.Where(q => (q.hi & 0xff00ff00u) != 0 || (q.hi & (uint)(mask | (mask << 16))) != 0).ToList();
                    int r = R(possible);
                    if (r < 23)
                        continue;
                    int gap = RankTarget(possible) - r;
                    min = Math.Min(min, gap);
                    if (gap != 0)
                        continue;
                    cover++;
                    var point = Recover(chart, possible, rng);
                    if (point == null)
                    {
                        if (run.Open.Length < 16)
                            run = run with { Open = [.. run.Open, new SectionCase(t.Chart, s, mask, sets[k])] };
                        continue;
                    }
                    if (run.Solutions.Any(old => old.SequenceEqual(point)))
                        continue;
                    run = run with { Solutions = [.. run.Solutions, point] };
                    var lift = LiftField(point, 3, out _);
                    t = t with { Modular = t.Modular + 1, Lifted = t.Lifted + (lift == null ? 0 : 1) };
                    proof ??= lift;
                }
            }
            stats[slot] = t with
            {
                Batches = t.Batches + 1,
                Spaces = t.Spaces + n,
                Lines = t.Lines + lines,
                Novel = t.Novel + novel,
                Covered = t.Covered + cover,
                Best = min,
                Surplus = surplus,
                Ms = t.Ms + timer.Elapsed.TotalMilliseconds,
                KernelMs = t.KernelMs + gpu
            };
            plan = plan with { Sections = run with { Stats = stats, Visits = run.Visits + 1 } };
            arm = arm with { Starts = arm.Starts + n };
            return proof;
        }

        public static bool Due(SectionRun run, double elapsed)
        {
            double ms = run.Stats.Sum(t => t.Ms);
            double share = ms < 60000 ? .20 : run.Stats.Any(t => t.Covered > 0) ? .30 : run.Stats.Any(t => t.Best < 2) ? .10 : .03;
            return ms < elapsed * share;
        }
        public static void Validate(SectionRun run)
        {
            ValidateParents(run.Parents);
            if (run.Stats.Length != 16 || run.Visits != run.Stats.Sum(x => x.Batches) || run.Open.Length > 16 ||
               run.Open.Any(x => (uint)x.Chart >= 4 || x.S is < 4 or > 8 || (uint)x.Mask > 255 || x.Pairs.Length != 24 + x.S || x.Pairs.Any(v => v.Length != 15)) ||
               run.Solutions.Any(point => point.Length != 2256 || point.Any(x => (uint)x >= 3) || !HasProducts(point) || FieldResidual(point, 3).Any(x => x != 0)) ||
               run.Stats.Where((t, i) => t.Chart != i % 4 || t.Kind != i / 4 || t.Batches < 0 || t.Novel > t.Spaces || t.Spaces < t.Batches || t.Best is < 0 or > 17 ||
                   !double.IsFinite(t.Ms + t.KernelMs) || t.Ms < t.KernelMs || t.KernelMs < 0 || t.Modular < t.Lifted).Any())
                throw new InvalidDataException("Section checkpoint");
        }
        public static void Test()
        {
            TestParents();
            var rng = new Random(74);
            foreach (var chart in Coupled.Charts.Value)
            {
                var original = Original(chart);
                var small = original.Take(23).ToArray();
                var v = Batch([original, small], codes, rng, out _);
                if (R(v[0]) != 24 || v[0].Count != 24 || R(v[1]) != 21 || v[1].Count != 21)
                    throw new Exception("Section control");
                var piv = Basis(small);
                for (int k = 0; k < 16; k++)
                {
                    var test = new uint[15];
                    for (int j = 0; j < 12; j++)
                        test[j] = chart.Packed[(j % 8) * 32 + j / 8 * 16 + k];
                    if (Insert(test, piv.ToArray()))
                        throw new Exception("Missing target slice");
                }
            }
            var planted = Enumerable.Range(0, 23).Select(i => Outer(1u << (i / 12), 1u << (i % 12))).ToArray();
            if (R(Batch([planted], codes, rng, out _)[0]) != 23)
                throw new Exception("Planted basis");
        }
    }
}
