using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_comm3")]
    private static unsafe partial int CommKernel(int* rows, int* dirs, byte* result, int m, int n);

    private static partial class Pencils
    {
        static int[][] PolarSlices(int[] tensor, int axis)
        {
            var slices = new int[8][];
            for (int i = 0; i < 8; i++)
            {
                var rows = slices[i] = new int[8];
                for (int j = 0; j < 8; j++)
                    for (int k = 0; k < 8; k++)
                    {
                        int x = tensor[axis == 0 ? 64 * i + 8 * j + k : axis == 1 ? 64 * k + 8 * i + j : 64 * j + 8 * k + i];
                        if (x > 0)
                            rows[j] |= 1 << (k + 8 * (x - 1));
                    }
            }
            return slices;
        }

        static int[] PolarSlice(int[][] slices, int r)
        {
            var acc = new int[8];
            for (int i = 0; i < 8; i++)
            {
                int a = At(r, i);
                if (a == 0)
                    continue;
                for (int j = 0; j < 8; j++)
                    acc[j] = Plus(acc[j], a == 1 ? slices[i][j] : Neg(slices[i][j]));
            }
            return acc;
        }

        // If r kills the seven hidden products and M(r) is invertible,
        // p' (M_i M(r)^-1 M_j - M_j M(r)^-1 M_i) q vanishes whenever
        // p and q kill their hidden legs. Omit one slice using linearity.
        static int[]? PolarRows(int[][] slices, int r)
        {
            var m = PolarSlice(slices, r);
            if (Reduce(m, new int[8]) != 8)
                return null;
            var inv = Transpose(Inverse(m));
            int skip = Array.FindIndex(unit, x => Dot(x, r) != 0);
            var a = slices.Where((_, i) => i != skip).ToArray();
            var b = a.Select(s => s.Select(x => Mul(x, inv)).ToArray()).ToArray();
            var rows = new int[168];
            int n = 0;
            for (int i = 0; i < 7; i++)
                for (int j = 0; j < i; j++)
                    for (int k = 0; k < 8; k++)
                        rows[n++] = Plus(Mul(b[i][k], a[j]), Neg(Mul(b[j][k], a[i])));
            return rows;
        }

        static unsafe byte[] PolarCheck(int[] data, int[] dirs)
        {
            int n = dirs.Length, m = data.Length / 168;
            if (data.Length != m * 168)
                throw new ArgumentException("Bad commutator shape");
            var result = new byte[m * n];
            if (m == 0)
                return result;
            fixed (int* a = data, b = dirs)
            fixed (byte* c = result)
                if (CommKernel(a, b, c, m, n) != 0)
                    throw new InvalidOperationException("CUDA commutator test");
            return result;
        }
        static int[] PolarImages(ReadOnlySpan<int> data, int q)
        {
            int[] v = new int[21];
            for (int i = 0; i < 168; i++)
            {
                int x = Dot(data[i], q);
                if (x != 0)
                    v[i / 8] |= 1 << ((i % 8) + 8 * (x - 1));
            }
            return v;
        }
        // If all three polar matrices are invertible, M_q^-T and M_p^-1
        // map the visible leg pairs to proportional vectors. The alternating
        // images then come only from seven hidden products. In dimension
        // seven their span must have a basis of decomposable bivectors.
        static int SkewDimension(int[][] s, int[] mp, int[] mq, int r, List<PlanePair>? pairs = null, int[]? leftMap = null, int[]? rightMap = null)
        {
            var left = leftMap ?? Inverse(mq);
            var right = rightMap ?? Inverse(mp);
            int skip = Array.FindIndex(unit, x => Dot(x, r) != 0);
            var skew = s.Where((_, i) => i != skip).Select(m =>
            {
                var a = left.Select(row => Mul(Mul(row, m), right)).ToArray();
                return Transpose(a).Select((v, i) => Plus(a[i], Neg(v))).ToArray();
            }).ToArray();
            var basis = new int[28];
            int cnt = 0;
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < i; j++)
                    basis[cnt++] = Encode(skew.Select(m => At(m[i], j)).ToArray());
            if (Reduce(basis, new int[8]) != 7)
                return -1;
            var rows = new int[8];
            var piv = new int[8];
            var lines = new List<int>();
            foreach (int t in points)
            {
                if ((t & 32896) != 0)
                    continue;
                Array.Clear(rows);
                for (int i = 0; i < 7; i++)
                    if (At(t, i) != 0)
                        for (int j = 0; j < 8; j++)
                            rows[j] = Plus(rows[j], At(t, i) == 1 ? skew[i][j] : Neg(skew[i][j]));
                if (Reduce(rows, piv) != 2)
                    continue;
                lines.Add(t);
                if (pairs == null)
                    continue;
                int[] plane = piv.Where(x => x != 0).ToArray();
                int[] lines4 = [plane[0], plane[1], Plus(plane[0], plane[1]), Plus(plane[0], Neg(plane[1]))];
                int dir = 0;
                for (int k = 0; k < 7; k++)
                    dir = Plus(dir, Scaled(unit[k >= skip ? k + 1 : k], At(t, k)));
                var mt = Transpose(mp);
                foreach (int u in lines4)
                    foreach (int v in lines4)
                        if (u != v)
                        {
                            int x = Mul(u, mq), y = Mul(v, mt);
                            int scale = 0;
                            for (int k = 0; k < 8 && scale == 0; k++)
                                for (int j = 0; j < 8 && scale == 0; j++)
                                    scale = Mod((At(u, k) * At(v, j) - At(v, k) * At(u, j)) * At(rows[k], j), 3);
                            if (scale == 0)
                                throw new Exception("Wedge mismatch");
                            if (x != Normalize(x))
                                scale = 3 - scale;
                            if (y != Normalize(y))
                                scale = 3 - scale;
                            pairs.Add(new(Normalize(x), Normalize(y), dir, scale));
                        }
            }
            return Reduce(lines.ToArray(), piv);
        }

        private sealed record PlanePair(int X, int Y, int Direction, int Scale);
        static int CompatibleHidden(int[] tensor, int[] dirs)
        {
            var slices = Enumerable.Range(0, 3).Select(i => PolarSlices(tensor, i)).ToArray();
            var m = slices.Select((s, i) => PolarSlice(s, dirs[i])).ToArray();
            var edges = new List<PlanePair>[3];
            for (int i = 0; i < 3; i++)
            {
                edges[i] = [];
                int d = SkewDimension(slices[i], m[(i + 1) % 3], m[(i + 2) % 3], dirs[i], edges[i]);
                if (d < 0)
                    return -1;
                if (d < 7)
                    return 0;
            }
            var bc = edges[0].ToLookup(v => v.X);
            var ca = edges[1].ToLookup(v => (v.X, v.Y));
            var hits = new List<(int[] Legs, int[] Dual)>();
            foreach (var e in edges[2])
                foreach (var f in bc[e.Y])
                    foreach (var g in ca[(f.Y, e.X)])
                    {
                        int a = Dot(e.Direction, f.Y), b = Dot(f.Direction, e.X), c = Dot(g.Direction, e.Y);
                        if (a == 0 || e.Scale * a % 3 != f.Scale * b % 3 || e.Scale * a % 3 != g.Scale * c % 3)
                            continue;
                        hits.Add(([e.X, e.Y, f.Y], [f.Direction, g.Direction, e.Direction]));
                    }
            // The chosen seven products have dual contraction bases on all
            // three axes. Directions for one product must kill all six others.
            bool Compatible(int i, int j)
            {
                for (int a = 0; a < 3; a++)
                    if (Dot(hits[i].Legs[a], hits[j].Dual[a]) != 0 ||
                        Dot(hits[j].Legs[a], hits[i].Dual[a]) != 0)
                        return false;
                return true;
            }
            int budget = 100000;
            bool Find(int[] ids, int k)
            {
                if (ids.Length < k)
                    return false;
                if (k <= 1 || --budget <= 0)
                    return true;
                for (int j = 0; j <= ids.Length - k; j++)
                {
                    var next = ids.Skip(j + 1).Where(x => Compatible(x, ids[j])).ToArray();
                    if (Find(next, k - 1))
                        return true;
                }
                return false;
            }
            bool pass = Find(Enumerable.Range(0, hits.Count).ToArray(), 7);
            return budget <= 0 ? -2 : pass ? hits.Count : 0;
        }

        public static void TestPolar()
        {
            var rng = new Random(1331);
            var data = new List<int>();
            for (int h = 0; h < 120; h++)
            {
                int[] tensor = new int[512];
                for (int t = 0; t < 8; t++)
                    tensor[73 * t] = 1;
                int[] Leg()
                {
                    int[] x = Enumerable.Range(0, 7).Select(_ => rng.Next(3)).ToArray();
                    return [.. x, Mod(-x.Sum(), 3)];
                }
                for (int t = 0; t < 7; t++)
                {
                    var a = Leg();
                    var b = Leg();
                    var c = Leg();
                    if (a.Sum() * b.Sum() * c.Sum() == 0)
                    {
                        t--;
                        continue;
                    }
                    for (int k = 0; k < 512; k++)
                        tensor[k] = (tensor[k] + a[k >> 6] * b[k >> 3 & 7] * c[k & 7]) % 3;
                }
                var rows = PolarRows(PolarSlices(tensor, h % 3), 255)!;
                if (PolarImages(rows, 255).Any(x => Dot(x, 255) != 0))
                    throw new Exception("Lost triple annihilator");
                if (SkewDimension(PolarSlices(tensor, h % 3), PolarSlice(PolarSlices(tensor, (h + 1) % 3), 255),
                   PolarSlice(PolarSlices(tensor, (h + 2) % 3), 255), 255) is >= 0 and < 7)
                    throw new Exception("Lost hidden skew basis");
                if (CompatibleHidden(tensor, [255, 255, 255]) == 0)
                    throw new Exception("Lost planted compatibility");
                // Independent shears change each polar matrix and dual chart.
                int[] dirs = [255, 255, 255];
                for (int op = 0; op < 48; op++)
                {
                    int axis = op % 3, i = rng.Next(8), j = (i + rng.Next(1, 8)) % 8;
                    int stride = 64 >> (axis * 3), v = rng.Next(1, 3);
                    for (int k = 0; k < 512; k++)
                        if (k / stride % 8 == i)
                            tensor[k] = (tensor[k] + v * tensor[k + (j - i) * stride]) % 3;
                    dirs[axis] = Plus(dirs[axis], Scaled(unit[j], Mod(-v * At(dirs[axis], i), 3)));
                }
                if (CompatibleHidden(tensor, dirs) == 0)
                    throw new Exception("Lost transformed hidden terms");
                data.AddRange(rows);
            }
            var plant = PolarCheck(data.ToArray(), [255]);
            if (plant.Any(x => x >= 8))
                throw new Exception("CUDA lost planted triple");
            var intersection = new HashSet<(int, int, int)>();
            for (int axis = 0; axis < 3; axis++)
            {
                var timer = System.Diagnostics.Stopwatch.StartNew();
                var tensor = FieldTarget(3);
                var s = PolarSlices(tensor, axis);
                data.Clear();
                var rs = new List<int>();
                foreach (int r in points)
                    if (PolarRows(s, r) is { } rows)
                    {
                        data.AddRange(rows);
                        rs.Add(r);
                    }
                int[] packed = data.ToArray();
                var ranks = PolarCheck(packed, points);
                int checkedCount = 0;
                for (int i = 0; i < ranks.Length; i += 997)
                {
                    int[] v = PolarImages(packed.AsSpan(i / 3280 * 168, 168), points[i % 3280]);
                    if (Reduce(v, new int[8]) != ranks[i])
                        throw new Exception("Bad commutator rank");
                    checkedCount++;
                }
                var alt = PolarSlices(tensor, (axis + 2) % 3);
                bool[] ok = points.Select(q => Reduce(PolarSlice(alt, q), new int[8]) == 8).ToArray();
                var third = PolarSlices(tensor, (axis + 1) % 3);
                var valid = points.Where(p => Reduce(PolarSlice(third, p), new int[8]) == 8).ToHashSet();
                var histogram = new int[9];
                var kept = new HashSet<(int, int, int)>();
                int good = 0, both = 0, all = 0, low = 0, triples = 0;
                for (int i = 0; i < ranks.Length; i++)
                    if (ranks[i] < 8)
                    {
                        good++;
                        if (!ok[i % 3280])
                            continue;
                        both++;
                        var ker = Null(PolarImages(packed.AsSpan(i / 3280 * 168, 168), points[i % 3280]));
                        if (ker.Length > 1)
                            low++;
                        int accepted = 0;
                        foreach (int t in points)
                        {
                            if (((t | t >> 8) & 255) >= (1 << ker.Length))
                                continue;
                            int p = Normalize(Mul(t, ker));
                            if (valid.Contains(p))
                            {
                                accepted++;
                                int d = SkewDimension(s, PolarSlice(third, p), PolarSlice(alt, points[i % 3280]), rs[i / 3280]);
                                histogram[d + 1]++;
                                if (d < 0 || d == 7)
                                {
                                    int r = rs[i / 3280], q = points[i % 3280];
                                    kept.Add(axis == 0 ? (r, p, q) : axis == 1 ? (q, r, p) : (p, q, r));
                                }
                            }
                        }
                        if (accepted > 0)
                            all++;
                        triples += accepted;
                    }
                if (axis == 0)
                    intersection = kept;
                else
                    intersection.IntersectWith(kept);
                Console.WriteLine($"Triple axis {axis}, 120 planted retained, {ranks.Length / 3280} invertible, {ranks.Length} pairs, {good} survivors, {both} with second invertible, {low} high nullity, {all} with third, {triples} triples, skew (-1..7) {string.Join("/", histogram)}, {intersection.Count} shared, {checkedCount} CPU checks, {timer.ElapsedMilliseconds} ms.");
            }
            var outcomes = intersection.Select(t => CompatibleHidden(FieldTarget(3), [t.Item1, t.Item2, t.Item3])).ToArray();
            if (outcomes.Length != 64 || outcomes.Any(x => x != 0))
                throw new Exception("Unexpected fixed residual replay");
            Console.WriteLine("Triple compatibility " + string.Join(", ", outcomes.GroupBy(i => i).Select(g => $"{g.Key} => {g.Count()}")));
        }
    }
}
