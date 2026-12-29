using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "core_pencil")]
    private static unsafe partial int PencilKernel(int* input, int* directions, uint* output, int count);

    private static partial class Pencils
    {
        // Eight-lane ternary arithmetic. Each 8-vector is stored as disjoint
        // masks of ones (low byte) and twos (high byte).
        static int Neg(int x) => ((x & 255) << 8) | (x >> 8);
        static int Plus(int a, int b)
        {
            int u = a & 255, v = a >> 8, x = b & 255, y = b >> 8;
            int mask = ~(x | y), none = ~(u | v);
            return (u & mask) | (x & none) | (v & y) | (((v & mask) | (y & none) | (u & x)) << 8);
        }
        static int Normalize(int a) => ((a >> BitOperations.TrailingZeroCount((uint)((a & 255) | (a >> 8)))) & 1) != 0 ? a : Neg(a);
        static int Encode(int[] a) => a.Select((v, j) => v == 0 ? 0 : 1 << (j + 8 * (v - 1))).Sum();
        static int At(int v, int j) => ((v >> j) & 1) + 2 * ((v >> (j + 8)) & 1);
        static readonly int[] points = Enumerable.Range(1, 6560).Select(i =>
        {
            int[] x = new int[8];
            for (int j = 0; j < 8; j++, i /= 3)
                x[j] = i % 3;
            return Encode(x);
        }).Where(i => Normalize(i) == i).ToArray();

        static int Reduce(ReadOnlySpan<int> vectors, Span<int> piv)
        {
            piv.Clear();
            int rank = 0;
            foreach (int w in vectors)
            {
                int x = w;
                while (x != 0)
                {
                    int j = BitOperations.TrailingZeroCount((uint)((x & 255) | (x >> 8)));
                    if (piv[j] == 0)
                    {
                        piv[j] = Normalize(x);
                        rank++;
                        break;
                    }
                    x = Plus(x, At(x, j) == 2 ? piv[j] : Neg(piv[j]));
                }
            }
            return rank;
        }
        static int[] Null(int[] rows)
        {
            Span<int> piv = stackalloc int[8];
            int rank = Reduce(rows, piv);
            var ker = new int[8 - rank];
            int n = 0;
            for (int f = 0; f < 8; f++)
                if (piv[f] == 0)
                {
                    int v = 1 << f;
                    for (int j = 7; j >= 0; j--)
                        if (piv[j] != 0)
                        {
                            int q = 0;
                            for (int i = j + 1; i < 8; i++)
                                q += At(piv[j], i) * At(v, i);
                            int z = (3 - q % 3) % 3;
                            if (z != 0)
                                v |= 1 << (j + 8 * (z - 1));
                        }
                    ker[n++] = v;
                }
            return ker;
        }
        static int Mul(int v, int[] m)
        {
            int x = 0;
            for (int bits = (v & 255) | (v >> 8); bits != 0; bits &= bits - 1)
            {
                int j = BitOperations.TrailingZeroCount((uint)bits);
                x = Plus(x, (v & (1 << j)) != 0 ? m[j] : Neg(m[j]));
            }
            return x;
        }
        static int Dot(int u, int v) => (BitOperations.PopCount((uint)(u & v)) + 2 * BitOperations.PopCount((uint)(u & Neg(v)))) % 3;
        static readonly int[] unit = Enumerable.Range(0, 8).Select(i => 1 << i).ToArray();
        static int[] Transpose(int[] m) => Enumerable.Range(0, 8).Select(i => Encode(m.Select(row => At(row, i)).ToArray())).ToArray();
        static List<(int A, int B)> Check(int[][] m, int[] labels)
        {
            var masks = labels.Distinct().Select(t => Enumerable.Range(0, 8).Where(i => labels[i] == t).Sum(i => 1 << i) * 257).ToArray();
            Span<int> rows = stackalloc int[7], eq = stackalloc int[84], piv = stackalloc int[8], cols = stackalloc int[7], joined = stackalloc int[16];
            List<(int, int)> matches = [];
            foreach (int a in points)
            {
                for (int k = 0; k < 7; k++)
                    rows[k] = Mul(a, m[k]);
                int n = 0;
                bool ok = true;
                foreach (int mask in masks)
                {
                    if ((a & mask) == 0)
                    {
                        for (int k = 1; k < 7; k++)
                            if ((rows[k] & mask) != 0)
                                ok = false;
                        if (!ok)
                            break;
                        continue;
                    }
                    for (int k = 0; k < 7; k++)
                        for (int l = 0; l < k; l++)
                            eq[n++] = Plus(Mul(rows[k] & mask, m[l]), Neg(Mul(rows[l] & mask, m[k])));
                    if (n >= 8 && Reduce(eq[..n], piv) == 8)
                    {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                    continue;
                var ker = Null(eq[..n].ToArray());
                int count = 1;
                foreach (int _ in ker)
                    count *= 3;
                for (int code = 1; code < count; code++)
                {
                    int b = 0, q = code;
                    for (int j = 0; j < ker.Length; j++, q /= 3)
                        if (q % 3 != 0)
                            b = Plus(b, q % 3 == 1 ? ker[j] : Neg(ker[j]));
                    if (Normalize(b) != b)
                        continue;
                    for (int k = 0; k < 7; k++)
                    {
                        int z = 0;
                        for (int j = 0; j < 8; j++)
                        {
                            int r = Dot(m[k][j], b);
                            if (r > 0)
                                z |= 1 << (j + 8 * (r - 1));
                        }
                        cols[k] = z;
                    }
                    ok = true;
                    foreach (int mask in masks)
                    {
                        int width = 0;
                        for (int j = 0; j < 8; j++)
                            if ((mask & (1 << j)) != 0)
                            {
                                int x = 0, y = 0;
                                for (int k = 0; k < 7; k++)
                                {
                                    if ((b & mask) == 0 && (cols[k] & mask) != 0)
                                        ok = false;
                                    int r = At(rows[k], j), s = At(cols[k], j);
                                    if (r > 0)
                                        x |= 1 << (k + 8 * (r - 1));
                                    if (s > 0)
                                        y |= 1 << (k + 8 * (s - 1));
                                }
                                joined[2 * width] = x;
                                joined[2 * width + 1] = y;
                                width++;
                            }
                        if (!ok || Reduce(joined[..(2 * width)], piv) > width)
                        {
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        matches.Add((a, b));
                }
            }
            return matches;
        }
        // Normalize the two pencil slices so each visible block is the identity
        // on one chosen nonvanishing slice and zero on its own vanishing slice.
        static Chart Build(int[][] pencil, int[][] rest, int[] dirs, int axis)
        {
            var left = pencil.Select(m => Null(Transpose(m))).ToArray();
            int[] u = left.SelectMany(x => x).ToArray();
            var labels = Enumerable.Range(0, 4).SelectMany(i => Enumerable.Repeat(i, left[i].Length)).ToArray();
            if (u.Length != 8 || Reduce(u, new int[8]) != 8)
                throw new Exception("Invalid left basis");
            int[] v = new int[8];
            for (int i = 0; i < 8; i++)
            {
                var other = pencil[labels[i] == 0 ? 1 : 0];
                var ker = Null(pencil[labels[i]].Concat(u.Where((x, j) => j != i).Select(x => Mul(x, other))).ToArray());
                if (ker.Length != 1)
                    throw new Exception("Invalid right basis");
                int z = Dot(Mul(u[i], other), ker[0]);
                if (z == 0)
                    throw new Exception("Singular pairing");
                v[i] = z == 1 ? ker[0] : Neg(ker[0]);
            }
            int[] Transform(int[] m) => u.Select(x => Mul(Mul(x, m), Transpose(v))).ToArray();
            foreach (var p in pencil)
                if (Transform(p).Where((x, i) => (x & ~(257 << i)) != 0).Any())
                    throw new Exception("Off diagonal");
            var m = new[] { unit }.Concat(rest.Select(Transform)).ToArray();
            return new(axis, Inverse(dirs), Inverse(u), Inverse(v), labels, Transform(pencil[0]), Transform(pencil[1]), m, Check(m, labels));
        }

        static int[] Inverse(int[] rows)
        {
            // Row i is the preimage of the i-th coordinate vector.
            return unit.Select((_, i) =>
            {
                int z = Null(rows.Where((_, j) => j != i).ToArray()).Single();
                return Dot(z, rows[i]) == 1 ? z : Neg(z);
            }).ToArray();
        }

        sealed record Chart(int Axis, int[] X, int[] Y, int[] Z, int[] Labels, int[] First, int[] Second,
            int[][] Slices, List<(int A, int B)> Matches);

        static Chart Load(string line)
        {
            var cells = line.Split(',');
            int h = int.Parse(cells[0]);
            var tensor = FieldTarget(3);
            int[] Slice(int v)
            {
                var x = new int[8, 8];
                for (int i = 0; i < 8; i++)
                    for (int j = 0; j < 8; j++)
                        for (int k = 0; k < 8; k++)
                            x[j, k] += At(v, i) * tensor[h == 0 ? 64 * i + 8 * j + k : h == 1 ? 64 * k + 8 * i + j : 64 * j + 8 * k + i];
                return Enumerable.Range(0, 8).Select(i => Encode(Enumerable.Range(0, 8).Select(j => x[i, j] % 3).ToArray())).ToArray();
            }
            int Parse(string v) => Encode(v.Select(x => x - '0').ToArray());
            int a = Parse(cells[1]), b = Parse(cells[2]);
            int[] piv = new int[8];
            Reduce([a, b], piv);
            int[] dirs = [a, b, .. unit.Where((_, i) => piv[i] == 0)];
            return Build([Slice(a), Slice(b), Slice(Plus(a, b)), Slice(Plus(a, Neg(b)))],
                dirs.Skip(2).Select(Slice).ToArray(), dirs, h);
        }

        static Lazy<Chart>[] ReadCharts()
        {
            using var file = SolverTables.Embedded("RankPencils.csv");
            using var reader = new StreamReader(file);
            var lines = reader.ReadToEnd().Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries).Skip(1).ToArray();
            if (lines.Length != 1357 || lines.Distinct().Count() != lines.Length)
                throw new InvalidDataException("Bad pencil census");
            new Random(71953).Shuffle(lines);
            return lines.Select(s => new Lazy<Chart>(() => Load(s))).ToArray();
        }
        static readonly Lazy<Chart>[] charts = ReadCharts();

        readonly record struct Term(int V, int W, int Lambda, bool Free);

        // In each block choose mutually dual columns V and rows W. Projecting
        // a^T S_k and S_k b onto the two vectors fixes the six coefficients
        // unless both projections of the annihilators vanish.
        static Term[][] Options(Chart c, (int A, int B) match)
        {
            var (a, b) = match;
            var r = c.Slices.Select(m => Mul(a, m)).ToArray();
            var s = c.Slices.Select(m => Mul(b, Transpose(m))).ToArray();
            List<Term[]> blocks = [];
            foreach (int label in c.Labels.Distinct())
            {
                int mask = unit.Where((_, i) => c.Labels[i] == label).Sum() * 257;
                int[] lines = points.Where(v => (v & mask) == v).ToArray();
                int i = Array.IndexOf(c.Labels, label);
                int lead = Encode([At(c.First[i], i), At(c.Second[i], i)]);
                List<Term> terms = [];
                foreach (int v in lines)
                    foreach (int dual in lines)
                    {
                        int t = Dot(v, dual);
                        if (t == 0)
                            continue;
                        int w = t == 1 ? dual : Neg(dual);
                        int x = Dot(a, v), y = Dot(b, w), lambda = lead;
                        bool ok = true;
                        for (int k = 1; k <= 6; k++)
                        {
                            int l = Dot(r[k], v), q = Dot(s[k], w);
                            int z = (x != 0 ? x * l : y * q) % 3;
                            if (l != x * z % 3 || q != y * z % 3)
                            {
                                ok = false;
                                break;
                            }
                            if (z != 0)
                                lambda |= 1 << (k + 1 + 8 * (z - 1));
                        }
                        if (ok)
                            terms.Add(new(v, w, lambda, x == 0 && y == 0));
                    }
                if (terms.Count < BitOperations.PopCount((uint)(mask & 255)))
                    return [];
                blocks.Add(terms.ToArray());
            }
            return blocks.ToArray();
        }

        static int[]? Recover(Chart c, Term[][] options, Random rng, (int A, int B) match = default, Screens? filters = null)
        {
            if (options.Length == 0)
                return null;
            Term[] basis = new Term[8];
            var groups = c.Labels.GroupBy(v => v).Select((g, i) => (Block: options[i], First: Array.IndexOf(c.Labels, g.Key), Size: g.Count()))
                .OrderByDescending(x => x.Size).ToArray();
            foreach (var (block, first, size) in groups)
            {
                rng.Shuffle(block);
                int n = first, target = first + size;
                int budget = 2048;
                bool Choose(int start)
                {
                    if (n == target)
                        return true;
                    for (int i = start; i <= block.Length - (target - n); i++)
                    {
                        if (--budget < 0)
                            return false;
                        var item = block[i];
                        bool ok = true;
                        for (int j = first; j < n; j++)
                            if (Dot(item.V, basis[j].W) != 0 || Dot(item.W, basis[j].V) != 0)
                            {
                                ok = false;
                                break;
                            }
                        if (!ok)
                            continue;
                        basis[n++] = item;
                        if (Choose(i + 1))
                            return true;
                        n--;
                    }
                    return false;
                }
                if (!Choose(0))
                    return null;
                if (filters != null && first == groups[0].First && !PartialPossible(c, match, basis, first, target, filters))
                    return [];
            }
            if (filters != null && !FamilyPossible(c, basis, filters, rng))
                return [];
            return Expose(c, basis, rng, filters);
        }

        static int[] Expose(Chart c, Term[] basis, Random? rng = null, Screens? filters = null)
        {
            int[] exposed = new int[192];
            for (int i = 0; i < 8; i++)
            {
                var t = basis[i];
                int lambda = t.Lambda;
                if (t.Free)
                    for (int j = 2; j < 8; j++)
                    {
                        int z = filters?.FreeValue is int value ? At(value, j - 2) : rng!.Next(3);
                        if (z != 0)
                            lambda |= 1 << (j + 8 * (z - 1));
                    }
                int x = Mul(lambda, c.X), y = Mul(t.V, c.Y), zeta = Mul(t.W, c.Z);
                for (int j = 0; j < 8; j++)
                {
                    exposed[24 * i + 8 * c.Axis + j] = At(x, j);
                    exposed[24 * i + 8 * ((c.Axis + 1) % 3) + j] = At(y, j);
                    exposed[24 * i + 8 * ((c.Axis + 2) % 3) + j] = At(zeta, j);
                }
            }
            return exposed;
        }

        static int[] Residual(int[] target, int[] f)
        {
            int[] residual = (int[])target.Clone();
            for (int n = 0; n < 512; n++)
            {
                for (int t = 0; t < f.Length; t += 24)
                    residual[n] -= f[t + n / 64] * f[t + 8 + n / 8 % 8] * f[t + 16 + n % 8];
                residual[n] = Mod(residual[n], 3);
            }
            return residual;
        }

        static int Cell(int h, int i, int j, int k) => h == 0 ? 64 * i + 8 * j + k : h == 1 ? 64 * k + 8 * i + j : 64 * j + 8 * k + i;

        static void Pack(int[] target, int h, Span<int> packed)
        {
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++)
                {
                    int row = 0;
                    for (int k = 0; k < 8; k++)
                    {
                        int z = target[Cell(h, i, j, k)];
                        if (z != 0)
                            row |= 1 << (k + 8 * (z - 1));
                    }
                    packed[i * 8 + j] = row;
                }
        }

        static unsafe uint[] Lines(int[] packed)
        {
            int count = packed.Length / 64;
            uint[] result = new uint[count * 104];
            fixed (int* x = packed, v = points)
            fixed (uint* y = result)
            {
                int rc = PencilKernel(x, v, y, count);
                if (rc != 0)
                    throw new InvalidOperationException($"CUDA pencil scan failed ({rc})");
            }
            return result;
        }

        // If one mode has unfolding rank seven, the seven pair products in any
        // minimal factorization must span exactly its slice space. At lower
        // unfolding ranks this construction is sufficient but not necessary.
        static int[]? CompleteSeven(int[] target, int axis, ReadOnlySpan<int> rows,
            ReadOnlySpan<uint> hits, out int rank)
        {
            var span = new PairSpan(3);
            int[] factors = new int[168];
            rank = 0;
            Span<int> slice = stackalloc int[8];
            for (int word = 0; word < hits.Length && rank < 7; word++)
                for (uint bits = hits[word]; bits != 0; bits &= bits - 1)
                {
                    int v = points[word * 32 + BitOperations.TrailingZeroCount(bits)];
                    slice.Clear();
                    for (int i = 0; i < 8; i++)
                    {
                        int a = At(v, i);
                        if (a == 0)
                            continue;
                        for (int j = 0; j < 8; j++)
                            slice[j] = Plus(slice[j], a == 1 ? rows[i * 8 + j] : Neg(rows[i * 8 + j]));
                    }
                    int w = 0;
                    foreach (int x in slice)
                        if (x != 0)
                        {
                            w = x;
                            break;
                        }
                    if (w == 0)
                        throw new InvalidOperationException("CUDA returned a zero line");
                    var matrix = new int[71];
                    for (int j = 0; j < 8; j++)
                    {
                        if (slice[j] != 0 && slice[j] != w && slice[j] != Neg(w))
                            throw new InvalidOperationException("Invalid CUDA line");
                        for (int k = 0; k < 8; k++)
                            matrix[8 * j + k] = At(slice[j], k);
                    }
                    matrix[64 + rank] = 1;
                    if (!span.Add(matrix))
                        continue;
                    for (int j = 0; j < 8; j++)
                    {
                        factors[rank * 24 + 8 * ((axis + 1) % 3) + j] = slice[j] == 0 ? 0 : slice[j] == w ? 1 : 2;
                        factors[rank * 24 + 8 * ((axis + 2) % 3) + j] = At(w, j);
                    }
                    if (++rank == 7)
                        break;
                }
            if (rank == 0)
                return null;
            for (int i = 0; i < 8; i++)
            {
                int[] row = new int[71];
                for (int j = 0; j < 64; j++)
                    row[j] = At(rows[8 * i + j / 8], j % 8);
                if (!span.Contains(row))
                    return null;
                for (int k = 0; k < rank; k++)
                    factors[24 * k + 8 * axis + i] = Mod(-row[64 + k], 3);
            }
            var answer = factors[..(rank * 24)];
            if (Residual(target, answer).Any(x => x != 0))
                throw new InvalidOperationException("Hidden reconstruction mismatch");
            return answer;
        }

        internal static int[]? Round(ref CorePlan plan, ref CoreArm arm, Random rng)
        {
            var stats = plan.Pencil ?? new();
            int cursor = stats.Cursor;
            var screens = new Screens();
            int pairs = 0, failed = 0, repeats = 0, seen = 0;
            // Retain fingerprints per pencil so other cases cannot evict
            // them before the cursor returns on the next pass.
            var recent = stats.Recent?.ToArray() ?? new ulong[charts.Length][];
            var batchKeys = new HashSet<ulong>();
            List<int[]> batch = [];
            var target = FieldTarget(3);
            var queue = Traverse(stats.Queue ?? new(), screens, batch);
            seen += batch.Count;
            var residuals = batch.Select(b => Residual(target, b)).ToList();
            for (int trial = 0; trial < 4; trial++)
            {
                int index = cursor;
                var c = charts[index].Value;
                var previous = recent[index] ?? [];
                List<ulong> fresh = [];
                cursor = (cursor + 1) % charts.Length;
                if (c.Matches.Count == 0)
                    throw new InvalidDataException("Inconsistent pencil census");
                int start = rng.Next(c.Matches.Count);
                for (int j = 0; j < Math.Min(2, c.Matches.Count); j++)
                {
                    pairs++;
                    var match = c.Matches[(start + j) % c.Matches.Count];
                    var options = Options(c, match);
                    // Retain a small unfiltered control sample.
                    bool control = j == 0;
                    var visible = Recover(c, options, rng, match, control ? null : screens);
                    if (visible is { Length: 0 })
                        continue;
                    if (control && visible != null)
                        screens.Controls++;
                    if (visible == null)
                    {
                        failed++;
                        continue;
                    }
                    seen++;
                    var residual = Residual(target, visible);
                    ulong key = 14695981039346656037UL;
                    foreach (int z in residual)
                        key = unchecked((key ^ (uint)z) * 1099511628211UL);
                    if (previous.Contains(key) || !batchKeys.Add(key))
                    {
                        repeats++;
                        continue;
                    }
                    fresh.Add(key);
                    batch.Add(visible);
                    residuals.Add(residual);
                }
                recent[index] = previous.Concat(fresh).TakeLast(96).ToArray();
            }
            int best = stats.Best, hits = 0, lifts = 0;
            int[]? proof = null;
            if (batch.Count != 0)
            {
                int[] packed = new int[batch.Count * 192];
                for (int i = 0; i < batch.Count * 3; i++)
                    Pack(residuals[i / 3], i % 3, packed.AsSpan(i * 64, 64));
                var masks = Lines(packed);
                for (int i = 0; i < batch.Count * 3; i++)
                {
                    var hidden = CompleteSeven(residuals[i / 3], i % 3, packed.AsSpan(i * 64, 64), masks.AsSpan(i * 104, 104), out int rank);
                    best = Math.Max(best, rank);
                    if (hidden == null)
                        continue;
                    hits++;
                    proof = TryCoreLift([.. batch[i / 3], .. hidden], 3, out _);
                    if (proof != null)
                    {
                        lifts++;
                        break;
                    }
                }
            }
            bool gain = best > stats.Best || hits > 0;
            arm = arm with
            {
                Starts = arm.Starts + batch.Count,
                Records = arm.Records + (gain ? 1 : 0),
                LastRecord = gain ? arm.Visits + 1 : arm.LastRecord
            };
            plan = plan with
            {
                Pencil = stats with
                {
                    Queue = queue,
                    Cursor = cursor,
                    Visits = stats.Visits + 4,
                    Matches = stats.Matches + pairs,
                    Failed = stats.Failed + failed,
                    Bases = stats.Bases + seen,
                    Repeats = stats.Repeats + repeats,
                    Best = best,
                    Directions = stats.Directions + 9840L * batch.Count,
                    Hits = stats.Hits + hits,
                    Lifts = stats.Lifts + lifts,
                    Partial = stats.Partial + screens.Partial,
                    Cached = stats.Cached + screens.Cached,
                    Pruned = stats.Pruned + screens.Pruned,
                    Full = stats.Full + screens.Full,
                    Rejected = stats.Rejected + screens.Rejected,
                    Controls = stats.Controls + screens.Controls,
                    Solved = stats.Solved + screens.Solved,
                    Recent = recent
                }
            };
            return proof;
        }

        internal static void Test()
        {
            // Plant a regular pencil with four repeated eigenspaces. Its seven
            // hidden terms have two zero pencil coordinates and independent
            // right and left factors. Include a nontrivial basis permutation.
            TestFilter();
            var rng = new Random(913);
            int recovered = 0;
            for (int trial = 0; trial < 12; trial++)
            {
                var order = Enumerable.Range(0, 8).ToArray();
                rng.Shuffle(order);
                int[] factors = new int[360];
                for (int t = 0; t < 15; t++)
                {
                    int off = t * 24;
                    if (t < 8)
                    {
                        factors[off] = t % 4 == 1 ? 0 : 1;
                        factors[off + 1] = new[] { 0, 1, 1, 2 }[t % 4];
                    }
                    for (int j = 2; j < 8; j++)
                        factors[off + j] = rng.Next(3);
                    factors[off + 2] = 1;
                    factors[off + 8 + (t < 8 ? t : t - 8)] = 1;
                    factors[off + 16 + order[t < 8 ? t : t - 8]] = 1;
                    if (t >= 8)
                    {
                        factors[off + 15] = 2;
                        factors[off + 16 + order[7]] = 2;
                    }
                }
                var target = Residual(new int[512], factors).Select(z => (3 - z) % 3).ToArray();
                int[] packed = new int[64];
                Pack(target, 0, packed);
                var rows = packed.Chunk(8).ToArray();
                var p = rows[0];
                var q = rows[1];
                var c = Build([p, q, p.Zip(q, Plus).ToArray(), p.Zip(q, (x, y) => Plus(x, Neg(y))).ToArray()], rows[2..], unit, 0);
                if (c.Matches.Count == 0)
                    throw new InvalidOperationException("Lost planted annihilators");
                var residual = Residual(target, factors[..192]);
                Pack(residual, 1, packed);
                var hidden = CompleteSeven(residual, 1, packed, Lines(packed), out int rank);
                if (rank != 7 || hidden == null || Residual(residual, hidden).Any(z => z != 0))
                    throw new InvalidOperationException("Lost seven terms");
                // Recover from the tensor alone, without supplying any factors
                // to the annihilator, dual basis or seven-product solver.
                foreach (var m in c.Matches.OrderByDescending(m => BitOperations.PopCount((uint)m.A) + BitOperations.PopCount((uint)m.B)).Take(64))
                {
                    var options = Options(c, m);
                    bool success = false;
                    for (int attempt = 0; attempt < 12; attempt++)
                    {
                        var f = Recover(c, options, rng, m, new Screens());
                        if (f == null)
                            break;
                        if (f.Length == 0)
                            continue;
                        var rem = Residual(target, f);
                        if (rem.Take(128).Any(z => z != 0))
                            throw new InvalidOperationException("Lost exposed pencil");
                        Pack(rem, 1, packed);
                        int[]? seven = CompleteSeven(rem, 1, packed, Lines(packed), out _);
                        if (seven == null)
                            continue;
                        if (Residual(target, [.. f, .. seven]).Any(x => x != 0))
                            throw new InvalidOperationException("Bad joint reconstruction");
                        recovered++;
                        success = true;
                        break;
                    }
                    if (success)
                        break;
                }
            }
            if (recovered != 12)
                throw new InvalidOperationException("Pencil recovery control failed");
            Console.WriteLine($"CUDA reconstructed seven hidden products and recovered bases on {recovered} planted pencils.");
        }
    }
    internal sealed record PencilStats(int Cursor = 0, long Visits = 0, long Matches = 0, long Failed = 0, long Bases = 0,
        long Repeats = 0, int Best = 0, long Directions = 0, long Hits = 0, long Lifts = 0, ulong[][]? Recent = null,
        long Partial = 0, long Cached = 0, long Pruned = 0, long Full = 0, long Rejected = 0, long Controls = 0, long Solved = 0, PencilQueue? Queue = null);
    internal static void TestStructural()
    {
        TestRepairRoute();
        Pencils.Test();
        Wide.Test();
        Pencils.TestDeficient();
        var state = new Progress { Core = new CorePlan() };
        for (int n = 0; n < 24; n++)
            RunCoreRound(state, 8 + n % 2, 331, n, 64);
        var plan = state.Core!;
        ValidateCore(plan);
        if (plan.Pencil!.Directions == 0 || plan.Wide!.Directions == 0)
            throw new InvalidOperationException("Inactive structural solver");
        var neutral = plan with { Credit = new double[24] };
        var credited = ChargeCore(neutral, 22, plan.Arms[22] with { Records = plan.Arms[22].Records + 1 }, 1);
        if (Math.Abs(CoreShares(credited).Sum() - 100) > 1e-8 || CoreShares(credited)[9] != 0 || CoreShares(credited)[22] <= CoreShares(neutral)[22] ||
            CoreShares(credited)[4] < 18 || CoreShares(neutral)[4] != 21 || CoreShares(credited)[8] != 0)
            throw new InvalidOperationException("Missing adaptive credit");
        Console.WriteLine($"Pencil directions {plan.Pencil.Directions}, best {plan.Pencil.Best}/7. Wide directions {plan.Wide.Directions}, best {plan.Wide.Best}/47.");
        TestCore();
        for (int n = 12; n < 340; n++)
            RunCoreRound(state, 8, 331, 1000 + n, 64);
        var checkedPlan = state.Core!;
        ValidateCore(checkedPlan);
        if (checkedPlan.Pencil!.Queue is not { Completed: > 0, Eliminated: > 0 } || checkedPlan.Pencil!.Cursor != 3 || checkedPlan.Pencil.Recent!.Any(x => x == null))
            throw new InvalidOperationException("Pencil traversal lost a case");
        Console.WriteLine($"Traversed 1,357 pencils. CUDA checked {checkedPlan.Pencil.Directions:N0} directions, best {checkedPlan.Pencil.Best}/7.");
    }
}
