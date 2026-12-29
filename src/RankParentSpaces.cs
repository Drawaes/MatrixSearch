using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

internal static partial class RankGpu
{
    internal sealed record ParentCell(int Chart, int Kind, long Batches = 0, long Draws = 0, long Archived = 0, long Repeats = 0, long Scanned = 0,
        long Eligible = 0, long Masks = 0, long Hyperplanes = 0, long Surviving = 0, long Unresolved = 0, long Modular = 0, long Lifts = 0,
        int Best = 17, int Missing = 40, double Ms = 0, double GpuMs = 0);
    internal sealed record ParentRun
    {
        public ParentCell[] Cells { get; init; } = Enumerable.Range(0, 16).Select(i => new ParentCell(i % 4, i / 4)).ToArray();
        public long Visits { get; init; }
        public double Origin { get; init; }
    }

    private static partial class Section
    {
        private static readonly List<int> Masks = Enumerable.Range(0, 256).Where(i => int.PopCount(i) <= 3).ToList();
        private static readonly uint[] Directions = Lines(8).Select(i => Dec((int)i) << 8).ToArray();
        private static readonly int[] Minimum = [1, 4, 13, 40];

        // A hash selects a short list of archived constructions. Check the complete reduced
        // basis before discarding a space, including when several entries share the hash.
        private sealed class Catalog
        {
            readonly int chart;
            readonly uint[][] edges, original;
            readonly uint[]?[] pivots;
            readonly int[][] five, six, wideFive, wideSix;
            readonly ulong[] index;
            readonly Quotient quotient;
            public Catalog(int c, BinaryReader file)
            {
                chart = c;
                var pair = Coupled.Charts.Value[c];
                var f = pair.Products;
                original = Original(pair);
                pivots = Basis(original);
                edges = Enumerable.Range(0, 576).Select(i => Outer(f[3 * (i / 24) + 1], f[3 * (i % 24) + 2])).ToArray();
                quotient = new Quotient(original);
                int[][] Read(int m) => Enumerable.Range(0, file.ReadInt32()).Select(_ => Enumerable.Range(0, m).Select(_ => (int)file.ReadUInt16()).ToArray()).ToArray();
                int[][] Wide(int[][] list) => list.Where(g => g.SelectMany(j => new[] { j / 24, j % 24 }).Distinct().Count() == g.Length * 2).ToArray();
                five = Read(5);
                six = Read(6);
                wideFive = Wide(five);
                wideSix = Wide(six);
                index = new ulong[file.ReadInt32()];
                file.BaseStream.ReadExactly(MemoryMarshal.AsBytes(index.AsSpan()));
                if (!BitConverter.IsLittleEndian)
                    BinaryPrimitives.ReverseEndianness(index, index);
                if (five.Length != 544 || six.Length != 1936 || wideFive.Length != 16 || wideSix.Length != 16 ||
                    index.Length != new[] { 161782, 162090, 161532, 161313 }[c])
                    throw new InvalidDataException("Parent catalog");
            }
            public string Key(uint[][] input) => quotient.Key(input.AsSpan(24));

            public uint[][] Rebuild(int ordinal)
            {
                int[] a, b;
                if (ordinal < 8704)
                {
                    a = Circuits[chart][ordinal / 544];
                    b = five[ordinal % 544];
                }
                else if (ordinal < 156944)
                {
                    int pos = ordinal - 8704;
                    int i = (int)((Math.Sqrt(1 + 8 * pos) - 1) * .5);
                    a = five[i];
                    b = five[pos - i * (i + 1) / 2];
                }
                else
                {
                    int pos = ordinal - 156944;
                    a = Circuits[chart][pos / 1936];
                    b = six[pos % 1936];
                }
                var p = pivots.ToArray();
                var cols = original.ToList();
                foreach (int k in a.Concat(b))
                    if (Insert(edges[k].ToArray(), p))
                        cols.Add(edges[k]);
                for (int h = 0; cols.Count < 32; h++)
                {
                    int k = (181 * h + 107) % 576;
                    if (Insert(edges[k].ToArray(), p))
                        cols.Add(edges[k]);
                }
                return cols.ToArray();
            }
            public bool Recorded(string key)
            {
                uint hash = BitConverter.ToUInt32(SHA256.HashData(MemoryMarshal.AsBytes(key.AsSpan())));
                int pos = Array.BinarySearch(index, (ulong)hash << 32);
                if (pos < 0)
                    pos = ~pos;
                for (; pos < index.Length && (index[pos] >> 32) == hash; pos++)
                    if (key == Key(Rebuild((int)(uint)index[pos])))
                        return true;
                return false;
            }
            public void Test()
            {
                foreach (int i in new[] { 0, 8703, 8704, 14157, 156943, 156944, 187919 })
                {
                    var set = Rebuild(i);
                    string key = Key(set);
                    if (!Recorded(key))
                        throw new Exception("Missing archived space");
                    Array.Reverse(set, 24, 8);
                    set[24] = set[24].Zip(set[27], Plus).Zip(set[2], Plus).ToArray();
                    if (Key(set) != key || quotient.Key(set.AsSpan(25)) == key)
                        throw new Exception("Quotient basis");
                }
                for (int i = 1; i < index.Length; i++)
                    if ((index[i - 1] >> 32) == (index[i] >> 32))
                    {
                        foreach (int j in new[] { i - 1, i })
                            if (!Recorded(Key(Rebuild((int)(uint)index[j]))))
                                throw new Exception("Catalog collision");
                    }
            }

            // Each draw derives from its ordinal, independently of the worker RNG and preceding draws.
            public uint[][] Next(int kind, long ordinal)
            {
                var rng = new Random(unchecked(2711371 + 10007 * chart + 179 * kind + 127217 * (int)ordinal));
                var cols = original.ToList();
                var p = pivots.ToArray();
                int used = 0;
                void Edge(int k, bool polar = false)
                {
                    int a = k / 24, b = k % 24;
                    if (a == b || cols.Count >= 32)
                        return;
                    var v = edges[k];
                    if (polar)
                    {
                        var f = Coupled.Charts.Value[chart].Products;
                        uint x = Plus(f[3 * a + 1], rng.Next(2) == 0 ? f[3 * b + 1] : Neg(f[3 * b + 1]));
                        uint y = Plus(f[3 * b + 2], rng.Next(2) == 0 ? f[3 * a + 2] : Neg(f[3 * a + 2]));
                        v = Outer(x, y);
                    }
                    if (Insert(v.ToArray(), p))
                    {
                        cols.Add(v);
                        used |= 1 << a | 1 << b;
                    }
                }
                var first = kind switch { 0 => Circuits[chart], 1 => wideFive, 2 => wideSix, _ => rng.Next(2) == 0 ? five : six };
                var second = kind switch { 0 or 1 => Circuits[chart], 2 => wideFive, _ => wideSix };
                int[] start = first[rng.Next(first.Length)];
                foreach (int k in start)
                    Edge(k);
                var finish = second[rng.Next(second.Length)];
                int best = -1;
                if (kind != 0)
                {
                    var tris = Coupled.Charts.Value[chart].Masks;
                    for (int j = 0; j < 12; j++)
                    {
                        var alt = second[rng.Next(second.Length)];
                        uint mask = (uint)used;
                        foreach (int e in alt)
                            mask |= 1u << (e / 24) | 1u << (e % 24);
                        int score = int.PopCount((int)mask) + 2 * tris.Count(t => (t & mask) == t);
                        if (score > best)
                        {
                            best = score;
                            finish = alt;
                        }
                    }
                }
                int[] order = finish.ToArray();
                rng.Shuffle(order);
                foreach (int e in order)
                    Edge(e, kind == 3 && rng.Next(2) == 0);
                for (int h = 0; cols.Count < 32 && h < 32; h++)
                {
                    int[] ids = Enumerable.Range(0, 24).Where(i => h > 6 || (used >> i & 1) == 0).ToArray();
                    if (ids.Length < 2)
                        continue;
                    rng.Shuffle(ids);
                    Edge(ids[0] * 24 + ids[1], kind == 3);
                }
                for (int k = 0; cols.Count < 32; k++)
                    Edge(k);
                return cols.ToArray();
            }
        }

        private static readonly Lazy<Catalog[]> Library = new(() =>
        {
            var bytes = SolverTables.ReadBytes("RankParents.bin", "C6C401D774F8001E99D057DD671E420D1439B883965E30D752FE74C6D973298E");
            using var reader = new BinaryReader(new MemoryStream(bytes, writable: false));
            return Enumerable.Range(0, 4).Select(c => new Catalog(c, reader)).ToArray();
        });
        private sealed class SeenParents
        {
            public readonly HashSet<string> Keys = new(StringComparer.Ordinal);
            public readonly long[] Counts = new long[4];
            public void Sync(ParentRun run, int c, Catalog lib)
            {
                if (Enumerable.Range(0, 4).Any(k => Counts[k] > run.Cells[c + 4 * k].Draws))
                {
                    Array.Clear(Counts);
                    Keys.Clear();
                }
                for (int k = 0; k < 4; k++)
                {
                    long n = run.Cells[c + 4 * k].Draws;
                    while (Counts[k] < n)
                        Keys.Add(lib.Key(lib.Next(k, Counts[k]++)));
                }
            }
        }
        [ThreadStatic] private static SeenParents[]? known;

        private static bool Allows(uint v, uint h) => (BitOperations.PopCount(v & h) + 2 * BitOperations.PopCount(v & Neg(h))) % 3 == 0;
        private static int[]? Inspect(PairChart chart, uint[][] input, List<(uint b, uint c, uint lo, uint hi)> vals,
            Random rng, ref ParentCell t, ref SectionRun sections)
        {
            var fresh = vals.Where(x => (x.hi & 0xff00ff00u) != 0).ToArray();
            if (vals.Count - fresh.Length != 24)
                throw new InvalidDataException("Missing original products");
            var raw = fresh.Select(v => Covers.Pack(v.lo, v.hi)).ToArray();
            int gap = RankTarget(fresh.ToList()) - R(fresh);
            if (gap < t.Best)
                t = t with { Best = gap };
            int[] eligible = new int[256];
            if (Covers.Feasible(raw, Masks, eligible) == 0)
                return null;
            var todo = Masks.Where(m => eligible[m] > 0).ToList();
            int[] passed = new int[256];
            ulong[] buf = new ulong[raw.Length];
            var masks = new List<uint>();
            int min = 23 - 3 * todo.Max(x => int.PopCount(x));
            foreach (uint h in Directions)
            {
                int n = 0;
                for (int j = 0; j < raw.Length; j++)
                    if (Allows(fresh[j].hi, h))
                        buf[n++] = raw[j];
                if (n < min)
                    continue;
                // Retain witnesses for recovery only after an entire mask passes the count bound.
                if (Covers.Feasible(buf.AsSpan(0, n), todo, passed) == 0)
                    continue;
                masks.Add(h);
            }
            int closest = todo.Min(m => Math.Max(0, Minimum[int.PopCount(m)] - passed[m]));
            t = t with
            {
                Eligible = t.Eligible + 1,
                Masks = t.Masks + todo.Count,
                Hyperplanes = t.Hyperplanes + masks.Count,
                Missing = Math.Min(t.Missing, closest)
            };
            if (closest != 0)
                return null;
            t = t with { Surviving = t.Surviving + 1 };
            foreach (int m in todo)
            {
                if (passed[m] < Minimum[int.PopCount(m)])
                    continue;
                foreach (var h in masks)
                {
                    var opts = vals.Where(v => (v.hi & 0xff00ff00u) != 0 ? Allows(v.hi, h) : (v.hi & (uint)(m | (m << 16))) != 0).ToList();
                    int r = R(opts);
                    if (r < 23 || RankTarget(opts) != r)
                        continue;
                    var point = Recover(chart, opts, rng);
                    if (point == null)
                        continue;
                    if (sections.Solutions.Any(v => v.SequenceEqual(point)))
                        return null;
                    sections = sections with { Solutions = [.. sections.Solutions, point] };
                    var lift = LiftField(point, 3, out _);
                    t = t with { Modular = t.Modular + 1, Lifts = t.Lifts + (lift == null ? 0 : 1) };
                    return lift;
                }
            }
            t = t with { Unresolved = t.Unresolved + 1 };
            if (sections.Open.Length < 16)
                sections = sections with
                {
                    Open = [..sections.Open,new SectionCase(t.Chart,8,
                todo.First(m=>passed[m]>=Minimum[int.PopCount(m)]),input)]
                };
            return null;
        }
        public static int[]? ParentRound(ref CorePlan plan, ref CoreArm arm)
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();
            var sections = plan.Sections;
            var run = sections.Parents;
            var cells = run.Cells.ToArray();
            int slot = (int)(run.Visits % 16);
            var t = cells[slot];
            var lib = Library.Value[t.Chart];
            known ??= Enumerable.Range(0, 4).Select(_ => new SeenParents()).ToArray();
            var seen = known[t.Chart];
            seen.Sync(run, t.Chart, lib);
            var todo = new List<uint[][]>();
            for (int j = 0; j < 40 && todo.Count < 16; j++)
            {
                var a = lib.Next(t.Kind, t.Draws);
                var key = lib.Key(a);
                t = t with { Draws = t.Draws + 1 };
                seen.Counts[t.Kind]++;
                if (!seen.Keys.Add(key))
                {
                    t = t with { Repeats = t.Repeats + 1 };
                    continue;
                }
                if (lib.Recorded(key))
                {
                    t = t with { Archived = t.Archived + 1 };
                    continue;
                }
                todo.Add(a);
            }
            int[]? hit = null;
            double gpu = 0;
            if (todo.Count > 0)
            {
                var rng = new Random(unchecked(292123 + (int)run.Visits * 180239));
                var groups = Batch(todo.ToArray(), codes, rng, out gpu);
                for (int j = 0; j < todo.Count; j++)
                {
                    var lift = Inspect(Coupled.Charts.Value[t.Chart], todo[j], groups[j], rng, ref t, ref sections);
                    hit ??= lift;
                }
            }
            cells[slot] = t with
            {
                Batches = t.Batches + 1,
                Scanned = t.Scanned + todo.Count,
                Ms = t.Ms + timer.Elapsed.TotalMilliseconds,
                GpuMs = t.GpuMs + gpu
            };
            run = run with { Cells = cells, Visits = run.Visits + 1, Origin = run.Visits > 0 ? run.Origin : arm.Ms };
            plan = plan with { Sections = sections with { Parents = run } };
            arm = arm with { Starts = arm.Starts + todo.Count };
            return hit;
        }
        public static bool ParentsDue(ParentRun run, double armMs)
        {
            if (run.Visits == 0)
                return true;
            double elapsed = Math.Max(0, armMs - run.Origin);
            double rate = run.Cells.Any(v => v.Modular > 0) ? .30 : run.Cells.Any(v => v.Surviving > 0) ? .12 : .024;
            return run.Cells.Sum(v => v.Ms) < .20 * Math.Min(elapsed, 225000) + rate * Math.Max(0, elapsed - 225000);
        }
        private static void ValidateParents(ParentRun run)
        {
            if (run.Cells.Length != 16 || run.Visits < 0 || run.Visits != run.Cells.Sum(t => t.Batches) ||
              run.Origin < 0 || !double.IsFinite(run.Origin) || run.Cells.Where((t, i) => t.Chart != i % 4 || t.Kind != i / 4 ||
                t.Draws != t.Archived + t.Repeats + t.Scanned || t.Draws < 0 || t.Archived < 0 || t.Repeats < 0 || t.Draws > 40 * t.Batches ||
                t.Scanned > 16 * t.Batches || t.Eligible > t.Scanned || t.Surviving > t.Eligible || t.Modular + t.Unresolved > t.Surviving ||
                t.Modular < t.Lifts || t.Ms < t.GpuMs || t.GpuMs < 0 || !double.IsFinite(t.Ms + t.GpuMs) ||
                t.Best is < 0 or > 17 || t.Missing is < 0 or > 40).Any())
                throw new InvalidDataException("Eight-dimensional scan");
        }
        private static void TestParents()
        {
            foreach (var lib in Library.Value)
                lib.Test();
            if (Directions.Length != 3280)
                throw new Exception("Hyperplane count");
            for (int k = 0; k <= 3; k++)
            {
                int s = 7 - k, m = (1 << k) - 1;
                var raw = new List<(uint lo, uint hi)>();
                for (int i = 0; i < s; i++)
                    raw.Add((0, 1u << (8 + i)));
                for (int j = 2 * k; j < 16; j++)
                    raw.Add((1u << j, 1u << (8 + j % s)));
                var pass = new int[256];
                var neg = new int[256];
                foreach (var h in Directions)
                {
                    var subset = raw.Where(x => Allows(x.hi, h)).Select(x => Covers.Pack(x.lo, x.hi)).ToArray();
                    Covers.Feasible(subset, [m], pass);
                    if (subset.Length > 0)
                        Covers.Feasible(subset.AsSpan(1), [m], neg);
                }
                if (pass[m] != Minimum[k] || neg[m] != 0)
                    throw new Exception("Parent mask corruption");
            }
            var prefix = new ParentRun();
            var t = prefix.Cells[0];
            prefix.Cells[0] = t with { Draws = 12 };
            var cache = new SeenParents();
            cache.Sync(prefix, 0, Library.Value[0]);
            if (!cache.Keys.Contains(Library.Value[0].Key(Library.Value[0].Next(0, 11))))
                throw new Exception("Replay lost a key");
            cache.Sync(new ParentRun(), 0, Library.Value[0]);
            if (cache.Keys.Count != 0)
                throw new Exception("Rollback retained a key");
        }
        private sealed class Quotient
        {
            private readonly (int p, uint[] row)[] space;
            private static uint Neg(uint x) => (x << 16) | (x >> 16);
            private static uint Plus(uint x, uint y) => (x & ~(y | Neg(y))) | (y & ~(x | Neg(x))) | Neg(x & y);
            private static void Reduce(uint[] x, int p, uint[] y)
            {
                int r = p / 12, c = p % 12;
                if ((x[r] & (0x10001u << c)) == 0)
                    return;
                if ((x[r] & (1u << c)) == 0)
                    for (int h = r; h < 12; h++)
                        x[h] = Plus(x[h], y[h]);
                else
                    for (int h = r; h < 12; h++)
                        x[h] = Plus(x[h], Neg(y[h]));
            }
            private static (int p, uint[] row)[] Echelon(ReadOnlySpan<uint[]> cols, (int p, uint[] row)[] prior)
            {
                var a = new (int p, uint[] row)[cols.Length];
                int n = 0;
                foreach (var v in cols)
                {
                    var x = v[..12];
                    foreach (var (p, row) in prior)
                        Reduce(x, p, row);
                    for (int i = 0; i < n; i++)
                        Reduce(x, a[i].p, a[i].row);
                    int k = 0;
                    while (k < 12 && x[k] == 0)
                        k++;
                    if (k == 12)
                        continue;
                    int j = BitOperations.TrailingZeroCount(x[k] | (x[k] >> 16));
                    if ((x[k] >> j & 1) == 0)
                        for (int i = k; i < 12; i++)
                            x[i] = Neg(x[i]);
                    int pivot = k * 12 + j;
                    for (int i = 0; i < n; i++)
                        Reduce(a[i].row, pivot, x);
                    int idx = n++;
                    while (idx > 0 && a[idx - 1].p > pivot)
                    {
                        a[idx] = a[idx - 1];
                        idx--;
                    }
                    a[idx] = (pivot, x);
                }
                return n == a.Length ? a : a[..n];
            }
            public Quotient(uint[][] basis)
            {
                space = Echelon(basis, []);
                if (space.Length != basis.Length)
                    throw new ArgumentException("Dependent base");
            }
            public string Key(ReadOnlySpan<uint[]> extra)
            {
                var spans = Echelon(extra, space);
                return string.Create(spans.Length * 24, spans, static (dst, a) =>
                {
                    int i = 0;
                    foreach (var (_, row) in a)
                    {
                        MemoryMarshal.Cast<uint, char>(row.AsSpan()).CopyTo(dst[i..]);
                        i += 24;
                    }
                });
            }
        }
        private static class Covers
        {
            public static ulong Pack(uint x, uint y) => (x & 65535ul) | ((y & 65535ul) << 16) | ((x & 0xffff0000ul) << 16) | ((y & 0xffff0000ul) << 32);
            private static ulong Neg(ulong x) => (x >> 32) | (x << 32);
            private static ulong Plus(ulong x, ulong y) => (x & ~(y | Neg(y))) | (y & ~(x | Neg(x))) | Neg(x & y);
            private static bool Add(Span<ulong> basis, ulong x)
            {
                while (x != 0)
                {
                    int i = 31 - BitOperations.LeadingZeroCount((uint)(x | (x >> 32)));
                    bool pos = (x >> i & 1) != 0;
                    var row = basis[i];
                    if (row == 0)
                    {
                        basis[i] = pos ? x : Neg(x);
                        return true;
                    }
                    x = Plus(x, pos ? Neg(row) : row);
                }
                return false;
            }
            private static int Supply(Span<ulong> a, int i)
            {
                int delta = 0;
                if (Add(a, 1ul << (i + 16)))
                    delta++;
                if (Add(a, 1ul << (2 * i)))
                    delta++;
                if (Add(a, 1ul << (2 * i + 1)))
                    delta++;
                return delta;
            }
            // RREF pivots start with quotient labels, then the 8 original tags and finally the 16 target coordinates.
            public static int Gap(Span<ulong> a)
            {
                int d = 0;
                for (int i = 0; i < 16; i++)
                    if (a[i] == 0)
                        d++;
                return d;
            }
            public static int Feasible(ReadOnlySpan<ulong> items, List<int> masks, int[] score, int threshold = 23)
            {
                Span<ulong> a = stackalloc ulong[32], v = stackalloc ulong[32];
                a.Clear();
                int r = 0;
                foreach (ulong x in items)
                    if (Add(a, x))
                        r++;
                if (r < 14)
                    return 0;
                int count = 0;
                foreach (int mask in masks)
                {
                    if (r + 3 * int.PopCount(mask) < threshold)
                        continue;
                    a.CopyTo(v);
                    int t = r, m = mask;
                    while (m != 0)
                    {
                        int i = int.TrailingZeroCount(m);
                        m &= m - 1;
                        t += Supply(v, i);
                    }
                    if (t >= threshold && Gap(v) == 0)
                    {
                        score[mask]++;
                        count++;
                    }
                }
                return count;
            }
        }
    }
}
