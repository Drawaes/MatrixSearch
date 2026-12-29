using System.Buffers.Binary;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "core_contracts")]
    private static unsafe partial int ContractKernel(ushort* input, int terms, int directions, int limit, int* scores);

    internal sealed record FitRoute(long Tested = 0, long Viable = 0, long FitLanes = 0, long Gains = 0, long Skips = 0, double Ms = 0);
    internal sealed record ExactRun(string Digest, int Cursor = 0, long Passes = 0, long Directions = 0, long Combinations = 0,
        long Hits = 0, long Lifts = 0, long Checked = 0, int Errors = 513, int OriginalErrors = 513, long Kernel = 0,
        long PairRejected = 0, long PairUnknown = 0, long Spanning = 0, long Viable = 0, long Repeats = 0,
        int BestSpan = 0, int BestLines = 0, FitRoute[]? Methods = null, ulong[]? Recent = null,
        long[]? ByVisible = null, int Depth = 0, byte[][]? History = null, long[]? FitByVisible = null,
        long Matched = 0, long[]? MatchedPass = null, long[]? MatchedBetter = null, long[]? Outcomes = null,
        long Covered = 0, long ArchiveSkips = 0, long CodeChecks = 0, long CodeRejected = 0, long BasicRejected = 0,
        long JointRejected = 0, long JointUnknown = 0, long Rechecked = 0, ExactWitness[]? Witnesses = null);

    private static partial class Pencils
    {
        sealed record Restriction(Pattern Map, int K, int Index, int[][] Seeds);
        sealed record Catalogue(Restriction[] Cases, string Digest, int Representatives, int Seeds);
        static readonly Lazy<Catalogue> pairs = new(() => CatalogueFor(2));
        static readonly Lazy<Catalogue> triples = new(() => CatalogueFor(3));
        static readonly int[][] contractions = [points.Where(x => (x & 0xc0c0) == 0).ToArray(), points.Where(x => (x & 0xe0e0) == 0).ToArray()];
        const string BorderHash = "DEE55C68F7670D223932F43B34E1210EEA0F0393D45A213542F9B2C465F9679C";
        const string TripleHash = "8CE946D7ABA50BCFC6A582563311CE50A1523DC5CC1AF1C9EB5E5D5799041F91";

        static Catalogue CatalogueFor(int k)
        {
            var list = new List<Restriction>();
            if (k == 2)
            {
                var s = schedule.Value;
                if (s.Digest != "7395B9FECA40654031BDC5F70326B09A859AE9937101D4ACF5012BD2684078D1")
                    throw new InvalidDataException("Wrong two-slice schedule");
                using var stream = new MemoryStream(SolverTables.ReadBytes("RankBorders.bin", BorderHash), writable: false);
                using var read = new BinaryReader(stream);
                while (stream.Position < stream.Length)
                {
                    int index = read.ReadUInt16(), n = read.ReadByte();
                    var p = s.Work[index];
                    if (n != 4 || list.Count > 0 && index <= list[^1].Index)
                        throw new InvalidDataException("Bad witness directory");
                    var seeds = new int[n][];
                    var template = Locks(p);
                    for (int i = 0; i < n; i++)
                    {
                        int[] f = new int[360];
                        for (int j = 0; j < p.Visible; j++)
                        {
                            f[24 * j] = template[24 * j];
                            f[24 * j + 1] = template[24 * j + 1];
                            for (int a = 1; a < 3; a++)
                            {
                                int v = read.ReadUInt16();
                                if (v == 0 || (v & (v >> 8) & 255) != 0)
                                    throw new InvalidDataException("Invalid F3 factor");
                                for (int r = 0; r < 8; r++)
                                    f[24 * j + a * 8 + r] = At(v, r);
                            }
                        }
                        seeds[i] = f;
                    }
                    list.Add(new(p, 2, index, seeds));
                }
            }
            else
            {
                var groups = InputFile("RankTriples.csv", TripleHash).Split('\n').Select(l => l.Split(',')).GroupBy(t => int.Parse(t[0]));
                foreach (var g in groups)
                {
                    int Read(string v) => Encode(v.Select(t => t - '0').ToArray());
                    var first = g.First();
                    int[][] basis = [Complete(first[2..5].Select(Read).ToArray()), [.. unit], [.. unit]];
                    int m = int.Parse(first[5]);
                    var p = new Pattern(g.Key, int.Parse(first[1]), basis, basis.Select(Inverse).ToArray(), 0, 0, [], m);
                    var seeds = g.Select(t =>
                    {
                        if (t[6].Length != m * 19 || !t[1..6].SequenceEqual(first[1..6]))
                            throw new InvalidDataException("Mixed triple basis");
                        int[] f = new int[360];
                        for (int j = 0; j < m; j++)
                            for (int i = 0; i < 19; i++)
                                f[24 * j + (i < 3 ? i : i + 5)] = t[6][19 * j + i] - '0';
                        return f;
                    }).ToArray();
                    list.Add(new(p, 3, g.Key, seeds));
                }
            }
            int expected = k == 2 ? 15109 : 38;
            if (list.Count != expected || list.Select(t => t.Map.Case).Distinct().Count() != (k == 2 ? 184 : 38))
                throw new InvalidDataException("Incomplete restrictions");
            return new(list.ToArray(), k == 2 ? BorderHash : TripleHash, k == 2 ? 184 : 38, list.Sum(t => t.Seeds.Length));
        }

        static int Scaled(int v, int k) => k == 0 ? 0 : k == 1 ? v : Neg(v);
        static int Leg(int[] f, int j, int a) => Encode(f.AsSpan(24 * j + 8 * a, 8).ToArray());

        // For equal leading coefficients, adding one left leg and subtracting
        // the other right leg preserves the two or three slices identically.
        static bool ChangeBasis(int[] f, int k, int m, Random rng, int moves)
        {
            var group = new List<(int, int)>();
            for (int i = 0; i < m; i++)
                for (int j = 0; j < m; j++)
                    if (i != j && f.AsSpan(i * 24, k).SequenceEqual(f.AsSpan(j * 24, k)))
                        group.Add((i, j));
            if (group.Count == 0)
                return false;
            bool changed = false;
            for (int t = 0; t < moves; t++)
            {
                var (i, j) = group[rng.Next(group.Count)];
                int a = rng.Next(1, 3);
                int x = Plus(Leg(f, i, 1), Scaled(Leg(f, j, 1), a)), y = Plus(Leg(f, j, 2), Scaled(Leg(f, i, 2), 3 - a));
                if (x == 0 || y == 0)
                    continue;
                for (int r = 0; r < 8; r++)
                {
                    f[24 * i + 8 + r] = At(x, r);
                    f[24 * j + 16 + r] = At(y, r);
                }
                changed = true;
            }
            return changed;
        }
        static sbyte[] Freeze(int[] terms, int k, int m)
        {
            sbyte[] locks = new sbyte[360];
            for (int i = 0; i < 360; i++)
                locks[i] = i % 24 < k || i < 24 * m && i % 24 >= 8 ? (sbyte)terms[i] : (sbyte)-1;
            return locks;
        }

        static ulong BasisKey(int[] f, int m, int index)
        {
            Span<ulong> keys = stackalloc ulong[m];
            for (int i = 0; i < m; i++)
            {
                int x = Leg(f, i, 1), y = Leg(f, i, 2);
                if (x == 0 || y == 0)
                    throw new InvalidDataException("Empty frozen leg");
                keys[i] = ((ulong)Normalize(x) << 16) | (uint)Normalize(y);
            }
            keys.Sort();
            ulong value = (ulong)index + 1;
            foreach (ulong k in keys)
                value = MixGroup(value ^ k);
            return value;
        }

        static ushort[] ContractInput(float[] target, int k, int m)
        {
            var dirs = contractions[k - 2];
            ushort[] data = new ushort[8 * (dirs.Length + m)];
            for (int i = 0; i < 8; i++)
            {
                var rows = new int[8];
                for (int h = k; h < 8; h++)
                {
                    int v = 0;
                    for (int j = 0; j < 8; j++)
                    {
                        int c = (int)target[64 * h + 8 * i + j];
                        if (c != 0)
                            v |= 1 << (j + 8 * (c - 1));
                    }
                    rows[h - k] = v;
                }
                for (int j = 0; j < dirs.Length; j++)
                    data[8 * (m + j) + i] = (ushort)Mul(dirs[j], rows);
            }
            return data;
        }

        static unsafe int[] Screen(ushort[] data, int[] f, int k, int m, int? cap = null)
        {
            int n = contractions[k - 2].Length;
            if (data.Length != 8 * (m + n) || m is < 6 or > 9 || 8 + k - m is < 1 or > 4)
                throw new InvalidDataException("Invalid visible dimensions");
            for (int t = 0; t < m; t++)
            {
                int y = Leg(f, t, 2);
                for (int j = 0; j < 8; j++)
                    data[8 * t + j] = (ushort)Scaled(y, f[24 * t + 8 + j]);
            }
            int[] scores = new int[n];
            fixed (ushort* a = data)
            fixed (int* b = scores)
            {
                int rc = ContractKernel(a, m, n, cap ?? (8 + k - m), b);
                if (rc != 0)
                    throw new InvalidOperationException($"CUDA contraction error {rc}");
            }
            return scores;
        }

        // With h hidden products and d remaining coordinates, an injective
        // coefficient map has a reduced basis of weight at most h-d+1.
        // For h=d+1 and no singleton, rescale pivot rows so that their
        // shared last coefficient cancels in every pairwise difference.
        static int Compatible(int[] good, int d)
        {
            var allowed = good.ToHashSet();
            var chosen = new int[d];
            int budget = 10000;
            bool Visit(int pos, int n)
            {
                if (n == d)
                    return true;
                for (int i = pos; i <= good.Length - d + n; i++)
                {
                    if (--budget < 0)
                        return false;
                    for (int sign = 1; sign <= (n == 0 ? 1 : 2); sign++)
                    {
                        int z = Scaled(good[i], sign);
                        bool ok = true;
                        for (int j = 0; j < n; j++)
                            if (!allowed.Contains(Normalize(Plus(z, Neg(chosen[j])))))
                            {
                                ok = false;
                                break;
                            }
                        if (!ok)
                            continue;
                        chosen[n] = z;
                        if (Reduce(chosen.AsSpan(0, n + 1), new int[8]) != n + 1)
                            break;
                        if (Visit(i + 1, n + 1))
                            return true;
                        if (budget < 0)
                            return false;
                    }
                }
                return false;
            }
            return Visit(0, 0) ? 1 : budget < 0 ? 0 : -1;
        }

        static int[] Remainder(ushort[] data, int m, int dir, int code)
        {
            int[] rows = new int[8];
            for (int j = 0; j < 8; j++)
                rows[j] = data[8 * (m + dir) + j];
            for (int t = 0; t < m; t++, code /= 3)
                for (int j = 0; j < 8; j++)
                    rows[j] = Plus(rows[j], Scaled(data[8 * t + j], code % 3));
            return rows;
        }

        // Use the winning visible coefficients to initialize the hidden fit.
        // Resolve each low-rank remainder into row outer products, retaining
        // one per basis vector before filling spare slots.
        static float[] Initialize(ushort[] data, int[] scores, int[] seed, int m, int k)
        {
            var dirs = contractions[k - 2];
            var selected = new List<int>();
            var basis = new List<int>();
            foreach (int i in Enumerable.Range(0, dirs.Length).OrderBy(j => scores[j]))
            {
                if ((scores[i] >> 16) > 8 + k - m)
                    break;
                if (Reduce([.. basis, dirs[i]], new int[8]) == basis.Count)
                    continue;
                basis.Add(dirs[i]);
                selected.Add(i);
                if (basis.Count == 8 - k)
                    break;
            }
            int[] dual = Inverse(Complete(basis.ToArray()));
            var sums = new int[m];
            var parts = new List<(int depth, int a, int x, int y)>();
            for (int i = 0; i < selected.Count; i++)
            {
                int row = selected[i], code = scores[row] & 65535;
                int[] mat = Remainder(data, m, row, code);
                int rank = Reduce(mat, new int[8]);
                if (rank != (scores[row] >> 16))
                    throw new InvalidOperationException("Wrong CUDA extension rank");
                for (int t = 0; t < m; t++, code /= 3)
                    sums[t] = Plus(sums[t], Scaled(Neg(dual[i]), code % 3));
                for (int h = 0; h < rank; h++)
                {
                    int y = Normalize(mat.First(x => x != 0));
                    int col = Array.FindIndex(unit, z => Dot(z, y) != 0);
                    int x = 0;
                    for (int j = 0; j < 8; j++)
                    {
                        int scale = At(mat[j], col);
                        if (scale != 0)
                            x |= 1 << (j + 8 * (scale - 1));
                        mat[j] = Plus(mat[j], Scaled(Neg(y), scale));
                    }
                    parts.Add((h, dual[i], x, y));
                }
            }
            float[] result = Array.ConvertAll(seed, z => (float)z);
            for (int t = 0; t < m; t++)
                for (int j = k; j < 8; j++)
                    result[t * 24 + j] = At(sums[t], j - k);
            int index = m;
            foreach (var a in parts.OrderBy(z => z.depth).Take(15 - m))
            {
                for (int j = 0; j < 8; j++)
                {
                    if (j >= k)
                        result[24 * index + j] = At(a.a, j - k);
                    result[24 * index + 8 + j] = At(a.x, j);
                    result[24 * index + 16 + j] = At(a.y, j);
                }
                index++;
            }
            return result;
        }

        static int[]? FitRestriction(Restriction item, float[] target, ushort[] data, int[] scores, int[] f,
            Random rng, int count, ref ExactRun stats, ref CoreArm arm)
        {
            int m = item.Map.Visible, k = item.K;
            var seed = Initialize(data, scores, f, m, k);
            var locks = Freeze(f, k, m);
            var costs = new float[count];
            var output = RunMasked(target, locks, seed, costs, (uint)rng.Next(), 32, count / 2, m);
            arm = arm with { Starts = arm.Starts + count };
            int[]? proof = null;
            int original = stats.OriginalErrors, errors = stats.Errors, depth = stats.Depth;
            long hits = 0, lifts = 0, checkedCount = 0;
            for (int j = 0; j < count; j++)
                if (costs[j] <= 512)
                {
                    var terms = CheckLane(output, j, locks, target, costs[j], out int wrong);
                    if (wrong != 0 || k == 3 && !Tensor(terms).AsSpan(128, 64).SequenceEqual(target.AsSpan(128, 64)))
                        throw new InvalidOperationException("Lost exact slices");
                    checkedCount++;
                    int[] full = MapTerms(terms, item.Map, true);
                    int loss = CoreErrors(full, 3);
                    if ((loss == 0) != (costs[j] == 0))
                        throw new InvalidOperationException("Bad original score");
                    original = Math.Min(original, loss);
                    errors = Math.Min(errors, (int)costs[j]);
                    if (loss == 0)
                    {
                        hits++;
                        var witness = TryCoreLift(full, 3, out int level);
                        depth = Math.Max(depth, level);
                        if (witness != null)
                        {
                            proof = witness;
                            lifts++;
                        }
                    }
                }
            stats = stats with
            {
                Hits = stats.Hits + hits,
                Lifts = stats.Lifts + lifts,
                Depth = depth,
                Checked = stats.Checked + checkedCount,
                OriginalErrors = original,
                Errors = errors
            };
            return proof;
        }

        static Catalogue ListFor(int k) => k == 2 ? pairs.Value : triples.Value;
        internal static int[]? ExactRound(ref CorePlan plan, ref CoreArm arm, Random rng, int count, int k, StartIndex? index = null)
        {
            var cat = ListFor(k);
            var stats = (k == 2 ? plan.Two : plan.Three) ?? new ExactRun(cat.Digest);
            var methods = stats.Methods?.ToArray() ?? [new(), new(), new()];
            var sizes = stats.ByVisible?.ToArray() ?? new long[10];
            var fits = stats.FitByVisible?.ToArray() ?? new long[10];
            var passes = stats.MatchedPass?.ToArray() ?? new long[3];
            var wins = stats.MatchedBetter?.ToArray() ?? new long[3];
            var outcomes = stats.Outcomes?.ToArray() ?? new long[4];
            int[] merit = [-1, -1, -1];
            // Copy only the modified page. The async checkpoint writer may
            // still be serializing older pages. Short hashes never certify cuts.
            int slots = k == 2 ? 16 : 128;
            int page = stats.Cursor / 32, offset = (stats.Cursor % 32) * (slots + 1) * 8;
            var history = stats.History?.ToArray() ?? new byte[(cat.Cases.Length + 31) / 32][];
            byte[] block = history[page]?.ToArray() ?? new byte[32 * (slots + 1) * 8];
            history[page] = block;
            int first = block[offset];
            bool Seen(ulong h)
            {
                for (int j = 1; j <= slots; j++)
                    if (BinaryPrimitives.ReadUInt64LittleEndian(block.AsSpan(offset + 8 * j)) == h)
                        return true;
                return false;
            }
            void Save(ulong h)
            {
                BinaryPrimitives.WriteUInt64LittleEndian(block.AsSpan(offset + 8 * (first + 1)), h);
                first = (first + 1) % slots;
                block[offset] = (byte)first;
            }
            var item = cat.Cases[stats.Cursor];
            int m = item.Map.Visible, d = 8 - k, limit = 8 + k - m;
            var target = Tensor(MapTerms(FieldControl(3), item.Map, false));
            var data = ContractInput(target, k, m);
            var dirs = contractions[k - 2];
            int[]? proof = null;
            var previous = stats;
            List<ulong> added = [];
            int shift = rng.Next(3);
            for (int step = 0; step < 3; step++)
            {
                int route = (shift + step) % 3;
                var timer = System.Diagnostics.Stopwatch.StartNew();
                var method = methods[route];
                int[]? candidate = null;
                byte[]? packed = null;
                for (int attempt = 0; attempt < 6; attempt++)
                {
                    // Original basis, a shear within a coefficient group, and
                    // a fresh completion with independent changes of basis.
                    int pos = route == 2 ? (int)((stats.Passes + 1 + attempt) % item.Seeds.Length) : 0;
                    var f = item.Seeds[pos].ToArray();
                    if (route == 1 || route == 2 && (attempt != 0 || stats.Passes >= item.Seeds.Length - 1) ||
                       route == 0 && (stats.Passes > 0 || attempt > 0))
                        ChangeBasis(f, k, m, rng, route == 1 ? 1 + rng.Next(3) : rng.Next(4, 24));
                    ulong key = BasisKey(f, m, item.Index);
                    if (Seen(key) || (stats.Recent ?? []).Contains(key))
                        continue;
                    if (index != null && k == 2)
                    {
                        packed = FactorKey(item.Map, f);
                        if (!index.Admit(packed))
                        {
                            stats = stats with { ArchiveSkips = stats.ArchiveSkips + 1 };
                            continue;
                        }
                        stats = stats with { Covered = stats.Covered + 1 };
                    }
                    Save(key);
                    added.Add(key);
                    candidate = f;
                    break;
                }
                if (candidate == null)
                {
                    stats = stats with { Repeats = stats.Repeats + 1 };
                    methods[route] = method with { Skips = method.Skips + 1, Ms = method.Ms + timer.Elapsed.TotalMilliseconds };
                    continue;
                }
                if (!Tensor(candidate).AsSpan(0, k * 64).SequenceEqual(target.AsSpan(0, k * 64)))
                    throw new InvalidDataException("Mutation changed a defining slice");
                int[] scores = Screen(data, candidate, k, m);
                int[] good = dirs.Where((_, i) => (scores[i] >> 16) <= limit).ToArray();
                bool kernel = scores.Any(q => q < 65536);
                int rank = Reduce(good, new int[8]);
                int pair = limit == 2 && rank == d && !scores.Any(q => q < 131072) ? Compatible(good, d) : 1;
                bool basic = kernel || rank == d && pair >= 0;
                bool survive = Admissible(ref stats, item, target, data, candidate, scores, basic, packed, index);
                merit[route] = survive ? 10 : rank;
                if (survive)
                    fits[m]++;
                outcomes[kernel ? 0 : rank != d ? 1 : pair < 0 ? 2 : 3]++;
                int oldLoss = stats.OriginalErrors;
                if (survive)
                    proof = FitRestriction(item, target, data, scores, candidate, rng, count, ref stats, ref arm);
                sizes[m]++;
                long work = dirs.Length;
                for (int i = 0; i < m; i++)
                    work *= 3;
                bool gain = rank > stats.BestSpan || stats.OriginalErrors < oldLoss;
                stats = stats with
                {
                    Directions = stats.Directions + dirs.Length,
                    Combinations = stats.Combinations + work,
                    BestSpan = Math.Max(stats.BestSpan, rank),
                    BestLines = Math.Max(stats.BestLines, good.Length),
                    Kernel = stats.Kernel + (kernel ? 1 : 0),
                    Spanning = stats.Spanning + (rank == d ? 1 : 0),
                    PairRejected = stats.PairRejected + (pair < 0 ? 1 : 0),
                    PairUnknown = stats.PairUnknown + (pair == 0 ? 1 : 0),
                    Viable = stats.Viable + (survive ? 1 : 0)
                };
                methods[route] = method with
                {
                    Tested = method.Tested + 1,
                    Viable = method.Viable + (survive ? 1 : 0),
                    Gains = method.Gains + (gain ? 1 : 0),
                    FitLanes = method.FitLanes + (survive ? count : 0),
                    Ms = method.Ms + timer.Elapsed.TotalMilliseconds
                };
                if (proof != null)
                    break;
            }
            bool matched = merit.Min() >= 0;
            if (matched)
                for (int i = 0; i < 3; i++)
                {
                    if (merit[i] == 10)
                        passes[i]++;
                    if (merit[i] > merit[(i + 1) % 3] && merit[i] > merit[(i + 2) % 3])
                        wins[i]++;
                }
            bool record = stats.BestSpan > previous.BestSpan || stats.OriginalErrors < previous.OriginalErrors || stats.Hits > previous.Hits;
            arm = arm with { Records = arm.Records + (record ? 1 : 0), LastRecord = record ? arm.Visits + 1 : arm.LastRecord };
            stats = stats with
            {
                Cursor = (stats.Cursor + 1) % cat.Cases.Length,
                Passes = stats.Passes + (stats.Cursor + 1 == cat.Cases.Length ? 1 : 0),
                History = history,
                Matched = stats.Matched + (matched ? 1 : 0),
                MatchedPass = passes,
                MatchedBetter = wins,
                Methods = methods,
                ByVisible = sizes,
                FitByVisible = fits,
                Outcomes = outcomes,
                Recent = [.. (stats.Recent ?? []).TakeLast(2048 - added.Count), .. added]
            };
            plan = k == 2 ? plan with { Two = stats } : plan with { Three = stats };
            return proof;
        }

        internal static object ExactSummary(ExactRun? saved, int k)
        {
            var cat = ListFor(k);
            var s = saved ?? new ExactRun(cat.Digest);
            return new
            {
                s.Digest,
                profiles = cat.Cases.Length,
                cat.Representatives,
                cat.Seeds,
                excluded = k == 2 ? 16782 : 69,
                s.Cursor,
                s.Passes,
                s.Directions,
                s.Combinations,
                s.Spanning,
                s.Kernel,
                s.PairRejected,
                s.PairUnknown,
                s.BestSpan,
                needed = 8 - k,
                s.BestLines,
                s.Viable,
                s.Repeats,
                s.ByVisible,
                s.FitByVisible,
                s.Methods,
                s.Matched,
                s.MatchedPass,
                s.MatchedBetter,
                s.Outcomes,
                s.Checked,
                s.Errors,
                s.OriginalErrors,
                s.Hits,
                s.Lifts,
                s.Depth,
                s.Covered,
                s.ArchiveSkips,
                s.CodeChecks,
                s.CodeRejected,
                s.BasicRejected,
                s.JointRejected,
                s.JointUnknown,
                s.Rechecked,
                witnesses = s.Witnesses?.Length ?? 0
            };
        }

        internal static void ValidateExact(ExactRun? s, CoreArm arm, int k)
        {
            var list = ListFor(k);
            if (s == null)
            {
                if (arm.Visits != 0)
                    throw new InvalidDataException("Missing restriction state");
                return;
            }
            ValidateScreen(s);
            if (s.Digest != list.Digest || (uint)s.Cursor >= list.Cases.Length || s.Passes < 0 ||
               s.Passes * list.Cases.Length + s.Cursor != arm.Visits || s.Recent?.Length > 2048 || s.ByVisible?.Length != 10 ||
               s.History is { } h && (h.Length != (list.Cases.Length + 31) / 32 ||
                   h.Any(t => t != null && t.Length != 32 * (k == 2 ? 17 : 129) * 8)) ||
               s.Matched < 0 || s.Matched > arm.Visits || s.MatchedPass is { Length: not 3 } || s.MatchedBetter is { Length: not 3 } ||
               s.Methods?.Length != 3 || s.Methods.Sum(m => m.Tested) != s.ByVisible.Sum() ||
               s.Methods.Sum(m => m.FitLanes) != arm.Starts || s.Methods.Sum(m => m.Viable) != s.Viable ||
               s.Methods.Any(m => m.Tested < 0 || m.Viable > m.Tested || !double.IsFinite(m.Ms) || m.Ms < 0) ||
               s.BestSpan < 0 || s.BestSpan > 8 - k || s.OriginalErrors is < 0 or > 513 || s.Errors is < 0 or > 513)
                throw new InvalidDataException("Invalid restriction state");
        }
    }
}
