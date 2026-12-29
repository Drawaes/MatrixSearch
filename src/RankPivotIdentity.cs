using System.Buffers.Binary;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_shifts")]
    private static unsafe partial int ShiftKernel(byte* matrices, int* codes, int n, int prime, byte* ranks);

    internal sealed record PivotStats(
        int P,
        long Visits = 0,
        long Skipped = 0,
        long From48 = 0,
        long FromWalk = 0,
        long FromFree = 0,
        long Starts = 0,
        long Dirty = 0,
        long Matrices = 0,
        long Shifts = 0,
        long Decreased = 0,
        long Neutral = 0,
        long Absorbed = 0,
        int Best = 257,
        long Restored48 = 0,
        long Saved = 0,
        long Hits = 0,
        long Lifts = 0,
        int Depth = 0,
        double Ms = 0,
        long ShareTests = 0,
        long Joined = 0,
        long ProductsSaved = 0,
        long Shared48 = 0,
        long Unshared48 = 0,
        long JointTrials = 0,
        long Invertible = 0,
        long Diagonalized = 0,
        long Same48 = 0,
        long Changed48 = 0,
        long Other48 = 0,
        long Duplicate48 = 0,
        long RandomDrop = 0,
        long RandomSaved = 0,
        long RandomHits = 0,
        long SixStarts = 0,
        long SixSaved = 0,
        long SixShorter = 0,
        long SplitStarts = 0,
        long SplitSaved = 0,
        long SplitShorter = 0);
    private static readonly Lazy<int[][]> SixProducts = new(() => SolverTables.ReadBrotli(
        "RankSix.br", "327E1E509848D209200F484758B95268E136196AF2496BE0707AF2441CD43BF0", stream =>
        {
            var values = new int[768][];
            Span<byte> packed = stackalloc byte[49 * Width * sizeof(short)];
            for (int j = 0; j < values.Length; j++)
            {
                stream.ReadExactly(packed);
                int[] row = values[j] = new int[49 * Width];
                for (int i = 0; i < row.Length; i++)
                    row[i] = BinaryPrimitives.ReadInt16LittleEndian(packed[(2 * i)..]);
                if (!ValidNode(row))
                    throw new InvalidDataException("Invalid six-term expansion");
            }
            return values;
        }));
    internal static readonly Lazy<int[]> ExpansionControl = new(() =>
    {
        using var stream = SolverTables.Embedded("RankOrbitSeeds.json");
        return System.Text.Json.JsonSerializer.Deserialize<OrbitLibrary>(stream)!.Sixteenths;
    });
    private static int[] ExpansionSeed(int p, long ordinal, bool six)
    {
        int index = (int)((ordinal % 768) * 197 % 768);
        if (six)
            return FieldPoint(SixProducts.Value[index], WalkGrid, p, out _) ?? throw new InvalidDataException("Invalid expansion");
        var original = ExpansionControl.Value.ToArray();
        var split = SplitAligned(original, new Random(index), out _);
        if (split == null || !ValidNode(split))
            throw new InvalidDataException("Invalid control split");
        return FieldPoint(split, WalkGrid, p, out _) ?? throw new InvalidDataException("Invalid split");
    }
    internal sealed record PivotPoint(int P, int[] Terms);
    internal sealed record PivotRun
    {
        public PivotStats[] Fields { get; init; } = [new(3), new(5), new(7)];
        public MotionRun Motion { get; init; } = new();
        public CutRun Cuts { get; init; } = new();
        public PivotPoint[] Pool { get; init; } = [];
    }

    // Canonical only for permutation of products and reciprocal leg scaling.
    private static string PivotKey(int[] terms, int p)
    {
        var keys = new string[terms.Length / 48];
        for (int i = 0; i < terms.Length; i += 48)
        {
            char[] key = new char[48];
            int scale = 1;
            for (int j = 0; j < 32; j += 16)
            {
                int k = 0;
                while (k < 16 && terms[i + j + k] == 0)
                    k++;
                if (k == 16)
                    return "";
                int a = terms[i + j + k], b = 1;
                while (a * b % p != 1)
                    b++;
                scale = scale * a % p;
                for (int l = 0; l < 16; l++)
                    key[j + l] = (char)(terms[i + j + l] * b % p);
            }
            for (int j = 32; j < 48; j++)
                key[j] = (char)(terms[i + j] * scale % p);
            keys[i / 48] = new string(key);
        }
        Array.Sort(keys, StringComparer.Ordinal);
        return string.Concat(keys);
    }

    private static int[] ShiftTable(int n, int p)
    {
        var list = new List<int> { 0 };
        for (int i = 1; i <= n; i++)
            for (int a = 1; a < p; a++)
            {
                list.Add(i + (a << 12));
                for (int j = 1; j < i; j++)
                    for (int b = 1; b < p; b++)
                        list.Add(i + (j << 6) + (a << 12) + (b << 15));
            }
        return list.ToArray();
    }
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<(int, int), int[]> ShiftTables = new();
    private static unsafe byte[] ShiftRanks(byte[] matrices, int[] codes, int p)
    {
        var ranks = new byte[codes.Length];
        if (matrices.Length != 48 * 256)
            throw new ArgumentException("Donor matrix dimensions");
        fixed (byte* a = matrices, c = ranks)
        fixed (int* b = codes)
            if (ShiftKernel(a, b, codes.Length, p, c) != 0)
                throw new InvalidOperationException("Rank shift kernel");
        return ranks;
    }
    private static int MatrixRank47(int[] m, int p)
    {
        var basis = new ModularRows(16, p);
        for (int i = 0; i < 256; i += 16)
            basis.Add(m[i..(i + 16)]);
        return basis.Count;
    }
    private static int[] ProductMatrix(int[] f, int t, int a, int p)
    {
        var v = new int[256];
        int b = 48 * t + 16 * ((a + 1) % 3), c = 48 * t + 16 * ((a + 2) % 3);
        for (int j = 0; j < 256; j++)
            v[j] = f[b + (j >> 4)] * f[c + (j & 15)] % p;
        return v;
    }
    // Factor by exact rank-one elimination at random nonzero pivots.
    private static void FactorMatrix(List<int> terms, int[] matrix, int[] leg, int a, int p, Random rng)
    {
        if (!leg.AsSpan().ContainsAnyExcept(0))
            return;
        var work = matrix.ToArray();
        while (true)
        {
            int i = rng.Next(256), k = 0;
            while (k < 256 && work[i] == 0)
            {
                i = (i + 1) & 255;
                k++;
            }
            if (k == 256)
                return;
            int inv = Reciprocal(work[i], p);
            int[] t = new int[48];
            leg.CopyTo(t, 16 * a);
            int b = (a + 1) % 3 * 16, c = (a + 2) % 3 * 16;
            for (int j = 0; j < 16; j++)
            {
                t[b + j] = work[j * 16 + (i & 15)];
                t[c + j] = work[(i & 240) + j] * inv % p;
            }
            for (int j = 0; j < 256; j++)
                work[j] = Mod(work[j] - t[b + (j >> 4)] * t[c + (j & 15)], p);
            terms.AddRange(t);
        }
    }

    // Find a common row (or column) by eliminating one row space
    // modulo the other. A shared component can be used by both pivots.
    private static int[]? CommonLine(int[] x, int[] y, int p, bool column)
    {
        var span = new ModularRows(16, p);
        int[] WithCopy(int[] m, int i, bool copy)
        {
            int[] v = new int[32];
            for (int j = 0; j < 16; j++)
                v[j] = m[column ? 16 * j + i : 16 * i + j];
            if (copy)
                Array.Copy(v, 0, v, 16, 16);
            return v;
        }
        for (int i = 0; i < 16; i++)
            span.Add(WithCopy(x, i, false));
        for (int i = 0; i < 16; i++)
        {
            var v = WithCopy(y, i, true);
            if (!span.Add(v) && v.AsSpan(16).ContainsAnyExcept(0))
                return v[16..];
        }
        return null;
    }
    private static int ShareMatrices(int[][] matrices, int[][] legs, int[] ranks, int p, int axis,
        List<int> terms, Random rng, ref int joined)
    {
        int saving = 0;
        for (int i = 0; i < 16; i++)
            if (ranks[i] >= 2)
                for (int j = 0; j < i && ranks[i] >= 2; j++)
                    if (ranks[j] >= 2)
                    {
                        var col = CommonLine(matrices[i], matrices[j], p, true);
                        if (col == null)
                            continue;
                        var row = CommonLine(matrices[i], matrices[j], p, false);
                        if (row == null)
                            continue;
                        var piece = new int[256];
                        for (int k = 0; k < 256; k++)
                            piece[k] = col[k >> 4] * row[k & 15] % p;
                        var changes = new List<(int I, int Scale, int[] Matrix)>();
                        for (int k = 0; k < 16; k++)
                            if (ranks[k] >= 2)
                            {
                                for (int c = 1; c < p; c++)
                                {
                                    var trial = new int[256];
                                    for (int h = 0; h < 256; h++)
                                        trial[h] = Mod(matrices[k][h] - c * piece[h], p);
                                    if (MatrixRank47(trial, p) >= ranks[k])
                                        continue;
                                    changes.Add((k, c, trial));
                                    break;
                                }
                            }
                        if (changes.Count < 2)
                            continue;
                        var w = new int[16];
                        foreach (var (idx, scale, m) in changes)
                        {
                            matrices[idx] = m;
                            ranks[idx]--;
                            for (int k = 0; k < 16; k++)
                                w[k] = (w[k] + scale * legs[idx][k]) % p;
                        }
                        FactorMatrix(terms, piece, w, axis, p, rng);
                        saving += changes.Count - (w.Any(z => z != 0) ? 1 : 0);
                        joined++;
                    }
        return saving;
    }

    // Keep 31 free products. The 16 remaining legs form a basis, so
    // their matrices are determined by the full tensor, with no fit.
    private static int[]? PivotIdentity(int[] input, int p, int axis, int[] target, Random rng,
        ref PivotStats stats, out int initial)
    {
        int count = input.Length / 48;
        initial = 0;
        int[] order = Enumerable.Range(0, count).ToArray();
        rng.Shuffle(order);
        var legs = new int[47][];
        var span = new ModularRows(16, p);
        var remaining = new List<int>();
        int[] LegAt(int j) => input.AsSpan(48 * j + 16 * axis, 16).ToArray();
        foreach (int j in order)
        {
            var row = new int[32];
            LegAt(j).CopyTo(row, 0);
            if (span.Count < 16)
            {
                int i = span.Count;
                row[16 + i] = 1;
                if (span.Add(row))
                {
                    legs[i] = LegAt(j);
                    continue;
                }
            }
            remaining.Add(j);
        }
        if (span.Count != 16)
            return null;
        int[] Coordinates(int[] x)
        {
            int[] row = new int[32];
            x.CopyTo(row, 0);
            if (span.Add(row, false))
                throw new InvalidOperationException("Singular pivot frame");
            return Array.ConvertAll(row[16..], z => Mod(-z, p));
        }
        // Route a short dependent circuit into the pivots when starting
        // from an exact point of rank 48 or higher.
        bool random = count == 48 && (stats.Starts / 2) % 2 == 1;
        if (random)
            stats = stats with { RandomDrop = stats.RandomDrop + 1 };
        var free = random ? remaining.Take(31).ToArray() : remaining.OrderByDescending(t => Coordinates(LegAt(t)).Count(z => z != 0)).Take(31).ToArray();
        var matrices = new int[47][];
        var residual = target.ToArray();
        for (int j = 0; j < 31; j++)
        {
            int t = free[j];
            int[] w = legs[16 + j] = LegAt(t), m = matrices[16 + j] = ProductMatrix(input, t, axis, p);
            for (int k = 0; k < 16; k++)
                if (w[k] != 0)
                    for (int h = 0; h < 256; h++)
                        residual[k * 256 + h] -= m[h] * w[k];
        }
        for (int i = 0; i < 16; i++)
            matrices[i] = new int[256];
        for (int k = 0; k < 16; k++)
        {
            var unit = new int[16];
            unit[k] = 1;
            var z = Coordinates(unit);
            for (int i = 0; i < 16; i++)
                if (z[i] != 0)
                    for (int j = 0; j < 256; j++)
                        matrices[i][j] += z[i] * residual[k * 256 + j];
        }
        var ranks = new int[47];
        for (int i = 0; i < 47; i++)
        {
            if (i < 16)
                for (int j = 0; j < 256; j++)
                    matrices[i][j] = Mod(matrices[i][j], p);
            ranks[i] = MatrixRank47(matrices[i], p);
            initial += ranks[i];
        }
        int[] dirty = Enumerable.Range(0, 16).Where(i => ranks[i] > 1).ToArray();
        rng.Shuffle(dirty);
        stats = stats with { Starts = stats.Starts + 1, Dirty = stats.Dirty + dirty.Length };
        var buffer = new byte[48 * 256];
        foreach (int i in dirty)
        {
            var donors = Enumerable.Range(0, 47).Where(j => ranks[j] == 1 && legs[j].AsSpan().ContainsAnyExcept(0)).ToArray();
            if (donors.Length == 0)
                continue;
            for (int j = 0; j <= donors.Length; j++)
            {
                var m = matrices[j == 0 ? i : donors[j - 1]];
                for (int k = 0; k < 256; k++)
                    buffer[j * 256 + k] = (byte)m[k];
            }
            var codes = ShiftTables.GetOrAdd((donors.Length, p), t => ShiftTable(t.Item1, t.Item2));
            var scores = ShiftRanks(buffer, codes, p);
            int old = ranks[i], best = old, pick = 0, ties = 1;
            if (scores[0] != old)
                throw new InvalidDataException("Bad GPU pivot rank");
            for (int h = 1; h < codes.Length; h++)
            {
                if (scores[h] < best)
                {
                    pick = h;
                    ties = 1;
                    best = scores[h];
                }
                else if (scores[h] == best && rng.Next(++ties) == 0)
                    pick = h;
            }
            stats = stats with
            {
                Matrices = stats.Matrices + 1,
                Shifts = stats.Shifts + codes.Length - 1,
                Decreased = stats.Decreased + (best < old ? 1 : 0),
                Neutral = stats.Neutral + (best == old && pick != 0 ? 1 : 0),
                Absorbed = stats.Absorbed + (best <= 1 ? 1 : 0)
            };
            if (pick == 0)
                continue;
            void Shift(int h, int coefficient)
            {
                if (h == 0)
                    return;
                int j = donors[h - 1];
                for (int k = 0; k < 256; k++)
                    matrices[i][k] = (matrices[i][k] + coefficient * matrices[j][k]) % p;
                for (int k = 0; k < 16; k++)
                    legs[j][k] = Mod(legs[j][k] - coefficient * legs[i][k], p);
            }
            int code = codes[pick];
            Shift(code & 63, code >> 12 & 7);
            Shift(code >> 6 & 63, code >> 15 & 7);
            ranks[i] = MatrixRank47(matrices[i], p);
            if (ranks[i] != best)
                throw new InvalidDataException("Rank shift mismatch");
        }
        var terms = new List<int>();
        if (dirty.Length != 0 && stats.Starts % 4 == 1)
        {
            var split = JointSlices(matrices, legs, axis, p, rng, out bool inv);
            stats = stats with
            {
                JointTrials = stats.JointTrials + 1,
                Invertible = stats.Invertible + (inv ? 1 : 0),
                Diagonalized = stats.Diagonalized + (split != null ? 1 : 0)
            };
            if (split != null)
            {
                terms.AddRange(split);
                for (int j = 16; j < 47; j++)
                    FactorMatrix(terms, matrices[j], legs[j], axis, p, rng);
                return terms.ToArray();
            }
        }
        bool shared = stats.Starts % 2 == 0;
        if (shared)
        {
            int joined = 0;
            int saved = ShareMatrices(matrices, legs, ranks, p, axis, terms, rng, ref joined);
            stats = stats with { ShareTests = stats.ShareTests + 1, Joined = stats.Joined + joined, ProductsSaved = stats.ProductsSaved + saved };
        }
        for (int i = 0; i < 47; i++)
            FactorMatrix(terms, matrices[i], legs[i], axis, p, rng);
        if (terms.Count == 48 * 48)
            stats = shared ? stats with { Shared48 = stats.Shared48 + 1 } : stats with { Unshared48 = stats.Unshared48 + 1 };
        return terms.ToArray();
    }
    private static int[] AxisTarget(int[] tensor, int axis)
    {
        var target = new int[4096];
        for (int i = 0; i < 4096; i++)
            target[i] = tensor[Index47(axis, i >> 8, i & 255)];
        return target;
    }
    private static int[]? PivotRound(ref CorePlan plan, Progress[] history, ref CoreArm arm, Random rng)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var data = plan.Pivots;
        var fields = data.Fields.ToArray();
        var pool = data.Pool.ToList();
        int slot = (int)(arm.Visits % 3);
        var s = fields[slot];
        int p = s.P;
        var walks = pool.Where(t => t.P == p).ToArray();
        var near = plan.Full.Pool.Where(t => t.P == p).ToArray();
        var motion = data.Motion;
        var options = motion.Pool.Where(t => t.P == p).ToArray();
        int[]? seed = null, proof = null;
        // Identical random streams for each matched expansion and ordinary split.
        bool six = s.SixStarts == s.SplitStarts;
        long ordinal = s.SplitStarts;
        bool match = !six || s.SixStarts == 0 || s.Visits % 32 == 6;
        long savedBefore = s.Saved;
        if (match)
        {
            seed = ExpansionSeed(p, ordinal, six);
            rng = new Random(unchecked((int)ordinal * 739 + 1777 * p));
            s = six ? s with { SixStarts = s.SixStarts + 1 } : s with { SplitStarts = s.SplitStarts + 1 };
        }
        else if (s.Visits % 4 == 0 && options.Length > 0)
        {
            seed = options[rng.Next(options.Length)].Terms.ToArray();
            s = s with { FromWalk = s.FromWalk + 1 };
            var ledger = motion.Fields.ToArray();
            ledger[slot] = ledger[slot] with { Feeds = ledger[slot].Feeds + 1 };
            motion = motion with { Fields = ledger };
        }
        else if (s.Visits % 5 == 1 && near.Length > 0)
        {
            seed = near[rng.Next(near.Length)].Terms;
            s = s with { FromFree = s.FromFree + 1 };
        }
        else if (s.Visits % 5 >= 3 && walks.Length > 0)
        {
            seed = walks[rng.Next(walks.Length)].Terms;
            s = s with { FromWalk = s.FromWalk + 1 };
        }
        else
        {
            var (f, divisor) = EndpointSource(ref plan, history, rng);
            seed = FieldPoint(f, divisor, p, out _);
            if (seed != null)
                s = s with { From48 = s.From48 + 1 };
        }
        int axis = rng.Next(3);
        long randomBefore = s.RandomDrop;
        int[]? point = seed == null ? null : (match ? null : MovePencils(seed, slot, axis, s.Ms, rng, ref motion))
            ?? PivotIdentity(seed, p, axis, AxisTarget(Formulas.Target(4), axis), rng, ref s, out _);
        if (point == null)
            s = s with { Skipped = s.Skipped + 1 };
        else
        {
            int rank = point.Length / 48;
            if (!HasProducts(point) || FieldResidual(point, p).Any(t => t != 0))
                throw new InvalidDataException("Lost pivot identity");
            bool record = rank < s.Best;
            arm = arm with
            {
                Starts = arm.Starts + 1,
                Records = arm.Records + (record ? 1 : 0),
                LastRecord = record ? arm.Visits + 1 : arm.LastRecord
            };
            s = s with { Best = Math.Min(s.Best, rank), Restored48 = s.Restored48 + (rank == 48 ? 1 : 0) };
            bool random = s.RandomDrop != randomBefore;
            if (rank <= 47)
            {
                if (random)
                    s = s with { RandomHits = s.RandomHits + 1 };
                var f = new int[2256];
                point.CopyTo(f, 0);
                if (rank < 47)
                    f = FillProducts(f, p);
                proof = LiftField(f, p, out int depth);
                s = s with { Hits = s.Hits + 1, Lifts = s.Lifts + (proof != null ? 1 : 0), Depth = Math.Max(depth, s.Depth) };
            }
            else if (rank <= 52)
            {
                bool save = true;
                if (rank == 48)
                {
                    string key = PivotKey(point, p);
                    bool same = seed!.Length == point.Length && PivotKey(seed, p) == key;
                    s = seed.Length != point.Length ? s with { Other48 = s.Other48 + 1 } :
                        same ? s with { Same48 = s.Same48 + 1 } : s with { Changed48 = s.Changed48 + 1 };
                    if (same || walks.Any(v => v.Terms.Length == point.Length && PivotKey(v.Terms, p) == key))
                    {
                        s = s with { Duplicate48 = s.Duplicate48 + 1 };
                        save = false;
                    }
                }
                if (save)
                {
                    if (walks.Length >= 8)
                        pool.Remove(walks.OrderBy(t => t.Terms.Length).Last());
                    pool.Add(new(p, point));
                    s = s with { Saved = s.Saved + 1, RandomSaved = s.RandomSaved + (random ? 1 : 0) };
                }
            }
        }
        if (match)
        {
            int shorter = point is { Length: < 49 * 48 } ? 1 : 0;
            s = six ? s with { SixSaved = s.SixSaved + s.Saved - savedBefore, SixShorter = s.SixShorter + shorter }
                : s with { SplitSaved = s.SplitSaved + s.Saved - savedBefore, SplitShorter = s.SplitShorter + shorter };
        }
        var cuts = data.Cuts;
        if (proof == null)
            proof = CutRound(plan, pool, slot, s.Ms, rng, ref cuts);
        fields[slot] = s with { Visits = s.Visits + 1, Ms = s.Ms + timer.Elapsed.TotalMilliseconds };
        plan = plan with { Pivots = data with { Fields = fields, Pool = pool.ToArray(), Motion = motion, Cuts = cuts } };
        return proof;
    }
    private static void ValidatePivots(CorePlan plan)
    {
        var run = plan.Pivots;
        ValidateMotion(run.Motion);
        ValidateCuts(run.Cuts);
        if (!run.Fields.Select(s => s.P).SequenceEqual(new[] { 3, 5, 7 }) ||
            run.Fields.Sum(s => s.Starts) != plan.Arms[23].Starts || run.Fields.Sum(s => s.Visits) != plan.Arms[23].Visits ||
            run.Fields.Any(s => s.SixStarts < s.SplitStarts || s.SixStarts - s.SplitStarts > 1 || s.SixSaved > s.SixStarts || s.SplitSaved > s.SplitStarts || s.SixShorter > s.SixStarts || s.SplitShorter > s.SplitStarts || s.Skipped + s.Starts != s.Visits || s.Lifts > s.Hits || s.Matrices > s.Dirty ||
                s.Same48 + s.Changed48 + s.Other48 > s.Restored48 || s.Duplicate48 > s.Restored48 || s.Absorbed > s.Decreased || !double.IsFinite(s.Ms) || s.Ms < 0) ||
            run.Pool.GroupBy(v => v.P).Any(g => g.Count() > 8))
            throw new InvalidDataException("Pivot ledger");
        foreach (var x in run.Pool)
            if (x.P is not (3 or 5 or 7) || x.Terms.Length % 48 != 0 || x.Terms.Length / 48 is < 48 or > 52 ||
                x.Terms.Any(v => v < 0 || v >= x.P) || !HasProducts(x.Terms) || FieldResidual(x.Terms, x.P).Any(v => v != 0))
                throw new InvalidDataException("Bad pivot walk");
    }

    private static void TestPivot47()
    {
        var rng = new Random(21247);
        foreach (int p in new[] { 3, 5, 7 })
        {
            TestJointSlices(p, rng);
            var table = ShiftTable(8, p);
            var m = new byte[256 * 48];
            var donors = new int[9][];
            for (int j = 0; j < 9; j++)
            {
                int[] u = Enumerable.Range(0, 16).Select(_ => rng.Next(p)).ToArray();
                int[] v = Enumerable.Range(0, 16).Select(_ => rng.Next(p)).ToArray();
                donors[j] = u.SelectMany(a => v.Select(b => a * b % p)).ToArray();
            }
            for (int i = 0; i < 256; i++)
                donors[0][i] = (donors[1][i] + donors[2][i]) % p;
            for (int j = 0; j < 9; j++)
                for (int i = 0; i < 256; i++)
                    m[256 * j + i] = (byte)donors[j][i];
            var ranks = ShiftRanks(m, table, p);
            for (int j = 0; j < table.Length; j++)
            {
                var x = table[j];
                var trial = new int[256];
                for (int k = 0; k < 256; k++)
                    trial[k] = (donors[0][k] + (x >> 12 & 7) * donors[x & 63][k] + (x >> 15 & 7) * donors[x >> 6 & 63][k]) % p;
                if (MatrixRank47(trial, p) != ranks[j])
                    throw new Exception("GPU donor chart failed");
            }
            if (ranks.Min() != 0)
                throw new Exception("Missed planted absorption");
            var stack = Enumerable.Range(0, 16).Select(_ => new int[256]).ToArray();
            int[] rank = new int[16];
            int[][] legs = Enumerable.Range(0, 16).Select(i => Enumerable.Range(0, 16).Select(j => j == i ? 1 : 0).ToArray()).ToArray();
            for (int i = 0; i < 3; i++)
            {
                stack[i][0] = 1;
                stack[i][17 * (i + 1)] = 1;
                rank[i] = 2;
            }
            int joined = 0;
            var shared = new List<int>();
            if (ShareMatrices(stack, legs, rank, p, 0, shared, rng, ref joined) != 2 || joined != 1 || shared.Count != 48)
                throw new Exception("Missing shared matrix");
            foreach (bool six in new[] { false, true })
                for (int j = 0; j < 768; j++)
                {
                    var point = ExpansionSeed(p, j, six);
                    if (point.Length != 49 * 48 || FieldResidual(point, p).Any(t => t != 0))
                        throw new Exception("Expansion control");
                }
            var f = FieldPoint(CoreFixture.Value.Full, 4, p, out _)!;
            var scrambled = f[48..].Concat(f[..48]).ToArray();
            for (int i = 0; i < 32; i++)
                scrambled[i] = Mod(-scrambled[i], p);
            if (PivotKey(scrambled, p) != PivotKey(f, p))
                throw new Exception("Pivot scaling key");
            TestTruncations(f, p);
            TestCuts(p);
            var tag = RankRationalCurve.Profile(f, p);
            if (tag != RankRationalCurve.Profile(scrambled, p))
                throw new Exception("Pencil permutation invariance");
            var rotated = new int[f.Length];
            for (int t = 0; t < 48; t++)
                for (int j = 0; j < 48; j++)
                    rotated[48 * t + j] = f[48 * t + (j + 16) % 48];
            if (RankRationalCurve.Profile(rotated, p) != tag)
                throw new Exception("Pencil rotation invariance");
            var step = RankRationalCurve.Walk(f, p, 0, new Random(5));
            if (step.Gauge != 63 || step.Dimension == 0)
                throw new Exception("Fixed-leg dimension");
            foreach (var g in step.Points)
            {
                if (FieldResidual(g, p).Any(z => z != 0))
                    throw new Exception("Inexact pencil step");
                for (int t = 0; t < 48; t++)
                    if (!g.AsSpan(48 * t, 16).SequenceEqual(f.AsSpan(48 * t, 16)))
                        throw new Exception("Changed fixed leg");
            }
            Console.WriteLine($"F{p} pencil tangent dimension {step.Dimension}, {step.Linear} linear, {step.Rational} rational endpoints.");
            scrambled[32] = (scrambled[32] + 1) % p;
            try
            {
                RankRationalCurve.Walk(scrambled, p, 1, new Random(0));
                throw new Exception("Accepted corrupt pencil parent");
            }
            catch (InvalidDataException) { }
            if (PivotKey(scrambled, p) == PivotKey(f, p))
                throw new Exception("Pivot key missed corruption");
            var stats = new PivotStats(p);
            for (int a = 0; a < 3; a++)
            {
                var point = PivotIdentity(f, p, a, AxisTarget(Formulas.Target(4), a), rng, ref stats, out _)!;
                if (FieldResidual(point, p).Any(t => t != 0))
                    throw new Exception("Pivot expansion mismatch");
                int[] plant = new int[47 * 48];
                for (int t = 0; t < 47; t++)
                    for (int b = 0; b < 3; b++)
                        plant[48 * t + b * 16 + t % 16] = 1;
                var target = Array.ConvertAll(FieldImage(plant, p), v => (int)v);
                var clean = PivotIdentity(plant, p, a, AxisTarget(target, a), rng, ref stats, out _)!;
                if (clean.Length > 47 * 48 || !FieldImage(clean, p).Select(v => (int)v).SequenceEqual(target))
                    throw new Exception("Missed planted pivot identity");
            }
        }
        Console.WriteLine("GPU pivot shifts, planted absorption and three field identities passed.");
    }
}
