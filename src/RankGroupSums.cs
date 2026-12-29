using System.Numerics;

internal static partial class RankGpu
{
    internal sealed record SumSearch(int Cursor = 0, long Proposals = 0, long NoPair = 0, long RankRejected = 0,
        long Stored = 0, long Families = 0, long FamilyRejected = 0, long Repeated = 0, long Screened = 0, long CodeRejected = 0,
        long GeometryChecks = 0, long SpanRejected = 0, long GeometryRejected = 0, long Deferred = 0, long JointRejected = 0,
        long Fits = 0, long Starts = 0, long Checked = 0, long Hits = 0, long Lifts = 0, int Errors = 513, int OriginalErrors = 513,
        long Combinations = 0, long NewSpans = 0, long DuplicateSpans = 0, long Covered = 0, long FamilyRepeats = 0,
        long AtWeight1 = 0, long AtWeight2 = 0, long AtWeight3 = 0, long AtWeight4 = 0, long ShortByOne = 0, int Closest = 365);

    private static partial class Pencils
    {
        public static object RetiredPairs() => new
        {
            residual = CoreHash,
            catalogue = BorderHash,
            field = 3,
            generator = "two-slice equal-tag GL",
            profiles = 15109,
            seeds = 60436,
            finalSets = new[] { 1656, 36270, 23765 },
            survivors = 0
        };

        static readonly Lazy<Restriction[]> sumProfiles = new(() => ListFor(2).Cases.Where(t =>
            Enumerable.Range(0, t.Map.Visible).Select(i => Leg(t.Seeds[0], i, 0)).Distinct().Count() == 4).ToArray());
        public static int SumProfileCount => sumProfiles.Value.Length;

        static int[][] GroupMatrices(int[] f, int[][] groups)
        {
            return groups.Select(g =>
            {
                var rows = new int[8];
                foreach (int j in g)
                {
                    int v = Leg(f, j, 2);
                    for (int i = 0; i < 8; i++)
                        rows[i] = Plus(rows[i], Scaled(v, f[24 * j + 8 + i]));
                }
                return rows;
            }).ToArray();
        }

        // A change in one free sum determines the two compensating changes.
        // Generate both free changes before imposing any of the four ranks.
        static (int X, int Y) Transfer(int[][] left, int[][] right, int k, Random rng)
        {
            int[][] triples = [[0, 1, k], [0, k, 1], [1, k, 0]];
            rng.Shuffle(triples);
            bool flip = rng.Next(2) == 0;
            for (int side = 0; side < 2; side++, flip = !flip)
            {
                var a = flip ? right : left;
                var b = flip ? left : right;
                foreach (var triple in triples)
                {
                    var common = Null([.. Null(a[triple[0]]), .. Null(a[triple[1]])]);
                    if (common.Length == 0)
                        continue;
                    int Sample(int[] rows)
                    {
                        int v = 0;
                        foreach (int z in rows)
                            v = Plus(v, Scaled(z, rng.Next(3)));
                        return v == 0 ? rows[rng.Next(rows.Length)] : v;
                    }
                    int x = Sample(common), y = Sample(b[triple[2]]);
                    return flip ? (y, x) : (x, y);
                }
            }
            return default;
        }

        // Pivot out a complete outer product at each step. A rank-deficient
        // nonzero sum can be split into exactly the requested number of terms.
        static bool FactorSum(int[] rows, int[] slots, int[] left, int[] right)
        {
            var matrix = rows.ToArray();
            int n = 0;
            for (int i = 0; i < 8; i++)
            {
                if (matrix[i] == 0)
                    continue;
                if (n == slots.Length)
                    return false;
                int v = Normalize(matrix[i]);
                int k = BitOperations.TrailingZeroCount((uint)(v & 255));
                int u = 0;
                for (int j = 0; j < 8; j++)
                {
                    int z = At(matrix[j], k);
                    u = Plus(u, Scaled(1 << j, z));
                    matrix[j] = Plus(matrix[j], Neg(Scaled(v, z)));
                }
                left[slots[n]] = u;
                right[slots[n]] = v;
                n++;
            }
            if (n == 0)
            {
                if (slots.Length < 2)
                    return false;
                left[slots[0]] = left[slots[1]] = right[slots[0]] = 1;
                right[slots[1]] = 256;
                n = 2;
            }
            while (n < slots.Length)
            {
                left[slots[n]] = left[slots[0]];
                right[slots[n]] = right[slots[0]] = Neg(right[slots[0]]);
                n++;
            }
            return true;
        }

        static int[]? ChangeSums(Restriction item, Random rng, ref SumSearch stats, out int[][] groups)
        {
            int m = item.Map.Visible;
            var source = item.Seeds[rng.Next(item.Seeds.Length)];
            int[] tags = Enumerable.Range(0, m).Select(i => Leg(source, i, 0)).ToArray();
            var parts = Enumerable.Range(0, m).GroupBy(i => tags[i]).Select(g => g.ToArray()).ToArray();
            rng.Shuffle(parts);
            groups = parts;
            int[] t = parts.Select(g => tags[g[0]]).ToArray();
            int[][] left = parts.Select(g => g.Select(i => Leg(source, i, 1)).ToArray()).ToArray();
            int[][] right = parts.Select(g => g.Select(i => Leg(source, i, 2)).ToArray()).ToArray();
            var first = Transfer(left, right, 2, rng);
            var second = Transfer(left, right, 3, rng);
            if (first.X == 0 || second.X == 0 || Normalize(first.X) == Normalize(second.X) && Normalize(first.Y) == Normalize(second.Y))
            {
                stats = stats with { NoPair = stats.NoPair + 1 };
                return null;
            }
            var sums = GroupMatrices(source, parts);
            for (int k = 2; k <= 3; k++)
            {
                var (x, y) = k == 2 ? first : second;
                int a = 0, b = 0;
                for (int i = 1; i <= 2; i++)
                    for (int j = 1; j <= 2; j++)
                        if (Plus(Plus(Scaled(t[0], i), Scaled(t[1], j)), t[k]) == 0)
                        {
                            a = i;
                            b = j;
                        }
                if (a == 0)
                    throw new InvalidDataException("Invalid ternary tags");
                for (int i = 0; i < 8; i++)
                {
                    int change = Scaled(y, At(x, i));
                    sums[k][i] = Plus(sums[k][i], change);
                    sums[0][i] = Plus(sums[0][i], Scaled(change, a));
                    sums[1][i] = Plus(sums[1][i], Scaled(change, b));
                }
            }
            int[] l = new int[m], r = new int[m];
            for (int i = 0; i < 4; i++)
                if (!FactorSum(sums[i], parts[i], l, r))
                {
                    stats = stats with { RankRejected = stats.RankRejected + 1 };
                    return null;
                }
            if (item.Seeds.Any(seed => GroupMatrices(seed, parts).Zip(sums).All(p => p.First.SequenceEqual(p.Second))))
            {
                stats = stats with { Stored = stats.Stored + 1 };
                return null;
            }
            var f = DecodeFactors(tags, l, r);
            if (!GroupMatrices(f, parts).Zip(sums).All(p => p.First.SequenceEqual(p.Second)))
                throw new InvalidDataException("Group factorization mismatch");
            return f;
        }

        // Relax an entire tag to a free rectangle. Project all other
        // interchangeable groups off one side. Enumerate fixed singleton terms.
        static bool FamilyPossible(int[] f, int[][] groups, ushort[] data, int m, bool all = false, bool dual = true)
        {
            var fixedSlots = groups.Where(g => g.Length == 1).Select(g => g[0]).ToArray();
            var variable = groups.Where(g => g.Length > 1).OrderByDescending(g => g.Length).ToArray();
            if (variable.Length == 0)
                return true;
            var bounds = new int[364];
            var piv = new int[8];
            for (int pivot = 0; pivot < (all ? variable.Length : 1); pivot++)
            {
                (variable[0], variable[pivot]) = (variable[pivot], variable[0]);
                for (int mask = 0; mask < 1 << (variable.Length - 1); mask++)
                {
                    int[] Transform(int side, int bit, out int count, out int before)
                    {
                        var omit = variable.Skip(1).Where((_, i) => (mask >> i & 1) == bit).SelectMany(g => g).Select(i => Leg(f, i, side)).ToArray();
                        var keep = Null(omit);
                        var lower = Null([.. omit, .. variable[0].Select(i => Leg(f, i, side))]);
                        var basis = lower.ToList();
                        foreach (int v in keep)
                            if (Reduce([.. basis, v], piv) > basis.Count)
                                basis.Add(v);
                        count = basis.Count;
                        before = lower.Length;
                        return basis.ToArray();
                    }
                    var a = Transform(1, 0, out int h, out int u);
                    var b = Transform(2, 1, out int w, out int v);
                    int band = ((1 << v) - 1) * 257;
                    int Image(int z)
                    {
                        int p = 0;
                        for (int j = 0; j < w; j++)
                            p |= Scaled(1 << j, Dot(z, b[j]));
                        return p;
                    }
                    var table = new List<int[]> { new int[h] };
                    foreach (int j in fixedSlots)
                    {
                        int r = Image(Leg(f, j, 2)), l = Leg(f, j, 1);
                        int n = table.Count;
                        for (int k = 1; k <= 2; k++)
                            for (int x = 0; x < n; x++)
                            {
                                int[] rows = table[x].ToArray();
                                for (int i = 0; i < h; i++)
                                    rows[i] = Plus(rows[i], Scaled(r, k * Dot(l, a[i]) % 3));
                                table.Add(rows);
                            }
                    }
                    var transformed = new int[h];
                    var rows8 = new int[8];
                    var z8 = new int[8];
                    for (int k = 0; k < 364; k++)
                    {
                        if (bounds[k] >= 5)
                            continue;
                        for (int i = 0; i < 8; i++)
                            rows8[i] = data[8 * (m + k) + i];
                        for (int i = 0; i < h; i++)
                            transformed[i] = Image(Mul(a[i], rows8));
                        int min = 5;
                        foreach (var term in table)
                        {
                            for (int i = 0; i < h; i++)
                                z8[i] = Plus(transformed[i], term[i]);
                            int r = Reduce(z8.AsSpan(0, u), piv);
                            if (r >= min)
                                continue;
                            for (int i = 0; i < h; i++)
                                z8[i] &= band;
                            min = Math.Min(min, r + Reduce(z8.AsSpan(0, h), piv) - Reduce(z8.AsSpan(0, u), piv));
                            if (min <= bounds[k])
                                break;
                        }
                        bounds[k] = Math.Max(bounds[k], min);
                    }
                    // Lower bounds need not have a linear kernel. Defer those.
                    if (!bounds.Contains(0))
                    {
                        // A dual basis kills five hidden terms in each direction.
                        if (dual && Reduce(contractions[0].Where((_, i) => bounds[i] <= 10 - m).ToArray(), piv) < 6)
                            return false;
                        if (!FitsCode(Array.ConvertAll(bounds, x => x << 16), 6, 15 - m, 4, out _))
                            return false;
                    }
                }
            }
            return true;
        }

        // Normalize the entire visible matrix space in original coordinates.
        // Different bases of the same space have the same contraction minima.
        static byte[] SumSpanKey(Pattern map, int[] f)
        {
            int m = map.Visible;
            var rows = new int[m][];
            for (int j = 0; j < m; j++)
            {
                int a = Mul(Leg(f, j, 1), map.Dual[1]), b = Mul(Leg(f, j, 2), map.Dual[2]);
                rows[j] = Enumerable.Range(0, 8).Select(i => Scaled(b, At(a, i))).ToArray();
            }
            int rank = 0;
            for (int col = 0; col < 64 && rank < m; col++)
            {
                int Cell(int i) => At(rows[i][col / 8], col % 8);
                int p = rank;
                while (p < m && Cell(p) == 0)
                    p++;
                if (p == m)
                    continue;
                (rows[rank], rows[p]) = (rows[p], rows[rank]);
                if (Cell(rank) == 2)
                    for (int k = 0; k < 8; k++)
                        rows[rank][k] = Neg(rows[rank][k]);
                for (int i = 0; i < m; i++)
                    if (i != rank && Cell(i) != 0)
                    {
                        int z = Cell(i);
                        for (int k = 0; k < 8; k++)
                            rows[i][k] = Plus(rows[i][k], Neg(Scaled(rows[rank][k], z)));
                    }
                rank++;
            }
            using var stream = new MemoryStream();
            using var writer = new BinaryWriter(stream);
            writer.Write("rank47/group-sums/F3/v1/" + CoreHash);
            writer.Write(map.Case);
            writer.Write(m);
            foreach (var row in rows.Take(rank))
                foreach (int v in row)
                    writer.Write((ushort)v);
            return stream.ToArray();
        }

        // Search for one linear assignment of the low-weight codewords,
        // using a complement to the directions that vanish modulo the visible span.
        // -2 means span rejection, -1 exhausted, 0 unresolved, +1 compatible.
        static int Embedding(int[] scores, int hidden, int budget = 120000)
        {
            var dirs = contractions[0];
            var rank = new int[65536];
            for (int i = 0; i < dirs.Length; i++)
                rank[dirs[i]] = rank[Neg(dirs[i])] = scores[i] >> 16;
            var kernel = dirs.Where(v => rank[v] == 0).ToArray();
            int[] piv = new int[8];
            int d = 6 - Reduce(kernel, piv);
            if (d == 0)
                return 1;
            int[] complement = unit.Take(6).Where((_, i) => piv[i] == 0).ToArray();
            int redundancy = hidden - d;
            if (redundancy > 3 || redundancy < 0)
                return 0;
            int[] Vectors(int length) => points.Where(t => ((t | t >> 8) & 255) < (1 << length)).ToArray();
            int[] axes = [0, .. Vectors(redundancy)];
            var domain = Vectors(d);
            var possible = domain.Select(t => Mul(t, complement)).ToArray();
            int[] targetCount = new int[5], targetDim = new int[5];
            for (int j = 1; j <= 4; j++)
            {
                var low = possible.Where(v => rank[v] <= j).ToArray();
                targetCount[j] = low.Length;
                targetDim[j] = Reduce(low, piv);
            }
            if (targetDim[redundancy + 1] < d)
                return -2;
            int[] cols = new int[d];
            bool any = false;
            int Weight(int x) => BitOperations.PopCount((uint)x) + BitOperations.PopCount((uint)Mul(x, cols));
            int Visit(int n, int start)
            {
                if (n < d)
                {
                    for (int j = start; j < axes.Length; j++)
                    {
                        if (axes[j] == 0 && targetCount[1] == 0)
                            continue;
                        cols[n] = axes[j];
                        int result = Visit(n + 1, j);
                        if (result >= 0)
                            return result;
                    }
                    return -1;
                }
                var weights = domain.Select(Weight).ToArray();
                for (int t = 1; t <= 4; t++)
                {
                    var low = domain.Where((_, i) => weights[i] <= t).ToArray();
                    if (low.Length > targetCount[t] || Reduce(low, piv) > targetDim[t])
                        return -1;
                }
                any = true;
                List<int> basis = [];
                foreach (var i in Enumerable.Range(0, domain.Length).OrderBy(j => weights[j]))
                {
                    if (Reduce([.. basis, domain[i]], piv) > basis.Count)
                        basis.Add(domain[i]);
                    if (basis.Count == d)
                        break;
                }
                int[] image = new int[d];
                var levels = Enumerable.Range(0, d).Select(t => domain.Where(v => BitOperations.Log2((uint)((v | v >> 8) & 255)) == t)
                    .Select(v => (v, cost: Weight(Mul(v, basis.ToArray())))).Where(q => q.cost <= 4).ToArray()).ToArray();
                int Assign(int t)
                {
                    if (t == d)
                        return 1;
                    foreach (int v in possible)
                    {
                        if (--budget < 0)
                            return 0;
                        if (rank[v] > Weight(basis[t]))
                            continue;
                        image[t] = v;
                        if (Reduce(image.AsSpan(0, t + 1), piv) != t + 1)
                            continue;
                        for (int sign = 1; sign <= (t == 0 ? 1 : 2); sign++)
                        {
                            image[t] = Scaled(v, sign);
                            bool valid = true;
                            foreach (var (q, cost) in levels[t])
                                if (rank[Mul(q, image)] > cost)
                                {
                                    valid = false;
                                    break;
                                }
                            if (!valid)
                                continue;
                            int result = Assign(t + 1);
                            if (result >= 0)
                                return result;
                        }
                    }
                    return -1;
                }
                return Assign(0);
            }
            int status = Visit(0, 0);
            return status < 0 && !any ? -2 : status;
        }

        // The relaxed bound depends on the grouped spans and singleton terms.
        // Store only rejected tuples, and leave passing families free to vary bases.
        static byte[] FamilyKey(Restriction item, int[] f)
        {
            using var stream = new MemoryStream();
            using var writer = new BinaryWriter(stream);
            writer.Write("rank47/family/F3/v1");
            writer.Write(Convert.FromHexString(CoreHash));
            writer.Write(item.Index);
            for (int i = 0; i < item.Map.Visible; i++)
            {
                writer.Write((ushort)Leg(f, i, 0));
                writer.Write((ushort)Leg(f, i, 1));
                writer.Write((ushort)Leg(f, i, 2));
            }
            return stream.ToArray();
        }

        static int[]? EvaluateSpan(Restriction item, float[] target, ushort[] data, int[] f,
            ref SumSearch s, ref CoreArm arm, Random rng, int count, StartIndex? db)
        {
            int m = item.Map.Visible;
            var old = s;
            int[]? proof = null;
            var key = FactorKey(item.Map, f);
            if (db != null && !db.Admit(key))
                s = s with { Repeated = s.Repeated + 1 };
            else if (db != null && !db.Admit(SumSpanKey(item.Map, f)))
                s = s with { DuplicateSpans = s.DuplicateSpans + 1, Covered = s.Covered + 1 };
            else
            {
                int[] scores = Screen(data, f, 2, m, 4);
                s = s with
                {
                    Covered = s.Covered + (db == null ? 0 : 2),
                    NewSpans = s.NewSpans + 1,
                    Screened = s.Screened + 1,
                    Combinations = s.Combinations + 364 * (long)Math.Pow(3, m)
                };
                if (!FitsCode(scores, 6, 15 - m, 4, out _, out int level, out int gap))
                    s = s with
                    {
                        CodeRejected = s.CodeRejected + 1,
                        AtWeight1 = s.AtWeight1 + (level == 1 ? 1 : 0),
                        AtWeight2 = s.AtWeight2 + (level == 2 ? 1 : 0),
                        AtWeight3 = s.AtWeight3 + (level == 3 ? 1 : 0),
                        AtWeight4 = s.AtWeight4 + (level == 4 ? 1 : 0),
                        ShortByOne = s.ShortByOne + (gap == 1 ? 1 : 0),
                        Closest = Math.Min(s.Closest, gap)
                    };
                else
                {
                    int fit = Embedding(scores, 15 - m);
                    s = s with { GeometryChecks = s.GeometryChecks + 1 };
                    if (fit == -2)
                        s = s with { SpanRejected = s.SpanRejected + 1 };
                    else if (fit < 0)
                        s = s with { GeometryRejected = s.GeometryRejected + 1 };
                    else if (fit == 0)
                        s = s with { Deferred = s.Deferred + 1 };
                    else if (Joint(target, f, 2, m) < 0)
                        s = s with { JointRejected = s.JointRejected + 1 };
                    else
                    {
                        var run = new ExactRun(BorderHash);
                        proof = FitRestriction(item, target, data, scores, f, rng, count, ref run, ref arm);
                        s = s with
                        {
                            Fits = s.Fits + 1,
                            Starts = s.Starts + count,
                            Checked = s.Checked + run.Checked,
                            Errors = Math.Min(s.Errors, run.Errors),
                            OriginalErrors = Math.Min(s.OriginalErrors, run.OriginalErrors),
                            Hits = s.Hits + run.Hits,
                            Lifts = s.Lifts + run.Lifts
                        };
                    }
                    var w = new ExactWitness(item.Index, item.Map.Case, 2, m, f, scores, fit <= 0 ? "geometry-" + fit :
                        s.Fits == old.Fits ? "joint-sums" : "sum-fit");
                    db?.Witness(key, System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(w));
                }
            }
            return proof;
        }

        public static int[]? GroupRound(ref CorePlan plan, ref CoreArm arm, Random rng, int count, StartIndex? db)
        {
            var old = plan.Sums;
            var item = sumProfiles.Value[old.Cursor];
            var s = old with { Proposals = old.Proposals + 1, Cursor = (old.Cursor + 1) % SumProfileCount };
            int[]? proof = null;
            var f = ChangeSums(item, rng, ref s, out var groups);
            if (f != null)
            {
                int m = item.Map.Visible;
                var target = Tensor(MapTerms(FieldControl(3), item.Map, false));
                if (!Tensor(f).AsSpan(0, 128).SequenceEqual(target.AsSpan(0, 128)))
                    throw new InvalidDataException("Group sums changed the defining slices");
                var data = ContractInput(target, 2, m);
                s = s with { Families = s.Families + 1 };
                var family = FamilyKey(item, f);
                if (db?.KnownRestriction(family) == true)
                    s = s with { FamilyRepeats = s.FamilyRepeats + 1 };
                else if (!FamilyPossible(f, groups, data, m))
                {
                    bool added = db?.Admit(family) == true;
                    s = s with { FamilyRejected = s.FamilyRejected + 1, Covered = s.Covered + (added ? 1 : 0) };
                }
                else
                {
                    ChangeBasis(f, 2, m, rng, rng.Next(1, 25));
                    if (!Tensor(f).AsSpan(0, 128).SequenceEqual(target.AsSpan(0, 128)))
                        throw new InvalidDataException("Factor change lost a slice");
                    proof = EvaluateSpan(item, target, data, f, ref s, ref arm, rng, count, db);
                }
            }
            if (s.OriginalErrors < old.OriginalErrors)
                arm = arm with { Records = arm.Records + 1, LastRecord = arm.Visits + 1 };
            plan = plan with { Sums = s };
            return proof;
        }
    }
}
