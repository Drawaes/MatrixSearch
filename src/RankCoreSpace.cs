using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "core_space_lines")]
    private static unsafe partial int SpaceKernel(int* input, int* output, int prime, int count, int capacity);

    // Rows are maintained in reduced echelon form, with optional coordinates
    // after column 63 recording the row combinations for exact reconstruction.
    private sealed class PairSpan(int p, int width = 64)
    {
        public readonly List<int[]> Rows = [];
        public readonly List<int> Keys = [];
        public void Reduce(int[] x)
        {
            for (int i = 0; i < Rows.Count; i++)
                Subtract(x, Rows[i], x[Keys[i]]);
        }
        private void Subtract(int[] x, int[] row, int z)
        {
            if (z == 0)
                return;
            for (int j = 0; j < x.Length; j++)
                x[j] = Mod(x[j] - z * row[j], p);
        }
        public bool Add(int[] source)
        {
            int[] x = (int[])source.Clone();
            Reduce(x);
            int k = Array.FindIndex(x, 0, width, z => z != 0);
            if (k < 0)
                return false;
            int inv = Reciprocal(x[k], p);
            for (int j = 0; j < x.Length; j++)
                x[j] = x[j] * inv % p;
            foreach (var row in Rows)
                Subtract(row, x, row[k]);
            int i = Keys.BinarySearch(k);
            Keys.Insert(~i, k);
            Rows.Insert(~i, x);
            return true;
        }
        public bool Contains(int[] x)
        {
            Reduce(x);
            return !x.AsSpan(0, width).ContainsAnyExcept(0);
        }
        // Reduced rows make the pivot coordinates the unique coefficients.
        // Reject at the first inconsistent entry without copying the matrix.
        public bool ContainsDirection(int[] x)
        {
            Span<int> active = stackalloc int[width];
            int n = 0;
            for (int i = 0; i < Keys.Count; i++)
                if (x[Keys[i]] != 0)
                    active[n++] = i;
            for (int j = 0; j < width; j++)
            {
                int z = x[j];
                for (int k = 0; k < n; k++)
                {
                    int i = active[k];
                    if (Keys[i] > j)
                        break;
                    z -= x[Keys[i]] * Rows[i][j];
                }
                if (z % p != 0)
                    return false;
            }
            return true;
        }
        public ulong Hash()
        {
            ulong h = 14695981039346656037UL;
            foreach (var row in Rows)
                foreach (int a in row)
                    h = unchecked((h ^ (uint)a) * 1099511628211UL);
            return h;
        }
    }

    internal sealed record SpaceSeed(int P, int Axis, int[] Pairs, int Independent, int Novel, ulong Key, int[]? Partial = null);
    internal sealed record SpaceStats(long Directions = 0, long Truncated = 0, long Repeated = 0, long Outside = 0,
        long Hits = 0, long Lifts = 0, long RankPruned = 0, long Crosses = 0, int Best = 0, int BestNovel = 0,
        SpaceSeed[]? Pool = null, ulong[]? Recent = null, long Expanded = 0, long FromBlocks = 0,
        long PairPruned = 0, long Rebuilt = 0, long Retired = 0, long PairChecked = 0);
    private sealed record SpaceProblem(int P, int Axis, int[][] Slices, int[][] Pairs, PairSpan Original);
    private sealed record SpaceBatch(PairSpan Space, int[] Generators, ulong Key);
    private sealed record SpaceFit(int Rank, int Novel, int[]? Factors, int Count, bool Truncated, int[] Partial);

    private static int[] PairVector(int[] pair, int p, int width = 64)
    {
        int[] x = new int[width];
        for (int j = 0; j < 64; j++)
            x[j] = pair[j / 8] * pair[8 + j % 8] % p;
        return x;
    }
    private static SpaceProblem MakeSpaceProblem(int[] target, int[] reference, int p, int a)
    {
        var slices = Enumerable.Range(0, 8).Select(_ => new int[64]).ToArray();
        for (int n = 0; n < 512; n++)
        {
            int i = n / 64, j = n / 8 % 8, k = n % 8;
            slices[a == 0 ? i : a == 1 ? j : k][a == 0 ? j * 8 + k : a == 1 ? k * 8 + i : i * 8 + j] = target[n];
        }
        var original = new PairSpan(p);
        var pairs = new List<int[]>();
        for (int t = 0; t < reference.Length; t += 24)
        {
            var pair = new int[16];
            for (int j = 0; j < 16; j++)
                pair[j] = reference[t + (8 * (a + 1) + j) % 24];
            pairs.Add(pair);
            original.Add(PairVector(pair, p));
        }
        return new(p, a, slices, pairs.ToArray(), original);
    }
    private static int[] FieldControl(int p) => Array.ConvertAll(CoreFixture.Value.Control, x => Mod(x * Reciprocal(4 % p, p), p));
    private static int[] FieldTarget(int p) => Array.ConvertAll(CoreFixture.Value.Target, x => Mod(x * Reciprocal(64 % p, p), p));
    private static readonly Lazy<SpaceProblem[]> SpaceProblems = new(() =>
        (from p in new[] { 3, 5 }
         from a in Enumerable.Range(0, 3)
         select MakeSpaceProblem(FieldTarget(p), FieldControl(p), p, a)).ToArray());

    // A rank-r slice contributes r rank-one directions at a cost of at
    // most r-1 extension dimensions. Random pivots and elementary changes
    // of factorization give different extensions for the same contraction.
    private static List<int[]> SplitSlice(SpaceProblem problem, Random rng)
    {
        int p = problem.P;
        int[] x = new int[64];
        for (int i = 0; i < 8; i++)
        {
            int z = rng.Next(p);
            for (int j = 0; j < 64; j++)
                x[j] = (x[j] + z * problem.Slices[i][j]) % p;
        }
        List<int[]> parts = [];
        while (true)
        {
            int k = rng.Next(64), seen = 0;
            while (x[k] == 0 && seen < 64)
            {
                k = (k + 1) % 64;
                seen++;
            }
            if (seen == 64)
                break;
            int[] q = new int[16];
            int inv = Reciprocal(x[k], p);
            for (int i = 0; i < 8; i++)
            {
                q[i] = x[8 * i + k % 8];
                q[8 + i] = x[8 * (k / 8) + i] * inv % p;
            }
            for (int j = 0; j < 64; j++)
                x[j] = Mod(x[j] - q[j / 8] * q[j % 8 + 8], p);
            parts.Add(q);
        }
        int steps = rng.Next(1, 10);
        if (parts.Count > 1)
            for (int i = 0; i < steps; i++)
            {
                var u = parts[rng.Next(parts.Count)];
                var v = parts[rng.Next(parts.Count)];
                if (u == v)
                    continue;
                for (int j = 0; j < 8; j++)
                {
                    u[j] = (u[j] + v[j]) % p;
                    v[8 + j] = Mod(v[8 + j] - u[8 + j], p);
                }
            }
        return parts;
    }
    private static SpaceBatch ExtendSpace(SpaceProblem problem, int budget, IEnumerable<int[]> proposals, Random rng)
    {
        var space = new PairSpan(problem.P);
        foreach (var row in problem.Slices)
            space.Add(row);
        var generators = new List<int>();
        void Offer(int[] pair)
        {
            if (space.Rows.Count < budget && space.Add(PairVector(pair, problem.P)))
                generators.AddRange(pair);
        }
        foreach (var pair in proposals)
        {
            Offer(pair);
            if (space.Rows.Count >= budget)
                break;
        }
        while (space.Rows.Count < budget)
            Offer(Enumerable.Range(0, 16).Select(_ => rng.Next(problem.P)).ToArray());
        return new(space, generators.ToArray(), space.Hash());
    }

    private static SpaceBatch ProposeSpace(SpaceProblem problem, int budget, SpaceSeed[] parents, int route, Random rng)
    {
        List<int[]> proposals = [];
        if (route == 0 || route == 3 && parents.Length == 0)
        {
            var shuffled = problem.Pairs.ToArray();
            rng.Shuffle(shuffled);
            proposals.AddRange(shuffled.Take(route == 0 ? budget : rng.Next(1, 5)));
        }
        if (route == 7 && parents.Length != 0)
        {
            var champion = parents.MaxBy(t => t.Independent)!;
            var genes = champion.Pairs.Chunk(16).ToArray();
            rng.Shuffle(genes);
            var last = genes[^1];
            int j = rng.Next(16);
            last[j] = (last[j] + rng.Next(1, problem.P)) % problem.P;
            proposals.AddRange(genes);
        }
        if (route == 3 && parents.Length > 0)
        {
            var a = parents[rng.Next(parents.Length)];
            var basis = new PairSpan(problem.P);
            foreach (var row in problem.Slices)
                basis.Add(row);
            foreach (var pair in a.Pairs.Chunk(16))
                basis.Add(PairVector(pair, problem.P));
            var b = parents.Where(t => t.Key != a.Key).MaxBy(t => t.Pairs.Chunk(16)
                .Count(pair => !basis.Contains(PairVector(pair, problem.P))));
            var genes = a.Pairs.Chunk(16).Concat(b?.Pairs.Chunk(16) ?? []).ToArray();
            rng.Shuffle(genes);
            proposals.AddRange(genes.Take(rng.Next(2, 7)));
        }
        if (route != 2)
        {
            for (int h = 0; h < 2; h++)
            {
                var parts = SplitSlice(problem, rng);
                if (route == 1)
                    for (int t = 0; t < 5; t++)
                    {
                        var other = SplitSlice(problem, rng);
                        if (other.Count > 0 && other.Count < parts.Count)
                            parts = other;
                    }
                proposals.AddRange(parts);
            }
        }
        return ExtendSpace(problem, budget, proposals, rng);
    }

    // Replace two terms by three whose sum is identical, then sample a
    // different pair span. Random cyclic orientation varies the changed legs.
    private static int[] ExpandFieldTerms(int[] reference, int p, Random rng)
    {
        var terms = reference.Chunk(24).ToList();
        int steps = rng.Next(2, 8);
        for (int t = 0; t < steps; t++)
        {
            int i = rng.Next(terms.Count), j = (i + rng.Next(1, terms.Count)) % terms.Count;
            var f = terms[i];
            var g = terms[j];
            int a = 8 * rng.Next(3), b = (a + 8) % 24, c = (b + 8) % 24;
            int u = rng.Next(1, p), v = rng.Next(1, p);
            var x = f.ToArray();
            var y = g.ToArray();
            int[] z = new int[24];
            for (int k = 0; k < 8; k++)
            {
                x[b + k] = Mod(f[b + k] - u * g[b + k], p);
                y[a + k] = (g[a + k] + v * f[a + k]) % p;
                z[a + k] = f[a + k];
                z[b + k] = g[b + k];
                z[c + k] = Mod(u * f[c + k] - v * g[c + k], p);
            }
            if (!x.AsSpan(b, 8).ContainsAnyExcept(0) || !y.AsSpan(a, 8).ContainsAnyExcept(0) ||
                !z.AsSpan(c, 8).ContainsAnyExcept(0))
                continue;
            terms[i] = x;
            terms[j] = y;
            terms.Add(z);
        }
        return terms.SelectMany(t => t).ToArray();
    }

    private static SpaceBatch ExpandedSpace(SpaceProblem problem, int[] reference, int budget, Random rng)
    {
        var terms = ExpandFieldTerms(reference, problem.P, rng);
        var pairs = terms.Chunk(24).Select(t => Enumerable.Range(0, 16)
            .Select(j => t[(8 * (problem.Axis + 1) + j) % 24]).ToArray()).ToArray();
        rng.Shuffle(pairs);
        return ExtendSpace(problem, budget, pairs, rng);
    }

    private static unsafe SpaceFit[] InspectSpaces(SpaceProblem problem, SpaceBatch[] batch, int budget)
    {
        const int cap = 1024, stride = 2 * cap + 1;
        int p = problem.P;
        int[] input = new int[batch.Length * 1041], result = new int[batch.Length * stride];
        for (int n = 0; n < batch.Length; n++)
        {
            var space = batch[n].Space;
            if (space.Rows.Count > 16)
                throw new InvalidOperationException("Space exceeds CUDA buffer");
            for (int i = 0; i < space.Rows.Count; i++)
            {
                space.Rows[i].CopyTo(input, 1041 * n + 65 * i);
                input[1041 * n + 65 * i + 64] = space.Keys[i];
            }
            input[n * 1041 + 1040] = space.Rows.Count;
        }
        fixed (int* x = input, y = result)
        {
            int rc = SpaceKernel(x, y, p, batch.Length, cap);
            if (rc != 0)
                throw new InvalidOperationException($"CUDA space solver failed ({rc})");
        }
        var fits = new SpaceFit[batch.Length];
        for (int n = 0; n < batch.Length; n++)
        {
            int count = result[n * stride];
            var pairs = new List<int[]>();
            var span = new PairSpan(p);
            var novel = new PairSpan(p);
            var codes = new List<long>();
            for (int i = 0; i < Math.Min(count, cap); i++)
                codes.Add(((long)result[n * stride + 2 * i + 1] << 32) | (uint)result[n * stride + 2 * i + 2]);
            codes.Sort();
            foreach (long code in codes)
            {
                int[] pair = new int[16];
                int a = (int)(code >> 32), b = (int)(code & 0xffffffff);
                for (int i = 0; i < 8; i++, a /= p, b /= p)
                {
                    pair[i] = a % p;
                    pair[i + 8] = b % p;
                }
                int[] x = PairVector(pair, p, 80);
                if (!batch[n].Space.Contains(x[..64]))
                    throw new InvalidOperationException("Invalid CUDA pair");
                var remainder = x[..64];
                if (!problem.Original.Contains(remainder))
                    novel.Add(remainder);
                if (pairs.Count == budget)
                    continue;
                x[64 + pairs.Count] = 1;
                if (span.Add(x))
                    pairs.Add(pair);
            }
            int[] f = new int[24 * pairs.Count];
            bool complete = true;
            int axis = problem.Axis;
            for (int i = 0; i < 8; i++)
            {
                int[] v = new int[80];
                problem.Slices[i].CopyTo(v, 0);
                if (!span.Contains(v))
                    complete = false;
                for (int j = 0; j < pairs.Count; j++)
                    f[24 * j + 8 * axis + i] = Mod(-v[64 + j], p);
            }
            for (int j = 0; j < pairs.Count; j++)
                for (int k = 0; k < 16; k++)
                    f[j * 24 + (8 * (axis + 1) + k) % 24] = pairs[j][k];
            f = f.Chunk(24).Where(t => t.AsSpan(8 * axis, 8).ContainsAnyExcept(0)).SelectMany(t => t).ToArray();
            fits[n] = new(pairs.Count, novel.Rows.Count, complete ? f : null, count, count > cap, f);
        }
        return fits;
    }

    private static int[]? TryCoreLift(int[] candidate, int p, out int depth)
    {
        if (candidate.Length == 0 || candidate.Length > 360 || candidate.Length % 24 != 0 || CoreErrors(candidate, p) != 0)
            throw new InvalidOperationException("Core identity mismatch");
        // Preserve the 47-slot promotion contract if the pair solve uses fewer terms.
        while (candidate.Length < 360)
        {
            var copy = candidate[..24];
            candidate = [.. candidate, .. copy];
            for (int j = 0; j < 8; j++)
            {
                candidate[j] = 2 * copy[j] % p;
                candidate[candidate.Length - 24 + j] = Mod(-copy[j], p);
            }
        }
        var full = ModularCore(candidate, p);
        if (!HasProducts(full) || FieldResidual(full, p).Any(x => x != 0))
            throw new InvalidOperationException("Invalid modular core embedding");
        return LiftField(full, p, out depth);
    }

    private static int[]? SpaceRound(ref CorePlan plan, Random rng, ref CoreArm arm)
    {
        int slot = (int)(arm.Visits % 6);
        var problem = SpaceProblems.Value[slot];
        int p = problem.P;
        var stats = plan.Spaces ?? new();
        var parents = (stats.Pool ?? []).Where(s => s.P == p && s.Axis == problem.Axis).ToArray();
        var seen = (stats.Recent ?? []).ToHashSet();
        var batch = new List<SpaceBatch>();
        long crosses = 0, repeated = 0, pruned = 0, expanded = 0, fromBlocks = 0;
        var blocks = (plan.Blocks?.Pool ?? []).Where(b => b.P == p).ToArray();
        // Reject extensions confined to the reference span. The exhaustive
        // span test is cached per field and orientation, not inferred from loss.
        bool rigid = RigidSpaces.Value[slot];
        var limits = SpaceLimits.Value[slot];
        bool constrained = limits.Leaders.Length > 0;
        long pairPruned = 0, rebuilt = 0, pairChecked = 0;
        for (int t = 0; t < 64 && batch.Count < 32; t++)
        {
            int route = rng.Next(12) switch
            {
                0 or 1 => 3,
                2 => 2,
                3 or 4 => 1,
                5 => 4,
                6 when blocks.Length > 0 => 5,
                10 or 11 when constrained || parents.Length > 0 => 7,
                _ => 6
            };
            SpaceBatch s;
            if (route == 5)
            {
                var pairs = MakeSpaceProblem(FieldTarget(p), blocks[rng.Next(blocks.Length)].Values, p, problem.Axis).Pairs;
                rng.Shuffle(pairs);
                s = ExtendSpace(problem, 15, pairs.Take(rng.Next(2, 7)).Concat(SplitSlice(problem, rng)), rng);
            }
            else if (route == 6)
                s = ExpandedSpace(problem, FieldControl(p), 15, rng);
            else if (route == 7 && constrained)
                s = limits.Rebuild(problem, parents, rng);
            else
                s = ProposeSpace(problem, 15, parents, route, rng);
            if (rigid && s.Generators.Chunk(16).All(v => problem.Original.Contains(PairVector(v, p))))
            {
                pruned++;
                continue;
            }
            if (!seen.Add(s.Key))
            {
                repeated++;
                continue;
            }
            if (constrained)
            {
                pairChecked++;
                if (limits.Excludes(s.Space))
                {
                    pairPruned++;
                    continue;
                }
                if (route == 7)
                    rebuilt++;
            }
            if (route == 3 && parents.Length >= 2)
                crosses++;
            if (route == 6)
                expanded++;
            if (route == 5)
                fromBlocks++;
            batch.Add(s);
        }
        var fits = batch.Count == 0 ? [] : InspectSpaces(problem, batch.ToArray(), 15);
        List<SpaceSeed> pool = [.. parents];
        int[]? solution = null;
        for (int i = 0; i < fits.Length; i++)
        {
            var fit = fits[i];
            pool.Add(new(p, problem.Axis, batch[i].Generators, fit.Rank, fit.Novel, batch[i].Key, fit.Partial));
            if (fit.Factors != null && solution == null)
            {
                solution = TryCoreLift(fit.Factors, p, out int depth);
                var fields = (CoreField[])plan.Fields.Clone();
                int k = p == 3 ? 0 : 1;
                var field = fields[k];
                fields[k] = field with
                {
                    Errors = 0,
                    Hits = field.Hits + 1,
                    Depth = Math.Max(field.Depth, depth),
                    Lifts = field.Lifts + (solution == null ? 0 : 1)
                };
                plan = plan with { Fields = fields };
                stats = stats with { Hits = stats.Hits + 1, Lifts = stats.Lifts + (solution == null ? 0 : 1) };
            }
        }
        var keep = pool.OrderByDescending(t => t.Independent).ThenByDescending(t => t.Novel).Take(4)
            .Concat(pool.OrderByDescending(t => t.Novel).ThenByDescending(t => t.Independent).Take(3))
            .Concat(pool.TakeLast(1)).DistinctBy(t => t.Key);
        int best = Math.Max(stats.Best, fits.Select(f => f.Rank).DefaultIfEmpty().Max());
        bool record = best > stats.Best;
        plan = plan with
        {
            Spaces = stats with
            {
                Pool = [.. (stats.Pool ?? []).Where(t => t.P != p || t.Axis != problem.Axis), .. keep],
                Recent = [.. (stats.Recent ?? []).Concat(batch.Select(t => t.Key)).TakeLast(8192)],
                Directions = stats.Directions + (long)(p == 3 ? 3280 : 97656) * batch.Count,
                Truncated = stats.Truncated + fits.Count(f => f.Truncated),
                Repeated = stats.Repeated + repeated,
                Outside = stats.Outside + fits.Count(f => f.Novel > 0),
                Crosses = stats.Crosses + crosses,
                Best = best,
                BestNovel = Math.Max(stats.BestNovel, fits.Select(f => f.Novel).DefaultIfEmpty().Max()),
                PairPruned = stats.PairPruned + pairPruned,
                Rebuilt = stats.Rebuilt + rebuilt,
                PairChecked = stats.PairChecked + pairChecked,
                RankPruned = stats.RankPruned + pruned,
                Expanded = stats.Expanded + expanded,
                FromBlocks = stats.FromBlocks + fromBlocks
            }
        };
        arm = arm with
        {
            Starts = arm.Starts + batch.Count,
            Records = arm.Records + (record ? 1 : 0),
            LastRecord = record ? arm.Visits + 1 : arm.LastRecord
        };
        return solution;
    }

    private static readonly Lazy<bool[]> RigidSpaces = new(() => SpaceProblems.Value.Select(problem =>
    {
        var fit = InspectSpaces(problem, [new(problem.Original, [], 0)], 16)[0];
        // With 16 distinct left directions each 1-dimensional right kernel
        // accounts for exactly one line. Higher nullity must not imply rigidity.
        return !fit.Truncated && fit.Count == 16 && fit.Rank == 16 && fit.Factors != null &&
            problem.Pairs.Select(pair => ProjectiveCode(pair.AsSpan(0, 8), problem.P)).Distinct().Count() == 16;
    }).ToArray());

    private static bool ConfinedPairs(int[] factor, int p)
    {
        for (int a = 0; a < 3; a++)
        {
            int slot = (p == 3 ? 0 : 3) + a;
            if (!RigidSpaces.Value[slot])
                continue;
            var space = SpaceProblems.Value[slot].Original;
            bool confined = true;
            for (int t = 0; t < factor.Length; t += 24)
            {
                int[] pair = new int[16];
                for (int j = 0; j < 16; j++)
                    pair[j] = factor[t + ((a + 1) * 8 + j) % 24];
                if (space.Contains(PairVector(pair, p)))
                    continue;
                confined = false;
                break;
            }
            if (confined)
                return true;
        }
        return false;
    }
    private static int ProjectiveCode(ReadOnlySpan<int> leg, int p)
    {
        int value = 0, inv = 0;
        foreach (int a in leg)
        {
            if (inv == 0 && a != 0)
                inv = Reciprocal(a, p);
            value = value * p + a * inv % p;
        }
        return value;
    }
}
