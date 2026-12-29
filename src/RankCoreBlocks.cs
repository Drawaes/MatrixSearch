internal static partial class RankGpu
{
    internal sealed record BlockParent(int P, int[] Values, int Errors, int ResidualRank, int Defects,
        int Independent, int Novel, int LiftErrors, ulong Key);
    internal sealed record CoreBlockStats(BlockParent[]? Pool = null, string[]? Cuts = null, long Checks = 0, long Exterior = 0,
        long Equality = 0, long Cached = 0, long Tested = 0, long NewParents = 0, long Fresh = 0, long Hits = 0, long Lifts = 0,
        long Twelve = 0, long Thirteen = 0, long Fourteen = 0, long Fifteen = 0, long FromSpaces = 0, long Confined = 0,
        long TailOne = 0, long TailTwo = 0, long TailPass = 0, long TailSolved = 0, int BestOne = 25, int BestTwo = 25,
        long FiveRedirected = 0, long FiveRelaxed = 0, long FiveRejected = 0);
    private static int[] BlockResidual(int[] factors, int p)
    {
        int[] result = FieldTarget(p);
        for (int t = 0; t < factors.Length; t += 24)
            for (int n = 0; n < 512; n++)
                result[n] = Mod(result[n] - factors[t + n / 64] * factors[t + 8 + n / 8 % 8] * factors[t + 16 + n % 8], p);
        return result;
    }

    // Only the full modular coordinates determine the cached exclusion.
    // A changed factor or field must be checked again.
    private static bool RejectTriple(int[] fixedTerms, int p, ref CoreBlockStats stats)
    {
        var key = p + "-" + string.Join(".", fixedTerms.Chunk(24).Select(t => string.Concat(t)).Order());
        var cuts = stats.Cuts ?? [];
        if (cuts.Contains(key))
        {
            stats = stats with { Cached = stats.Cached + 1 };
            return true;
        }
        var (rank, space) = RankCoreCut.Test(BlockResidual(fixedTerms, p), p);
        bool equality = rank == 420 && space < 12;
        bool reject = rank > 420 || equality;
        stats = stats with
        {
            Checks = stats.Checks + 1,
            Exterior = stats.Exterior + (rank > 420 ? 1 : 0),
            Equality = stats.Equality + (equality ? 1 : 0),
            Cuts = reject ? [.. cuts.TakeLast(2047), key] : cuts
        };
        return reject;
    }

    private static BlockParent ScoreBlock(int[] f, int p, int errors, int sample)
    {
        int[] residual = BlockResidual(f, p);
        if (CountNonzero(residual) != errors)
            throw new InvalidOperationException("Block score mismatch");
        int rank = 0, independent = 0, novel = 0, defects = 0;
        ulong hash = 14695981039346656037UL;
        for (int axis = 0; axis < 3; axis++)
        {
            var problem = SpaceProblems.Value[(p == 3 ? 0 : 3) + axis];
            var r = new PairSpan(p);
            var pairs = new PairSpan(p);
            var outside = new PairSpan(p);
            int[] row = new int[64];
            for (int i = 0; i < 8; i++)
            {
                for (int j = 0; j < 64; j++)
                    row[j] = residual[axis == 0 ? i * 64 + j : axis == 1 ? j % 8 * 64 + i * 8 + j / 8 : j * 8 + i];
                r.Add(row);
            }
            rank += r.Rows.Count;
            for (int t = 0; t < f.Length; t += 24)
            {
                int[] pair = new int[16];
                for (int j = 0; j < 16; j++)
                    pair[j] = f[t + ((axis + 1) * 8 + j) % 24];
                int[] matrix = PairVector(pair, p);
                pairs.Add(matrix);
                problem.Original.Reduce(matrix);
                outside.Add(matrix);
            }
            hash = MixGroup(hash ^ pairs.Hash());
            independent += pairs.Rows.Count;
            novel += outside.Rows.Count;
            // Sample the same directions for all candidates in this batch.
            for (int k = 0; k < 24; k++)
            {
                var v = CoreFixture.Value.Directions[(sample + 137 * k) % 3280];
                int active = 0;
                for (int t = 0; t < f.Length; t += 24)
                {
                    int z = 0;
                    for (int j = 0; j < 8; j++)
                        z += v[j] * f[t + 8 * axis + j];
                    if (z % p != 0)
                        active++;
                }
                if (active >= 8)
                    continue;
                int[] slice = new int[64];
                for (int i = 0; i < 8; i++)
                    for (int j = 0; j < 64; j++)
                        slice[j] += v[i] * problem.Slices[i][j];
                int dimension = p == 3 ? CoreRank3(slice) : SmallFieldRank(slice, p);
                defects += Math.Max(0, dimension - active);
            }
        }
        // A balanced lift score is only a heuristic, never a rejection.
        var centered = Array.ConvertAll(f, x => x > p / 2 ? x - p : x);
        int lift = 0;
        for (int n = 0; n < 512; n++)
        {
            int x = CoreFixture.Value.Target[n];
            for (int t = 0; t < f.Length; t += 24)
                x -= 64 * centered[t + n / 64] * centered[t + 8 + n / 8 % 8] * centered[t + 16 + n % 8];
            if (x % (p * p) != 0)
                lift++;
        }
        return new(p, f, errors, rank, defects, independent, novel, lift, hash);
    }

    private static int SmallFieldRank(int[] slice, int p)
    {
        var rows = new PairSpan(p);
        for (int i = 0; i < 8; i++)
        {
            int[] row = new int[64];
            for (int j = 0; j < 8; j++)
                row[j] = Mod(slice[i * 8 + j], p);
            rows.Add(row);
        }
        return rows.Rows.Count;
    }

    private static BlockParent[] KeepBlocks(IEnumerable<BlockParent> entries)
    {
        var list = entries.OrderBy(x => x.Errors).DistinctBy(x => x.Key).ToArray();
        return list.Take(3).Concat(list.OrderBy(x => x.ResidualRank).Take(3))
            .Concat(list.OrderBy(x => x.Defects).Take(3)).Concat(list.OrderByDescending(x => x.Independent).Take(3))
            .Concat(list.OrderByDescending(x => x.Novel).Take(3)).Concat(list.OrderBy(x => x.LiftErrors).Take(3))
            .DistinctBy(x => x.Key).ToArray();
    }

    private static int[]? BlockRound(ref CorePlan plan, Random rng, int count, ref CoreArm arm)
    {
        int slot = (int)(arm.Visits % 2), p = slot == 0 ? 3 : 5;
        var stats = plan.Blocks ?? new();
        var pool = stats.Pool ?? [];
        var local = pool.Where(x => x.P == p && !KeepsOriginal(x.Values, p) && !ConfinedPairs(x.Values, p)).ToArray();
        var spaces = (plan.Spaces?.Pool ?? []).Where(x => x.P == p && x.Partial is { Length: > 0 }).ToArray();
        var fields = (CoreField[])plan.Fields.Clone();
        var field = fields[slot];
        var control = FieldControl(p);
        int freeze = arm.Visits / 2 % 8 == 0 ? 3 : rng.Next(3);
        if (p == 3 && local.Length == 0)
            freeze = 0;
        // Neither field permits a single weighted control product here.
        // Slot zero supplies the frozen prefix for every lane in this batch.
        bool redirect = p == 5 && freeze > 0 && local.Length != 0;
        if (redirect)
            stats = stats with { FiveRedirected = stats.FiveRedirected + count };
        else if (p == 5 && freeze > 0)
        {
            freeze = 0;
            stats = stats with { FiveRelaxed = stats.FiveRelaxed + count };
        }
        float[] packed = new float[2904];
        for (int i = 0; i < 7; i++)
        {
            int[] source = (i <= 1 && freeze == 0) || local.Length == 0 ? control : local[rng.Next(local.Length)].Values;
            var terms = source.Chunk(24).ToArray();
            rng.Shuffle(terms);
            if (i == 0 && p == 3 && freeze > 0)
            {
                terms = terms.OrderBy(t => ForbiddenDirections(t)).ToArray();
                while (freeze > 0 && ForbiddenDirections(terms[freeze - 1]) > 0)
                    freeze--;
            }
            if (i >= 5 && spaces.Length != 0)
            {
                var incoming = spaces[rng.Next(spaces.Length)].Partial!.Chunk(24).ToArray();
                rng.Shuffle(incoming);
                Array.Copy(incoming, 0, terms, freeze, Math.Min(incoming.Length, 15 - freeze));
                stats = stats with { FromSpaces = stats.FromSpaces + 1 };
            }
            if (i == 0 && freeze == 3 && RejectTriple(terms.Take(3).SelectMany(t => t).ToArray(), p, ref stats))
                freeze = 2;
            for (int t = 0; t < 15; t++)
                for (int j = 0; j < 24; j++)
                    packed[384 + i * 360 + t * 24 + j] = t < freeze && i > 0 ? packed[384 + t * 24 + j] : terms[t][j];
        }
        var target = Array.ConvertAll(FieldTarget(p), x => (float)x);
        float[] seeds = new float[count * 360], scores = new float[count];
        ProjectedCore(ref field, arm.Visits / 2, seeds, target, scores, 16, (uint)rng.Next(1, int.MaxValue), packed, -1 - freeze);
        int[] tails = [];
        int[]? solution = null;
        if (p == 3)
        {
            var study = TailStudy(seeds, ref stats);
            tails = study.Lanes;
            if (study.Found is { } terms)
            {
                var nonzero = terms.Chunk(24).Where(t => Enumerable.Range(0, 3).All(a => t.AsSpan(a * 8, 8).ContainsAnyExcept(0))).SelectMany(t => t).ToArray();
                solution = TryCoreLift(nonzero, 3, out int depth);
                stats = stats with { Hits = stats.Hits + 1, Lifts = stats.Lifts + (solution == null ? 0 : 1) };
                field = field with
                {
                    Hits = field.Hits + 1,
                    Depth = Math.Max(depth, field.Depth),
                    Errors = 0,
                    Lifts = field.Lifts + (solution == null ? 0 : 1)
                };
            }
        }
        int sample = rng.Next(3280);
        List<BlockParent> candidates = [];
        // Include random and high-diversity lanes, even when their error is higher.
        var lanes = Enumerable.Range(0, count).Where(i => scores[i] == 0).Concat(LocalLeaders(scores, 10))
            .Concat(Enumerable.Range(0, 6).Select(_ => rng.Next(count))).Concat(tails).Distinct();
        int old = field.Errors;
        foreach (int i in lanes)
        {
            if (solution != null)
                break;
            int[] f = Array.ConvertAll(seeds[(360 * i)..(360 * i + 360)], x => (int)x);
            for (int j = 0; j < freeze * 24; j++)
                if (f[j] != packed[384 + j])
                    throw new InvalidOperationException("Frozen block changed");
            if (scores[i] != 0 && KeepsOriginal(f, p))
            {
                if (p == 5)
                    stats = stats with { FiveRejected = stats.FiveRejected + 1 };
                plan = plan with { OriginalRejected = plan.OriginalRejected + 1 };
                continue;
            }
            var parent = ScoreBlock(f, p, (int)scores[i], sample);
            if (ConfinedPairs(f, p))
                stats = stats with { Confined = stats.Confined + 1 };
            else
                candidates.Add(parent);
            if (parent.Errors < field.Errors)
                field = field with { Errors = parent.Errors };
            if (parent.Errors != 0)
                continue;
            solution = TryCoreLift(f, p, out int depth);
            stats = stats with { Hits = stats.Hits + 1, Lifts = stats.Lifts + (solution == null ? 0 : 1) };
            field = field with { Hits = field.Hits + 1, Lifts = field.Lifts + (solution == null ? 0 : 1), Depth = Math.Max(field.Depth, depth) };
            if (solution != null)
                break;
        }
        var retained = KeepBlocks(local.Concat(candidates));
        stats = stats with
        {
            Pool = [.. pool.Where(x => x.P != p), .. retained],
            Tested = stats.Tested + candidates.Count + stats.Confined - (plan.Blocks?.Confined ?? 0),
            NewParents = stats.NewParents + retained.Count(x => !local.Any(y => x.Key == y.Key)),
            Fresh = stats.Fresh + (freeze == 0 ? (count + 3) / 4 : 0),
            Twelve = stats.Twelve + (freeze == 3 ? count : 0),
            Thirteen = stats.Thirteen + (freeze == 2 ? count : 0),
            Fourteen = stats.Fourteen + (freeze == 1 ? count : 0),
            Fifteen = stats.Fifteen + (freeze == 0 ? count : 0)
        };
        fields[slot] = field;
        plan = plan with { Blocks = stats, Fields = fields };
        arm = arm with
        {
            Starts = arm.Starts + count,
            Records = arm.Records + (field.Errors < old ? 1 : 0),
            LastRecord = field.Errors < old ? arm.Visits + 1 : arm.LastRecord
        };
        return solution;
    }
}
