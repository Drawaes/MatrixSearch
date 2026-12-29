using System.Diagnostics;

internal static partial class RankGpu
{
    internal sealed record SupportStats(
        long Batches = 0,
        long Draws = 0,
        long Clean = 0,
        long Reused = 0,
        long Improved = 0,
        long Added = 0,
        long Duplicates = 0,
        long Hits = 0,
        long Lifts = 0,
        int Best = 4097,
        long BestAt = 0,
        double Ms = 0,
        long RotatedBatches = 0,
        long RotatedAdded = 0,
        long GuidedBatches = 0,
        long GuidedImprovements = 0,
        long GuidedAdded = 0,
        long OverflowSteps = 0,
        double GuidedMs = 0,
        long Shifted = 0,
        long ProfileChanges = 0,
        long ProfileWins = 0,
        long NewProfiles = 0,
        int Profiles = 0,
        long ExchangeStarts = 0,
        long ExchangeChanges = 0,
        long ExchangeNovel = 0,
        long ExchangeClose = 0,
        long Rechecked = 0,
        long DuplicateHits = 0,
        long DistanceBatches = 0,
        long FarClose = 0,
        long FarRetained = 0,
        int GreatestDistance = 0,
        long ReferenceDraws = 0,
        long ReferencePass = 0,
        long ReferenceClose = 0,
        int ReferenceBest = 4097,
        long DisplacedDraws = 0,
        long DisplacedNovel = 0,
        long DisplacedClose = 0,
        long StandardDraws = 0,
        long StandardNovel = 0,
        long StandardClose = 0,
        long EarlyDraws = 0,
        long EarlyNovel = 0,
        long EarlyClose = 0,
        long NineDraws = 0,
        long NineNovel = 0,
        long NineClose = 0,
        long HalfDraws = 0,
        long HalfNovel = 0,
        long HalfClose = 0,
        long ShearBatches = 0,
        long ShearMoves = 0,
        long ShearNovel = 0,
        long ShearClose = 0,
        double ShearMs = 0,
        long GreedyBatches = 0,
        long GreedyMoves = 0,
        long GreedyNovel = 0,
        long GreedyClose = 0,
        double GreedyMs = 0,
        long PlainBatches = 0,
        long PlainNovel = 0,
        long PlainClose = 0,
        double PlainMs = 0);

    private static bool SupportDue(long visits, long batches, long bestAt) =>
        visits % 256 == 128 || batches - bestAt < 24 && visits % 256 == 0;

    private static int[]? SupportRound(FullEntry[] seeds, ref FullEntry[] retained, ref SupportStats stats, Random rng)
    {
        var watch = Stopwatch.StartNew();
        var bank = retained.ToList();
        int reuse = Math.Min(6, retained.Length);
        // Use four-batch blocks so every mode includes the guided walk.
        int mode = (int)(stats.Batches / 4 % 4);
        bool anchor = reuse == 6 && mode >= 2;
        if (anchor)
            reuse--;
        int start = rng.Next(seeds.Length);
        // Alternate passes through the best six with passes through both
        // halves of the sorted archive. The six fresh draws stay independent.
        bool rotate = retained.Length == 12 && stats.Batches / 24 % 2 == 0;
        int parity = 1 - (int)((stats.Batches + stats.Batches / 4) % 2);
        var batch = Enumerable.Range(0, 12).Select(i => i < reuse ? bank[rotate ? 2 * i + parity : i].Terms : seeds[(start + i) % seeds.Length].Terms).ToArray();
        // One in four batches uses the two other legs' active spans.
        bool guided = stats.Batches % 4 == 1;
        int seed = rng.Next(), skipped = 0;
        long added = stats.Added, improved = stats.Improved;
        var parents = batch.Take(reuse).ToArray();
        var profiles = new Dictionary<int[], string>();
        string Profile(int[] x)
        {
            if (!profiles.TryGetValue(x, out var s))
                profiles[x] = s = SupportProfile.Key(x);
            return s;
        }
        var distances = new Dictionary<int[], int>();
        int Distance(int[] x)
        {
            if (!distances.TryGetValue(x, out int d))
                distances[x] = d = SupportDistance.LowerBound(x);
            return d;
        }
        var initial = retained.Select(x => Profile(x.Terms)).ToHashSet();
        // The support test is basis independent. Coordinate updates after the change are not.
        int exchanges = 0, altered = 0, novel = 0, close = 0;
        Span<bool> exchanged = stackalloc bool[6];
        exchanged.Clear();
        for (int k = 0; k < reuse; k++)
        {
            int count = (int)((stats.Batches + 1 + k) % 4);
            var startState = parents[k];
            if (count != 0)
            {
                exchanges++;
                var random = new Random(unchecked(seed + 97 * k));
                startState = SupportExchange.Move(startState, random, 24, 40);
                if (count > 1)
                    startState = SupportExchange.Move(startState, random, 24, 40);
                if (!parents[k].AsSpan().SequenceEqual(startState))
                {
                    exchanged[k] = true;
                    altered++;
                }
            }
            batch[k] = SupportProfile.Shifted(startState, seed, k);
        }
        var bias = new SupportDisplacement?[batch.Length];
        int displaced = 0;
        if ((mode & 1) != 0)
            for (int k = 3; k < Math.Min(5, reuse); k++)
            {
                // Use bits of the batch seed independent of the guided and archive rotation cycles.
                // Alternate lane order, retaining a full walk in one eighth of the longer trials.
                bool shorter = (k + stats.Batches + stats.Batches / 4) % 2 == 0;
                int duration = shorter ? ((seed & 256) == 0 ? 9 : 18) : ((seed & 3584) == 0 ? 54 : 27);
                bias[k] = new(SupportProfile.Shifted(parents[k], seed, k), 5, duration);
                if (duration == 9)
                    stats = stats with { NineDraws = stats.NineDraws + 1 };
                if (duration == 18)
                    stats = stats with { EarlyDraws = stats.EarlyDraws + 1 };
                if (duration == 27)
                    stats = stats with { HalfDraws = stats.HalfDraws + 1 };
                displaced++;
            }
        if (anchor)
        {
            batch[5] = SupportDistance.Deletion(seed, 5, 32 + (seed & 15), out var frame);
            bias[5] = new(frame, 7);
        }
        stats = stats with
        {
            ReferenceDraws = stats.ReferenceDraws + (anchor ? 1 : 0),
            DisplacedDraws = stats.DisplacedDraws + displaced,
            StandardDraws = stats.StandardDraws + reuse - displaced
        };
        int changes = 0, wins = 0;
        // Randomize within the same cadence. Keep the long, unreduced walk separate.
        int period = stats.Batches % 8 == 7 ? 0 : 9;
        // Split reduced batches equally between exploratory shear and
        // the combined greedy and no-shear controls.
        int arm = period == 0 ? -1 : ((seed >> 14) & 3) switch { 0 => 0, 1 => 2, _ => 1 };
        var pass = arm > 0 ? new RankSupport47.ExchangePass(arm == 2) : null;
        int trialNovel = 0, trialClose = 0;
        var outcomes = guided ? RankSupport47.Guided(batch, seed, 9, 2, out skipped, bias, pass) :
            RankSupport47.Explore(batch, seed, period: period, bias: bias, pass: pass);
        stats = stats with { Batches = stats.Batches + 1, Draws = stats.Draws + batch.Length, Reused = stats.Reused + reuse };
        int[]? proof = null;
        for (int i = 0; i < outcomes.Length; i++)
        {
            var result = outcomes[i];
            if (result == null)
                continue;
            int[] x = result.Terms, e = FieldResidual(x, 3);
            int score = e.Count(t => t != 0);
            if (score != result.Errors)
                throw new InvalidDataException("Support candidate score mismatch");
            int before = i < reuse ? retained[rotate ? 2 * i + parity : i].Errors : result.Initial;
            stats = stats with { Clean = stats.Clean + 1, Improved = stats.Improved + (score < before ? 1 : 0) };
            if (score > 0 && !HasProducts(x))
                continue;
            if (i == 5 && anchor)
            {
                if (result.Reference == null || RankGauge47.Error(result.Reference, 3).Any(z => z != 0))
                    throw new InvalidDataException("Support reference transport");
                if (new SupportDisplacement(result.Reference, 7).Passed(x))
                    stats = stats with
                    {
                        ReferencePass = stats.ReferencePass + 1,
                        ReferenceClose = stats.ReferenceClose + (score <= 32 ? 1 : 0),
                        ReferenceBest = Math.Min(stats.ReferenceBest, score)
                    };
            }
            if (i < reuse && score <= 32 && !initial.Contains(Profile(x)))
            {
                trialNovel++;
                if (score <= 16)
                    trialClose++;
                if (bias[i]?.Duration == 9)
                    stats = stats with
                    {
                        NineNovel = stats.NineNovel + 1,
                        NineClose = stats.NineClose + (score <= 16 ? 1 : 0)
                    };
                if (bias[i]?.Duration == 27)
                    stats = stats with
                    {
                        HalfNovel = stats.HalfNovel + 1,
                        HalfClose = stats.HalfClose + (score <= 16 ? 1 : 0)
                    };
                if (bias[i]?.Duration == 18)
                    stats = stats with
                    {
                        EarlyNovel = stats.EarlyNovel + 1,
                        EarlyClose = stats.EarlyClose + (score <= 16 ? 1 : 0)
                    };
                if (bias[i] != null)
                    stats = stats with
                    {
                        DisplacedNovel = stats.DisplacedNovel + 1,
                        DisplacedClose = stats.DisplacedClose + (score <= 16 ? 1 : 0)
                    };
                else
                    stats = stats with
                    {
                        StandardNovel = stats.StandardNovel + 1,
                        StandardClose = stats.StandardClose + (score <= 16 ? 1 : 0)
                    };
            }
            if (i < reuse && Profile(x) != Profile(parents[i]))
            {
                changes++;
                if (score < before)
                    wins++;
            }
            if (i < reuse && score is > 0 and <= 32)
            {
                int lower = Distance(x);
                stats = stats with
                {
                    GreatestDistance = Math.Max(stats.GreatestDistance, lower),
                    FarClose = stats.FarClose + (score <= 16 && lower >= 4 ? 1 : 0)
                };
            }
            if (i < reuse && exchanged[i] && !initial.Contains(Profile(x)))
            {
                novel++;
                if (score <= 16)
                    close++;
            }
            string key = ErrorKey(e);
            if (score < stats.Best)
                stats = stats with { Best = score, BestAt = stats.Batches };
            int[]? exact = score == 0 ? x : null;
            if (score > 0)
            {
                // Equal residuals can have different spans. Test every candidate before deduplicating the archive.
                for (int a = 0; a < 3 && exact == null; a++)
                    exact = CompleteAxis(x, e, 3, a);
                if (bank.Any(z => z.Key == key))
                {
                    stats = stats with
                    {
                        Duplicates = stats.Duplicates + 1,
                        Rechecked = stats.Rechecked + 1,
                        DuplicateHits = stats.DuplicateHits + (exact == null ? 0 : 1)
                    };
                }
                else
                    bank.Add(new(3, x, score, key));
            }
            if (exact == null)
                continue;
            if (FieldResidual(exact, 3).Any(t => t != 0))
                throw new InvalidDataException("Support completion mismatch");
            proof = LiftField(HasProducts(exact) ? exact : FillProducts(exact, 3), 3, out _);
            stats = stats with { Hits = stats.Hits + 1, Lifts = stats.Lifts + (proof == null ? 0 : 1) };
            if (proof != null)
                break;
        }
        // Always retain the best. Give profiles absent at batch start a four-error
        // preference for the remaining seats, then store the true scores in order.
        bank = bank.OrderBy(v => v.Errors).ToList();
        var keep = bank.Take(1).ToList();
        var occupied = keep.Select(v => Profile(v.Terms)).ToHashSet();
        int Price(FullEntry z) => z.Errors + (initial.Contains(Profile(z.Terms)) ? 4 : 0);
        foreach (var v in bank.Skip(1).OrderBy(Price))
        {
            if (keep.Count == 7)
                break;
            if (occupied.Add(Profile(v.Terms)))
                keep.Add(v);
        }
        // Favor distance from the reference on the last five seats only.
        foreach (var v in bank.Skip(1).OrderBy(z => Price(z) - 3 * Math.Min(10, Distance(z.Terms))))
        {
            if (keep.Count == 12)
                break;
            if (occupied.Add(Profile(v.Terms)))
                keep.Add(v);
        }
        var selected = keep.Concat(bank.Except(keep)).Take(12).OrderBy(v => v.Errors).ToArray();
        var keys = retained.Select(v => v.Key).ToHashSet();
        stats = stats with
        {
            Added = stats.Added + selected.Count(v => !keys.Contains(v.Key)),
            DistanceBatches = stats.DistanceBatches + 1,
            FarRetained = stats.FarRetained + selected.Count(v => v.Errors <= 32 && Distance(v.Terms) >= 4),
            ExchangeStarts = stats.ExchangeStarts + exchanges,
            ExchangeChanges = stats.ExchangeChanges + altered,
            ExchangeNovel = stats.ExchangeNovel + novel,
            ExchangeClose = stats.ExchangeClose + close,
            Shifted = stats.Shifted + reuse,
            ProfileChanges = stats.ProfileChanges + changes,
            ProfileWins = stats.ProfileWins + wins,
            NewProfiles = stats.NewProfiles + occupied.Except(initial).Count(),
            Profiles = occupied.Count
        };
        retained = selected;
        double ms = watch.Elapsed.TotalMilliseconds;
        stats = stats with { Ms = stats.Ms + ms };
        if (arm == 0)
            stats = stats with
            {
                PlainBatches = stats.PlainBatches + 1,
                PlainMs = stats.PlainMs + ms,
                PlainNovel = stats.PlainNovel + trialNovel,
                PlainClose = stats.PlainClose + trialClose
            };
        if (arm == 1)
            stats = stats with
            {
                ShearBatches = stats.ShearBatches + 1,
                ShearMs = stats.ShearMs + ms,
                ShearMoves = stats.ShearMoves + pass!.Changes,
                ShearNovel = stats.ShearNovel + trialNovel,
                ShearClose = stats.ShearClose + trialClose
            };
        if (arm == 2)
            stats = stats with
            {
                GreedyBatches = stats.GreedyBatches + 1,
                GreedyMs = stats.GreedyMs + ms,
                GreedyMoves = stats.GreedyMoves + pass!.Changes,
                GreedyNovel = stats.GreedyNovel + trialNovel,
                GreedyClose = stats.GreedyClose + trialClose
            };
        if (rotate)
            stats = stats with
            {
                RotatedBatches = stats.RotatedBatches + 1,
                RotatedAdded = stats.RotatedAdded + (stats.Added - added)
            };
        if (guided)
            stats = stats with
            {
                GuidedBatches = stats.GuidedBatches + 1,
                GuidedMs = stats.GuidedMs + ms,
                GuidedImprovements = stats.GuidedImprovements + (stats.Improved - improved),
                GuidedAdded = stats.GuidedAdded + (stats.Added - added),
                OverflowSteps = stats.OverflowSteps + skipped
            };
        return proof;
    }

    private static void ValidateSupport(FullRun run)
    {
        var s = run.Support;
        static bool ValidArm(long count, long moves, long novel, long close, double ms) =>
            count >= 0 && moves >= 0 && moves <= 60 * count && novel >= 0 && novel <= 6 * count && close >= 0 && close <= novel && ms >= 0 && double.IsFinite(ms);
        if (!ValidArm(s.ShearBatches, s.ShearMoves, s.ShearNovel, s.ShearClose, s.ShearMs) ||
           !ValidArm(s.GreedyBatches, s.GreedyMoves, s.GreedyNovel, s.GreedyClose, s.GreedyMs) ||
           !ValidArm(s.PlainBatches, 0, s.PlainNovel, s.PlainClose, s.PlainMs) ||
           s.ShearBatches + s.GreedyBatches + s.PlainBatches > s.Batches)
            throw new InvalidDataException("Support shear counters");
        if (s.Batches < 0 || s.Draws != 12 * s.Batches || s.Clean < 0 || s.Clean > s.Draws || s.Reused < 0 || s.Reused > 6 * s.Batches ||
           s.Improved < 0 || s.Improved > s.Clean || s.Added < 0 || s.Duplicates < 0 || s.Added + s.Duplicates > s.Clean ||
           s.Hits < 0 || s.Hits > s.Clean || s.Lifts < 0 || s.Lifts > s.Hits || s.Best is < 0 or > 4097 || s.BestAt < 0 || s.BestAt > s.Batches ||
           s.RotatedBatches < 0 || s.RotatedBatches > s.Batches || s.RotatedAdded < 0 || s.RotatedAdded > s.Added ||
           s.GuidedBatches < 0 || s.GuidedBatches > s.Batches || s.GuidedImprovements < 0 || s.GuidedImprovements > s.Improved ||
           s.GuidedAdded < 0 || s.GuidedAdded > s.Added || s.OverflowSteps < 0 || s.OverflowSteps > 648 * s.GuidedBatches ||
           s.DistanceBatches < 0 || s.DistanceBatches > s.Batches || s.FarClose < 0 || s.FarClose > 6 * s.DistanceBatches ||
           s.FarRetained < 0 || s.FarRetained > 12 * s.DistanceBatches || s.GreatestDistance is < 0 or > 47 ||
           s.ReferenceDraws < 0 || s.ReferenceDraws > s.Batches || s.ReferencePass < 0 || s.ReferencePass > s.ReferenceDraws ||
           s.ReferenceClose < 0 || s.ReferenceClose > s.ReferencePass || s.ReferenceBest is < 0 or > 4097 ||
           s.DisplacedDraws < 0 || s.DisplacedDraws > 2 * s.Batches || s.DisplacedNovel < 0 || s.DisplacedNovel > s.DisplacedDraws ||
           s.DisplacedClose < 0 || s.DisplacedClose > s.DisplacedNovel || s.StandardDraws < 0 ||
           s.StandardDraws + s.DisplacedDraws > s.Reused || s.StandardNovel < 0 || s.StandardNovel > s.StandardDraws ||
           s.EarlyDraws < 0 || s.EarlyDraws > s.DisplacedDraws || s.EarlyNovel < 0 || s.EarlyNovel > s.EarlyDraws ||
           s.EarlyClose < 0 || s.EarlyClose > s.EarlyNovel || s.EarlyClose > s.DisplacedClose ||
           s.NineDraws < 0 || s.NineNovel < 0 || s.NineClose < 0 || s.NineClose > s.NineNovel || s.NineNovel > s.NineDraws ||
           s.HalfDraws < 0 || s.HalfNovel < 0 || s.HalfClose < 0 || s.HalfClose > s.HalfNovel || s.HalfNovel > s.HalfDraws ||
           s.NineDraws + s.HalfDraws + s.EarlyDraws > s.DisplacedDraws ||
           s.NineNovel + s.HalfNovel + s.EarlyNovel > s.DisplacedNovel || s.NineClose + s.HalfClose + s.EarlyClose > s.DisplacedClose ||
           s.StandardClose < 0 || s.StandardClose > s.StandardNovel ||
           s.ExchangeStarts < 0 || s.ExchangeStarts > s.Shifted || s.ExchangeChanges < 0 || s.ExchangeChanges > s.ExchangeStarts ||
           s.ExchangeNovel < 0 || s.ExchangeNovel > s.ExchangeChanges || s.ExchangeClose < 0 || s.ExchangeClose > s.ExchangeNovel ||
           s.Rechecked < 0 || s.Rechecked > s.Duplicates || s.DuplicateHits < 0 || s.DuplicateHits > s.Rechecked || s.DuplicateHits > s.Hits ||
           s.Shifted < 0 || s.Shifted > s.Reused || s.ProfileChanges < 0 || s.ProfileChanges > s.Shifted ||
           s.ProfileWins < 0 || s.ProfileWins > s.ProfileChanges || s.NewProfiles < 0 || s.NewProfiles > s.Added ||
           s.Profiles < 0 || s.Profiles > run.Supported.Length ||
           !double.IsFinite(s.GuidedMs) || s.GuidedMs < 0 || s.GuidedMs > s.Ms ||
           !double.IsFinite(s.Ms) || s.Ms < 0 || run.Supported.Length > 12 || run.Supported.Length > s.Added ||
           run.Supported.DistinctBy(v => v.Key).Count() != run.Supported.Length)
            throw new InvalidDataException("Support counters");
        int previous = 0;
        foreach (var v in run.Supported)
        {
            if (v.P != 3 || v.Terms.Length != 2256 || v.Terms.Any(t => (uint)t >= 3) || !HasProducts(v.Terms) ||
               v.Errors < previous || v.Errors < 1 || v.Errors < s.Best)
                throw new InvalidDataException("Support archive");
            var e = FieldResidual(v.Terms, 3);
            if (ErrorKey(e) != v.Key || e.Count(t => t != 0) != v.Errors)
                throw new InvalidDataException("Support residual");
            previous = v.Errors;
        }
    }

    private static void SupportControls()
    {
        CutControls();
        for (int i = 0; i < 1024; i++)
        {
            if (SupportDue(i, 37, 14) != (i % 128 == 0) || SupportDue(i, 38, 14) != (i % 256 == 128))
                throw new InvalidDataException("Support cadence");
        }
        using var stream = SolverTables.Embedded("RankOrbitSeeds.json");
        var f = System.Text.Json.JsonSerializer.Deserialize<OrbitLibrary>(stream)!.Sixteenths.Select(z => Mod(z, 3)).ToArray();
        if (f.Length != 2304 || RankGauge47.Error(f, 3).Any(z => z != 0))
            throw new InvalidDataException("Rank 48 control");
        SupportExchange.Validate(f);
        for (int i = 0; i < 48; i++)
        {
            var v = f[..(48 * i)].Concat(f[(48 * i + 48)..]).ToArray();
            if (SupportDistance.LowerBound(v) != 0 || SupportDistance.LowerBound(SupportProfile.Shifted(v, 691, i)) != 0)
                throw new InvalidDataException("Reference deletion distance");
            v.AsSpan(0, 48).CopyTo(v.AsSpan(48, 48));
            if (SupportDistance.LowerBound(v) < 1)
                throw new InvalidDataException("Missed duplicate product");
        }
        // Removing the last product leaves zero support violations despite
        // a wrong tensor. Removing the first product breaks 881 directions.
        int[] shifted = SupportProfile.Shifted(f, 191, 3);
        if (RankGauge47.Error(shifted, 3).Any(z => z != 0) || SupportProfile.Key(f) != SupportProfile.Key(shifted))
            throw new InvalidDataException("Changed reference profile");
        int[] drop = f[48..], hidden = f[..2256];
        int violations = 0;
        RankSupport47.CheckShears(hidden);
        foreach (bool greedy in new[] { true, false })
        {
            var pass = new RankSupport47.ExchangePass(greedy);
            var outcomes = RankSupport47.Guided([hidden, shifted[..2256]], 9184, 9, 2, out int missed, pass: pass);
            if (missed != 0 || outcomes.Any(z => z == null || FieldResidual(z.Terms, 3).Count(t => t != 0) != z.Errors))
                throw new InvalidDataException("Shear walk");
        }
        if (RankGauge47.Error(hidden, 3).Count(t => t != 0) != 2560)
            throw new InvalidDataException("Hidden residual");
        if (RankGauge47.Error(drop, 3).All(z => z == 0))
            throw new InvalidDataException("Deletion control");
        for (int a = 0; a < 3; a++)
        {
            int[] g = RankSupport47.Inspect([f, drop, hidden], a);
            if (g[0] != 0 || g[1] != 0)
                throw new InvalidDataException("Rank 48 rejected");
            violations += g[1506];
            if (g[3012] != 0)
                throw new InvalidDataException("Unexpected support on last deletion");
            var changed = new int[32][];
            for (int j = 0; j < 32; j++)
            {
                int[] v = changed[j] = drop.ToArray();
                int id = 48 * ((7 * j + 3) % 47) + a * 16 + j / 2;
                v[id] = (v[id] + j % 2 + 1) % 3;
            }
            int[] next = RankSupport47.Inspect(changed, a);
            for (int j = 0; j < 32; j++)
                if (next[1506 * j + 1] != g[1507] + g[1508 + 47 * j + (7 * j + 3) % 47])
                    throw new InvalidDataException("Incorrect ternary gradient");
        }
        if (violations != 881)
            throw new InvalidDataException("Undetected deletion");
        // The final deletion passes every support check, but is missing
        // dimensions in the paired contractions. Also exercise cache reuse.
        if (!RankSupport47.Deficits([drop, hidden]).SequenceEqual(new[] { 2292, 200 }) ||
           RankSupport47.Deficits([hidden])[0] != 200)
            throw new InvalidDataException("Incorrect active column spaces");
        var guided = RankSupport47.Guided([drop, hidden], 9184, 9, 2, out int skipped);
        if (skipped != 0 || guided[1] == null || guided.Any(t => t != null && FieldResidual(t.Terms, 3).Count(z => z != 0) != t.Errors))
            throw new InvalidDataException("Incorrect paired support walk");
        var fresh = SupportDistance.Deletion(771, 0, 36, out var frame);
        var exactFrame = new SupportDisplacement(frame, 7);
        if (exactFrame.Passed(frame[..2256]) || exactFrame.Deficit(frame[..2256]) != 23)
            throw new InvalidDataException("Deletion counted as external");
        var tracker = new SupportDisplacement(drop, 5);
        int cost = tracker.Deficit(drop);
        int[] edit = drop.ToArray();
        edit[0] = (edit[0] + 1) % 3;
        if (cost != 15 || tracker.Delta(0, 0, 0, edit[0]) + cost != tracker.Deficit(edit))
            throw new InvalidDataException("Displacement prediction");
        var joint = RankSupport47.Explore([fresh, drop], 9184, bias: [exactFrame, tracker]);
        if (joint[0]?.Reference is not { } atBest || RankGauge47.Error(atBest, 3).Any(t => t != 0) ||
           joint.Any(o => o != null && FieldResidual(o.Terms, 3).Count(t => t != 0) != o.Errors))
            throw new InvalidDataException("Support reference walk");
        foreach (int duration in new[] { 9, 18, 27, 54 })
        {
            var timed = new SupportDisplacement(drop, 5, duration);
            var outcome = RankSupport47.Explore([drop], 9184, bias: [timed])[0];
            if (timed.Duration != duration || outcome is { } o && FieldResidual(o.Terms, 3).Count(z => z != 0) != o.Errors)
                throw new InvalidDataException("Displacement schedule");
        }
        var trial = RankSupport47.Explore([drop], 9184, 18);
        if (trial[0] is { } x && FieldResidual(x.Terms, 3).Count(z => z != 0) != x.Errors)
            throw new InvalidDataException("Incorrect support walk");
    }
}
