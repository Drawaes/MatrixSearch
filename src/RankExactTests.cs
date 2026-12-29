internal static partial class RankGpu
{
    private static void TestCurveReduction(int[] exact)
    {
        HashSet<int> roots = [];
        // (t - 23)^2 (t + 7), including a repeated root outside the sample grid.
        CurvePolynomial.Roots([3703, 207, Prime - 39, 1], roots);
        if (!roots.SetEquals([23, Prime - 7]))
            throw new InvalidOperationException("Lost nonlinear roots");
        roots.Clear();
        CurvePolynomial.Roots([1, 0, 1], roots);
        if (roots.Count != 0)
            throw new InvalidOperationException("Invented a field root");
        var c = Enumerable.Range(0, 2 * Width).Select(_ => (Top: new int[5], Bottom: new[] { 1 })).ToArray();
        for (int l = 0; l < Width; l += 16)
            c[l].Top[0] = c[Width + l].Top[0] = 1;
        c[1].Top[0] = 1;
        c[Width + 1] = ([24], [1, 1]);
        c[Width + 17] = ([Prime - 529, 0, 1], [1]);
        c[Width + 33].Top[0] = 1;
        CurveStats stats = new();
        var steps = ReductionSteps(c, [Width], ref stats);
        if (!steps.Contains(23) || steps.Contains(Prime - 23) || stats.MergeSteps == 0)
            throw new InvalidOperationException("Missed simultaneous proportionality");
        c[Width + 17] = ([Prime - 11, 1], [1]);
        if (ReductionSteps(c, [Width], ref stats).Contains(23))
            throw new InvalidOperationException("Accepted a single proportional leg");

        int[] split = [.. exact, .. exact[..Width]];
        for (int j = 0; j < 16; j++)
        {
            split[j] /= 2;
            split[exact.Length + j] /= 2;
        }
        if (!Exact(split) || RationalMerge(split) is not { } merged || merged.Length != exact.Length || !Exact(merged))
            throw new InvalidOperationException("Cannot merge a split exact product");
        var modular = Array.ConvertAll(split, x => x / (Scale / WalkGrid));
        int pivot = Array.FindIndex(modular, 0, 16, x => x != 0);
        modular[pivot] = Mod(modular[pivot] + 123457, Prime);
        modular[exact.Length + pivot] = Mod(modular[exact.Length + pivot] - 123457, Prime);
        if (LiftCurveValue(modular[pivot], out _) || MergeBeforeLift(modular, 0) is not { } lifted ||
            lifted.Length != exact.Length || !Exact(lifted))
            throw new InvalidOperationException("Pre-lift merger failed");
        var h = new Progress();
        for (int mask = 0; mask < 32; mask++)
        {
            int[] g = exact.Select((x, i) => x * Sign(mask, i % Width)).ToArray();
            if (!ValidArchivedCurve(g))
                throw new InvalidOperationException("Bad archive control");
            StoreCurve(h, g);
            StoreCurve(h, g);
        }
        if (h.CurveArchive.Count <= 12 || h.CurveDuplicateSeeds < 32)
            throw new InvalidOperationException("Lost distinct seeds in a burst");
        for (int i = 0; i < h.CurveArchive.Count; i++)
            if (DrawCurve(h, 0).Ordinal != 0)
                throw new InvalidOperationException("Early deletion repeat");
        var snap = h.Snapshot();
        var next = DrawCurve(h, 0);
        RestoreCurves(snap);
        var replay = DrawCurve(snap, 0);
        if (next.Ordinal != 1 || replay.Ordinal != 1 || !next.Seed.SequenceEqual(replay.Seed) ||
            DrawCurve(snap, 1).Ordinal != 0)
            throw new InvalidOperationException("Changed deletion coverage on resume");
        var broken = (int[])exact.Clone();
        broken[0] += Scale;
        if (ValidArchivedCurve(broken))
            throw new InvalidOperationException("Invalid archived seed accepted");
    }

    private static void TestExactSearch(double[] source, int[] control, int d, int[] transformed, int e, int[] permuted)
    {
        var random = new Random(107);
        static RepairPoint Point(int[] f, int den)
        {
            var r = GridResidual(f, den);
            return new(den, f, SplitCost(r), ResidualPattern(r), 0);
        }
        var a = Point(control, d);
        if (!ExplicitMap(a, Point(transformed, e)) || !ExplicitMap(a, Point(permuted, d)))
            throw new InvalidOperationException("Missed exact change of basis");
        var changed = (int[])permuted.Clone();
        changed[0]++;
        if (ExplicitMap(a, Point(changed, d)))
            throw new InvalidOperationException("Accepted damaged map");

        var p = Point(control[..^Width], d);
        var initial = new ReleaseAudit(AuditId(p), 2, 0, false, []);
        var first = ScanReleases(p, initial, 137, 10000);
        var second = ScanReleases(p, first.Entry, long.MaxValue, 10000);
        if (first.Entry.Offset != 137 || first.Advanced || first.Checked + second.Checked != ChooseCount(47, 2) ||
            second.Entry.Size != 3 || !second.Advanced)
            throw new InvalidOperationException("Audit range gap");
        var valid = ScanReleases(p, initial, long.MaxValue, 10000, 48);
        if (!valid.Survivor || valid.Advanced || !valid.Entry.Stopped || valid.Entry.Supports.Length != 1)
            throw new InvalidOperationException("Known completion rejected by exhaustive scan");
        var test = new Progress { Audits = [second.Entry with { Size = 8 }] };
        RestoreAudits(test, 47);
        if (test.Audits.Length != 0 || test.AuditRestarts != 1)
            throw new InvalidOperationException("Corrupt proof accepted");
        test.Audits = [second.Entry];
        RestoreAudits(test, 47);
        ApplyAudit(test, p);
        if (Profile(p).Minimum != 3 || ApplyAudit(test, Point(permuted[..^Width], d)) != null)
            throw new InvalidOperationException("Certificate scope mismatch");
        var groups = GrowSupports([0b111, 0b1100], 47, 9, 64, random);
        if (groups.Length == 0 || groups.Chunk(9).Any(g => g.Distinct().Count() != 9 ||
            (ReleasedMask(g) & 7) != 7 && (ReleasedMask(g) & 12) != 12))
            throw new InvalidOperationException("Lost audited support");

        foreach (int denom in new[] { 3, 5, 7, 11, 13, 16 })
        {
            int residue = Mod(-3L * WalkGrid * Inverse(denom), Prime);
            if (!LiftCurveValue(residue, out int lifted) || lifted != -3 * (Scale / denom) ||
                !ParameterSteps.Value.Contains(Inverse(denom)))
                throw new InvalidOperationException("Rational lift failed");
        }
        int[] testTerm = new int[Width], testLift = new int[Width];
        testTerm[0] = Mod((long)WalkGrid * Inverse(21), Prime);
        testTerm[16] = WalkGrid * 3;
        testTerm[32] = WalkGrid;
        bool needed = false;
        if (LiftCurveValue(testTerm[0], out _) || !LiftCurveTerm(testTerm, testLift, ref needed) || !needed ||
            (Int128)testLift[0] * testLift[16] * testLift[32] * 7 != (Int128)Scale * Scale * Scale)
            throw new InvalidOperationException("Reciprocal rational reconstruction failed");
        var cross = Array.ConvertAll(control, x => x * (Scale / d));
        TestCurveReduction(cross);
        if (!CurveCrossCheck(cross))
            throw new InvalidOperationException("Failed second-prime control");
        cross[0] += Scale;
        if (CurveCrossCheck(cross))
            throw new InvalidOperationException("Accepted corruption in second field");
        var tangent = AnalyzeTangent(Array.ConvertAll(control, x => x * (WalkGrid / d)));
        Console.WriteLine($"Jacobian rank {tangent.Rank}, gauges {tangent.Gauge}, free {tangent.Free}, lifted {tangent.Directions.Length}, orders {string.Join(',', tangent.Orders)}, exact seeds {tangent.Seeds.Length}.");
        var stats = tangent.Stats;
        if (stats.Samples == 0 || stats.Samples != stats.Poles + stats.OutsideBounds + stats.Unchanged + stats.WrongRank +
           stats.SecondPrimeRejected + stats.ExactRejected + stats.GridPoints + stats.RationalPoints ||
           tangent.Rational.Any(x => !Exact(x)))
            throw new InvalidOperationException("Invalid reconstruction accounting");
        if (tangent.Rational.Length == 0)
            throw new InvalidOperationException("No rational curve controls");
        var trial = new Progress { RationalSeeds = [tangent.Rational[0]] };
        var batch = Batch.Create(8, 47);
        for (int lane = 0; lane < 8; lane++)
        {
            var factors = batch.Factors.AsSpan(lane * 47 * Width, 47 * Width);
            SeedCurve(trial, batch, lane, factors, 1);
            if (!double.IsFinite(Loss(factors)))
                throw new InvalidOperationException("Invalid deletion candidate");
        }
        var options = new Options(5, 8, 16, [47], null, Explore: true);
        Diversify(batch, 47, 1, options, trial);
        Solve(batch, 47, 16);
        RecordSeedRoutes(trial, batch, 47, 1, []);
        if (trial.CurveDeletionStarts != 8 || trial.SeedRoutes.Take(4).Any(x => x.Starts != 2 || x.Best == null))
            throw new InvalidOperationException("Lost a rational deletion route");
        ValidateResearch(trial, 47);
        Console.WriteLine($"Order-eight reconstruction {stats}");
        if (tangent.Gauge + tangent.Rank + tangent.Free != control.Length || tangent.Directions.Length > tangent.Free ||
           tangent.MixedTrials != 12 || tangent.MixedContinued == 0 ||
           tangent.Seeds.Length == 0 || tangent.Seeds.Any(x => !ValidNode(x)))
            throw new InvalidOperationException("Invalid tangent reconstruction");
        if (WeightedTraceKey(control, d) != WeightedTraceKey(transformed, e) || WeightedTraceKey(control, d) != WeightedTraceKey(permuted, d))
            throw new InvalidOperationException("Trace weight invariance");
        const string maps = "results/rank47-equivalence-93012/maps.json";
        if (File.Exists(maps))
        {
            using var json = System.Text.Json.JsonDocument.Parse(File.ReadAllText(maps));
            var cases = json.RootElement.GetProperty("candidates").EnumerateArray().Select(x =>
                Point(x.GetProperty("values").EnumerateArray().Select(y => y.GetInt32()).ToArray(), x.GetProperty("d").GetInt32())).ToArray();
            foreach (var item in cases.Skip(1))
                if (Projective.Find(cases[0], item) == null)
                    throw new InvalidOperationException("Missing projective map " + AuditId(item));
            var auto = Projective.Find(cases[0], cases[0], true) ?? throw new InvalidOperationException("Missing symmetry");
            var start = new ReleaseAudit(AuditId(cases[0]), 3, 0, false, []);
            var one = ScanReleases(cases[0], start, 137, 10000, 47, auto.Terms);
            var two = ScanReleases(cases[0], one.Entry, long.MaxValue, 10000, 47, auto.Terms);
            long count = ChooseCount(47, 3);
            long canonical = GroupRange(47, 3, 0, (int)count).Chunk(3).LongCount(set =>
                set.AsSpan().SequenceCompareTo(set.Select(i => auto.Terms[i]).Order().ToArray()) <= 0);
            if (one.Advanced || !two.Advanced || one.Checked + two.Checked != canonical ||
               one.Symmetric + two.Symmetric != count - canonical)
                throw new InvalidOperationException("Symmetric release audit gap");
            var parallel = ScanParallel(cases[0], one.Entry, auto.Terms, [], 5, 4000, 10000);
            if (!parallel.Advanced || parallel.Checked != two.Checked || parallel.Symmetric != two.Symmetric)
                throw new InvalidOperationException("Parallel audit coverage mismatch");
            var eleven = SealAudit(new(AuditId(cases[0]), 11, 0, true, []));
            var auditState = new Progress { Audits = [eleven] };
            RestoreAudits(auditState, 47);
            var open = auditState.Audits.Single();
            if (open.Stopped || open.Size != 11 || open.Offset != 0 || open.Seal != SealAudit(open).Seal)
                throw new InvalidOperationException("Did not migrate completed ten-product scan");
            var start11 = open with { Offset = 137 };
            var serial11 = ScanReleases(cases[0], start11, 1132, 10000, 47, auto.Terms);
            var shards = ScanParallel(cases[0], start11, auto.Terms, [], 4, 283, 10000);
            if (shards.Checked != serial11.Checked || shards.Symmetric != serial11.Symmetric ||
                shards.Entry.Offset != serial11.Entry.Offset || shards.Survivor != serial11.Survivor)
                throw new InvalidOperationException("Eleven-product cursor mismatch");
            var nextLevel = SealAudit(open with { Size = 12, Stopped = true });
            auditState.Audits = [nextLevel];
            RestoreAudits(auditState, 47);
            var twelve = auditState.Audits.Single();
            if (twelve.Stopped || twelve.Size != 12 || twelve.Offset != 0)
                throw new InvalidOperationException("Twelve-product audit did not open");
            var serial12 = ScanReleases(cases[0], twelve, 1132, 10000, 47, auto.Terms);
            var shards12 = ScanParallel(cases[0], twelve, auto.Terms, [], 4, 283, 10000);
            if (shards12.Checked != serial12.Checked || shards12.Symmetric != serial12.Symmetric ||
                shards12.Entry.Offset != serial12.Entry.Offset || shards12.Survivor != serial12.Survivor ||
                ChooseCount(47, 12) != 52251400851L)
                throw new InvalidOperationException("Size twelve coverage mismatch");
            auditState.Audits = [SealAudit(nextLevel with { Supports = [4095UL] })];
            RestoreAudits(auditState, 47);
            if (!auditState.Audits.Single().Stopped)
                throw new InvalidOperationException("Reopened size twelve survivor");
            var terminal = SealAudit(open with { Size = 13, Stopped = true });
            auditState.Audits = [terminal];
            RestoreAudits(auditState, 47);
            if (auditState.Audits.Single() != terminal)
                throw new InvalidOperationException("Lost release minimum");
            var classes = new Progress { Frontier = cases };
            RefreshClasses(classes);
            if (classes.Representatives.Length != 1 || cases.Any(x => Profile(x).Minimum != 10) ||
               TranslateMask(7, auto.Terms) != ReleasedMask(auto.Terms.AsSpan(0, 3)))
                throw new InvalidOperationException("Shared audit failed");
            Console.WriteLine($"Verified all {cases.Length} audited coordinates and internal symmetry.");
        }
        var state = new Progress();
        for (int j = 0; j < 32; j++)
        {
            var proof = ExactWalk(state, source, random, out var seed);
            if (proof != null ? !Exact(proof) : seed == null || !ValidNode(seed))
                throw new InvalidOperationException("Invalid structural walk");
        }
        if (state.Heights.Any(x => x == 0) || state.ExactFlips == 0 || state.ExactMerges == 0 ||
            state.RecursiveWalks == 0 || state.HybridWalks == 0 || state.LongWalks == 0 || state.ResumedBranches == 0)
            throw new InvalidOperationException($"Walk coverage failed: {string.Join(',', state.Heights)} flips {state.ExactFlips}, merges {state.ExactMerges}, returns {state.Returned48}");
        double ms = 0;
        var wider = state.ExactPool.First(x => x.Values.Length > 48 * Width);
        var result = CompressWalk(state, wider.Values, 1, random, ref ms);
        if (result != null && !Exact(result) || state.WalkScreens == 0 || state.WalkFits == 0)
            throw new InvalidOperationException("Invalid contraction trial");
        var snapshot = state.Snapshot();
        ValidateExactWalk(snapshot);
        ExactWalk(state, source, random, out _);
        if (snapshot.Heights.Sum() != 32)
            throw new InvalidOperationException("Mutated exact snapshot");
        Console.WriteLine($"Release audit continuation, positive control, corruption, explicit maps and exact ranks 49-56 passed. {snapshot.ExactSplits} splits, {snapshot.AlignedSplits} aligned, {snapshot.ExactFlips} flips, {snapshot.ExactMerges} merges, {snapshot.Returned48} returns, {snapshot.Distinct48} new keys.");
    }
}
