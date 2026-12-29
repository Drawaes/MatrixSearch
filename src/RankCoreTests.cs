using System.Text.Json;

internal static partial class RankGpu
{
    private static void TestPairLimits()
    {
        var rng = new Random(1531);
        int checkedSix = 0, rebuilds = 0;
        foreach (var problem in SpaceProblems.Value)
        {
            int p = problem.P, slot = (p == 3 ? 0 : 3) + problem.Axis;
            var limits = SpaceLimits.Value[slot];
            if (limits.Leaders.Length != (problem.Axis == 0 ? 0 : 4) || limits.Excludes(problem.Original))
                throw new InvalidOperationException("Exclusion outside certified scope");
            foreach (var leader in limits.Leaders)
            {
                var matrices = leader.Select(t => PairVector(t, p)).ToArray();
                for (int mask = 63; mask < 4096; mask++)
                {
                    if (System.Numerics.BitOperations.PopCount((uint)mask) != 6)
                        continue;
                    var basis = new PairSpan(p);
                    for (int j = 0; j < 12; j++)
                        if ((mask >> j & 1) != 0)
                        {
                            if (basis.Rows.Count == 5 && limits.Excludes(basis))
                                throw new InvalidOperationException("Excluded only five directions");
                            basis.Add(Array.ConvertAll(matrices[j], z => (p - 1) * z % p));
                        }
                    if (!limits.Excludes(basis))
                        throw new InvalidOperationException("Missed scaled pair subset");
                    checkedSix++;
                }
                var span = new PairSpan(p);
                foreach (var s in problem.Slices)
                    span.Add(s);
                var generators = leader.Where(t => span.Add(PairVector(t, p))).SelectMany(t => t).ToArray();
                var seed = new SpaceSeed(p, problem.Axis, generators, 12, 0, span.Hash());
                var plan = RefreshSpacePool(new CorePlan { Spaces = new(Pool: [seed], Best: 12) });
                if (plan.Spaces is not { Retired: 1, Best: 12, Pool.Length: 0 } || !limits.Excludes(span))
                    throw new InvalidOperationException("Retired parent survived migration");
                for (int j = 0; j < 12; j++)
                {
                    var s = limits.Rebuild(problem, [], rng);
                    bool excluded = limits.Leaders.Any(g => g.Count(t => s.Space.Contains(PairVector(t, p))) >= 6);
                    if (excluded != limits.Excludes(s.Space))
                        throw new InvalidOperationException("Span membership mismatch");
                    if (!excluded)
                        rebuilds++;
                }
            }
        }
        if (checkedSix != 14784 || rebuilds == 0)
            throw new InvalidOperationException("Incomplete pair tests");
        Console.WriteLine($"Verified {checkedSix} six-pair exclusions, five-pair boundaries, span membership and pool migration.");
    }

    private static void TestCore()
    {
        var d = CoreFixture.Value;
        if (SkewCharts.Value.Length != 3)
            throw new InvalidDataException("Skew charts");
        var skewPlan = new CorePlan();
        ValidateSkew(skewPlan.Skew);
        var limited = skewPlan with { Skew = [new(1, Pairs: 24, Losses: 24), new(2, Pairs: 24, Wins: 24)] };
        if (Enumerable.Range(0, 512).Count(i => SkewDue(limited, i)) != 5)
            throw new InvalidDataException("Independent skew budgets");
        var matched = SkewCharts.Value.Select(chart => CorePopulation(chart, new CoreArm("skew"), new Random(101), 16, null)).ToArray();
        if (!matched.All(p => p.SequenceEqual(matched[0])))
            throw new InvalidDataException("Matched skew starts");
        if (SkewDue(skewPlan, 0) || !SkewDue(skewPlan, 1))
            throw new Exception("Skew schedule");
        var raw = MainChart();
        var ortho = OrthoCore.Value;
        if (Loss(ExpandCore(raw, raw.Control)) != 0 || Loss(ExpandCore(ortho, ortho.Control)) > 1e-9)
            throw new InvalidOperationException("Core control did not reproduce the full tensor");
        var mapped = (float[])raw.Control.Clone();
        ProjectSlices(mapped, ortho);
        if (Loss(ExpandCore(ortho, mapped)) > 1e-9)
            throw new InvalidOperationException("Fiber conversion failed");
        var damaged = ExpandCore(raw, raw.Control);
        damaged[0] += 1;
        if (Reconstruct(damaged) != null)
            throw new InvalidOperationException("Damaged core accepted");

        int[] permuted = d.Full.Chunk(48).SelectMany(t => t[16..].Concat(t[..16])).Select(x => -2 * x).ToArray();
        if (ResidualKey(d.Full, OriginalCore) != ResidualKey(permuted, OriginalCore))
            throw new InvalidOperationException("Residual normalization mismatch");
        var rng = new Random(311);
        foreach (int p in new[] { 3, 5 })
        {
            var original = Array.ConvertAll(d.Control, x => Mod(x * Reciprocal(4 % p, p), p));
            if (CoreErrors(original, p) != 0 || FieldResidual(ModularCore(original, p), p).Any(x => x != 0) ||
                FailedCoreDirection(original, p) != null || !KeepsOriginal(original[..360], p))
                throw new InvalidOperationException("Field embedding rejected control");
            if (p == 5)
            {
                if (OriginalFive.Value.Count != 16 || OriginalFive.Value.Contains(0))
                    throw new Exception("F5 weighted keys");
                for (int a = 0; a < 16; a++)
                    for (int b = a + 1; b < 16; b++)
                    {
                        var pair = new int[360];
                        original.AsSpan(24 * a, 24).CopyTo(pair);
                        if (!KeepsOriginal(pair, 5))
                            throw new Exception("F5 original missed");
                        Array.Clear(pair);
                        original.AsSpan(24 * b, 24).CopyTo(pair.AsSpan(336));
                        for (int j = 336; j < 360; j++)
                            pair[j] = pair[j] * (j < 344 ? 2 : j < 352 ? 4 : 2) % 5;
                        if (!KeepsOriginal(pair, 5))
                            throw new Exception("F5 equivalent pair missed");
                        for (int j = 352; j < 360; j++)
                            pair[j] = pair[j] * 3 % 5;
                        if (KeepsOriginal(pair, 5))
                            throw new Exception("F5 changed weight rejected");
                    }
            }
            const int count = 32;
            var values = Enumerable.Range(0, 360 * count).Select(_ => (float)rng.Next(p)).ToArray();
            var target = Array.ConvertAll(d.Target, v => (float)Mod(v * Reciprocal(64 % p, p), p));
            float[] scores = new float[count];
            CoreKernel(values, target, scores, p, 7);
            for (int i = 0; i < count; i++)
            {
                int[] f = Array.ConvertAll(values[(i * 360)..((i + 1) * 360)], x => (int)x);
                if (CoreErrors(f, p) != scores[i] || f.Chunk(8).Any(v => v.All(x => x == 0)))
                    throw new InvalidOperationException("Field kernel score or nonzero leg failed");
            }
            float[] packed = new float[2904];
            for (int i = 0; i < packed.Length; i++)
                packed[i] = original[i % 384];
            CoreKernel(values, target, scores, p, 7, 117, packed, 18, true, true);
            for (int i = 0; i < count; i++)
            {
                int[] f = Array.ConvertAll(values[(i * 360)..((i + 1) * 360)], v => (int)v);
                if (CoreErrors(f, p) != scores[i] || f.Any(v => v < 0 || v >= p) || f.Chunk(8).Any(v => v.All(x => x == 0)))
                    throw new InvalidOperationException("Generated CUDA seeds failed field check");
            }
            if (p == 3)
            {
                var field = new CoreField(3);
                var pilot = new float[128 * 360];
                var scores2 = new float[128];
                foreach (int rotation in new[] { -1, 20 })
                {
                    ProjectedCore(ref field, 0, pilot, target, scores2, 7, 741, packed, rotation);
                    for (int lane = 0; lane < 128; lane++)
                    {
                        int[] q = Array.ConvertAll(pilot[(360 * lane)..(360 * lane + 360)], x => (int)x);
                        if (CoreErrors(q, 3) != scores2[lane] || lane >= 64 && ForbiddenDirections(q) != 0)
                            throw new Exception("Ternary guarded CUDA disagreement");
                    }
                }
                if (field.FreeTrial is not { Pairs: 64, Invalid: false, Support.Pairs: 64 } || field.BlockTrial is not { Pairs: 64, Invalid: false, Support.Pairs: 64 })
                    throw new Exception("Ternary paired batch accounting");
                var clone = pilot[(64 * 360)..];
                var frozen = clone.ToArray();
                var reports = new int[128];
                var refined = new float[64];
                SupportStep(clone, target, refined, reports, 3, 1);
                for (int j = 0; j < 64; j++)
                {
                    var f = Array.ConvertAll(clone[(360 * j)..(360 * j + 360)], v => (int)v);
                    if (!clone.AsSpan(j * 360, 72).SequenceEqual(frozen.AsSpan(j * 360, 72)) ||
                       ForbiddenDirections(f) != 0 || CoreErrors(f, 3) != refined[j] ||
                       16 * refined[j] + reports[2 * j + 1] > 16 * scores2[64 + j] + reports[2 * j])
                        throw new InvalidDataException("Frozen support mismatch");
                }
                Array.Clear(clone, 0, 8);
                SupportStep(clone, target, refined, reports, 3, 1);
                if (reports[0] != -1)
                    throw new InvalidDataException("Missing support corruption");
            }
            // Exercise the actual restart encoding, including triples that survive the bounds.
            for (int frozen = 0; frozen <= 3; frozen++)
            {
                CoreKernel(values, target, scores, p, 7, 117, packed, -1 - frozen);
                for (int lane = 0; lane < count; lane++)
                {
                    int offset = 384 + 360 * ((lane / 4) % 7);
                    var f = Array.ConvertAll(values[(lane * 360)..((lane + 1) * 360)], v => (int)v);
                    if (!values.AsSpan(lane * 360, frozen * 24).SequenceEqual(packed.AsSpan(offset, frozen * 24)) ||
                        CoreErrors(f, p) != scores[lane])
                        throw new InvalidOperationException($"Incorrect frozen prefix or score for {frozen} terms modulo {p}");
                }
            }
        }
        if (FailedCoreDirection(new int[360]) == null)
            throw new InvalidOperationException("Empty decomposition passed rank filter");
        for (int n = 0; n < 8; n++)
        {
            var chart = NewSlice(137 * n, rng);
            float[] seven = Enumerable.Range(0, 168).Select(_ => rng.NextSingle() - .5f).ToArray();
            float[] scores = [0];
            CoreKernel(seven, chart.Target, scores, 0, 8);
            double loss = 0;
            for (int i = 0; i < 512; i++)
            {
                if (i % 8 == i / 8 % 8)
                    continue;
                double value = chart.Target[i];
                for (int j = 0; j < 168; j += 24)
                    value -= (double)seven[j + i / 64] * seven[j + 8 + i / 8 % 8] * seven[j + 16 + i % 8];
                loss += value * value;
            }
            if (!double.IsFinite(loss) || Math.Abs(loss - scores[0]) > 1e-4 * Math.Max(1, loss))
                throw new InvalidOperationException("Masked slice kernel residual mismatch");
            var terms = FromSlice(chart, seven);
            for (int j = 0; j < 64; j++)
            {
                double e = 0;
                for (int i = 0; i < 8; i++)
                {
                    double x = d.Tensor[64 * i + j];
                    for (int t = 0; t < terms.Length; t += Width)
                        x -= (double)terms[t + i] * terms[t + 16 + j / 8] * terms[t + 32 + j % 8];
                    e += chart.Direction[i] * x;
                }
                if (!double.IsFinite(e) || Math.Abs(e) > .002)
                    throw new InvalidOperationException("Lost identity contraction");
            }
        }
        var plan = new CorePlan();
        CoreChart? family = null;
        for (int i = 0; i < 8 && family == null; i++)
            family = AlternateChart(ref plan, rng);
        if (family == null || family.Mask == OriginalCore || Loss(ExpandCore(family, family.Control)) > 1e-8)
            throw new InvalidOperationException("Family complement was not preserved");
        var state = new Progress { Core = plan };
        var checkpoint5 = plan with { Arms = plan.Arms[..5] };
        ValidateCore(UpgradeCore(checkpoint5));
        var rational = Array.ConvertAll(d.Full, x => x * (Scale / 4));
        StoreCurve(state, rational);
        var endpoint = EndpointChart(ref plan, [state], rng);
        if (endpoint.Divisor != Scale || Loss(ExpandCore(endpoint, endpoint.Control)) > 1e-7)
            throw new InvalidOperationException("Damaged endpoint extension");
        var alternatives = Enumerable.Range(0, 120).Select(i => new CoreFamily(IndependentMask(rng), i, 512, i % 4));
        var families = DiverseFamilies(alternatives);
        if (families.Length < 2 || families.Any(f => families.Any(g => f != g &&
            System.Numerics.BitOperations.PopCount(f.Mask ^ g.Mask) < 8)))
            throw new InvalidOperationException("Family collision");
        ValidateCore(UpgradeCore(plan with { Arms = plan.Arms[..8], Baseline = new double[8] }));
        Borders.Test();
        Section.Test();
        Coupled.Test();
        foreach (int route in new[] { 0, 1, 2, 3, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17 })
            RunCoreRound(state, route, 5, route, 64);
        plan = state.Core!;
        var saved = JsonSerializer.Serialize(plan);
        var restored = JsonSerializer.Deserialize<CorePlan>(saved)!;
        ValidateCore(restored);
        if (NextCore(plan) != NextCore(restored) || restored.Rounds != 15)
            throw new InvalidOperationException("Bad core resume");
        for (int i = 0; i < 2500; i++)
        {
            int k = NextCore(restored);
            restored = ChargeCore(restored, k, restored.Arms[k], k == 4 ? 500 : 20);
        }
        var shares = CoreShares(restored);
        if (Math.Abs(shares.Sum() - 100) > 1e-8 || shares[4] < 12 || shares[11] != 0 || shares[9] != 0 || shares[12] != 0 || shares[18] != 0 || shares[20] != 0 || shares[21] < 4 || shares[22] < 7 || shares[23] < 8 || shares[19] < 4 || shares[13] != 0 || shares[14] != 0 || shares[15] != 0 || shares[16] != shares[17] || shares[8] != 0 || restored.Arms.Where((a, i) => shares[i] > 0).Any(a => a.Visits == 0) || restored.Arms[10].Visits != 0 || shares[10] != 0 ||
            restored.Arms.Any(a => Math.Abs(a.Ms - a.TargetMs) > 550))
            throw new InvalidOperationException("Core time allocation drift");
        var initial = CoreShares(new CorePlan());
        if (initial[12] != 0 || initial[18] != 0 || initial[20] != 0 || initial[21] != 5 || initial[22] != 15.5 || initial[23] != 12 ||
           initial[19] != 16 || initial[13] != 0 || initial[14] != 0 || initial[15] != 0 || initial[16] != 5 || initial[17] != 5 ||
           initial[4] != 21 || initial[5] != .5 || initial[3] != 0 || initial[7] != 0)
            throw new InvalidOperationException("Incorrect trial shares");
        var legacy = plan with { AllocationVersion = 8, Credit = new double[24] };
        foreach (int i in new[] { 3, 5, 7, 15, 18, 20, 22 })
            legacy.Credit[i] = 8;
        var migrated = UpgradeCore(legacy);
        ValidateCore(migrated);
        if (migrated.Arms != legacy.Arms || migrated.Credit.Sum() != 8 || migrated.Credit[22] != 8 ||
           migrated.AllocationVersion != 9 || migrated.Spaces != legacy.Spaces)
            throw new Exception("Lost core history on migration");
        var replay = new Progress { Core = migrated };
        for (int i = 0; i < 4; i++)
            RunCoreRound(replay, 5, 3, i, 64);
        var schur = replay.Core!;
        if (schur.Border.Visits - migrated.Border.Visits != 2 || schur.Border.WideVisits - migrated.Border.WideVisits != 2 ||
           schur.Spaces != migrated.Spaces)
            throw new Exception("Unexpected fixed-target dispatch");
        bool corrupt = false;
        try
        { Pencils.CheckFixedCore(new MemoryStream([1, 2, 3])); }
        catch (InvalidDataException) { corrupt = true; }
        if (!corrupt)
            throw new Exception("Uncertified fixture accepted");
        TestCubic();
        TestRealComm();
        TestLattice();
        Pencils.TestSingular();
        TestTail();
        TestPivot47();
        TestLaurent();
        var probe = new CorePlan();
        probe.Pivots.Fields[0] = probe.Pivots.Fields[0] with { Same48 = 4000 };
        probe.Pivots.Motion.Fields[1] = new MotionStats(5, Attempts: 20, Admitted: 3);
        probe.Full.Corners[0] = new CornerStats(3, 128, Ms: 300001, WatchPairs: 128);
        var boosted = CoreShares(probe);
        if (Math.Abs(boosted.Sum() - 100) > 1e-8 || boosted[4] < 12)
            throw new Exception("Pencil trial allocation");
        probe.Pivots.Motion.Fields[1] = new MotionStats(5, Attempts: 180, Admitted: 3);
        probe.Full.Corners[0] = new CornerStats(3, 128, Ms: 300001, WatchPairs: 128, WatchFinals: 50, WatchWins: 49,
            WatchTrialErrors: 14700, WatchControlErrors: 10000);
        var split = CoreShares(probe);
        if (Math.Abs(split.Sum() - 100) > 1e-8 || split[4] < 12 || split[14] <= 0 || split[22] >= boosted[22])
            throw new Exception("Incorrect split trial or watch budget");
        TestPairedRepair();
        TestNewRoutes();
        Pencils.TestRestrictions();
        TestContinuous();
        TestPairLimits();
        CheckSpaceKernels();
        Console.WriteLine("Core embedding, rank-one spaces, block cuts, exact endpoints, diverse evolution, scheduling and resume passed.");
    }
}
