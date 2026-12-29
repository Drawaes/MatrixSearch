using System.Numerics;
using System.Text.Json;

internal static partial class RankGpu
{
    private static void TestNewRoutes()
    {
        var control = Array.ConvertAll(CoreFixture.Value.Full, x => x / 4d);
        for (int i = 0; i < 3; i++)
        {
            var trial = control.ToArray();
            for (int j = 0; j < trial.Length; j += Width)
                trial[j + i * 16 + 1] += .01;
            if (Loss(ModeCorrection(trial, i)) > 1e-12)
                throw new Exception("Projection failed to recover planted leg");
        }
        foreach (int cap in new[] { 10, 30, 100 })
            for (int kind = 0; kind < 4; kind++)
            {
                var x = BalancedSeed(new Random(125), cap, kind, null, []);
                if (!BalanceLengths(x) || NormRatio(x) > cap || !FitsScale(x))
                    throw new Exception("Invalid balanced seed");
            }
        var seeds = CoreFixture.Value.Full;
        var mask = SupportMask(seeds, OriginalCore, new Random(891), out _);
        if (CoreSlots(mask).Length != 16)
            throw new Exception("Support sampling size");
        foreach (int p in new[] { 2, 3 })
            if (SupportScore(seeds, mask, p) != SupportScore(Array.ConvertAll(seeds, x => x * p), mask, p))
                throw new Exception("Support score depends on denominator");
        var frac = FractionProbe(control);
        if (frac.Wrong != 0 || frac.Proof == null)
            throw new Exception("Rational control failed");
        var e = new double[4096];
        e[145] = 1;
        if (DefectDirection(e, 1) is not { } dir || !SameDefect(dir, dir))
            throw new Exception("Missing unit defect");
        e[145] = Math.Sqrt(.5);
        e[4095] = Math.Sqrt(.5);
        if (DefectDirection(e, 1) != null)
            throw new Exception("False unit defect");
        var trap = new CorePlan();
        var dirPlan = trap with { Plateau = new ReleaseStudy(Directions: [dir]) };
        if (!SameDefect(dirPlan.Plateau.Directions![0], dir) || SameDefect(dir, dir.Reverse().ToArray()))
            throw new Exception("Defect cache comparison failed");
        var old = new CorePlan { AllocationVersion = 4, Arms = new CorePlan().Arms[..18] };
        var plan = UpgradeCore(old);
        ValidateCore(plan);
        var rng = new Random(7911);
        var state = new Progress { Core = plan };
        int total = 0;
        for (int i = 0; i < 600; i++)
        {
            RunCoreRound(state, 18, 5, i, 64);
            total++;
        }
        var planted = control[..(47 * Width)];
        var candidate = new Candidate(47, 100, 0, 0, 0, "rebuild", Loss(planted), planted);
        RunCoreRound(state, 19, 5, 600, 64, [state], [candidate]);
        var restored = JsonSerializer.Deserialize<CorePlan>(JsonSerializer.Serialize(state.Core))!;
        ValidateCore(restored);
        var s = restored.Sums;
        if (restored.Projection.BalanceStarts != 1 || s.Families == 0 || s.Proposals != total || restored.Projection.Refinements != 1 || restored.Arms[12].Visits != 0)
            throw new Exception("Experiment migration or sampling failed");
        Pencils.TestGeometry(rng);
        Pencils.TestExtensions();
        Console.WriteLine($"Rank-48 projection and fractions recovered. {s.Families}/{total} new sum draws survived rank budgets. Matched controls and v4 migration passed.");
    }
    private static partial class Pencils
    {
        public static void TestExtensions()
        {
            var emptyScores = Enumerable.Repeat(5 << 16, 364).ToArray();
            if (FitsCode(emptyScores, 6, 7, 4, out _, out int fail, out int gap) || fail != 2 || gap != 148)
                throw new Exception("Ternary distribution diagnostic");
            var busy = new ExtensionRun { Next = 512, Pending = Enumerable.Range(0, 512).Select(i => new ExtensionJob(i)).ToArray() };
            busy.Pending[8] = new ExtensionJob(8, Legs: pilotLegs[0]);
            if (ResumeIndex(busy, 1000) != 8 || ResumeIndex(busy with { Resumes = 1 }, 1000) != 0 ||
               ResumeIndex(busy with { Dispatches = 3 }, 1000) != -1 || ResumeIndex(busy with { Dispatches = 3 }, 512) < 0)
                throw new Exception("Extension queue priority");
            var order = order8.Value;
            if (order.Excluded != 376 || order.Compulsory != 728 || order.Unrestricted != 891 || order.Items.Length != 13826)
                throw new Exception("Unexpected corner replay");
            var rng = new Random(3817);
            int forced = 0, weak = 0, zero = 0;
            for (int trial = 0; trial < 120; trial++)
            {
                int[] tags = [2, 2, 1, 1, 513, 513, 3, 3];
                var f = new int[360];
                for (int i = 0; i < 15; i++)
                {
                    for (int j = 0; j < 24; j++)
                        f[24 * i + j] = rng.Next(3);
                    f[24 * i] = i < 8 ? At(tags[i], 0) : 0;
                    f[24 * i + 1] = i < 8 ? At(tags[i], 1) : 0;
                    if (i < 8)
                    {
                        Array.Clear(f, 24 * i + 8, 2);
                        Array.Clear(f, 24 * i + 16, 2);
                    }
                    if (trial % 3 == 0)
                        f[24 * i + 2] = 0;
                    if (i == 14 && trial % 2 == 0)
                        Array.Copy(f, 24 * 13 + 8, f, 24 * 14 + 8, 16);
                }
                var target = Tensor(f);
                var data = ContractInput(target, 2, 8);
                var corner = CornerData(data);
                if (corner == null)
                    zero++;
                else if (!SupportsPivots(corner, f, singletons8))
                    throw new Exception("False Schur exclusion");
                var h = new Hidden(target, 2, 2);
                if (!h.Possible(f, singletons8))
                    throw new Exception("False projected pencil exclusion");
                if (h.Alpha.Dim == 7 || h.Beta.Dim == 7)
                    forced++;
                else
                    weak++;
                int[][] groups = [[0, 1], [2, 3], [4, 5], [6, 7]];
                if (!FamilyPossible(f, groups, data, 8, true))
                    throw new Exception("False all-pivot exclusion");
            }
            if (forced == 0 || weak == 0 || zero == 0)
                throw new Exception("Incomplete hidden controls");
            int checkedCharts = 0, over = 0, pencil = 0;
            foreach (var item in pairs.Value.Cases.Where(q => q.Map.Visible == 8))
            {
                var chart = new Chart8(item);
                if (!chart.Hidden.Valid)
                {
                    if (Math.Max(chart.Hidden.Alpha.Dim, chart.Hidden.Beta.Dim) > 7)
                        over++;
                    else
                        pencil++;
                }
                if (chart.X == 6 && chart.Total != 11376)
                    throw new Exception("Invalid quotient size");
                checkedCharts++;
            }
            Console.WriteLine($"Checked {checkedCharts} charts. Excluded by hidden span {over}, by pencil {pencil} before corner overlap. Retained {forced} forced and {weak} weak plants including {zero} kernels.");
            var pilot = new Chart8(order.Items[0]);
            int retained = 0;
            foreach (var legs in pilotLegs)
            {
                var f = DecodeFactors(pilot.Tags, legs[..8], legs[8..]);
                pilot.ValidateSlices(f);
                if (!FamilyPossible(f, pilot.Groups, pilot.Data, 8, true, false))
                    throw new Exception("Pilot count mismatch");
                if (FamilyPossible(f, pilot.Groups, pilot.Data, 8, true))
                    retained++;
                foreach (var g in pilot.Groups)
                {
                    var framesForGroup = frames[g.Length].Value;
                    for (int i = 0; i < framesForGroup.Length; i += Math.Max(1, framesForGroup.Length / 30))
                    {
                        var l = legs[..8];
                        var r = legs[8..];
                        if (ApplyFrame(l, r, g, i))
                            pilot.ValidateSlices(DecodeFactors(pilot.Tags, l, r));
                    }
                }
            }
            Console.WriteLine($"Pilot counts retained both, dual span retained {retained}.");
            int index = Array.FindIndex(order.Items, 1, t => t.Index == 6469);
            var test = new Chart8(order.Items[index]);
            var state = new ExtensionRun();
            var job = new ExtensionJob(index);
            int recovered = 0;
            while (job.Aux < test.Total)
            {
                job = test.Advance(job, ref state);
                if (job.Legs != null)
                {
                    test.ValidateSlices(DecodeFactors(test.Tags, job.Legs[..8], job.Legs[8..]));
                    recovered++;
                    job = job with { Legs = null };
                }
                if (state.Choices == 60)
                {
                    job = JsonSerializer.Deserialize<ExtensionJob>(JsonSerializer.Serialize(job))!;
                    test = new Chart8(order.Items[index]);
                }
            }
            if (state.Direct != 561 || state.Families != 561 || state.Survived + state.AnnihilatorRejected != retained)
                throw new Exception($"Profile 6469 replay mismatch {state.Direct}/{state.Families}/{state.Survived}/{state.AnnihilatorRejected}");
            Console.WriteLine($"Profile 6469 reconstructed 561 direct sums. {recovered} survived all family tests. All planted checks passed.");
        }
        public static void TestGeometry(Random rng)
        {
            int deferred = 0;
            for (int n = 0; n < 72; n++)
            {
                int m = 6 + n % 3;
                var f = new int[360];
                int[] tags = [1, 2, 3, 513];
                for (int j = 0; j < 15; j++)
                {
                    if (j < m)
                    {
                        f[j * 24] = At(tags[j % 4], 0);
                        f[j * 24 + 1] = At(tags[j % 4], 1);
                    }
                    for (int t = 2; t < 24; t++)
                        f[24 * j + t] = rng.Next(3);
                    if (n % 2 == 0)
                        f[24 * j + 2] = 0;
                    if (j == 14 && n % 4 == 0)
                        Array.Copy(f, 24 * 13 + 8, f, 24 * 14 + 8, 8);
                }
                var target = Tensor(f);
                int[][] groups = Enumerable.Range(0, m).GroupBy(i => i % 4).Select(g => g.ToArray()).ToArray();
                var data = ContractInput(target, 2, m);
                if (!FamilyPossible(f, groups, data, m))
                    throw new Exception("Lost planted family " + n);
                var scores = Screen(data, f, 2, m, 4);
                int match = Embedding(scores, 15 - m, 3000);
                if (match < 0)
                    throw new Exception($"Lost planted embedding {n}");
                if (match == 0)
                    deferred++;
            }
            int[] sparse = contractions[0].Select(v => BitOperations.PopCount((uint)v) << 16).ToArray();
            if (Embedding(sparse, 7) != 1)
                throw new Exception("Known geometry not recovered");
            if (Embedding(Enumerable.Repeat(5 << 16, 364).ToArray(), 7) >= 0)
                throw new Exception("Impossible geometry accepted");
            Console.WriteLine($"All 72 planted families and their geometry retained, {deferred} geometry checks deferred.");
        }
    }
}
