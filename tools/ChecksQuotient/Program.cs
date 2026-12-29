using System.Text.Json;
using static RankGpu;

internal static unsafe partial class QuotientChecks
{
    private static void Main(string[] args)
    {
        if (args.Contains("--allocation"))
        {
            CheckAllocation();
            return;
        }
        if (args.Contains("--bridge"))
        {
            CheckHub();
            CheckBridges();
            return;
        }
        static void Check(bool ok, string why)
        {
            if (!ok)
                throw new InvalidDataException(why);
        }
        static void CheckHub()
        {
            // Rank-54 exact binary control with a broad flip neighbourhood.
            ulong[] hub = [
                0x002058209af7UL,0x312208000c68UL,0x0dda30029008UL,0x550200080398UL,
                0x770090080098UL,0x018856204000UL,0x0daa74028008UL,0x010a03752002UL,
                0xc10630a80200UL,0x01220e007417UL,0x716698000c08UL,0x011a03206365UL,
                0x011603020501UL,0x7add10000008UL,0x01669a020400UL,0x000700010001UL,
                0x052294028418UL,0x00025bb03057UL,0x110b00100002UL,0x055200029508UL,
                0x110053c50064UL,0xaa00504000a8UL,0x01000d953013UL,0x02220400d148UL,
                0x0020b8208088UL,0x101800900367UL,0xc146b8200808UL,0x0404040e1110UL,
                0x062607951110UL,0x011101000004UL,0xa700d0481200UL,0x2202d0481288UL,
                0x11005b551174UL,0xc1d630200a08UL,0x8802004030a8UL,0x0700940c0010UL,
                0x872058c02220UL,0x002256207057UL,0x000a00453002UL,0xa10058c03310UL,
                0x00b000206a08UL,0x0106039b1011UL,0x17225b551110UL,0x8502d0009a08UL,
                0x110600980301UL,0x752290000c98UL,0x0aaa5400c008UL,0x00d030009a08UL,
                0x812258006a08UL,0x8a225000c0a8UL,0x011203006507UL,0xa72258c03330UL,
                0x0d0a30461000UL,0x011a03b00367UL];
            var survey = Neighborhood.Explore(RankBinary.Expand(hub), false);
            Check(!survey.Truncated && survey.Layers[1] == 32 && survey.Reducible[1] == 4 && survey.Results.Length > 0,
                "exhaustive shallow graph control");
            var broken = survey.Results[0].Terms.ToArray();
            broken[0] ^= 2;
            try
            {
                Neighborhood.Replay(survey.Root, new(broken, survey.Results[0].Steps));
                throw new Exception("bad path accepted");
            }
            catch (InvalidDataException) { }
            Console.WriteLine($"Graph survey layers={string.Join(',', survey.Layers)}, reduction branches={survey.Drops}.");
        }
        if (args.Contains("--layouts"))
        {
            foreach (int rank in new[] { 47, 46 })
                for (int i = 0; i < 2 * OrbitLayouts.Length; i++)
                {
                    string label = OrbitLabel(i, rank);
                    var t = LiveTemplate.Read(label, rank);
                    var r = t.Search(t.Seed, 242 + i);
                    Check(r.Ms > 0 && Loss(r.Best) <= Loss(t.Seed) + 1e-9 && NormRatio(r.Best) <= 4096, label);
                    Console.WriteLine($"{label}: {Loss(t.Seed):G6} -> {Loss(r.Best):G6} ({r.Ms:F1} ms)");
                }
            return;
        }
        var walk = new LiveWalk();
        walk.InitializeGraph();
        var graph = walk.Graph;
        Check(graph.InitialClasses == 5 && graph.Nodes.Count == 5, "reference partition");
        string folder = Directory.CreateDirectory(Path.Combine("tmp", "graph-" + Guid.NewGuid().ToString("N"))).FullName;
        graph.Open(folder);
        int[] f = graph.Nodes[0].Expand();
        int[] rotated = f.Chunk(48).Reverse().SelectMany(t => t.Skip(16).Concat(t.Take(16))).ToArray();
        Check(!graph.Observe(0, rotated, true) && graph.Nodes.Count == 5 && graph.Returns == 1, "rotated duplicate");
        var bad = (int[])f.Clone();
        bad[16] ^= 1;
        try
        {
            graph.Observe(0, bad, true);
            throw new Exception("corrupted sum admitted");
        }
        catch (InvalidDataException) { }
        // Add cancelling pairs. These have repeated terms, unlike the seed list.
        int[] pair = [.. f, .. f[..48], .. f[..48]];
        graph.Observe(0, pair, false);
        graph.Observe(0, pair, false);
        Check(graph.Nodes.Count == 6 && graph.Nodes[0].Next[5] == 2 && graph.NewEdges == 1, "edge counts");
        Check(!graph.Observe(5, f, true) && graph.Descents == 1, "obstructed descent");
        bool branched = false;
        for (int i = 0; i < 24; i++)
        {
            var (id, x) = graph.Select(i);
            Check(x.SequenceEqual(graph.Nodes[id].Expand()), "selection");
            branched |= id == 5;
            Check(graph.SuggestedDepth(id) is >= 0 and <= 2, "invalid depth");
        }
        Check(branched, "no intermediate selected");
        var rng = new Random(82);
        for (int i = 0; i < 300; i++)
        {
            int[] extra = Enumerable.Range(0, 48).Select(_ => rng.Next(2)).ToArray();
            extra[0] = extra[16] = extra[32] = 1;
            graph.Observe(0, [.. f, .. extra, .. extra], false);
        }
        Check(graph.Replacements > 0 && graph.Nodes.Count == 261, "frontier limit");
        Check(graph.Nodes[0].Next.Values.Sum() == 257, "recycled edge ownership");
        Check(graph.Trials.Sum() == 24 && graph.Trials.Count(n => n > 0) >= 3, "policy coverage");
        long edges = graph.NewEdges, vertices = graph.Archived.Sum();
        Check(vertices == 306 && graph.ArchivedEdges == 303, "persistent counts");
        graph.Dispose();
        var clone = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.SerializeToUtf8Bytes(walk))!;
        clone.InitializeGraph();
        Check(clone.Graph.Nodes.Count == graph.Nodes.Count &&
            clone.Graph.Select(42).Factors.SequenceEqual(graph.Select(42).Factors), "resume graph");
        clone.Graph.Open(folder);
        clone.Graph.Observe(0, pair, false);
        Check(clone.Graph.Archived.Sum() == vertices && clone.Graph.NewEdges == edges &&
            clone.Graph.Reentries > 0 && clone.Graph.ArchivedEdges == 303, "duplicate after eviction");
        for (int i = 0; i < 2; i++)
        {
            clone.Graph.Survey(i * 1000, false, clone.Pending);
            clone.Graph.Survey(i * 1000, true, clone.Pending);
        }
        Check(clone.Graph.Surveys == 2 && clone.Graph.ReverseSurveys == 1 && clone.Graph.StoredPaths > 0, "bidirectional survey");
        clone.Graph.Dispose();
        CheckHub();
        Check(!clone.Graph.Observe(0, rotated, true), "checkpoint obstruction");
        Console.WriteLine("Graph controls passed including 48 seeds, rotations, corruption, repeated terms, recycling and resume.");

        var ancestry = new LiveAllocation();
        var root = Link(new(47, 1, 0, 0, 0, "a", 10, new double[47 * 48]), null, "live ALS seed");
        var mid = Link(root with { Round = 2 }, root, "regularized GPU L-BFGS");
        for (int i = 0; i < 12; i++)
            mid = Link(mid with { Round = i + 3 }, mid, "schedule refinement");
        ancestry.Attribute(Link(mid with { Round = 3 }, mid, "QR projection"), -1, .1);
        Check(ancestry.CpuRecords == 1 && ancestry.Assisted[2] > 0 && ancestry.Assisted[4] > 0 &&
            ancestry.Assisted.Sum() <= .5, "delayed credit");
        var school = new double[96 * 64];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                {
                    int t = 96 * (16 * i + 4 * j + k);
                    school[t + 4 * i + j] = school[t + 16 + 4 * j + k] = school[t + 80 + 4 * k + i] = 1;
                }
        Check(LiveBorder.Replay(school).Linear == 0, "polynomial identity");
        school[80] += .1;
        var damaged = LiveBorder.Replay(school);
        var repaired = LiveBorder.Search(new double[64 * 48], damaged, 41, 2);
        Check(damaged.Linear > .009 && repaired.Loss < damaged.Loss && LiveBorder.Replay(repaired.Coefficients).Loss == repaired.Loss,
            "polynomial alternating solve");
        school[32] = 1;
        Check(LiveBorder.Replay(school).Constant == 1, "constant term ignored");
        Console.WriteLine("CPU ancestry and polynomial controls passed.");
        var modulus = System.Numerics.BigInteger.Pow(5, 16);
        var integral = new System.Numerics.BigInteger[48 * 64];
        for (int t = 0; t < 64; t++)
        {
            for (int k = 0; k < 48; k++)
                integral[t * 48 + k] = (int)school[96 * t + k + (k < 32 ? 0 : 48)];
        }
        integral[32] = 1;
        for (int t = 0; t < 64 * 48; t += 48)
            for (int j = 0; j < 4; j++)
            {
                integral[t + j] += 17 * integral[t + 4 + j];
                integral[t + 32 + 4 * j + 1] = Canon(integral[t + 32 + 4 * j + 1] - 17 * integral[t + 32 + 4 * j], modulus);
            }
        var framed = PrimeFrame(integral, 5, modulus);
        Check(RecoverPrime(framed, 5, modulus) != null, "projective lift");
        Array.Clear(framed, 0, 16);
        Check(RecoverPrime(framed, 5, modulus) == null, "corrupt lift");
        Console.WriteLine("Projective lift controls passed.");
        foreach (int q in new[] { 2, 4, 8 })
        {
            int[] raw = new int[64 * 48];
            for (int t = 0; t < 64; t++)
                for (int i = 0; i < 48; i++)
                    raw[t * 48 + i] = (i >= 32 ? q : 1) * (int)school[t * 96 + i + (i >= 32 ? 48 : 0)];
            raw[32] = q;
            Check(LiveScaled.Extend(raw, q, new()) != null, "scaled exact");
            raw[32] ^= 1;
            Check(LiveScaled.Extend(raw, q, new()) == null, "corrupt scaled input");
            const int lanes = 32;
            var data = new sbyte[lanes * 47 * 48];
            var scores = new int[lanes];
            var scaledRng = new Random(776);
            for (int i = 0; i < lanes; i++)
                LiveScaled.Start(data.AsSpan(i * 47 * 48, 47 * 48), 47, scaledRng);
            fixed (sbyte* x = data)
            fixed (int* r = scores)
            {
                Check(ScaledRepair(x, r, 47, lanes, q, 3, 7, out _) == 0, "scaled kernel");
            }
            for (int i = 0; i < lanes; i++)
            {
                int[] y = Array.ConvertAll(data.AsSpan(i * 47 * 48, 47 * 48).ToArray(), v => (int)v);
                Check(LiveScaled.Residual(y, q, 2 * q).Count(v => v != 0) == scores[i] &&
                    LiveScaled.Residual(y, q, 2).All(v => v == 0), "scaled replay");
            }
        }
        var scaled = new LiveScaled();
        for (int i = 0; i < 12; i++)
            scaled.Step(i % 2, i, 42 + i, 64);
        Console.WriteLine("Scaled target controls passed " + JsonSerializer.Serialize(scaled.Summary()));
        CheckAllocation();
    }

    private static void CheckAllocation()
    {
        static void Check(bool ok, string why)
        {
            if (!ok)
                throw new InvalidDataException(why);
        }
        var blocked = new LiveAllocation();
        blocked.Credit[0] = 2;
        blocked.Credit[1] = 10;
        blocked.Credit[7] = 1;
        Check(blocked.ReadyAlternative() == 0 && blocked.Credit[1] == 10, "deferred credit");
        blocked.Next(true);
        blocked.Credit[0] = 20;
        blocked.Credit[1] = 10;
        blocked.Credit[3] = 2;
        Check(blocked.ReadyAlternative() == 3, "deferred promoted walk");
        var budget = new LiveAllocation();
        double[] durations = [80, 5, 128, 100, 55, 36, 27, 26, 15, 22];
        int[] count = new int[10];
        for (int i = 0; i < 6000; i++)
        {
            int k = budget.Next(false);
            count[k]++;
            budget.Charge(k, durations[k], durations[k] * 1.3, k == 2 ? .5 : 0);
        }
        Check(count.All(n => n > 0) && budget.Windows > 0 && budget.Targets[2] > 1.5, "reward or starvation");
        Check(Math.Abs(budget.Targets.Sum() - 100) < 1e-8 && budget.Credit.All(v => Math.Abs(v) < 300), "allocation deficit");
        var resume = JsonSerializer.Deserialize<LiveAllocation>(JsonSerializer.SerializeToUtf8Bytes(budget))!;
        Check(budget.Next(false) == resume.Next(false), "allocation resume");
        var capped = JsonSerializer.Deserialize<LiveAllocation>(
            """{"Windows":120,"Targets":[0,14,1,1,0.5,1.5,2,52,28],"Credit":[0,343000,-290000,0,0,0,0,-53000,0]}""")!;
        Check(capped.Targets.Length == 10 && Math.Abs(capped.Credit[1] - 8000) < 1e-9 &&
            Math.Abs(capped.Credit[2] + 8000) < 1e-9, "9-engine migration or resume credit cap failed");
        for (int i = 0; i < 2500; i++)
        {
            int k = resume.Next(true);
            Check(k > 0, "promoted walk");
            resume.Charge(k, durations[k], durations[k], 0);
        }
        Check(Math.Abs(resume.Targets.Sum() - 100) < 1e-8 && resume.Targets[0] == 0, "promoted budget");
        var loaded = JsonSerializer.Deserialize<LiveAllocation>(
            """{"Windows":9848,"Credit":[-71376,17324,7323,7149,2415,7189,12657,17319]}""")!;
        Check(loaded.Credit.All(c => c == 0) && loaded.Windows == 9848, "stale graph deficit");
        loaded.ChargeGraph(0, 100, 0);
        Check(loaded.Credit.All(c => c == 0) && loaded.Host[0] == 100, "CPU-only graph charge");
        loaded.ChargeGraph(.125, 30, .5);
        Check(Math.Abs(loaded.Credit[0] + .10625) < 1e-9 && loaded.GraphWallMs == 130 &&
            loaded.GraphKernelMs == .125 && loaded.LifetimeReward[0] == .5, "graph kernel accounting");
        // Small kernels with 2.4 ms of unconditionally scheduled graph work
        // per round used to dispatch just prime and defect after warmup.
        double[] kernel = [80, 3.3, 128, 100, 55, 36, 5, .49, 8, 9.5];
        double[] host = [95, 12.3, 142, 104, 60, 40, 7, 1.15, 10, 14.0];
        Array.Clear(count);
        for (int i = 0; i < 30000; i++)
        {
            int k = loaded.Next(false);
            loaded.ChargeGraph(.003, 2.4, 0);
            loaded.Charge(k, kernel[k], host[k], 0);
            if (i >= 15000)
                count[k]++;
        }
        Check(count.All(n => n > 0) && loaded.Credit.All(c => Math.Abs(c) < 300), "graph starved regular dispatch");
        Console.WriteLine("Adaptive allocation controls passed including simulated unequal kernels, promotion and resume.");
    }
}
