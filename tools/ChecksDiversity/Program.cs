using System.Diagnostics;
using System.Text.Json;
using static RankGpu;
using static RankGpu.LiveQuotient;

internal static unsafe class DiversityChecks
{
    private static void Main(string[] args)
    {
        string folder = Directory.CreateDirectory(Path.Combine("tmp", "R11walk", Guid.NewGuid().ToString("N"))).FullName;
        var walk = new LiveWalk();
        walk.InitializeGraph();
        using var graph = walk.Graph;
        graph.CheckDiversity(folder, args.Contains("--scale"));
    }

    private static void Assert(bool result, string test)
    {
        if (!result)
            throw new InvalidDataException(test);
    }

    private static void Execute(this LiveQuotient graph, string sql, params object[] parameters)
    {
        using var cmd = graph.Query(sql, parameters);
        cmd.ExecuteNonQuery();
    }

    private static DiversityChoice Start(this LiveQuotient graph, int seed, Func<int, double>? rate = null)
    {
        long trials = graph.Trials.Sum(), starts = graph.Nodes.Sum(n => n.Starts), previous = graph.Selections;
        var (id, f) = graph.DiverseStart(seed, rate);
        Assert(graph.Selections == previous + 1 && graph.Trials.Sum() == trials + 1, "Selection accounting");
        Assert(graph.active == id && graph.SuggestedDepth(id) is >= 0 and <= 2, "Depth selection");
        Assert(graph.Nodes.Sum(n => n.Starts) == starts + 1 && graph.Nodes[id].LastUse == graph.Observations, "Node accounting");
        Assert(f.SequenceEqual(graph.Nodes[id].Expand()) && RankBinary.Exact(f, 4), "Resolved representative");
        Assert(f.Length / 48 is >= 47 and <= 54 && graph.DiversityLast!.Rank == f.Length / 48, "Rank bounds");
        Assert(graph.DiversityLast!.Profile == LiveSpan.Profile(RankBinary.Pack(f)), "Selected profile");
        return graph.DiversityLast;
    }

    private static void CheckScore()
    {
        DiversityChoice c = new(1, 48, "", 0, 1, 1, 1, 1, 0, true);
        void Better(DiversityChoice a, DiversityChoice b, string label)
        {
            double[] scores = DiversityScores([a, b]);
            Assert(scores[0] > scores[1] && scores[1] == 0, label);
        }
        Better(c, c with { Uses = 3 }, "Usage");
        Better(c, c with { Observations = 100 }, "Rarity");
        Better(c, c with { NoReturn = false }, "Return");
        Better(c, c with { Distance = .25 }, "Endpoint distance");
        Better(c with { Supports = 32 }, c, "Supports");
        Better(c with { FlipPairs = 8 }, c, "Flips");
        Assert(DiversityScores([c]).Single() == 0, "Singleton");
        var known = c with { NoReturn = false, Distance = 100, Supports = 999, FlipPairs = 40, Exits = 100 };
        var fresh = c with { Observations = 0, NoReturn = false };
        var both = c with { Observations = 0, Uses = 5, Distance = 0 };
        var random = new Random(151);
        Assert(ChooseDiverse([known, c], random) == 1 && ChooseDiverse([known, fresh], random) == 1 &&
            ChooseDiverse([known, c, fresh, both], random) == 3 && ChooseDiverse([known], random) == 0,
            "New and no-return preference with scored fallback");
        Assert(DiversityScores([c, c with { Distance = 1.001 }]).SequenceEqual(
            DiversityScores([c, c with { Distance = 100 }])), "Within-rank scaling");
    }

    private static void CheckMetric(byte[] data)
    {
        const int axis = 105, pair = 421;
        byte[] shuffled = new byte[data.Length];
        int total = 0;
        for (int i = 0; i < 3; i++)
        {
            int src = i * pair, dst = (2 - i) * pair;
            shuffled[dst] = data[src];
            total += axis * data[src];
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < axis; k++)
                {
                    byte x = data[src + 1 + j * axis + k];
                    shuffled[dst + 1 + (3 - j) * axis + k] = x;
                    total += x;
                }
        }
        Assert(LiveSpan.Distance(data, shuffled) == 0, "Pair, side and axis alignment");
        Assert(LiveSpan.Distance(data, new byte[data.Length]) == total / (15.0 * axis), "Absolute distance");
    }

    public static void CheckDiversity(this LiveQuotient graph, string folder, bool scale)
    {
        CheckScore();
        Assert(graph.Nodes.Count == 5, "Five seed classes");
        var initial = graph.Start(321);
        Assert(initial.Distance == 0 && !initial.NoReturn, "Resident-only endpoint fallback");
        var endpoints = graph.EndpointProfiles();
        foreach (var endpointProfile in endpoints)
            CheckMetric(endpointProfile);
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
            {
                double d = LiveSpan.Distance(endpoints[i], endpoints[j]);
                Assert((d == 0) == (i == j) && d == LiveSpan.Distance(endpoints[j], endpoints[i]), "Distance");
            }

        graph.Open(folder);
        Assert(graph.Start(24).Distance == 0 && graph.wideReady, "Automatic schema initialization");
        var terms = RankBinary.Pack(graph.Nodes[0].Expand());
        Array.Sort(terms);
        long AddSplit(int number)
        {
            int i = 3 * number % terms.Length;
            ulong mask = (ulong)(number + 101);
            if ((terms[i] & 65535) == mask)
                mask++;
            terms = PairCircuit.Apply(terms, new("split", 0, i, Mask: mask));
            PairCircuit.Check(terms);
            var factors = RankBinary.Expand(terms);
            return graph.Intern(factors, new LiveEquivalence(factors), out _);
        }
        long root = AddSplit(1);
        long endpoint = graph.Nodes[0].Key;
        graph.Execute("INSERT INTO exact_roots VALUES($p0,64,0,NULL)", root);
        int old = graph.Nodes.Count;
        DiversityChoice Pick48(int seed)
        {
            var choice = graph.Start(seed, r => r == 48 ? 1 : 0);
            return choice.Rank == 48 ? choice : graph.Start(seed + 1, r => r == 48 ? 1 : 0);
        }
        var winner = Pick48(10);
        Assert(winner.Vertex == root && winner.Distance > 0 && winner.NoReturn && winner.Supports == 64,
            "Exchange-rich archive parent");
        Assert(graph.Nodes.Count == old + 1 && winner.Observations == 0 && winner.Uses == 0, "Cold recall");
        var repeat = Pick48(11);
        Assert(repeat.Vertex == root && repeat.Uses == 1 && repeat.Observations == 1, "Bank charge");
        void Returned(string label)
        {
            var pick = Pick48(42);
            Assert(pick.Vertex == root && !pick.NoReturn, label);
        }
        graph.Execute("INSERT INTO wide_exits(a,b) VALUES($p0,$p1)", root, endpoint);
        Returned("Wide exit");
        graph.Execute("DELETE FROM wide_exits");
        graph.Execute("INSERT INTO exact_paths(a,b,n) VALUES($p0,$p1,3)", root, endpoint);
        Returned("Chained exit");
        graph.Execute("DELETE FROM exact_paths");
        graph.Execute("INSERT INTO witnesses(a,b,reverse,steps) VALUES($p0,$p1,1,X'0000000000')", endpoint, root);
        Returned("Reverse witness");
        graph.Execute("DELETE FROM witnesses");
        graph.Execute("INSERT INTO edges VALUES($p0,$p0,1)", root);
        Returned("Self return");
        graph.Execute("DELETE FROM edges");
        graph.Execute("INSERT INTO survey_queue(id,r,low) VALUES($p0,48,1)", root);
        Returned("Observed descent");
        graph.Execute("DELETE FROM survey_queue");
        graph.Execute("UPDATE exact_roots SET exits=2");
        Returned("Exact exit count");
        graph.Execute("UPDATE exact_roots SET exits=0");
        for (int i = 2; i <= 8; i++)
            AddSplit(i);
        Assert(terms.Length == 55, "Over-limit control");
        graph.TrackSpan(LiveSpan.Profile(terms), graph.Scalar("SELECT max(id) FROM vertices"));
        var counts = (long[])graph.DiversityRanks.Clone();
        for (int i = 0; i < 32; i++)
            graph.Start(200 + i, r => r == 52 ? 4 : 0);
        Assert(graph.DiversityRanks.Sum() == graph.DiversityStarts && graph.DiversityRanks[5] - counts[5] == 25 &&
            graph.DiversityRanks.Zip(counts).All(p => p.First > p.Second), "Adaptive rank floor");
        graph.CheckGaps();
        Assert(graph.Scalar("SELECT sum(uses) FROM span_bank") == graph.DiversityStarts - 1, "One bank charge per archive choice");
        var state = JsonSerializer.SerializeToUtf8Bytes(graph);
        using var restored = JsonSerializer.Deserialize<LiveQuotient>(state)!;
        restored.Initialize(graph.Nodes.Where(n => n.Rank == 47).Select(n => n.Expand()).ToArray());
        restored.Open(folder);
        Assert(restored.DiversityLast == graph.DiversityLast && restored.DiversityStarts == graph.DiversityStarts, "Checkpoint");
        restored.Start(5150);
        using var legacy = JsonSerializer.Deserialize<LiveQuotient>("{}")!;
        Assert(legacy.DiversityRanks.Length == 8 && legacy.DiversityLast == null, "Older checkpoint");
        Console.WriteLine(JsonSerializer.Serialize(graph.DiversitySummary()));

        var clock = Stopwatch.StartNew();
        for (int i = 0; i < 48; i++)
            graph.DiverseStart(1000 + i);
        Console.WriteLine($"48 full selections, {clock.Elapsed.TotalMilliseconds / 48:F3} ms/selection");
        if (scale)
            graph.Scale();
    }

    private static void CheckGaps(this LiveQuotient graph)
    {
        using var tx = graph.db!.BeginTransaction();
        long first = graph.Scalar("SELECT max(id) FROM vertices") + 1;
        for (int i = 0; i < 31; i++)
            graph.Execute("INSERT INTO vertices(id,r) VALUES($p0,54)", first + i);
        graph.Execute("INSERT INTO vertices(id,r) VALUES($p0,54)", first + 1000000);
        graph.Archived[54] += 32;
        var rng = new Random(191);
        Dictionary<long, int> hits = [];
        for (int i = 0; i < 512; i++)
        {
            var sample = graph.DiversitySample(rng, 54).ToHashSet();
            Assert(sample.Count == 16, "Distinct uniform sample");
            foreach (long id in sample)
                hits[id] = hits.GetValueOrDefault(id) + 1;
        }
        Assert(hits.Count == 33 && hits.Values.All(n => n is > 180 and < 320), "Sparse id bias");
        graph.Archived[54] -= 32;
        tx.Rollback();
    }

    // The synthetic rows only exercise the indexed sampler. They have
    // no factors and are never handed to the solver or its verifier.
    private static void Scale(this LiveQuotient graph)
    {
        var rng = new Random(48);
        void Measure()
        {
            long count = graph.Scalar("SELECT count(*) FROM vertices");
            var endpoints = graph.Nodes.Where(n => n.Rank == 47).Select(n => n.Key).ToHashSet();
            var sampled = new HashSet<long>();
            var timer = Stopwatch.StartNew();
            for (int i = 0; i < 128; i++)
            {
                var ids = graph.DiversitySample(rng, 48).ToHashSet();
                Assert(ids.Count == Math.Min(16, graph.Archived[48]), "Unbounded sample");
                sampled.UnionWith(graph.DiversitySample(rng, 47));
            }
            Assert(endpoints.IsSubsetOf(sampled), "Rank-48 arrivals crowded out older endpoints");
            Console.WriteLine($"{count} vertices, {timer.Elapsed.TotalMicroseconds / 128:F1} us/indexed sample");
        }
        using var tx = graph.db!.BeginTransaction();
        graph.Execute("DELETE FROM span_bank");
        Measure();
        graph.Execute("""
                WITH RECURSIVE ids(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM ids WHERE i<1000000)
                INSERT INTO vertices(r) SELECT 48 FROM ids
                """);
        graph.Archived[48] += 1000000;
        Measure();
        graph.Archived[48] -= 1000000;
        graph.rankPages.Clear();
        tx.Rollback();
    }
}
