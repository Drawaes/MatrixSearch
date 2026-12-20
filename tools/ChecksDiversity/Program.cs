using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static void Main(string[] args)
    {
        string folder = Directory.CreateDirectory(Path.Combine("tmp", "R11walk", Guid.NewGuid().ToString("N"))).FullName;
        var walk = new LiveWalk();
        walk.InitializeGraph();
        using var graph = walk.Graph;
        graph.CheckDiversity(folder, args.Contains("--scale"));
    }

    private sealed partial class LiveQuotient
    {
        private static void Assert(bool result, string test)
        {
            if (!result) throw new InvalidDataException(test);
        }

        private void Execute(string sql, params object[] parameters)
        {
            using var cmd = Query(sql, parameters);
            cmd.ExecuteNonQuery();
        }

        private DiversityChoice Start(int seed, Func<int, double>? rate = null)
        {
            long trials = Trials.Sum(), starts = Nodes.Sum(n => n.Starts), previous = Selections;
            var (id, f) = DiverseStart(seed, rate);
            Assert(Selections == previous + 1 && Trials.Sum() == trials + 1, "Selection accounting");
            Assert(active == id && SuggestedDepth(id) is >= 0 and <= 2, "Depth selection");
            Assert(Nodes.Sum(n => n.Starts) == starts + 1 && Nodes[id].LastUse == Observations, "Node accounting");
            Assert(f.SequenceEqual(Nodes[id].Expand()) && RankBinary.Exact(f, 4), "Resolved representative");
            Assert(f.Length / 48 is >= 47 and <= 54 && DiversityLast!.Rank == f.Length / 48, "Rank bounds");
            Assert(DiversityLast!.Profile == LiveSpan.Profile(RankBinary.Pack(f)), "Selected profile");
            return DiversityLast;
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

        public void CheckDiversity(string folder, bool scale)
        {
            CheckScore();
            Assert(Nodes.Count == 5, "Five seed classes");
            var initial = Start(321);
            Assert(initial.Distance == 0 && !initial.NoReturn, "Resident-only endpoint fallback");
            var endpoints = EndpointProfiles();
            foreach (var endpointProfile in endpoints) CheckMetric(endpointProfile);
            for (int i = 0; i < 5; i++)
                for (int j = 0; j < 5; j++)
                {
                    double d = LiveSpan.Distance(endpoints[i], endpoints[j]);
                    Assert((d == 0) == (i == j) && d == LiveSpan.Distance(endpoints[j], endpoints[i]), "Distance");
                }

            Open(folder);
            Assert(Start(24).Distance == 0 && wideReady, "Automatic schema initialization");
            var terms = RankBinary.Pack(Nodes[0].Expand());
            Array.Sort(terms);
            long AddSplit(int number)
            {
                int i = 3 * number % terms.Length;
                ulong mask = (ulong)(number + 101);
                if ((terms[i] & 65535) == mask) mask++;
                terms = PairCircuit.Apply(terms, new("split", 0, i, Mask: mask));
                PairCircuit.Check(terms);
                var factors = RankBinary.Expand(terms);
                return Intern(factors, new LiveEquivalence(factors), out _);
            }
            long root = AddSplit(1);
            long endpoint = Nodes[0].Key;
            Execute("INSERT INTO exact_roots VALUES($p0,64,0,NULL)", root);
            int old = Nodes.Count;
            DiversityChoice Pick48(int seed)
            {
                var choice = Start(seed, r => r == 48 ? 1 : 0);
                return choice.Rank == 48 ? choice : Start(seed + 1, r => r == 48 ? 1 : 0);
            }
            var winner = Pick48(10);
            Assert(winner.Vertex == root && winner.Distance > 0 && winner.NoReturn && winner.Supports == 64,
                "Exchange-rich archive parent");
            Assert(Nodes.Count == old + 1 && winner.Observations == 0 && winner.Uses == 0, "Cold recall");
            var repeat = Pick48(11);
            Assert(repeat.Vertex == root && repeat.Uses == 1 && repeat.Observations == 1, "Bank charge");
            void Returned(string label)
            {
                var pick = Pick48(42);
                Assert(pick.Vertex == root && !pick.NoReturn, label);
            }
            Execute("INSERT INTO wide_exits(a,b) VALUES($p0,$p1)", root, endpoint);
            Returned("Wide exit");
            Execute("DELETE FROM wide_exits");
            Execute("INSERT INTO exact_paths(a,b,n) VALUES($p0,$p1,3)", root, endpoint);
            Returned("Chained exit");
            Execute("DELETE FROM exact_paths");
            Execute("INSERT INTO witnesses(a,b,reverse,steps) VALUES($p0,$p1,1,X'0000000000')", endpoint, root);
            Returned("Reverse witness");
            Execute("DELETE FROM witnesses");
            Execute("INSERT INTO edges VALUES($p0,$p0,1)", root);
            Returned("Self return");
            Execute("DELETE FROM edges");
            Execute("INSERT INTO survey_queue(id,r,low) VALUES($p0,48,1)", root);
            Returned("Observed descent");
            Execute("DELETE FROM survey_queue");
            Execute("UPDATE exact_roots SET exits=2");
            Returned("Exact exit count");
            Execute("UPDATE exact_roots SET exits=0");
            for (int i = 2; i <= 8; i++) AddSplit(i);
            Assert(terms.Length == 55, "Over-limit control");
            TrackSpan(LiveSpan.Profile(terms), Scalar("SELECT max(id) FROM vertices"));
            var counts = (long[])DiversityRanks.Clone();
            for (int i = 0; i < 32; i++) Start(200 + i, r => r == 52 ? 4 : 0);
            Assert(DiversityRanks.Sum() == DiversityStarts && DiversityRanks[5] - counts[5] == 25 &&
                DiversityRanks.Zip(counts).All(p => p.First > p.Second), "Adaptive rank floor");
            CheckGaps();
            Assert(Scalar("SELECT sum(uses) FROM span_bank") == DiversityStarts - 1, "One bank charge per archive choice");
            var state = JsonSerializer.SerializeToUtf8Bytes(this);
            using var restored = JsonSerializer.Deserialize<LiveQuotient>(state)!;
            restored.Initialize(Nodes.Where(n => n.Rank == 47).Select(n => n.Expand()).ToArray());
            restored.Open(folder);
            Assert(restored.DiversityLast == DiversityLast && restored.DiversityStarts == DiversityStarts, "Checkpoint");
            restored.Start(5150);
            using var legacy = JsonSerializer.Deserialize<LiveQuotient>("{}")!;
            Assert(legacy.DiversityRanks.Length == 8 && legacy.DiversityLast == null, "Older checkpoint");
            Console.WriteLine(JsonSerializer.Serialize(DiversitySummary()));

            var clock = Stopwatch.StartNew();
            for (int i = 0; i < 48; i++) DiverseStart(1000 + i);
            Console.WriteLine($"48 full selections, {clock.Elapsed.TotalMilliseconds / 48:F3} ms/selection");
            if (scale) Scale();
        }

        private void CheckGaps()
        {
            using var tx = db!.BeginTransaction();
            long first = Scalar("SELECT max(id) FROM vertices") + 1;
            for (int i = 0; i < 31; i++) Execute("INSERT INTO vertices(id,r) VALUES($p0,54)", first + i);
            Execute("INSERT INTO vertices(id,r) VALUES($p0,54)", first + 1000000);
            Archived[54] += 32;
            var rng = new Random(191);
            Dictionary<long, int> hits = [];
            for (int i = 0; i < 512; i++)
            {
                var sample = DiversitySample(rng, 54).ToHashSet();
                Assert(sample.Count == 16, "Distinct uniform sample");
                foreach (long id in sample) hits[id] = hits.GetValueOrDefault(id) + 1;
            }
            Assert(hits.Count == 33 && hits.Values.All(n => n is > 180 and < 320), "Sparse id bias");
            Archived[54] -= 32;
            tx.Rollback();
        }

        // The synthetic rows only exercise the indexed sampler. They have
        // no factors and are never handed to the solver or its verifier.
        private void Scale()
        {
            var rng = new Random(48);
            void Measure()
            {
                long count = Scalar("SELECT count(*) FROM vertices");
                var endpoints = Nodes.Where(n => n.Rank == 47).Select(n => n.Key).ToHashSet();
                var sampled = new HashSet<long>();
                var timer = Stopwatch.StartNew();
                for (int i = 0; i < 128; i++)
                {
                    var ids = DiversitySample(rng, 48).ToHashSet();
                    Assert(ids.Count == Math.Min(16, Archived[48]), "Unbounded sample");
                    sampled.UnionWith(DiversitySample(rng, 47));
                }
                Assert(endpoints.IsSubsetOf(sampled), "Rank-48 arrivals crowded out older endpoints");
                Console.WriteLine($"{count} vertices, {timer.Elapsed.TotalMicroseconds / 128:F1} us/indexed sample");
            }
            using var tx = db!.BeginTransaction();
            Execute("DELETE FROM span_bank");
            Measure();
            Execute("""
                WITH RECURSIVE ids(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM ids WHERE i<1000000)
                INSERT INTO vertices(r) SELECT 48 FROM ids
                """);
            Archived[48] += 1000000;
            Measure();
            Archived[48] -= 1000000;
            rankPages.Clear();
            tx.Rollback();
        }
    }
}
