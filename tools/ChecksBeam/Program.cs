using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static void Require(bool ok, string why)
    {
        if (!ok) throw new InvalidDataException(why);
    }

    private sealed partial class LiveQuotient
    {
        public static void CheckCoverage()
        {
            using var graph = new LiveQuotient();
            graph.Initialize([]);
            graph.Open(BeamFolder());
            graph.OpenBeam();
            void Execute(string sql)
            {
                using var cmd = graph.Query(sql);
                cmd.ExecuteNonQuery();
            }
            Execute("""
                CREATE TABLE exact_roots(id INTEGER PRIMARY KEY,supports INTEGER,exits INTEGER,masks BLOB);
                INSERT INTO exact_roots VALUES(1,1,0,NULL),(2,1024,0,NULL),(2000000,1024,0,NULL);
                INSERT INTO beam_paths VALUES(2,10,8,''),(2,10,16,''),(2000000,10,8,''),(2000000,11,8,'');
                """);
            var state = new BeamState();
            long Pick() => graph.BeamParent(new Random(52), state, graph.BeamDestinations());
            Require(Pick() == 1 && state.UncoveredStarts == 1, "Missed uncovered root without optional ledgers");
            Execute("UPDATE exact_roots SET supports=0 WHERE id=1");
            Require(Pick() == 2 && state.Destinations == 1 && state.FewStarts == 1, "Counted duplicate depths");
            graph.InitializeWide();
            Execute("""
                INSERT INTO exact_paths VALUES(2,10,1,''),(2,12,1,''),(2,13,2,''),(2,14,3,'');
                INSERT INTO wide_exits VALUES(2,11,0,0,0,''),(2000000,11,0,0,0,'');
                """);
            Require(Pick() == 2000000 && state.Destinations == 2 && state.SaturatedCandidates == 1,
                "Missed combined coverage or counted duplicate ledgers");
            Execute("UPDATE exact_roots SET exits=5 WHERE id=2000000");
            Require(Pick() != 0 && state.SaturatedStarts == 1, "Saturated fallback unavailable");
            Execute("""
                UPDATE exact_roots SET supports=1 WHERE id=1;
                WITH RECURSIVE ids(n) AS (VALUES(3) UNION ALL SELECT n+1 FROM ids WHERE n<100)
                INSERT INTO exact_roots SELECT n,1,0,NULL FROM ids;
                """);
            long before = state.Candidates;
            Require(Pick() != 0 && state.Candidates - before == BeamSample, "Exceeded root sample budget");
            using var plan = graph.Query("EXPLAIN QUERY PLAN " + graph.BeamDestinations(), 2);
            using var rows = plan.ExecuteReader();
            int seeks = 0;
            while (rows.Read())
            {
                string detail = rows.GetString(3);
                if (detail.StartsWith("SEARCH ") && detail.Contains("a=?")) seeks++;
            }
            Require(seeks == 3, "Expected indexed destination seeks");
        }

        public static void CheckPair()
        {
            // Sorting swaps the first two products. The shared term moves
            // from index 1 to 0 and becomes the second pivot.
            ulong[] x = [0x0001_0001_0001, 0x0001_0002_0002, 0x0001_0004_0004, 0x0001_0008_0008];
            BeamNode parent = new(x, [], [], 0, 0);
            PairCircuit.Move first = new("exchange", 0, 0, Mask: 3);
            PairCircuit.Move second = new("exchange", 0, 1, Mask: 6);
            var pair = CoordinateBeam(parent, [first, second], new()) ?? throw new Exception("Missing pair");
            Require(pair.First == first && pair.Second.I == 0 && pair.Second.Mask == 5, "Incorrect transport");
            ulong[] expected = [0x0001_0003_0001, 0x0001_0004_0007, 0x0001_0006_0003, 0x0001_0008_0008];
            Require(PairCircuit.Apply(pair.Middle, pair.Second).SequenceEqual(expected), "Incorrect paired endpoint");
            Require(CoordinateBeam(parent, [first, second with { I = 2, Mask = 12 }], new()) == null,
                "Disjoint supports counted as coordinated");
        }

        private void SeedBeam(ulong[] root)
        {
            InitializeWide();
            Observe(-1, RankBinary.Expand(root.Reverse().ToArray()), false);
            ulong[] masks = Enumerable.Range(0, 3).SelectMany(a =>
                ExactSupports.Find(root, a).Select(m => m | ((ulong)a << 48))).Order().ToArray();
            Require(masks.Length > 0, "No CPU supports");
            using var insert = Query("INSERT INTO exact_roots VALUES($p0,$p1,0,$p2)",
                resolved, masks.Length, MemoryMarshal.AsBytes(masks.AsSpan()).ToArray());
            insert.ExecuteNonQuery();
        }

        public static void CheckLegacy(ulong[] root)
        {
            using var graph = new LiveQuotient();
            graph.Initialize([]);
            graph.Open(BeamFolder());
            graph.OpenBeam();
            graph.SeedBeam(root);
            var rng = new Random(7);
            var terms = root;
            List<PairCircuit.Move> steps = [];
            List<string> profiles = [LiveSpan.Profile(terms)];
            for (int i = 0; i < BeamSlice; i++)
            {
                var move = BeamSingles(BeamMoves(terms, [], rng)).First();
                terms = PairCircuit.Apply(terms, move);
                steps.Add(move);
                profiles.Add(LiveSpan.Profile(terms));
            }
            var legacy = new
            {
                Root = graph.resolved, Runs = 1, Depth = BeamSlice, Slices = 1,
                Frontier = new[] { new { Terms = terms, Steps = steps, Profiles = profiles, LastChange = 0, Score = 0 } }
            };
            using var save = graph.Query("INSERT INTO beam_checkpoint VALUES(1,$p0)", JsonSerializer.Serialize(legacy));
            save.ExecuteNonQuery();
            graph.OpenBeam();
            Require(graph.beam!.Frontier.Single().Pairs == 0, "Legacy pair count");
            Queue<LiveWalk.Hit> pending = [];
            graph.BeamTick(0, false, pending);
            graph.BeamTick(0, true, pending);
            Require(graph.beam.Depth == 8 && graph.beam.Runs == 1 && graph.beam.Slices == 2, "Legacy restart");
        }

        private string CheckPaths(ulong[] root)
        {
            using var paths = Query("""
                SELECT n,steps,v.f FROM beam_paths p JOIN vertices v ON p.b=v.id ORDER BY n,b
                """);
            using var rows = paths.ExecuteReader();
            List<string> routes = [];
            HashSet<int> depths = [];
            while (rows.Read())
            {
                int n = rows.GetInt32(0);
                depths.Add(n);
                Require(n is 8 or 16 or 32, "Unexpected exit depth");
                var steps = JsonSerializer.Deserialize<PairCircuit.Move[]>(rows.GetString(1))!;
                Require(steps.Count(m => m.Kind == "exchange") == n, "Exchange count");
                var x = root;
                foreach (var step in steps)
                {
                    Require(x.Length is >= 48 and <= 52, "Rank range");
                    x = PairCircuit.Apply(x, step);
                    PairCircuit.Check(x);
                }
                Require(x.Length == 47 && new LiveEquivalence(RankBinary.Expand(x)).Equivalent(
                    new LiveEquivalence(Decode((byte[])rows[2]))), "Wrong beam class");
                routes.Add(rows.GetString(1));
            }
            Require(routes.Count == beam!.Witnesses && routes.Count > 0, "Missing witnesses");
            Require(depths.SetEquals([8, 16, 32]), "Missing milestone");
            return string.Join("|", routes);
        }

        public static void CheckReturns(ulong[] root, int[][] classes)
        {
            string folder = BeamFolder();
            Queue<LiveWalk.Hit> pending = [];
            using var graph = new LiveQuotient();
            graph.Initialize(classes);
            graph.Open(folder);
            graph.SeedBeam(root);
            for (int round = 0; round <= 2 * BeamInterval; round += BeamInterval)
            {
                graph.BeamTick(round, false, pending);
                graph.BeamTick(round, true, pending);
            }
            Console.WriteLine(JsonSerializer.Serialize(graph.BeamSummary()));
            Require(graph.beam!.KnownReturns > 0 && graph.beam.Penalized >= graph.beam.KnownReturns,
                "No known return penalty");
            Require(graph.Suppressed > 0 && pending.Count == 0 && graph.beam.Endpoints == 0, "Obstructed return escaped");
            using var corrupt = graph.Query("""
                UPDATE beam_checkpoint SET state=json_set(state,'$.Frontier[0].Terms[0]',0) WHERE id=1
                """);
            Require(corrupt.ExecuteNonQuery() == 1, "Checkpoint not found");
            using var resumed = new LiveQuotient();
            resumed.Initialize([]);
            resumed.Open(folder);
            resumed.BeamTick(100, false, pending);
            try
            {
                resumed.BeamTick(100, true, pending);
                throw new Exception("Accepted corrupted checkpoint");
            }
            catch (InvalidDataException e) when (e.Message == "Invalid beam replay") { }
            Require(resumed.Observations == 0 && pending.Count == 0, "Corrupt path reached classification");
        }

        public static string RunBeam(ulong[] root, bool restart)
        {
            string folder = BeamFolder();
            var graph = new LiveQuotient();
            Queue<LiveWalk.Hit> pending = [];
            graph.Initialize([]);
            Require(graph.BeamTick(0, false, pending) == default, "Offline tick");
            graph.Open(folder);
            graph.BeamTick(0, false, pending);
            Require(graph.beamTask == null, "Launched before exact cache");
            graph.SeedBeam(root);
            double reward = 0;
            for (int i = 1; i <= 8; i++)
            {
                long round = i * BeamInterval;
                graph.BeamTick(round, false, pending);
                Require(graph.beamTask != null && graph.beam!.Slices == i - 1, "Cursor changed before commit");
                reward += graph.BeamTick(round, true, pending).Reward;
                Require(graph.BeamTick(round, true, pending) == default, "Duplicate drain");
                var s = graph.beam!;
                Require(s.Depth == (i * BeamSlice) % 32 && s.Slices == i && s.Runs == 1, "Slice boundary");
                Require(s.Frontier.Length <= BeamWidth && graph.beamTask == null, "Unbounded beam");
                foreach (var node in s.Frontier)
                {
                    ReplayBeam(root, node, s.Depth, false);
                    int n = 0, changed = 0;
                    foreach (var step in node.Steps)
                    {
                        if (step.Kind == "exchange") n++;
                        if (step.Kind is "split" or "merge")
                        {
                            Require(n - changed >= BeamDelay, "Early rank change");
                            changed = n;
                        }
                    }
                }
                if (restart && i == 3)
                {
                    graph.Dispose();
                    graph = new();
                    graph.Initialize([]);
                    graph.Open(folder);
                }
            }
            Console.WriteLine(JsonSerializer.Serialize(graph.BeamSummary()));
            var end = graph.beam!;
            Require(end.PeakRank == 52 && end.Ascents > 0 && end.Reductions > 0, "Missing rank excursions");
            Require(end.Penalized > 0 && end.At8 == 1 && end.At16 == 1 && end.At32 == 1, "Beam policy");
            Require(end.PairAttempts >= end.PairedMoves && end.PairedMoves > 0 && end.PairedWitnesses > 0 &&
                end.PairedWitnesses <= end.Witnesses, "No certified paired witnesses");
            Require(reward == 2 * end.Endpoints && pending.Count > 0, "Missing reward or pending hits");
            foreach (var hit in pending)
            {
                Require(hit.P == 2 && hit.Denominator == 1 && hit.Factors.Length == 47 * Width, "Wrong pending hit");
                Verify(hit.Factors);
            }
            Require(graph.Scalar("SELECT count(*) FROM exact_roots") == 1 &&
                graph.Scalar("SELECT count(*) FROM exact_paths") == 0, "Modified exact ledger");
            string paths = graph.CheckPaths(root);
            graph.Dispose();
            return paths;
        }

        private static string BeamFolder() => Directory.CreateDirectory(
            Path.Combine("tmp", "R11beam", Guid.NewGuid().ToString("N"))).FullName;
    }

    private static void Main()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("proofs/binary-circuit-3-4.json"));
        var root = doc.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!;
        Array.Sort(root);
        LiveQuotient.CheckCoverage();
        LiveQuotient.CheckPair();
        LiveQuotient.CheckLegacy(root);
        Require(LiveQuotient.RunBeam(root, false) == LiveQuotient.RunBeam(root, true), "Resume changed paths");
        LiveQuotient.CheckReturns(root, Enumerable.Range(1, 5).Select(i =>
            RankBinary.Expand(doc.RootElement.GetProperty("Class" + i).Deserialize<ulong[]>()!)).ToArray());
        Console.WriteLine("Beam controls passed.");
    }
}
