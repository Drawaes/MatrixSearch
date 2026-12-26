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
            Require(Pick() != 0 && state.Candidates - before is > 0 and <= BeamSample, "Exceeded root sample budget");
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

        public static void CheckQueue()
        {
            string folder = BeamFolder();
            using var graph = new LiveQuotient();
            graph.Initialize([]);
            graph.Open(folder);
            graph.OpenBeam();
            void Execute(string sql)
            {
                using var cmd = graph.Query(sql);
                cmd.ExecuteNonQuery();
            }
            Execute("""
                CREATE TABLE exact_roots(id INTEGER PRIMARY KEY,supports INTEGER,exits INTEGER,masks BLOB);
                WITH RECURSIVE ids(n) AS (VALUES(2) UNION ALL SELECT n+1 FROM ids WHERE n<2000001)
                INSERT INTO exact_roots SELECT n,1,CASE WHEN n<=1999901 THEN 5 ELSE n%2 END,NULL FROM ids;
                """);
            long Pick()
            {
                var prior = graph.beam!;
                var state = prior with { };
                state.Root = graph.BeamParent(new Random(12), state, graph.BeamDestinations());
                Require(state.Scanned - prior.Scanned <= BeamPage && state.Candidates - prior.Candidates <= BeamSample,
                    "Exceeded selection budget");
                if (state.Root != 0)
                {
                    state.Runs++;
                    graph.SaveBeam(new(state, []), []);
                }
                return state.Root;
            }
            long saturated = Pick();
            Require(saturated != 0 && graph.beam!.Quarantines == 1 && graph.beam.Scanned == BeamPage &&
                graph.Scalar("SELECT count(*) FROM beam_queue") == BeamPage, "Unbounded migration");
            using (var plan = graph.Query("EXPLAIN QUERY PLAN " + BeamSeek, 0, 1, 6))
            using (var reader = plan.ExecuteReader())
                Require(reader.Read() && reader.GetString(3).Contains("SEARCH beam_queue USING COVERING INDEX beam_pending")
                    && !reader.Read(), "Queue scan or sort");

            // Populate the remainder directly to exercise a full-sized index.
            Execute("""
                INSERT INTO beam_queue(id,tier)
                SELECT id,CASE WHEN exits=5 THEN 3 ELSE exits END FROM exact_roots WHERE id>129;
                INSERT INTO exact_roots VALUES(1,1,0,NULL);
                """);
            Require(graph.Scalar("SELECT tier FROM beam_queue WHERE id=1") == 0, "Missed insertion behind cursor");
            graph.OpenBeam();
            Require(graph.beam!.QueueCursor == 129 && graph.beam.Selections == 1 &&
                graph.Scalar($"SELECT ready FROM beam_queue WHERE id={saturated}") == BeamQuarantine + 1,
                "Lost queue state on reopen");
            var watch = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 1; i < 16; i++)
            {
                Require(Pick() > 0, "Missing queue candidate");
                if (i % 8 != 7)
                    Require(graph.beam.Destinations == (i % 8 < 5 ? 0 : 1), "Wrong quota");
            }
            var end = graph.beam;
            Require(end.ZeroQuotaHits == 9 && end.FewQuotaHits == 4 && end.UnrestrictedStarts == 2 &&
                end.FallbackStarts == 1 && end.Selections == 16, "Selection counters");
            Console.WriteLine($"2M queue, 15 picks in {watch.Elapsed.TotalMilliseconds:F1} ms, scanned {end.Scanned}, candidates {end.Candidates}");
        }

        public static void CheckQuarantine()
        {
            using var graph = new LiveQuotient();
            graph.Initialize([]);
            graph.Open(BeamFolder());
            graph.OpenBeam();
            using (var setup = graph.Query("""
                CREATE TABLE exact_roots(id INTEGER PRIMARY KEY,supports INTEGER,exits INTEGER,masks BLOB);
                INSERT INTO exact_roots VALUES(1,1,5,NULL);
                """)) setup.ExecuteNonQuery();
            var state = new BeamState();
            long Pick() => graph.BeamParent(new Random(3), state, graph.BeamDestinations());
            state.Root = Pick();
            graph.CommitBeamStart(state);
            Require(state.Root == 1 && Pick() == 0, "Saturated root escaped quarantine");
            state.Selections = 7;
            Require(Pick() == 1 && state.UnrestrictedStarts == 1, "Unrestricted selection blocked");
            state.Selections = BeamQuarantine;
            Require(Pick() == 1 && state.ReleasedStarts == 1, "Quarantine never expired");
        }

        public static void CheckPair()
        {
            // Sorting swaps the first two products. The shared term moves
            // from index 1 to 0 and becomes the second pivot.
            ulong[] x = [0x0001_0001_0001, 0x0001_0002_0002, 0x0001_0004_0004, 0x0001_0008_0008];
            BeamNode parent = new(x, [], [], 0, 0);
            PairCircuit.Move first = new("exchange", 0, 0, Mask: 3);
            PairCircuit.Move second = new("exchange", 0, 1, Mask: 6);
            var pair = CoordinateBeam(parent, [first, second], new(), 2) ?? throw new Exception("Missing pair");
            Require(pair.Steps[0] == first && pair.Steps[1].I == 0 && pair.Steps[1].Mask == 5, "Incorrect transport");
            ulong[] expected = [0x0001_0003_0001, 0x0001_0004_0007, 0x0001_0006_0003, 0x0001_0008_0008];
            Require(pair.End.SequenceEqual(expected), "Incorrect paired endpoint");
            // Pivot 0 changes the shared leg to 4 XOR 1 = 5, matching
            // the untouched leg. Pivot 1 leaves a legal final pivot.
            ulong[] collision = [x[0], x[1], x[2], 0x0001_0008_0005];
            BeamState state = new();
            var alternate = CoordinateBeam(parent with { Terms = collision },
                [first with { Mask = 7 }, second with { I = 2, Mask = 12 }], state, 2)
                ?? throw new Exception("Missed alternate private pivot");
            Require(state.PairAttempts == 1 && alternate.Steps[0] == (first with { Mask = 7, I = 1 }),
                "Abandoned the support order after a pivot collision");
            ulong[] endpoint = [0x0001_0001_0003, 0x0001_0007_0002, 0x0001_0008_0003, 0x0001_000C_0006];
            Require(alternate.End.SequenceEqual(endpoint) &&
                PairCircuit.Apply(PairCircuit.Apply(collision, alternate.Steps[0]), alternate.Steps[1]).SequenceEqual(endpoint),
                "Incorrect alternate paired endpoint");
            Require(CoordinateBeam(parent, [first, second with { I = 2, Mask = 12 }], new(), 2) == null,
                "Disjoint supports counted as coordinated");
            ulong[] five = [..x, 0x0001_0010_0010];
            parent = new(five, [], [], 0, 0);
            for (int size = 3; size <= 4; size++)
            {
                var moves = Enumerable.Range(0, size).Select(i => first with { I = i, Mask = 3UL << i }).ToList();
                var route = CoordinateBeam(parent, moves, new(), size) ?? throw new Exception("Missing coordinated route");
                var replay = five;
                Require(route.Steps.Length == size, "Wrong route length");
                foreach (var op in route.Steps) replay = PairCircuit.Apply(replay, op);
                Require(replay.SequenceEqual(route.End) && replay.Length == five.Length, "Wrong transported endpoint");
                moves[^1] = moves[0];
                Require(CoordinateBeam(parent, moves, new(), size) == null, "Duplicate support counted");
            }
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
            Require(depths.SetEquals(beam.At32 > 0 ? [8, 16, 32] : [8, 16]), "Missing milestone");
            return string.Join("|", routes);
        }

        private static void CheckRemote(ulong[] root, int[][] classes)
        {
            using var graph = new LiveQuotient();
            graph.Initialize(classes);
            graph.Open(BeamFolder());
            graph.SeedBeam(root);
            long first = graph.resolved;
            var seed = RankBinary.Pack(classes[0]);
            var split = PairCircuit.Apply(seed, new("split", 0, 0, Mask: (ushort)seed[0] == 1 ? 2UL : 1UL));
            graph.SeedBeam(split);
            long second = graph.resolved;
            double Distance(ulong[] x)
            {
                byte[] data = new byte[LiveSpan.Size];
                LiveSpan.Describe(x, data);
                return graph.EndpointProfiles().Min(p => LiveSpan.Distance(data, p));
            }
            double a = Distance(root), b = Distance(split);
            Require(a != b && first != second, "Expected distinct structural distances");
            var (far, near) = a > b ? (first, second) : (second, first);
            BeamInput Pick() => graph.PrepareBeam(12) ?? throw new Exception("Missing remote start");
            var initial = Pick();
            Require(initial.State.Root == far && initial.State.RemoteCandidates == 2 &&
                initial.State.LastRemoteStart?.MinSpanDistance == Math.Max(a, b), "Ignored structural distance");
            void Execute(string sql)
            {
                using var cmd = graph.Query(sql);
                cmd.ExecuteNonQuery();
            }
            var keys = graph.Nodes.Take(5).Select(n => n.Key).ToArray();
            long five = keys[4];
            Execute($"""
                INSERT INTO edges VALUES({near},{five},1);
                INSERT INTO paths VALUES({near},{five},0,'');
                INSERT INTO witnesses VALUES({keys[0]},{far},1,1,X'01',X'02');
                """);
            var chosen = Pick();
            Require(chosen.State.Root == near && chosen.State.NoKnownSeedReturnStarts == 1 &&
                chosen.State.LastRemoteStart is { HasWitnessedSeedReturn: false }, "Missed inverse return to seed one alone");
            Execute($"INSERT INTO witnesses VALUES({near},{five},0,1,X'01',X'')");
            Require(Pick().State.LastRemoteStart is { HasWitnessedSeedReturn: true, Root: var winner } &&
                winner == far, "Missed forward witness");
            var result = AdvanceBeam(chosen);
            Require(result.State.Frontier.Length > 0, "Missing targeted frontier");
            foreach (var node in result.State.Frontier) ReplayBeam(chosen.Root, node, BeamSlice, false);
            graph.SaveBeam(result, []);
            graph.OpenBeam();
            Require(graph.beam!.RemoteStarts == 1 && graph.beam.LastRemoteStart == chosen.State.LastRemoteStart,
                "Lost targeting evidence on resume");
            Execute($"""
                DELETE FROM witnesses;
                UPDATE beam_queue SET tier=1,visits=0;
                INSERT INTO exact_paths VALUES({far},{keys[0]},1,'');
                INSERT INTO wide_exits VALUES({near},10000,0,0,0,'');
                """);
            BeamState few = new() { Selections = 5 };
            Require(graph.BeamParent(new Random(7), few, graph.BeamDestinations()) == near &&
                few.FewQuotaHits == 1 && few.NoKnownSeedReturnStarts == 1, "Ignored exact return to seed one alone");
            Execute($"""
                INSERT INTO beam_paths VALUES({near},{five},8,'');
                """);
            few = new() { Selections = 5 };
            Require(graph.BeamParent(new Random(7), few, graph.BeamDestinations()) == far &&
                few.LastRemoteStart is { HasWitnessedSeedReturn: true }, "Ignored beam return in few quota");
            Execute($"""
                DELETE FROM beam_paths;
                UPDATE wide_exits SET b={keys[2]} WHERE a={near};
                """);
            few = new() { Selections = 5 };
            Require(graph.BeamParent(new Random(7), few, graph.BeamDestinations()) == far &&
                few.LastRemoteStart is { HasWitnessedSeedReturn: true }, "Ignored wide return to seed three");
            using (var probe = graph.Query("EXPLAIN QUERY PLAN " + graph.BeamReturnSql(), near, five))
            using (var rows = probe.ExecuteReader())
            {
                int lookups = 0;
                while (rows.Read())
                {
                    string detail = rows.GetString(3);
                    if (detail.StartsWith("SEARCH ")) lookups++;
                    Require(!detail.StartsWith("SCAN ") || detail == "SCAN CONSTANT ROW", "Witness scan");
                }
                Require(lookups == 5, "Expected indexed witness and exit probes");
            }
            using var plan = graph.Query("EXPLAIN QUERY PLAN " + BeamFreshSeek, 0, 100, 6);
            using var reader = plan.ExecuteReader();
            int seeks = 0;
            while (reader.Read())
            {
                string detail = reader.GetString(3);
                if (detail.Contains("SEARCH beam_queue USING COVERING INDEX beam_pending") && detail.Contains("id")) seeks++;
                Require(!detail.Contains("SCAN ") && !detail.Contains("TEMP B-TREE"), "Unbounded remote sample");
            }
            Require(seeks == 2, "Expected two remote index seeks");
        }

        public static void CheckReturns(ulong[] root, int[][] classes)
        {
            CheckRemote(root, classes);
            string folder = BeamFolder();
            Queue<LiveWalk.Hit> pending = [];
            using var graph = new LiveQuotient();
            graph.Initialize(classes);
            graph.Open(folder);
            graph.SeedBeam(root);
            for (int round = 0; round <= 6 * BeamInterval; round += BeamInterval)
            {
                graph.BeamTick(round, false, pending);
                graph.BeamTick(round, true, pending);
            }
            Console.WriteLine(JsonSerializer.Serialize(graph.BeamSummary()));
            Require(graph.beam!.KnownReturns > 0 && graph.beam.Penalized >= graph.beam.KnownReturns,
                "No known return penalty");
            Require(graph.beam.QuadAttempts >= graph.beam.QuadMoves && graph.beam.QuadMoves > 0 &&
                graph.beam.QuadWitnesses > 0 && graph.beam.QuadWitnesses <= graph.beam.Witnesses,
                "Missing certified four-way exchanges");
            graph.CheckPaths(root);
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
                Require(s.FirstStarts == 1 && s.Selections == 1 && s.Scanned == 1 &&
                    graph.Scalar("SELECT visits FROM beam_queue") == 1, "Resumed root counted twice");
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
                    Require(graph.beam?.Slices == i && graph.beam.Runs == 1, "Missing counters before first resumed dispatch");
                }
            }
            Console.WriteLine(JsonSerializer.Serialize(graph.BeamSummary()));
            var end = graph.beam!;
            Require(end.PeakRank == 52 && end.Ascents > 0 && end.Reductions > 0, "Missing rank excursions");
            Require(end.Penalized > 0 && end.At8 == 1 && end.At16 == 1 && end.At32 == 1, "Beam policy");
            Require(end.PairAttempts >= end.PairedMoves && end.PairedMoves > 0 && end.PairedWitnesses > 0 &&
                end.PairedWitnesses <= end.Witnesses, "No certified paired witnesses");
            Require(end.TripleAttempts >= end.TripleMoves && end.TripleMoves > 0 && end.TripleWitnesses > 0 &&
                end.TripleWitnesses <= end.Witnesses, "No certified triple witnesses");
            Require(end.Quarantines == 1 && graph.Scalar("SELECT ready FROM beam_queue") == 1 + BeamQuarantine,
                "Probe saturation did not quarantine the root");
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
            Path.Combine("tmp", "analysis26", "ChecksBeam", Guid.NewGuid().ToString("N"))).FullName;
    }

    private static void Main(string[] args)
    {
        foreach (string path in args)
        {
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            var checkpoint = JsonSerializer.Deserialize<Checkpoint>(file)!;
            using var live = checkpoint.Live!;
            Require(checkpoint.Rounds >= 0 && checkpoint.Elites.Length == checkpoint.Options.Ranks.Length &&
                live.Walk.Graph.BeamSummary() != null, "Invalid campaign checkpoint");
            Console.WriteLine($"Loaded {path} at round {checkpoint.Rounds}");
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes("proofs/binary-circuit-3-4.json"));
        var root = doc.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!;
        Array.Sort(root);
        LiveQuotient.CheckCoverage();
        LiveQuotient.CheckQuarantine();
        LiveQuotient.CheckQueue();
        LiveQuotient.CheckPair();
        LiveQuotient.CheckLegacy(root);
        Require(LiveQuotient.RunBeam(root, false) == LiveQuotient.RunBeam(root, true), "Resume changed paths");
        LiveQuotient.CheckReturns(root, Enumerable.Range(1, 5).Select(i =>
            RankBinary.Expand(doc.RootElement.GetProperty("Class" + i).Deserialize<ulong[]>()!)).ToArray());
        Console.WriteLine("Beam controls passed.");
    }
}
