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
            string folder = Directory.CreateDirectory(Path.Combine("tmp", "returns-" + Guid.NewGuid().ToString("N"))).FullName;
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
            string folder = Directory.CreateDirectory(Path.Combine("tmp", "beam-" + Guid.NewGuid().ToString("N"))).FullName;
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
    }

    private static void Main()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("proofs/binary-circuit-3-4.json"));
        var root = doc.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!;
        Array.Sort(root);
        Require(LiveQuotient.RunBeam(root, false) == LiveQuotient.RunBeam(root, true), "Resume changed paths");
        LiveQuotient.CheckReturns(root, Enumerable.Range(1, 5).Select(i =>
            RankBinary.Expand(doc.RootElement.GetProperty("Class" + i).Deserialize<ulong[]>()!)).ToArray());
        Console.WriteLine("Beam controls passed.");
    }
}
