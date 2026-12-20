using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        private const int BeamWidth = 6, BeamSlice = 4, BeamDelay = 2, BeamInterval = 12;
        private sealed record BeamNode(ulong[] Terms, PairCircuit.Move[] Steps, string[] Profiles,
            int LastChange, double Score);
        private sealed record BeamState
        {
            public long Root { get; set; }
            public long Runs { get; set; }
            public int Depth { get; set; }
            public BeamNode[] Frontier { get; set; } = [];
            public string[] Home { get; set; } = [];
            public long Slices { get; set; }
            public long Exchanges { get; set; }
            public long Ascents { get; set; }
            public long Reductions { get; set; }
            public long Penalized { get; set; }
            public long KnownReturns { get; set; }
            public int PeakRank { get; set; }
            public long At8 { get; set; }
            public long At16 { get; set; }
            public long At32 { get; set; }
            public long Witnesses { get; set; }
            public long Endpoints { get; set; }
            public double WorkerMs { get; set; }
        }

        private sealed record BeamInput(BeamState State, ulong[] Root, ulong[] Masks, List<ulong[]> Known);
        private sealed record BeamResult(BeamState State, BeamNode[] Exits);
        private BeamState? beam;
        private Task<BeamResult>? beamTask;
        private long nextBeam;

        public object BeamSummary()
        {
            var s = beam ?? new BeamState();
            return new
            {
                width = BeamWidth, slice = BeamSlice, delay = BeamDelay, active = beamTask != null,
                s.Root, s.Depth, frontier = s.Frontier.Length, s.Runs, s.Slices, s.Exchanges,
                s.Ascents, s.Reductions, s.PeakRank, s.Penalized, s.KnownReturns, s.At8, s.At16, s.At32,
                s.Witnesses, s.Endpoints, s.WorkerMs
            };
        }

        private void OpenBeam()
        {
            using var setup = Query("""
                CREATE TABLE IF NOT EXISTS beam_checkpoint(id INTEGER PRIMARY KEY, state TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS beam_paths(
                    a INTEGER,b INTEGER,n INTEGER,steps TEXT,PRIMARY KEY(a,b,n)) WITHOUT ROWID;
                SELECT state FROM beam_checkpoint WHERE id=1;
                """);
            beam = setup.ExecuteScalar() is string json
                ? JsonSerializer.Deserialize<BeamState>(json) ?? throw new InvalidDataException("Empty beam checkpoint")
                : new();
            if (beam.Depth is < 0 or >= 32 || beam.Depth % BeamSlice != 0 ||
                beam.Frontier.Length > BeamWidth || (beam.Depth == 0) != (beam.Frontier.Length == 0))
                throw new InvalidDataException("Invalid beam checkpoint");
        }

        // Choose among a small rowid window. Roots with no known exit get a bonus,
        // but a new random offset and tie break allow revisits on small archives.
        private long BeamParent(Random rng)
        {
            if (Scalar("SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name='exact_roots')") == 0) return 0;
            long last = Scalar("SELECT coalesce(max(id),0) FROM exact_roots");
            if (last == 0) return 0;
            using var cmd = Query("""
                SELECT id,supports,exits FROM exact_roots WHERE id>=$p0 ORDER BY id LIMIT 8
                """, 1 + rng.NextInt64(last));
            using var rows = cmd.ExecuteReader();
            long winner = 0;
            double best = double.NegativeInfinity;
            while (rows.Read())
            {
                int supports = rows.GetInt32(1);
                if (supports == 0) continue;
                double score = Math.Log2(1.0 + supports) + (rows.GetInt32(2) == 0 ? 2 : 0) + 3 * rng.NextDouble();
                if (score > best) (winner, best) = (rows.GetInt64(0), score);
            }
            return winner;
        }

        private BeamInput? PrepareBeam(long round)
        {
            var state = beam! with { };
            ulong[] masks = [];
            List<ulong[]> known = [];
            if (state.Depth == 0)
            {
                var rng = new Random(unchecked((int)(round + 1640531527 * state.Runs)));
                state.Root = BeamParent(rng);
                if (state.Root == 0) return null;
                state.Runs++;
                using var read = Query("""
                    SELECT supports,length(masks),substr(masks,1+8*($p1 % max(1,supports-1023)),8192)
                    FROM exact_roots WHERE id=$p0
                    """, state.Root, rng.Next());
                using var row = read.ExecuteReader();
                if (!row.Read() || row.GetInt64(1) != 8 * row.GetInt64(0))
                    throw new InvalidDataException("Invalid cached beam masks");
                masks = MemoryMarshal.Cast<byte, ulong>((byte[])row[2]).ToArray();
                row.Close();
                // Freeze the reference profiles for this trajectory so concurrent
                // archive growth cannot change a resumed search.
                foreach (var n in Nodes.Where(n => n.Rank == 47 && n.Obstructed).Take(5))
                    known.Add(RankBinary.Pack(n.Expand()));
                using var exits = Query("""
                    SELECT f FROM vertices WHERE id IN (
                        SELECT b FROM (SELECT b FROM exact_paths WHERE a=$p0 LIMIT 8)
                        UNION ALL SELECT b FROM (SELECT b FROM beam_paths WHERE a=$p0 LIMIT 8))
                    """, state.Root);
                using var reader = exits.ExecuteReader();
                while (reader.Read()) known.Add(MemoryMarshal.Cast<byte, ulong>((byte[])reader[0]).ToArray());
            }
            using var get = Query("SELECT f FROM vertices WHERE id=$p0 AND r=48", state.Root);
            if (get.ExecuteScalar() is not byte[] bytes || bytes.Length != 48 * sizeof(ulong))
                throw new InvalidDataException("Missing beam root");
            var root = MemoryMarshal.Cast<byte, ulong>(bytes).ToArray();
            Array.Sort(root);
            return new(state, root, masks, known);
        }

        private double SaveBeam(BeamResult result, Queue<LiveWalk.Hit> pending)
        {
            long before = NewEndpoints;
            var state = result.State;
            using var tx = db!.BeginTransaction();
            foreach (var exit in result.Exits)
            {
                long to = ClassOf(exit.Terms, pending);
                using var save = Query("INSERT OR IGNORE INTO beam_paths VALUES($p0,$p1,$p2,$p3)",
                    state.Root, to, state.Depth, JsonSerializer.Serialize(exit.Steps));
                state.Witnesses += save.ExecuteNonQuery();
            }
            state.Endpoints += NewEndpoints - before;
            if (state.Depth == 32 || state.Frontier.Length == 0)
            {
                state.Depth = 0;
                state.Frontier = [];
                state.Home = [];
            }
            using var write = Query("INSERT OR REPLACE INTO beam_checkpoint VALUES(1,$p0)", JsonSerializer.Serialize(state));
            write.ExecuteNonQuery();
            tx.Commit();
            beam = state;
            return 2 * (NewEndpoints - before);
        }

        // Only the dispatch thread touches SQLite, graph classes or the hit queue.
        // Drain commits the in-flight slice without starting the next one.
        public (double Wall, double Reward) BeamTick(long round, bool finish, Queue<LiveWalk.Hit> pending)
        {
            if (db == null || (beamTask == null && (finish || round < nextBeam)) ||
                (!finish && beamTask is { IsCompleted: false })) return default;
            long start = Stopwatch.GetTimestamp();
            double reward = 0;
            if (beamTask != null)
            {
                reward = SaveBeam(beamTask.GetAwaiter().GetResult(), pending);
                beamTask = null;
            }
            if (!finish && round >= nextBeam)
            {
                nextBeam = round + BeamInterval;
                if (beam == null) OpenBeam();
                if (PrepareBeam(round) is { } input) beamTask = Task.Run(() => AdvanceBeam(input));
            }
            return (Stopwatch.GetElapsedTime(start).TotalMilliseconds, reward);
        }
    }
}
