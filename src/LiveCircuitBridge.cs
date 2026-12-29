using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        public long CircuitRoots { get; set; }
        public long PairExchanges { get; set; }
        public long CircuitCertificates { get; set; }
        public long CircuitConnections { get; set; }
        private object CircuitSummary() => new { CircuitRoots, PairExchanges, CircuitCertificates, CircuitConnections, wide = WideSummary() };

        // Keep these witnesses apart from ordinary walk edges. Both local
        // legs and the simultaneous pair exchange must replay successfully.
        private void CircuitSurvey(int id, long origin, ulong[] root, Queue<LiveWalk.Hit> pending)
        {
            // Revisit older rank-48 forks even if already surveyed locally.
            // This queue survives checkpoint restarts via the graph database.
            using (var cmd = Query("""
                SELECT q.id,v.f FROM survey_queue q JOIN vertices v ON q.id=v.id
                WHERE q.r=48 AND NOT EXISTS(SELECT 1 FROM circuit_roots c WHERE c.id=q.id)
                ORDER BY q.low DESC,q.id LIMIT 1
                """))
            {
                using var reader = cmd.ExecuteReader();
                if (reader.Read())
                {
                    origin = reader.GetInt64(0);
                    root = RankBinary.Pack(Decode((byte[])reader[1]));
                    Array.Sort(root);
                }
                else if (root.Length != 48 || id < 0)
                    return;
                else
                {
                    reader.Close();
                    using var check = Query("SELECT 1 FROM circuit_roots WHERE id=$p0", origin);
                    if (check.ExecuteScalar() != null)
                        return;
                }
            }
            PairCircuit.Check(root);
            var local = PairCircuit.Descents(root).FirstOrDefault();
            if (local != null)
            {
                var enter = PairCircuit.Reverse(local);
                long source = ClassOf(enter.Start, pending);
                HashSet<long> seen = [source];
                foreach (var exchange in PairCircuit.Exchanges(root))
                {
                    var middle = PairCircuit.Apply(root, exchange);
                    PairExchanges++;
                    foreach (var leave in PairCircuit.Descents(middle))
                    {
                        long destination = ClassOf(leave.End, pending);
                        if (!seen.Add(destination))
                            continue;
                        var bridge = new PairCircuit.Bridge(enter, exchange, leave);
                        PairCircuit.Verify(bridge);
                        var localSteps = PairCircuit.Elementary(bridge, 16);
                        using var save = Query("INSERT OR IGNORE INTO circuit_bridges VALUES($p0,$p1,$p2,$p3)",
                            source, destination, origin, JsonSerializer.Serialize(new { bridge, localSteps }));
                        if (save.ExecuteNonQuery() != 0)
                            RefreshCircuits();
                    }
                }
            }
            using var mark = Query("INSERT OR IGNORE INTO circuit_roots VALUES($p0)", origin);
            CircuitRoots += mark.ExecuteNonQuery();
        }

        private long ClassOf(ulong[] x, Queue<LiveWalk.Hit> pending)
        {
            int[] f = RankBinary.Expand(x);
            if (Observe(-1, f, true))
                pending.Enqueue(new(2, 1, f));
            return resolved;
        }

        private void RefreshCircuits()
        {
            using var counts = Query("""
                SELECT (SELECT count(*) FROM circuit_roots),(SELECT count(*) FROM circuit_bridges),
                       (SELECT count(*) FROM (SELECT DISTINCT a,b FROM circuit_bridges))
                """);
            using var reader = counts.ExecuteReader();
            reader.Read();
            CircuitRoots = reader.GetInt64(0);
            CircuitCertificates = reader.GetInt64(1);
            CircuitConnections = reader.GetInt64(2);
            reader.Close();
            CountVerifiedConnections();
        }
    }
}
