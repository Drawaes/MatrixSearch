using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        internal const int BeamPage = 128, BeamQuarantine = 32;
        internal const string BeamSeek = """
            SELECT id,visits,ready FROM beam_queue INDEXED BY beam_pending
            WHERE tier=$p0 AND ready<=$p1 ORDER BY ready,visits,id LIMIT $p2
            """;

        private static int BeamTier(int coverage) => coverage switch { 0 => 0, <= 2 => 1, < 5 => 2, _ => 3 };

        internal sealed record BeamEvidence(long Root, long Visits, double MinSpanDistance,
            bool HasWitnessedSeedReturn);

        // Probe all five seeds independently of the capped coverage sample.
        // A miss leaves indirect paths and undiscovered returns open.
        // Reverse scans store the verified inverse in back.
        internal string BeamReturnSql() => """
            SELECT EXISTS(SELECT 1 FROM witnesses WHERE a=$p0 AND b=$p1 AND reverse=0)
                OR EXISTS(SELECT 1 FROM witnesses WHERE a=$p1 AND b=$p0 AND reverse=1 AND length(back)>0)
            """ + " OR " + string.Join(" OR ", BeamLedgers().Select(table =>
                $"EXISTS(SELECT 1 FROM {table} WHERE a=$p0 AND b=$p1)"));

        internal const string BeamFreshSeek = """
            SELECT id,visits,ready FROM beam_queue INDEXED BY beam_pending
            WHERE tier=$p0 AND ready=0 AND visits=0 AND id>=$p1
            UNION ALL
            SELECT id,visits,ready FROM beam_queue INDEXED BY beam_pending
            WHERE tier=$p0 AND ready=0 AND visits=0 AND id<$p1 LIMIT $p2
            """;

        // The exact cache can grow behind the migration cursor. Capture new
        // rows immediately and walk the old cache by primary key, including
        // zero-support rows in the page limit.
        private void StageBeam(BeamState state)
        {
            using var setup = Query("""
                CREATE TABLE IF NOT EXISTS beam_queue(
                    id INTEGER PRIMARY KEY,tier INTEGER NOT NULL,ready INTEGER NOT NULL DEFAULT 0,
                    visits INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS beam_pending ON beam_queue(tier,ready,visits,id);
                CREATE TRIGGER IF NOT EXISTS beam_enqueue AFTER INSERT ON exact_roots WHEN NEW.supports>0
                BEGIN
                    INSERT OR IGNORE INTO beam_queue(id,tier) VALUES(NEW.id,
                        CASE WHEN NEW.exits=0 THEN 0 WHEN NEW.exits<=2 THEN 1 WHEN NEW.exits<5 THEN 2 ELSE 3 END);
                END;
                """);
            setup.ExecuteNonQuery();
            using var scan = Query("SELECT id,supports,exits FROM exact_roots WHERE id>$p0 ORDER BY id LIMIT $p1",
                state.QueueCursor, BeamPage);
            using var add = Query("INSERT OR IGNORE INTO beam_queue(id,tier) VALUES($p0,$p1)", 0L, 0);
            using var rows = scan.ExecuteReader();
            while (rows.Read())
            {
                state.Scanned++;
                state.QueueCursor = rows.GetInt64(0);
                if (rows.GetInt32(1) == 0)
                    continue;
                add.Parameters[0].Value = state.QueueCursor;
                add.Parameters[1].Value = BeamTier(rows.GetInt32(2));
                add.ExecuteNonQuery();
            }
        }

        internal void CommitBeamStart(BeamState state)
        {
            long ready = 0;
            if (state.Destinations == 5)
            {
                ready = state.Selections + BeamQuarantine;
                state.Quarantines++;
            }
            using var visit = Query("""
                INSERT INTO beam_queue(id,tier,ready,visits) VALUES($p0,$p1,$p2,1)
                ON CONFLICT(id) DO UPDATE SET tier=excluded.tier,ready=excluded.ready,visits=visits+1
                RETURNING visits
                """, state.Root, BeamTier(state.Destinations), ready);
            if ((long)visit.ExecuteScalar()! == 1)
                state.FirstStarts++;
        }

        // A probe can saturate a formerly uncovered root. Move it out of
        // its old quota in the same transaction as the new witnesses.
        private void RefreshBeamRoot(BeamState state)
        {
            using var count = Query($"SELECT count(*) FROM ({BeamDestinations()})", state.Root);
            int tier = BeamTier(Math.Max(state.Destinations, (int)(long)count.ExecuteScalar()!));
            using var update = Query("""
                UPDATE beam_queue SET tier=$p1,ready=$p2 WHERE id=$p0 AND tier<$p1
                """, state.Root, tier, tier == 3 ? state.Selections + BeamQuarantine : 0);
            if (update.ExecuteNonQuery() > 0 && tier == 3)
                state.Quarantines++;
        }

        internal long BeamParent(Random rng, BeamState state, string destinations)
        {
            using var tx = db!.BeginTransaction();
            StageBeam(state);
            int slot = (int)(state.Selections++ % 8);
            int target = slot < 5 ? 0 : 1;
            bool free = slot == 7;
            // Spread two quota samples across the archive instead of always
            // comparing adjacent early ids. Other slots retain FIFO diversity.
            long[] seeds = slot is 0 or 5
                ? Nodes.Where(n => n.Rank == 47 && n.Obstructed).Take(5).Select(n => n.Key).ToArray() : [];
            bool remote = seeds.Length == 5 && seeds.All(id => id > 0);
            using var path = remote ? Query(BeamReturnSql(), 0L, 0L) : null;
            using var factors = remote ? Query("SELECT f FROM vertices WHERE id=$p0 AND r=48", 0L) : null;
            BeamEvidence? selected = null;
            using var count = Query($"SELECT count(*) FROM ({destinations})", 0L);
            using var read = Query("SELECT supports,exits FROM exact_roots WHERE id=$p0", 0L);
            long winner = 0;
            bool released = false;
            (int Tier, bool Known, long Visits, int Coverage, double Distance, double Tie) best =
                (int.MaxValue, false, 0, 0, 0, 0);
            HashSet<long> seen = [];
            void Consider(long id, long visits, long ready, int tier)
            {
                if (!seen.Add(id))
                    return;
                read.Parameters[0].Value = id;
                using var row = read.ExecuteReader();
                if (!row.Read() || row.GetInt32(0) == 0)
                {
                    row.Close();
                    using var remove = Query("DELETE FROM beam_queue WHERE id=$p0", id);
                    remove.ExecuteNonQuery();
                    return;
                }
                int supports = row.GetInt32(0), coverage = Math.Min(5, row.GetInt32(1));
                row.Close();
                if (coverage < 5)
                {
                    count.Parameters[0].Value = id;
                    coverage = Math.Max(coverage, (int)(long)count.ExecuteScalar()!);
                }
                state.Candidates++;
                if (coverage == 5)
                    state.SaturatedCandidates++;
                int actual = BeamTier(coverage);
                if (!free && tier != actual)
                {
                    using var refresh = Query("UPDATE beam_queue SET tier=$p1 WHERE id=$p0", id, actual);
                    refresh.ExecuteNonQuery();
                }
                BeamEvidence? evidence = null;
                if (remote && actual == target)
                {
                    factors!.Parameters[0].Value = id;
                    if (factors.ExecuteScalar() is not byte[] bytes || bytes.Length != 48 * sizeof(ulong))
                        throw new InvalidDataException("Missing remote beam root");
                    byte[] profile = new byte[LiveSpan.Size];
                    LiveSpan.Describe(MemoryMarshal.Cast<byte, ulong>(bytes).ToArray(), profile);
                    double distance = (diversityEndpoints ??= EndpointProfiles()).Min(p => LiveSpan.Distance(profile, p));
                    path!.Parameters[0].Value = id;
                    bool known = seeds.Any(source =>
                    {
                        path.Parameters[1].Value = source;
                        return (long)path.ExecuteScalar()! != 0;
                    });
                    evidence = new(id, visits, distance, known);
                    state.RemoteCandidates++;
                }
                var score = (actual == target ? -1 : actual, evidence?.HasWitnessedSeedReturn ?? false,
                    visits, coverage, -(evidence?.MinSpanDistance ?? 0),
                    -rng.NextDouble() - .05 * Math.Min(10, Math.Log2(1.0 + supports)));
                if (score.CompareTo(best) < 0)
                {
                    (winner, best, state.Destinations) = (id, score, coverage);
                    selected = evidence;
                    released = ready != 0;
                }
            }

            if (free)
            {
                // Seek the entire cache, including quarantined and unstaged roots.
                long last = Scalar("SELECT coalesce(max(id),0) FROM exact_roots");
                if (last > 0)
                {
                    using var sample = Query("""
                        SELECT id FROM exact_roots WHERE id>=$p0
                        UNION ALL SELECT id FROM exact_roots WHERE id<$p0 LIMIT $p1
                        """, 1 + rng.NextInt64(last), BeamSample);
                    using var rows = sample.ExecuteReader();
                    while (winner == 0 && rows.Read())
                        Consider(rows.GetInt64(0), 0, 0, -1);
                }
            }
            if (winner == 0)
            {
                free = false;
                foreach (int tier in new[] { target, 1 - target, 2, 3 })
                {
                    List<(long Id, long Visits, long Ready)> batch = [];
                    if (remote && tier == target)
                    {
                        long last = Scalar("SELECT coalesce(max(id),0) FROM beam_queue");
                        if (last > 0)
                        {
                            using var fresh = Query(BeamFreshSeek, tier, 1 + rng.NextInt64(last), BeamSample / 4);
                            using var rows = fresh.ExecuteReader();
                            while (rows.Read())
                                batch.Add((rows.GetInt64(0), 0, 0));
                        }
                    }
                    if (batch.Count == 0)
                    {
                        using var seek = Query(BeamSeek, tier, state.Selections, BeamSample / 4);
                        using var rows = seek.ExecuteReader();
                        while (rows.Read())
                            batch.Add((rows.GetInt64(0), rows.GetInt64(1), rows.GetInt64(2)));
                    }
                    foreach (var item in batch)
                        Consider(item.Id, item.Visits, item.Ready, tier);
                    if (best.Tier == -1)
                        break;
                }
            }
            tx.Commit();
            if (winner == 0)
                return 0;
            if (selected != null)
            {
                state.RemoteStarts++;
                state.LastRemoteStart = selected;
                if (!selected.HasWitnessedSeedReturn)
                    state.NoKnownSeedReturnStarts++;
            }
            if (free)
                state.UnrestrictedStarts++;
            else if (slot == 7 || best.Tier != -1)
                state.FallbackStarts++;
            else if (target == 0)
                state.ZeroQuotaHits++;
            else
                state.FewQuotaHits++;
            if (released)
                state.ReleasedStarts++;
            if (state.Destinations == 0)
                state.UncoveredStarts++;
            else if (state.Destinations <= 2)
                state.FewStarts++;
            else if (state.Destinations == 5)
                state.SaturatedStarts++;
            return winner;
        }
    }
}
