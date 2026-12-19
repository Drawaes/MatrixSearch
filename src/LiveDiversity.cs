using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        public sealed record DiversityChoice(long Vertex, int Rank, string Profile, long Uses, long Observations,
            double Distance, long Supports, int FlipPairs, long Exits, bool NoReturn);

        public long DiversityStarts { get; set; }
        public long DiversityScored { get; set; }
        public long DiversityNew { get; set; }
        public long DiversityNoReturn { get; set; }
        public long[] DiversityRanks { get; set; } = new long[8];
        public DiversityChoice? DiversityLast { get; set; }
        private byte[][]? diversityEndpoints;

        public object DiversitySummary() => new
        {
            DiversityStarts, DiversityScored, DiversityNew, DiversityNoReturn,
            ranks = DiversityRanks.Select((starts, i) => new { rank = 47 + i, starts }),
            last = DiversityLast
        };

        // Initialize retains the five obstructed seed classes before importing
        // walk results. Resolve never evicts a reduced representative.
        private byte[][] EndpointProfiles()
        {
            return Nodes.Where(n => n.Rank == 47 && n.Obstructed).Take(5).Select(n =>
            {
                byte[] data = new byte[LiveSpan.Size];
                LiveSpan.Describe(RankBinary.Pack(n.Expand()), data);
                return data;
            }).ToArray();
        }

        // Use indexed seeks even when nearly every vertex has rank 48.
        // Seek between the first and last rowids of each rank so old ranks
        // still get varied starts after a large influx at a different rank.
        private HashSet<long> DiversitySample(Random random)
        {
            var ids = new HashSet<long>();
            using var bounds = Query("""
                SELECT (SELECT id FROM vertices INDEXED BY rankindex WHERE r=$p0 ORDER BY id LIMIT 1),
                       (SELECT id FROM vertices INDEXED BY rankindex WHERE r=$p0 ORDER BY id DESC LIMIT 1)
                """, 0);
            using var rank = Query("SELECT id FROM vertices INDEXED BY rankindex WHERE r=$p0 AND id>=$p1 ORDER BY id LIMIT 1", 0, 0L);
            for (int r = 47; r <= 54; r++)
            {
                bounds.Parameters[0].Value = r;
                using var range = bounds.ExecuteReader();
                if (!range.Read() || range.IsDBNull(0)) continue;
                long low = range.GetInt64(0), high = range.GetInt64(1);
                if (low == high) { ids.Add(low); continue; }
                rank.Parameters[0].Value = r;
                rank.Parameters[1].Value = low + random.NextInt64(high - low + 1);
                if (rank.ExecuteScalar() is long id) ids.Add(id);
            }
            using var rare = Query("SELECT vertex FROM span_bank ORDER BY uses,observations,profile LIMIT 4");
            using (var rows = rare.ExecuteReader())
                while (rows.Read()) ids.Add(rows.GetInt64(0));

            // Completed parents can be sparse or much older than the latest
            // graph arrivals. Sample in their own rowid range.
            long complete = Scalar("SELECT coalesce(max(id),0) FROM exact_roots");
            if (complete > 0)
            {
                using var root = Query("SELECT id FROM exact_roots WHERE id>=$p0 ORDER BY id LIMIT 1", 0L);
                for (int i = 0; i < 3; i++)
                {
                    root.Parameters[0].Value = 1 + random.NextInt64(complete);
                    if (root.ExecuteScalar() is long id) ids.Add(id);
                }
            }
            long last = Scalar("SELECT coalesce(max(a),0) FROM wide_exits");
            if (last > 0)
            {
                using var wide = Query("SELECT a FROM wide_exits WHERE a>=$p0 ORDER BY a LIMIT 1", 1 + random.NextInt64(last));
                if (wide.ExecuteScalar() is long source) ids.Add(source);
            }
            return ids;
        }

        // A shared factor with distinct other factors permits a nonzero flip.
        // This cheap lower-level signal also covers unenumerated parents.
        private static int FlipPairs(ulong[] terms)
        {
            int pairs = 0;
            for (int i = 0; i < terms.Length; i++)
                for (int j = 0; j < i; j++)
                {
                    ulong diff = terms[i] ^ terms[j];
                    int same = ((diff & 65535) == 0 ? 1 : 0) + ((diff & 0xffff0000UL) == 0 ? 1 : 0)
                        + ((diff >> 32) == 0 ? 1 : 0);
                    if (same == 1) pairs++;
                }
            return pairs;
        }

        private static double DiversityScore(DiversityChoice c)
        {
            double rarity = 4 / Math.Sqrt(1.0 + c.Uses) + 2 / Math.Sqrt(1.0 + c.Observations);
            double distance = 4 * c.Distance / (1 + c.Distance);
            double exchanges = .5 * Math.Min(6, Math.Log2(1.0 + c.Supports))
                + .25 * Math.Min(5, Math.Log2(1.0 + c.FlipPairs))
                + .2 * Math.Min(3, Math.Log2(1.0 + c.Exits));
            return rarity + distance + exchanges + (c.NoReturn ? 2 : 0);
        }

        public (int Id, int[] Factors) DiverseStart(int seed)
        {
            if (db != null) InitializeWide();
            var random = new Random(seed);
            diversityEndpoints ??= EndpointProfiles();
            DiversityChoice? best = null;
            ulong[]? winner = null;
            double high = double.NegativeInfinity;
            using var frequency = db == null ? null :
                Query("SELECT uses,observations FROM span_bank WHERE profile=$p0", "");

            void Consider(ulong[] terms, long vertex, long supports, long exits, bool returned,
                long uses = 0, long observations = 0)
            {
                if (terms.Length is < 47 or > 54) return;
                Span<byte> values = stackalloc byte[LiveSpan.Size];
                string profile = LiveSpan.Describe(terms, values);
                double distance = double.PositiveInfinity;
                foreach (var endpoint in diversityEndpoints)
                    distance = Math.Min(distance, LiveSpan.Distance(values, endpoint));
                if (diversityEndpoints.Length == 0) distance = 0;
                if (frequency != null)
                {
                    frequency.Parameters[0].Value = profile;
                    using var row = frequency.ExecuteReader();
                    if (row.Read()) (uses, observations) = (row.GetInt64(0), row.GetInt64(1));
                }
                var choice = new DiversityChoice(vertex, terms.Length, profile, uses, observations,
                    distance, supports, FlipPairs(terms), exits, terms.Length > 47 && !returned && exits == 0);
                DiversityScored++;
                double score = DiversityScore(choice) + .5 * random.NextDouble();
                if (score <= high) return;
                (high, best, winner) = (score, choice, terms);
            }

            if (db != null)
            {
                // Absence of a recorded return is a sampling preference only.
                // Check reverse witnesses, direct walk reductions and self
                // loops, including exits from older or chained exchanges.
                using var candidate = Query("""
                    SELECT v.r,v.f,coalesce(e.supports,0),
                        max(coalesce(e.exits,0),
                            (SELECT count(*) FROM (SELECT 1 FROM wide_exits WHERE a=$p0 LIMIT 8)),
                            EXISTS(SELECT 1 FROM exact_paths WHERE a=$p0)),
                        EXISTS(SELECT 1 FROM witnesses WHERE b=$p0 AND reverse=1) OR
                        EXISTS(SELECT 1 FROM survey_queue WHERE id=$p0 AND low>0) OR
                        EXISTS(SELECT 1 FROM edges WHERE a=$p0 AND b=$p0)
                    FROM vertices v LEFT JOIN exact_roots e ON e.id=v.id
                    WHERE v.id=$p0 AND v.r BETWEEN 47 AND 54
                    """, 0L);
                foreach (long id in DiversitySample(random))
                {
                    candidate.Parameters[0].Value = id;
                    using var row = candidate.ExecuteReader();
                    if (!row.Read()) continue;
                    byte[] bytes = (byte[])row[1];
                    if (bytes.Length != row.GetInt32(0) * sizeof(ulong))
                        throw new InvalidDataException("Invalid diversity vertex rank");
                    Consider(MemoryMarshal.Cast<byte, ulong>(bytes).ToArray(), id, row.GetInt64(2),
                        row.GetInt64(3), row.GetBoolean(4));
                }
            }
            if (winner == null && Nodes.Count != 0)
            {
                int offset = random.Next(Nodes.Count);
                for (int i = 0, sampled = 0; i < Nodes.Count && sampled < 16; i++)
                {
                    int id = (offset + i) % Nodes.Count;
                    var n = Nodes[id];
                    if (n.Rank is < 47 or > 54) continue;
                    Consider(RankBinary.Pack(n.Expand()), n.Key, 0, 0,
                        n.Next.Keys.Any(k => k == id || Nodes[k].Rank <= 47), n.Starts, n.Arrivals);
                    sampled++;
                }
            }
            if (winner == null || best == null) throw new InvalidOperationException("Missing diverse graph starts");

            // Resolve only the winner. Loading losing candidates into the
            // resident frontier could evict the selected vertex.
            int choice = Resolve(RankBinary.Expand(winner), -1, out _);
            var selected = Nodes[choice];
            if (db != null)
            {
                if (best.Observations == 0 && TrackSpan(best.Profile, selected.Key)) DiversityNew++;
                using var charge = Query("UPDATE span_bank SET uses=uses+1 WHERE profile=$p0", best.Profile);
                charge.ExecuteNonQuery();
            }
            ChooseDepth(choice, random);
            selected.Starts++;
            selected.LastUse = Observations;
            Selections++;
            DiversityStarts++;
            DiversityRanks[selected.Rank - 47]++;
            if (best.NoReturn) DiversityNoReturn++;
            DiversityLast = best;
            return (choice, selected.Expand());
        }
    }
}
