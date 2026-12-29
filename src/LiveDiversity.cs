using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        public sealed record DiversityChoice(long Vertex, int Rank, string Profile, long Uses, long Observations,
            double Distance, long Supports, int FlipPairs, long Exits, bool NoReturn);

        public long DiversityStarts { get; set; }
        public long DiversityScored { get; set; }
        public long DiversityNew { get; set; }
        public long DiversityNoReturn { get; set; }
        public long DiversityFallbacks { get; set; }
        public long[] DiversityRanks { get; set; } = new long[8];
        public DiversityChoice? DiversityLast { get; set; }
        private byte[][]? diversityEndpoints;

        public object DiversitySummary() => new
        {
            DiversityStarts,
            DiversityScored,
            DiversityNew,
            DiversityNoReturn,
            DiversityFallbacks,
            ranks = DiversityRanks.Select((starts, i) => new { rank = 47 + i, starts }),
            last = DiversityLast
        };

        // Initialize retains the five obstructed seed classes before importing
        // walk results. Resolve never evicts a reduced representative.
        internal byte[][] EndpointProfiles()
        {
            return Nodes.Where(n => n.Rank == 47 && n.Obstructed).Take(5).Select(n =>
            {
                byte[] data = new byte[LiveSpan.Size];
                LiveSpan.Describe(RankBinary.Pack(n.Expand()), data);
                return data;
            }).ToArray();
        }

        private const int SampleSize = 16, PageSize = 256;
        // Vertices are append-only. Cache every 256th rank-index key, never
        // the factors. A random ordinal then costs at most one page scan,
        // regardless of gaps between successive ids of the same rank.
        internal readonly Dictionary<int, List<long>> rankPages = [];

        private static IEnumerable<long> Ordinals(Random random, long count)
        {
            // Floyd's uniform subset without replacement.
            HashSet<long> taken = [];
            for (long i = Math.Max(0, count - SampleSize); i < count; i++)
            {
                long draw = random.NextInt64(i + 1);
                if (!taken.Add(draw))
                    taken.Add(i);
            }
            return taken;
        }

        internal IEnumerable<long> DiversitySample(Random random, int rank)
        {
            if (!rankPages.TryGetValue(rank, out var pages))
                rankPages[rank] = pages = [];
            using var seek = Query("""
                SELECT id FROM vertices INDEXED BY rankindex
                WHERE r=$p0 AND id>$p1 ORDER BY id LIMIT 1 OFFSET $p2
                """, rank, 0L, 0);
            long Seek(long after, int skip)
            {
                seek.Parameters[1].Value = after;
                seek.Parameters[2].Value = skip;
                return (long)(seek.ExecuteScalar() ?? throw new InvalidDataException("Missing diversity vertex"));
            }
            foreach (long ordinal in Ordinals(random, Archived[rank]))
            {
                int page = checked((int)(ordinal / PageSize));
                while (pages.Count < page)
                    pages.Add(Seek(pages.Count == 0 ? 0 : pages[^1], PageSize - 1));
                yield return Seek(page == 0 ? 0 : pages[page - 1], (int)(ordinal % PageSize));
            }
        }

        private int DiversityRank(Random random, int[] ranks, Func<int, double>? rate)
        {
            if (ranks.Length == 0)
                throw new InvalidOperationException("Missing diverse graph starts");
            // Reserve every fourth selection for a rotating rank. With no
            // evidence, spread the remaining starts evenly across ranks.
            if (DiversityStarts % 4 == 0)
                return ranks[DiversityStarts / 4 % ranks.Length];
            if (rate != null)
            {
                double total = ranks.Sum(rate);
                double draw = random.NextDouble() * total;
                foreach (int rank in ranks)
                    if ((draw -= rate(rank)) < 0)
                        return rank;
            }
            return ranks.MinBy(r => DiversityRanks[r - 47] + random.NextDouble());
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
                    if (same == 1)
                        pairs++;
                }
            return pairs;
        }

        internal static double[] DiversityScores(IReadOnlyList<DiversityChoice> choices)
        {
            // All candidates share a rank. Normalize each signal separately
            // so a compressed range of distances can still affect selection.
            double[] scores = new double[choices.Count];
            void Add(double weight, Func<DiversityChoice, double> feature)
            {
                var values = choices.Select(feature).ToArray();
                double low = values.Min(), range = values.Max() - low;
                if (range == 0)
                    return;
                for (int i = 0; i < scores.Length; i++)
                    scores[i] += weight * (values[i] - low) / range;
            }
            Add(4, c => 1 / Math.Sqrt(1.0 + c.Uses));
            Add(2, c => 1 / Math.Sqrt(1.0 + c.Observations));
            Add(4, c => c.Distance);
            Add(3, c => Math.Log2(1.0 + c.Supports));
            Add(1.25, c => Math.Log2(1.0 + c.FlipPairs));
            Add(.6, c => Math.Log2(1.0 + c.Exits));
            Add(2, c => c.NoReturn ? 1 : 0);
            return scores;
        }

        // Prefer both signals together, then either. Retain the rank budget
        // even if every sampled profile has already returned.
        private static int Priority(DiversityChoice c) => (c.Observations == 0 ? 1 : 0) + (c.NoReturn ? 1 : 0);

        internal static int ChooseDiverse(IReadOnlyList<DiversityChoice> choices, Random random)
        {
            double[] scores = DiversityScores(choices);
            return Enumerable.Range(0, scores.Length)
                .MaxBy(i => (Priority(choices[i]), scores[i] + .5 * random.NextDouble()));
        }

        public (int Id, int[] Factors) DiverseStart(int seed, Func<int, double>? rate = null)
        {
            if (db != null)
                InitializeWide();
            var random = new Random(seed);
            int[] ranks = Enumerable.Range(47, 8)
                .Where(r => db != null ? Archived[r] > 0 : Nodes.Any(n => n.Rank == r)).ToArray();
            int rank = DiversityRank(random, ranks, rate);
            diversityEndpoints ??= EndpointProfiles();
            List<DiversityChoice> choices = [];
            List<ulong[]> candidates = [];
            using var frequency = db == null ? null :
                Query("SELECT uses,observations FROM span_bank WHERE profile=$p0", "");

            void Consider(ulong[] terms, long vertex, long supports, long exits, bool returned,
                long uses = 0, long observations = 0)
            {
                if (terms.Length != rank)
                    throw new InvalidDataException("Mismatched diversity rank");
                Span<byte> values = stackalloc byte[LiveSpan.Size];
                string profile = LiveSpan.Describe(terms, values);
                double distance = double.PositiveInfinity;
                foreach (var endpoint in diversityEndpoints)
                    distance = Math.Min(distance, LiveSpan.Distance(values, endpoint));
                if (diversityEndpoints.Length == 0)
                    distance = 0;
                if (frequency != null)
                {
                    frequency.Parameters[0].Value = profile;
                    using var row = frequency.ExecuteReader();
                    if (row.Read())
                        (uses, observations) = (row.GetInt64(0), row.GetInt64(1));
                }
                var choice = new DiversityChoice(vertex, terms.Length, profile, uses, observations,
                    distance, supports, FlipPairs(terms), exits, terms.Length > 47 && !returned && exits == 0);
                DiversityScored++;
                choices.Add(choice);
                candidates.Add(terms);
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
                foreach (long id in DiversitySample(random, rank))
                {
                    candidate.Parameters[0].Value = id;
                    using var row = candidate.ExecuteReader();
                    if (!row.Read())
                        throw new InvalidDataException("Missing diversity candidate");
                    byte[] bytes = (byte[])row[1];
                    if (bytes.Length != row.GetInt32(0) * sizeof(ulong))
                        throw new InvalidDataException("Invalid diversity vertex rank");
                    Consider(MemoryMarshal.Cast<byte, ulong>(bytes).ToArray(), id, row.GetInt64(2),
                        row.GetInt64(3), row.GetBoolean(4));
                }
            }
            else
            {
                var ids = Enumerable.Range(0, Nodes.Count).Where(i => Nodes[i].Rank == rank).ToArray();
                foreach (long index in Ordinals(random, ids.Length))
                {
                    int id = ids[index];
                    var n = Nodes[id];
                    Consider(RankBinary.Pack(n.Expand()), n.Key, 0, 0,
                        n.Next.Keys.Any(k => k == id || Nodes[k].Rank <= 47), n.Starts, n.Arrivals);
                }
            }
            int indexOfBest = ChooseDiverse(choices, random);
            var best = choices[indexOfBest];
            var winner = candidates[indexOfBest];

            // Resolve only the winner. Loading losing candidates into the
            // resident frontier could evict the selected vertex.
            int choice = Resolve(RankBinary.Expand(winner), -1, out _);
            var selected = Nodes[choice];
            if (db != null)
            {
                if (best.Observations == 0 && TrackSpan(best.Profile, selected.Key))
                    DiversityNew++;
                using var charge = Query("UPDATE span_bank SET uses=uses+1 WHERE profile=$p0", best.Profile);
                charge.ExecuteNonQuery();
            }
            ChooseDepth(choice, random);
            selected.Starts++;
            selected.LastUse = Observations;
            Selections++;
            DiversityStarts++;
            DiversityRanks[selected.Rank - 47]++;
            if (best.NoReturn)
                DiversityNoReturn++;
            if (Priority(best) == 0)
                DiversityFallbacks++;
            DiversityLast = best;
            return (choice, selected.Expand());
        }
    }
}
