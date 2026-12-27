internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        // The two original capture modes are 0 and 1. Profiling appends
        // three counters to the event buffer without changing old callers.
        private const int BandFlag = 1, DelayFlag = 2, ProfileFlag = 4, ProfileWords = 3;

        // Compare complete triplets of fresh F7 starts. Count each distinct
        // endpoint once per batch even if another arm observed it first.
        private static readonly int[] Periods = [64, 128, 256];
        public sealed class ProbeStats
        {
            public long Batches { get; set; }
            public long Endpoints { get; set; }
            public long Parents { get; set; }
            public double KernelMs { get; set; }
            public double EndpointRate => 1000 * Endpoints / Math.Max(1, KernelMs);
            public double ParentRate => 1000 * Parents / Math.Max(1, KernelMs);
        }
        public long MatchedBatches { get; set; }
        public int MatchSeed { get; set; }
        public Dictionary<int, ProbeStats> ProbeRates { get; set; } = Periods.ToDictionary(p => p, _ => new ProbeStats());
        public int PreferredPeriod { get; set; } = 128;

        private void ChooseProbe()
        {
            if (MatchedBatches < 9 || MatchedBatches % 3 != 0) return;
            PreferredPeriod = Periods.OrderByDescending(p => ProbeRates[p].EndpointRate)
                .ThenByDescending(p => ProbeRates[p].ParentRate).ThenByDescending(p => p == 128).First();
        }

        public sealed class RankStats
        {
            public long Batches { get; set; }
            public double KernelMs { get; set; }
            public long NovelDescents { get; set; }
            public double PerGpuSecond => KernelMs > 0 ? 1000 * NovelDescents / KernelMs : 0;
        }

        public sealed class SourceStats
        {
            public long Batches { get; set; }
            public long Walks { get; set; }
            public double KernelMs { get; set; }
            public int Minimum { get; set; } = 65;
            public Dictionary<int, long> MinimumRanks { get; set; } = [];
            public Dictionary<int, long> Ceilings { get; set; } = [];
            public long DelayedSteps { get; set; }
            public long Drops49To48 { get; set; }
            public long DropsAbove49To48 { get; set; }
            public long SnapshotSlots { get; set; }
            public long DuplicateSnapshots { get; set; }
            public long VerifiedSnapshots { get; set; }
            public long Ineligible48 { get; set; }
            public long Feedback48 { get; set; }
            public long RejectedSimilar { get; set; }
            public long RejectedDependent { get; set; }
            public long Accepted48 { get; set; }
            public long DefectSent { get; set; }

            // Legacy kernel totals predate novelty measurements. Only use
            // batches with both a numerator and a denominator for rates.
            public Dictionary<int, RankStats> StartRanks { get; set; } = [];
            public long NovelDescents => StartRanks.Values.Sum(x => x.NovelDescents);
            public double MeasuredMs => StartRanks.Values.Sum(x => x.KernelMs);
            public double PerGpuSecond => MeasuredMs > 0 ? 1000 * NovelDescents / MeasuredMs : 0;

            public void Complete(ReadOnlySpan<byte> minimum, int ceiling, double ms, int startRank, long novel)
            {
                if (!StartRanks.TryGetValue(startRank, out var stats)) StartRanks[startRank] = stats = new();
                stats.Batches++;
                stats.KernelMs += ms;
                stats.NovelDescents += novel;
                Batches++;
                Walks += minimum.Length;
                KernelMs += ms;
                Ceilings[ceiling] = Ceilings.GetValueOrDefault(ceiling) + 1;
                // One observation per physical lane across all segments,
                // including any same-batch reinforcement in that lane.
                foreach (byte rank in minimum)
                {
                    MinimumRanks[rank] = MinimumRanks.GetValueOrDefault((int)rank) + 1;
                    Minimum = Math.Min(Minimum, rank);
                }
            }
        }

        public Dictionary<string, SourceStats> Sources { get; set; } = [];
        public string? LastSource { get; set; }
        public long DivertedSquares { get; set; }

        private double DiversityRate(int rank) =>
            Sources.GetValueOrDefault("BinaryDiverse")?.StartRanks.GetValueOrDefault(rank)?.PerGpuSecond ?? 0;

        // Run a complete square rotation, then reserve one in four fresh
        // opportunities even when stagnant. Compare pooled rates across
        // plans so the twelve experiments always run in order.
        private bool DivertSquare()
        {
            if (Binary49Starts < 12 || (Binary49Starts + DivertedSquares) % 4 == 0) return false;
            double ms = 0;
            long novel = 0;
            foreach (var (name, stats) in Sources)
            {
                if (!name.StartsWith("Strassen", StringComparison.Ordinal)) continue;
                ms += stats.MeasuredMs;
                novel += stats.NovelDescents;
            }
            double diverse = Sources.GetValueOrDefault("BinaryDiverse")?.PerGpuSecond ?? 0;
            return novel == 0 || 1000 * novel < diverse * ms;
        }

        private (int Route, long Visit, bool Diverse, bool Diverted) NextRoute()
        {
            int slot = (int)(Batches % Schedule.Length);
            int route = Schedule[slot];
            // Visits counts actual launches. Advance only the rotation
            // cursor past a diverted fresh turn, preserving pool and 48 turns.
            long visit = Visits[route] + (route == 3 ? DivertedSquares : 0);
            bool diverted = route == 3 && (visit % 3 == 0 || visit % 3 == 2 && BlockRows(visit) == 0 && Pools[3].Count == 0)
                && DivertSquare();
            if (diverted) route = 0;
            if (route == 0)
                visit = Visits[0] - (Sources.GetValueOrDefault("BinaryDiverse")?.Batches ?? 0);
            return (route, visit, diverted || slot == DiverseSlot, diverted);
        }

        private bool ObserveBinary(int source, int[] factors, bool endpoint, Journal? journal)
        {
            long prior = Graph.Equivalents;
            bool lift = Graph.Observe(source, factors, endpoint);
            // Resolve checks resident and archived classes. A new edge to
            // an old vertex (including an evicted one) earns no credit.
            if (journal != null && Graph.Equivalents == prior && factors.Length <= 54 * Width)
                journal.Descent(factors.Length / Width);
            return lift;
        }
    }
}
