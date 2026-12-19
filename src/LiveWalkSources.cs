internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        // The two original capture modes are 0 and 1. Profiling appends
        // three counters to the event buffer without changing old callers.
        private const int BandFlag = 1, DelayFlag = 2, ProfileFlag = 4, ProfileWords = 3;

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

            public void Complete(ReadOnlySpan<byte> minimum, int ceiling, double ms)
            {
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
    }
}
