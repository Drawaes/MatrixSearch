internal static partial class RankGpu
{
    // The device reports one elapsed time for a mixed batch. Attribute its cost
    // evenly to the systems actually solved, including each rotated Joint pass.
    internal sealed class LowerRankBudget
    {
        internal static ReadOnlySpan<int> Weights => [2, 5, 18, 5, 20, 22, 28];
        public double[] PrimeMs { get; set; } = new double[7];
        public double[] JointMs { get; set; } = new double[7];
        public double[] SymmetryMs { get; set; } = new double[7];
        public double FixedMs { get; set; }
        public long PrimeSlots { get; set; }

        internal double Spent(int i) => PrimeMs[i] + JointMs[i] + SymmetryMs[i] + (i == 6 ? FixedMs : 0);

        internal int Choose(long turn, int available, ReadOnlySpan<int> planned)
        {
            // Reserve a turn for each rank every 100 slots even if fixed work
            // alone exceeds its target. Unavailable ranks cannot take a slot.
            int position = (int)(turn % 100);
            if (position <= 84 && position % 14 == 0 && (available & (1 << (position / 14))) != 0)
                return 40 + position / 14;

            double perSlot = PrimeMs.Sum() / Math.Max(1, PrimeSlots);
            double earliest = double.PositiveInfinity;
            int next = -1;
            for (int i = 0; i < 7; i++)
            {
                if ((available & (1 << i)) == 0)
                    continue;
                double time = (Spent(i) + perSlot * planned[i]) / Weights[i];
                if (time >= earliest)
                    continue;
                earliest = time;
                next = i;
            }
            return next >= 0 ? 40 + next : throw new InvalidOperationException("No eligible lower rank");
        }

        internal object Summary()
        {
            double[] total = Enumerable.Range(0, 7).Select(Spent).ToArray();
            double ms = total.Sum();
            return new
            {
                firstRank = 40,
                targetPercent = Weights.ToArray(),
                PrimeSlots,
                PrimeMs,
                JointMs,
                SymmetryMs,
                FixedMs,
                totalMs = total,
                estimatedPercent = total.Select(t => ms > 0 ? 100 * t / ms : 0).ToArray()
            };
        }
    }

    internal sealed partial class LiveState
    {
        public LowerRankBudget LowerGpu { get; set; } = new();
    }

    internal sealed partial class LiveDefect
    {
        internal LowerRankBudget? LowerGpu { get; set; }
    }
}
