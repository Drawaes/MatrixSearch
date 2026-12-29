internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        public sealed class ExpansionProgress
        {
            public long Attempts { get; set; }
            public long Models { get; set; }
            public long Fits { get; set; }
            public long Seeds { get; set; }
            public long Skipped { get; set; }
            public long PairSearches { get; set; }
            public long PairWins { get; set; }
            public long WinningSearchTrials { get; set; }
            public long OpposedWins { get; set; }
            public double? MinLeadingCosine { get; set; }
            public double? LastCosine { get; set; }
            public double? LastPairGain { get; set; }
            public string? Root { get; set; }
            public LiveExpansion.Diagnostic? Latest { get; set; }
        }

        public ExpansionProgress[] Expansions { get; set; } = [new(), new()];
        public LiveExpansion.Result?[] ExpansionModels { get; set; } = new LiveExpansion.Result?[2];
        public Candidate?[] ExpansionStarts { get; set; } = new Candidate?[4];

        internal sealed record ExpansionInput(Candidate[] Family, Candidate[] Pairs, int Axis, double? MinLeadingCosine);
        internal sealed record ExpansionWork(ExpansionInput Input, LiveExpansion.Result? Model,
            LiveComplement.Result? Pair, int Skipped);

        // Snapshot before starting the CPU task. The GPU may replace any
        // champion or evict a trajectory while this work is in progress.
        internal ExpansionInput CaptureExpansion(int slot, Candidate[] leaders, long turn)
        {
            var bank = Portfolios[slot];
            var caps = bank.Champions.OfType<Candidate>().DistinctBy(Id).ToArray();
            var family = caps.Length == 5 && caps.All(c => RootOf(c) == RootOf(caps[0])) ? caps : [];
            // Every rank-47 analysis, every other rank-46 analysis.
            if (slot == 1 && turn % 2 != 0)
                family = [];
            // Use the previous prediction to find donors pointing against
            // its signed error. Diversity selection uses the unsigned angle.
            double? minCosine = null;
            Candidate[] donors = [];
            if (ExpansionModels[slot]?.Leading is { Length: 4096 } leading)
            {
                double length = Math.Sqrt(leading.Sum(x => x * x));
                var ordered = bank.Entries.Where(e => e.Residual.Length == 4096)
                    .Select(e => (e.Parent, Cosine: SignedDot(e.Residual, leading) / length))
                    .Where(p => double.IsFinite(p.Cosine)).OrderBy(p => p.Cosine).Take(4).ToArray();
                if (ordered.Length > 0)
                    minCosine = ordered[0].Cosine;
                donors = ordered.Select(p => p.Parent).ToArray();
            }
            var peers = bank.Entries.OrderBy(e => e.Parent.Loss).Select(e => e.Parent)
                .DistinctBy(RootOf).Take(6);
            var pairs = leaders.OrderBy(c => c.Loss).Take(4).Concat(donors).Concat(peers).Concat(caps)
                .Concat(Recent[slot]).Concat(leaders).DistinctBy(Id).Take(20).ToArray();
            return new(family, pairs, (int)((turn / (slot + 1) + 2) % 3), minCosine);

            static double SignedDot(double[] a, double[] b)
            {
                double sum = 0;
                for (int i = 0; i < a.Length; i++)
                    sum += a[i] * b[i];
                return sum;
            }
        }

        internal static ExpansionWork AnalyzeExpansion(ExpansionInput input, int seed)
        {
            int skipped = 0;
            LiveExpansion.Result? model = null;
            LiveComplement.Result? pair = null;
            if (input.Family.Length > 0)
            {
                try
                { model = LiveExpansion.Search(input.Family.Select(c => c.Factors).ToArray(), input.Axis, seed); }
                catch (ArithmeticException) { skipped++; }
            }
            try
            { pair = LiveComplement.Search(input.Pairs.Select(c => c.Factors).ToArray(), seed); }
            catch (ArithmeticException) { skipped++; }
            return new(input, model, pair, skipped);
        }

        internal void RecordExpansion(int slot, int round, ExpansionWork work, List<Candidate> fresh)
        {
            var stats = Expansions[slot];
            stats.Skipped += work.Skipped;
            if (work.Input.Family.Length > 0)
                stats.Attempts++;
            if (work.Model is { } m)
            {
                stats.Models++;
                stats.Fits += m.Report.Fits;
                stats.Latest = m.Report;
                ExpansionModels[slot] = m;
                var anchor = work.Input.Family.MaxBy(c => NormRatio(c.Factors))!;
                stats.Root = RootOf(anchor);
                if (m.Certificate != null)
                    PublishBorder(m.Certificate, $"expansion-{47 - slot}-{m.Fit.Degree}");
                int index = 2 * (m.Refined.Degree - 1) + slot;
                if (m.Refined.Loss < (Border[index]?.Loss ?? double.PositiveInfinity))
                    Border[index] = m.Refined;
                if (m.Finite is { } f && Queue(f, anchor, null))
                    stats.Seeds++;
            }
            stats.PairSearches++;
            stats.MinLeadingCosine = work.Input.MinLeadingCosine;
            if (work.Pair is { } pair)
            {
                var first = work.Input.Pairs[pair.First];
                var second = work.Input.Pairs[pair.Second];
                if (Queue(pair.Factors, first, second))
                {
                    stats.PairWins++;
                    if (pair.Cosine < 0)
                        stats.OpposedWins++;
                    stats.WinningSearchTrials += pair.Trials;
                    stats.LastCosine = pair.Cosine;
                    stats.LastPairGain = 1 - pair.Relative * 8 / Math.Sqrt(Math.Min(first.Loss, second.Loss));
                }
            }

            bool Queue(double[] factors, Candidate parent, Candidate? donor)
            {
                var x = factors.ToArray();
                if (x.Length != (47 - slot) * Width || !BalanceLengths(x) || !(NormRatio(x) <= 4096))
                    return false;
                double loss = Loss(x);
                if (!double.IsFinite(loss) || loss > 4 * parent.Loss ||
                    donor != null && loss >= Math.Min(parent.Loss, donor.Loss) ||
                    Fingerprint(x) == Fingerprint(parent.Factors))
                    return false;
                var c = Link(new(parent.Rank, round, -1, 0, 0, "jacobian", loss, x), parent,
                    donor == null ? "aligned Laurent expansion" : "complementary residual", donor: donor);
                fresh.Add(c);
                ExpansionStarts[2 * slot + (donor == null ? 0 : 1)] = c;
                return true;
            }
        }
    }
}
