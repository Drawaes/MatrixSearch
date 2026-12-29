internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        public sealed class OrbitScore
        {
            public long Visits { get; set; }
            public long Wins { get; set; }
            public long Last { get; set; }
            public double Rate { get; set; }
            public double KernelMs { get; set; }
        }
        public sealed record ReleasePath(string Label, int Stage, double[] Factors)
        {
            public ulong FreeMask { get; init; }
        }
        public Dictionary<string, OrbitScore> OrbitStats { get; set; } = [];
        public ReleasePath?[] Releasing { get; set; } = new ReleasePath?[2];
        public long[] Releases { get; set; } = new long[6];
        public long[] ReleaseWins { get; set; } = new long[6];
        public ReleaseDecision?[] LastRelease { get; set; } = new ReleaseDecision?[6];
        public double?[] ReleaseBest { get; set; } = new double?[6];
        public long[] OrbitChoices { get; set; } = new long[2];

        private object ReleaseSummary() => new
        {
            Releases,
            ReleaseWins,
            ReleaseBest,
            LastRelease,
            OrbitChoices,
            paths = Releasing.Select(x => x == null ? null : new { x.Label, x.Stage, x.FreeMask }),
            layouts = OrbitStats
        };

        // Every fifth selection covers a layout without regard to its score.
        // The other slots favour a low residual or recent progress per ms.
        private string ChooseOrbit(int slot, int seed)
        {
            int rank = 47 - slot;
            long visit = OrbitChoices[slot]++;
            if (visit % 5 == 4)
                return OrbitLabel(visit / 5, rank);
            var rng = new Random(seed);
            return Enumerable.Range(0, OrbitLayouts.Length * 2).Select(i => OrbitLabel(i, rank)).MaxBy(label =>
            {
                var stats = OrbitStats.GetValueOrDefault(label);
                double loss = OrbitLeaders.TryGetValue(label, out var factors) ? Loss(factors) : 64;
                double quality = -Math.Log(Math.Max(1e-16, loss / 64));
                return quality + Math.Min(2, (stats?.Rate ?? 0) * 2) + rng.NextDouble()
                    + Math.Min(2, (visit - (stats?.Last ?? 0)) * .05);
            })!;
        }

        private double OrbitStep(int slot, int round, int seed, List<Candidate> fresh, out double reward)
        {
            var path = Releasing[slot];
            int rank = 47 - slot;
            string label = path?.Label ?? ChooseOrbit(slot, seed);
            if (!templates.TryGetValue(label, out var t))
                templates[label] = t = LiveTemplate.Read(label, rank);
            var parent = path?.Factors ?? OrbitLeaders.GetValueOrDefault(label) ?? t.Seed;
            if (NormRatio(parent) > 4096)
            {
                parent = t.Seed;
                path = null;
            }
            ReleaseDecision? decision = null;
            var endpoint = path == null ? t.Search(parent, seed) :
                t.ReleaseTracked(parent, seed, path.Stage, path.FreeMask, out decision);
            double before = Loss(parent), after = Loss(endpoint.Best);
            if (!double.IsFinite(after) || after > before + 1e-8 * (1 + before))
                throw new InvalidDataException("Invalid symmetry result");
            double gain = before > 0 ? Math.Max(0, 1 - after / before) : 0;
            reward = 0;
            OrbitBatches[slot]++;
            OrbitMs += endpoint.Ms;
            Releasing[slot] = null;
            if (!(NormRatio(endpoint.Best) <= 4096))
            {
                NormRejects++;
                return endpoint.Ms;
            }
            if (path == null)
            {
                OrbitLeaders[label] = endpoint.Best;
                if (!OrbitStats.TryGetValue(label, out var stats))
                    OrbitStats[label] = stats = new();
                stats.Visits++;
                stats.Last = OrbitChoices[slot];
                stats.KernelMs += endpoint.Ms;
                stats.Rate = .7 * stats.Rate + .3 * 1000 * gain / Math.Max(1, endpoint.Ms);
                if (gain > 1e-6)
                    stats.Wins++;
                reward = Math.Min(.5, Math.Log(1 + 10 * gain));
                if (after < 2.56 && OrbitChoices[slot] % 2 == 1)
                    Releasing[slot] = new(label, 1, endpoint.Best);
            }
            else
            {
                int i = slot * 3 + path.Stage - 1;
                LastRelease[i] = decision! with { Label = label };
                Releases[i]++;
                if (gain > 1e-6)
                    ReleaseWins[i]++;
                double rel = Math.Sqrt(after) / 8;
                if (rel < (ReleaseBest[i] ?? double.MaxValue))
                {
                    if (ReleaseBest[i] is { } previous)
                        reward = Math.Min(.5, 10 * (1 - rel / previous));
                    ReleaseBest[i] = rel;
                }
                if (path.Stage < 3)
                    Releasing[slot] = new(label, path.Stage + 1, endpoint.Best) { FreeMask = decision.FreeMask };
            }
            var item = Make(endpoint.Best, round, null, "projected " + label + (path == null ? "" : " release " + path.Stage));
            fresh.Add(item);
            if (path?.Stage == 3)
                Released[slot] = item;
            return endpoint.Ms;
        }
        public Candidate?[] Released { get; set; } = new Candidate?[2];
    }
}
