internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        public sealed class ResidualStats
        {
            public long Probes { get; set; }
            public long Distinct { get; set; }
            public long Replacements { get; set; }
            public long SecondPaths { get; set; }
            public long ParentUses { get; set; }
            public long ProjectedUses { get; set; }
            public double? LastNearest { get; set; }
            public double? PathCosine { get; set; }
        }

        internal static double[] Direction(Candidate c)
        {
            var r = new double[4096];
            double loss = Loss(c.Factors, r);
            if (!(loss > 1e-24 && loss < 64))
                return [];
            double scale = 1 / Math.Sqrt(loss);
            for (int i = 0; i < r.Length; i++)
                r[i] *= scale;
            return r;
        }

        // Opposite signs represent the same line. Degenerate residuals
        // cannot establish novelty or justify displacing another path.
        internal static double Alignment(double[] a, double[] b)
        {
            if (a.Length == 0 || b.Length == 0)
                return 1;
            double sum = 0;
            for (int i = 0; i < a.Length; i++)
                sum += a[i] * b[i];
            return Math.Min(1, Math.Abs(sum));
        }

        public sealed partial class Portfolio
        {
            public ResidualStats Diversity { get; set; } = new();
            private const double DistinctLimit = .95;
            private int probesLeft = 4;

            private Trajectory? DiversityVictim(Candidate c, HashSet<string> protect)
            {
                if (probesLeft == 0)
                    return null;
                probesLeft--;
                Diversity.Probes++;
                var direction = Direction(c);
                double nearest = Entries.Max(e => Alignment(direction, e.Residual));
                Diversity.LastNearest = nearest;
                if (nearest > DistinctLimit)
                    return null;
                Diversity.Distinct++;
                return Entries.Where(e => e.Visits > 0 && Selected - e.Last >= PoolSize &&
                        !protect.Contains(e.Key) && !ActivePaths.Contains(e.Key) &&
                        c.Loss <= 1.25 * e.Parent.Loss && e.Residual.Length != 0)
                    .OrderByDescending(e => e.Parent.Loss)
                    .FirstOrDefault(e => Entries.Any(t => t != e && t.Parent.Loss <= e.Parent.Loss &&
                        t.Residual.Length != 0 && Alignment(e.Residual, t.Residual) >= .995));
            }

            public Candidate? DiverseParent()
            {
                if (Diversity.PathCosine is not <= DistinctLimit)
                    return null;
                return Entries.FirstOrDefault(e => e.Key == ActivePaths[1])?.Parent;
            }
        }
    }
}
