internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public long GuidedReconstructions { get; set; }
        public long SharedPatterns { get; set; }
        public long CancellingPatterns { get; set; }
        public long RepeatedPatterns { get; set; }
        public long GuidedLegChecks { get; set; }
        public long GuidedRecords { get; set; }
        public long GuidedStructural { get; set; }
    }

    // Compare normalized factors so the grouping is invariant to reciprocal
    // rescalings. Indices refer only to the numerical seed that supplied them.
    private sealed record Relation(int X, int Y, int Leg, double Alignment, bool Cancels, int Support);

    private static Relation? FindRelation(double[] unit, double[][] peers, Random rng)
    {
        List<Relation> pairs = [];
        for (int x = 0; x < unit.Length; x += Width)
            for (int y = x + Width; y < unit.Length; y += Width)
            {
                double alignment = 0, product = 1;
                int axis = 0;
                for (int l = 0; l < 3; l++)
                {
                    double dot = Inner(unit.AsSpan(x + l * 16, 16), unit.AsSpan(y + l * 16, 16));
                    product *= dot;
                    if (Math.Abs(dot) > alignment)
                    {
                        alignment = Math.Abs(dot);
                        axis = l;
                    }
                }
                if (alignment < .88 && product > -.6)
                    continue;
                pairs.Add(new(x, y, axis, alignment, product < -.6, 1));
            }
        // Find the same two terms in other leaders without assuming their order.
        var shortlist = pairs.OrderByDescending(a => a.Alignment + (a.Cancels ? .1 : 0)).Take(16).ToArray();
        for (int i = 0; i < shortlist.Length; i++)
        {
            var pair = shortlist[i];
            foreach (var peer in peers)
            {
                int u = MatchTerm(unit, pair.X, peer, -1, .65);
                int v = MatchTerm(unit, pair.Y, peer, u, .65);
                if (u < 0 || v < 0)
                    continue;
                int leg = 16 * pair.Leg;
                if (Math.Abs(Inner(peer.AsSpan(u + leg, 16), peer.AsSpan(v + leg, 16))) < .85)
                    continue;
                double sign = 1;
                for (int a = 0; a < Width; a += 16)
                    sign *= Inner(peer.AsSpan(u + a, 16), peer.AsSpan(v + a, 16));
                if (!pair.Cancels || sign < -.5)
                    pair = pair with { Support = pair.Support + 1 };
            }
            shortlist[i] = pair;
        }
        if (shortlist.Length == 0)
            return null;
        var leaders = shortlist.OrderByDescending(p => p.Support).ThenByDescending(p => p.Alignment).Take(5).ToArray();
        return leaders[rng.Next(leaders.Length)];
    }

    private static int MatchTerm(double[] source, int from, double[] target, int except, double minimum)
    {
        int match = -1;
        for (int t = 0; t < target.Length; t += Width)
        {
            if (t == except)
                continue;
            double score = 0;
            for (int l = 0; l < Width; l += 16)
                score += Math.Abs(Inner(source.AsSpan(from + l, 16), target.AsSpan(t + l, 16)));
            if (score / 3 > minimum)
            {
                match = t;
                minimum = score / 3;
            }
        }
        return match;
    }

    private static double[]? UnitTerms(double[] f)
    {
        double[] result = new double[f.Length];
        return NormalizeLegs(f, result, new double[f.Length / 16]) ? result : null;
    }

    private static int[]? GuidedReconstruction(Progress h, Candidate[] leaders, int round, Random rng, ref double ms)
    {
        long visit = h.GuidedReconstructions++;
        var seed = visit % 2 == 0 ? leaders[0] : leaders.FirstOrDefault(c => FitsScale(c.Factors)) ?? leaders[0];
        var anchor = ObjectiveParent(h, rng);
        if (anchor == null || UnitTerms(seed.Factors) is not { } unit)
            return null;
        var peers = leaders.Where(c => c != seed).Take(4).Select(c => UnitTerms(c.Factors)).OfType<double[]>().ToArray();
        var relation = FindRelation(unit, peers, rng);
        int d = anchor.D;
        var f = (int[])anchor.Values.Clone();
        int unknown = (int)(visit % 3);
        if (relation is { } pair)
        {
            h.SharedPatterns++;
            if (pair.Cancels)
                h.CancellingPatterns++;
            if (pair.Support > 1)
                h.RepeatedPatterns++;
            double[] grid = UnitTerms(Array.ConvertAll(f, v => (double)v))!;
            int a = MatchTerm(unit, pair.X, grid, -1, -1);
            int b = MatchTerm(unit, pair.Y, grid, a, -1);
            int l = pair.Leg * 16;
            // Align both numerical vectors and snap their common direction.
            // The recipient signs preserve the current gauge of each product.
            double sign = Math.Sign(Inner(unit.AsSpan(pair.X + l, 16), unit.AsSpan(pair.Y + l, 16)));
            double[] common = new double[16];
            for (int j = 0; j < 16; j++)
                common[j] = unit[pair.X + l + j] + sign * unit[pair.Y + l + j];
            double peak = common.Max(Math.Abs);
            int orientation = 1;
            for (int j = 0; j < Width; j += 16)
                if (j != l && Inner(grid.AsSpan(a + j, 16), grid.AsSpan(b + j, 16)) < 0)
                    orientation *= -1;
            int left = Inner(common, grid.AsSpan(a + l, 16)) < 0 ? -1 : 1;
            int right = pair.Cancels ? -left * orientation : Inner(common, grid.AsSpan(b + l, 16)) < 0 ? -1 : 1;
            for (int j = 0; j < 16; j++)
            {
                int value = (int)Math.Round(d * common[j] / peak);
                f[a + l + j] = left * value;
                f[b + l + j] = right * value;
            }
            unknown = (pair.Leg + 1 + (int)(visit % 2)) % 3;
        }
        else
        {
            // The free leg absorbs all scale, including peaks outside the grid.
            double[] rounded = new double[unit.Length];
            for (int t = 0; t < unit.Length; t += 16)
            {
                double peak = 0;
                for (int j = 0; j < 16; j++)
                    peak = Math.Max(peak, Math.Abs(unit[t + j]));
                for (int j = 0; j < 16; j++)
                    rounded[t + j] = unit[t + j] / peak;
            }
            f = RoundGrid(rounded, d);
        }
        h.GuidedLegChecks++;
        int[] rational = Array.ConvertAll(f, v => v * (Scale / d));
        if (CompleteLeg(rational, unknown) && HasProducts(rational))
            return rational;
        int[] r = GridResidual(f, d);
        if (JointGrid(f, d, r, JointAxes(f, r, unknown), h) is { } solved)
            return solved;
        RepairGridLeg(f, d, r, unknown);
        long prior = h.InvariantWins;
        double energy = h.RepairPool[0].Energy;
        double time = h.RepairGpuMs;
        var result = WalkRepairs(h, f, d, round, rng, 3, objective: (int)(visit % 3));
        ms += h.RepairGpuMs - time;
        if (h.RepairPool[0].Energy < energy)
            h.GuidedRecords++;
        h.GuidedStructural += h.InvariantWins - prior;
        return result;
    }
}
