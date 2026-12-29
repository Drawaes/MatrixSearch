internal static partial class RankGpu
{
    internal sealed record BoundPool(int Tier, Candidate[] Members, long Starts = 0, long Wins = 0,
        string? ProtectedRoot = null, int Remaining = 0, long Refinements = 0, long Returns = 0, long Admissions = 0);
    internal static string RootOf(Candidate c) => c.Trace?.Root.Id ?? Id(c);

    // Spread the reservation over the ordinary lanes, leaving wave, bridge,
    // grid, island, structured and adaptive-arm positions intact.
    private static int[] AlternativeLanes(int count, int main)
    {
        var slots = Enumerable.Range(0, main).Where(i => i % 32 is 1 or 2 or 5 or 6 or 13 or 18 or 19 or 21 or 22 or 27 or 29).ToArray();
        int n = Math.Min(slots.Length, (count * 15 + 50) / 100);
        int[] indices = new int[main];
        for (int i = 0; i < n; i++)
            indices[slots[i * slots.Length / n]] = 1 + i;
        return indices;
    }
    internal sealed partial class Progress
    {
        public BoundPool[] BoundPools { get; set; } = [new(2, []), new(5, []), new(8, [])];
        public long AlternativeStarts { get; set; }
        public long EligibleStarts { get; set; }
        public long AlternativeRefinements { get; set; }
        public long AlternativeOvertakes { get; set; }
        public string[] SuccessfulRoots { get; set; } = [];
        public long TighteningTrials { get; set; }
        public long TighteningGains { get; set; }
        public double TighteningCredit { get; set; }
    }
    private static void SeedBoundPool(Progress h, Batch batch, int lane, Span<double> values, int round, int index)
    {
        int j = index % 3;
        var pool = h.BoundPools[j];
        Random rng = new(unchecked(round * 7433 + lane * 977 + values.Length));
        batch.Families[lane] = 4;
        batch.Policies[lane] = TierPolicy(pool.Tier);
        batch.Operations[lane] = "bound-pool";
        int draw = index / 3;
        if (pool.Members.Length == 0 || draw % 5 == 0)
        {
            batch.Repeatable[lane] = true;
            SeedTensorProduct(values, rng.Next(2) == 0, rng);
        }
        else
        {
            var parent = pool.Members[(draw - draw / 5 - 1) % pool.Members.Length];
            batch.Parents[lane] = parent;
            parent.Factors.CopyTo(values);
            if (rng.Next(4) == 0)
                Rebuild(values, rng, rng.Next(1, 5));
            else
                for (int i = 0; i < values.Length; i++)
                    values[i] += (rng.NextDouble() - .5) * .001;
        }
    }
    private static void SaveBoundPools(Progress h, Batch b, Batch end, List<Candidate> results, int rank, int round)
    {
        if (b.MainCount < 128 || !b.Operations.Contains("bound-pool"))
            return;
        h.EligibleStarts += b.Masks.Length;
        var updated = (BoundPool[])h.BoundPools.Clone();
        for (int j = 0; j < updated.Length; j++)
        {
            var pool = updated[j];
            int limit = NormLimits[pool.Tier];
            var lanes = Enumerable.Range(0, b.MainCount).Where(i => b.Operations[i] is "bound-pool" or "bound-rebuild" &&
                b.Policies[i] == TierPolicy(pool.Tier)).ToArray();
            if (lanes.Length == 0)
                continue;
            h.AlternativeStarts += lanes.Length;
            var pop = pool.Members.ToDictionary(RootOf);
            Candidate? fresh = null;
            // Filter before truncating. A low-loss lane outside its budget
            // must not displace a feasible endpoint or a different root.
            foreach (var (batch, i) in lanes.SelectMany(i => new[] { (b, i), (end, i) }).OrderBy(x => x.Item1.Losses[x.i]))
            {
                double loss = batch.Losses[i];
                if (!double.IsFinite(loss))
                    continue;
                Candidate? parent = b.Parents[i];
                string? root = parent == null ? null : RootOf(parent);
                if (root == null ? fresh != null : pop.TryGetValue(root, out var prior) && prior.Loss <= loss)
                    continue;
                var values = batch.Factors.AsSpan(i * rank * Width, rank * Width);
                if (!FitsScale(values) || NormRatio(values) > limit)
                    continue;
                var c = results.FirstOrDefault(c => c.Lane == i && c.Sweep == batch.Steps[i]) ?? Inspect(batch, i, rank, round);
                if (!results.Contains(c))
                    results.Add(c);
                if (root == null)
                    fresh = c;
                string key = RootOf(c);
                if (!pop.TryGetValue(key, out var old) || old.Loss > c.Loss)
                    pop[key] = c;
            }
            int remaining = Math.Max(0, pool.Remaining - 1);
            string? keep = remaining > 0 ? pool.ProtectedRoot : null;
            bool admit = keep == null && fresh != null && !pool.Members.Any(c => RootOf(c) == RootOf(fresh));
            if (admit)
            {
                keep = RootOf(fresh!);
                remaining = 6;
            }
            var members = pop.Values.OrderByDescending(c => RootOf(c) == keep).ThenBy(c => c.Loss)
                .Take(4).OrderBy(c => c.Loss).ToArray();
            bool gain = members.Length > 0 && (pool.Members.Length == 0 || members[0].Loss < pool.Members[0].Loss);
            updated[j] = pool with
            {
                Members = members,
                Starts = pool.Starts + lanes.Length,
                Wins = pool.Wins + (gain ? 1 : 0),
                ProtectedRoot = keep,
                Remaining = remaining,
                Admissions = pool.Admissions + (admit ? 1 : 0)
            };
        }
        h.BoundPools = updated;
    }

    private static void ReturnRefinement(Progress h, Candidate seed, Candidate child)
    {
        string root = RootOf(seed);
        for (int j = 0; j < h.BoundPools.Length; j++)
        {
            var pool = h.BoundPools[j];
            var old = pool.Members.FirstOrDefault(c => RootOf(c) == root);
            if (old == null)
                continue;
            bool better = child.Loss < old.Loss && RootOf(child) == root && FitsScale(child.Factors) &&
                NormRatio(child.Factors) <= NormLimits[pool.Tier];
            var members = better ? pool.Members.Select(c => c == old ? child : c).OrderBy(c => c.Loss).ToArray() : pool.Members;
            h.BoundPools = (BoundPool[])h.BoundPools.Clone();
            h.BoundPools[j] = pool with
            {
                Members = members,
                Refinements = pool.Refinements + 1,
                Returns = pool.Returns + (better ? 1 : 0),
                Wins = pool.Wins + (members[0].Loss < pool.Members[0].Loss ? 1 : 0)
            };
        }
    }

    // Project a contraction of the factors toward the numerical null space
    // of the tensor Jacobian. Backtrack until the original loss is preserved.
    private static double Tighten(Candidate parent, Progress h, int round, List<Candidate> results)
    {
        var f = parent.Factors;
        double[] u = new double[f.Length], s = new double[f.Length / 16], image = new double[4096];
        if (!NormalizeLegs(f, u, s))
            return 0;
        Differential(u, u, image);
        var job = new Job(parent, new(), null) { Unit = u, Image = image, Rule = .00001 };
        double ms = SolveJobs([job], 64);
        h.TighteningTrials++;
        double ratio = NormRatio(f);
        for (double alpha = .1; alpha >= 1e-6; alpha *= .5)
        {
            var trial = new double[f.Length];
            for (int j = 0; j < f.Length; j++)
                trial[j] = f[j] + alpha * s[j / 16] * (job.Step[j] - u[j]);
            double norm = NormRatio(trial);
            if (norm >= ratio * (1 - 1e-8) || !FitsScale(trial))
                continue;
            double loss = Loss(trial);
            if (!(loss <= parent.Loss * 1.00001))
                continue;
            var c = Link(parent with { Round = round, Lane = -1, Factors = trial, Loss = loss }, parent, "tighten");
            results.Add(c);
            h.TighteningGains++;
            h.TighteningCredit = Math.Max(h.TighteningCredit, .25 * (1 - norm / ratio));
            break;
        }
        return ms;
    }
}
