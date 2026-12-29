internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public long ResidualMerges { get; set; }
        public long TrapFlags { get; set; }
        public long TrapControls { get; set; }
        public long TrapControlGains { get; set; }
        public long EscapeAttempts { get; set; }
        public long EscapeStarts { get; set; }
        public long EscapeReturns { get; set; }
        public long EscapeNovel { get; set; }
        public long EscapeDispersed { get; set; }
        public long EscapeGains { get; set; }
        public long ContinuedGains { get; set; }
        public double? BestContinuedLoss { get; set; }
        public double? BestEscapeLoss { get; set; }
    }

    private static bool SameError(Candidate a, Candidate b) =>
        Math.Abs(Inner(Shape(a).Direction, Shape(b).Direction)) >= .99;

    private static void SelectLocal(Progress h, IEnumerable<LocalMember> source)
    {
        var ranked = source.OrderBy(m => m.Seed.Loss).DistinctBy(m => Id(m.Seed));
        List<LocalMember> retained = [];
        foreach (var m in ranked)
        {
            if (retained.Any(x => SameError(x.Seed, m.Seed)))
            {
                h.ResidualMerges++;
                continue;
            }
            if (m.Age < 96 || retained.Count < 4)
                retained.Add(m);
        }
        // Preserve six leaders and two alternatives outside missing-product traps.
        h.LocalPool = retained.Take(6).Concat(retained.Skip(6)
            .OrderBy(m => m.Seed.Loss >= Near && Shape(m.Seed).Share >= .95).Take(2))
            .OrderBy(m => m.Seed.Loss).ToArray();
    }

    private static void RestoreLocal(Progress h)
    {
        SelectLocal(h, h.LocalPool);
        foreach (var m in h.LocalPool)
        {
            double loss = m.Seed.Loss;
            h.BestGroupLoss = Math.Min(h.BestGroupLoss ?? loss, loss);
            var r = h.Routes[m.Route];
            h.Routes[m.Route] = r with { Best = Math.Min(r.Best ?? loss, loss) };
        }
    }


    private static void EscapeSeed(Candidate seed, Span<double> target, ReadOnlySpan<int> drops, Random rng)
    {
        int rank = seed.Rank;
        Span<double> work = stackalloc double[(rank + drops.Length + 1) * Width];
        seed.Factors.CopyTo(work);
        Shape(seed).Products.CopyTo(work[(rank * Width)..]);
        // All restored terms coexist during redistribution. Exclude every term
        // scheduled for deletion when choosing the two partners for each shear.
        for (int term = rank; term < rank + drops.Length; term++)
        {
            int partner = rng.Next(rank);
            for (int j = 0; j < 2; j++)
            {
                do
                    partner = (partner + 1) % rank;
                while (drops.Contains(partner));
                int a = rng.Next(3), b = (a + rng.Next(1, 3)) % 3;
                var x = work.Slice(term * Width + a * 16, 16);
                var y = work.Slice(partner * Width + a * 16, 16);
                double k = Inner(x, y) / Math.Max(1e-16, Inner(y, y));
                double step = (rng.Next(2) == 0 ? -.25 : .25) * (1 + rng.NextDouble());
                ApplyShear(work, new(term, partner, a, b, 3 - a - b, k, step));
                Absorb(work[^Width..], work[..(rank * Width)]);
            }
        }
        work[..target.Length].CopyTo(target);
        for (int i = 0; i < drops.Length; i++)
            work.Slice((rank + i) * Width, Width).CopyTo(target.Slice(drops[i] * Width, Width));
        foreach (int drop in drops)
            Absorb(work.Slice(drop * Width, Width), target);
    }

    private static Candidate? EscapeLocal(Progress h, LocalMember first, Random rng, int round, ref double ms)
    {
        const int count = 32;
        Candidate seed = first.Seed;
        int rank = seed.Rank, length = seed.Factors.Length;
        int width = Shape(seed).Products.Length / Width;
        if (width == 0)
            return null;
        int[] remove = Enumerable.Range(0, rank).ToArray();
        rng.Shuffle(remove);
        var batch = Batch.Create(count, rank);
        int[] drops = new int[count * width];
        for (int i = 0; i < count; i++)
        {
            var chosen = drops.AsSpan(i * width, width);
            for (int j = 0; j < width; j++)
                chosen[j] = remove[(i + j) % rank];
            EscapeSeed(seed, batch.Factors.AsSpan(i * length, length), chosen, rng);
        }
        h.EscapeAttempts++;
        if (width > 1)
            h.MultiEscapes++;
        h.EscapeStarts += count;
        ms += Solve(batch, rank, 48);
        var eligible = new List<(Candidate Child, double Similarity, int Order)>();
        int order = 0;
        foreach (int i in Enumerable.Range(0, count).OrderBy(i => batch.Losses[i]))
        {
            order++;
            var f = batch.Factors.AsSpan(i * length, length).ToArray();
            if (!FitsScale(f))
                continue;
            double loss = Loss(f);
            if (!double.IsFinite(loss))
                continue;
            var child = seed with { Round = round, Factors = f, Loss = loss, DeletedTerm = drops[i * width], Sweep = batch.Steps[i] };
            // Compare every feasible lane to the whole archive before selection.
            double similarity = h.LocalPool.Max(m => Math.Abs(Inner(Shape(m.Seed).Direction, Shape(child).Direction)));
            h.EscapeScored++;
            if (loss > seed.Loss * 1.25)
                continue;
            if (loss >= Near && SameError(seed, child))
            {
                h.EscapeReturns++;
                continue;
            }
            eligible.Add((child, similarity, order));
        }
        if (eligible.Count == 0)
            return null;
        Candidate best = eligible.MinBy(x => x.Child.Loss).Child;
        var alt = eligible.Where(x => x.Similarity < .99 && x.Child.Loss >= Near)
            .OrderBy(x => Shape(x.Child).Share >= .95)
            .ThenBy(x => QualityCost(ProtectedScore(x.Child)) + .25 * x.Similarity)
            .FirstOrDefault();
        if (alt.Child != null)
        {
            h.AlternateScored++;
            if (Shape(alt.Child).Share < .95)
                h.AlternateDispersed++;
            if (alt.Order > 8)
                h.EscapeOutsideTopEight++;
            var diverse = Link(alt.Child, seed, "local-diverse");
            var member = first with { Seed = diverse, Age = 0 };
            ProtectFit(h, member);
            if (best != alt.Child)
                SelectLocal(h, h.LocalPool.Append(member));
        }
        if (best.Loss >= Near)
        {
            var next = LocalNewton(best.Factors, Enumerable.Range(0, rank).ToArray(), h, ref ms, true);
            var polished = best with { Factors = next, Loss = Loss(next) };
            if (polished.Loss < Near || !SameError(seed, polished))
                best = polished;
            else
                h.EscapeReturns++;
        }
        return Link(best, seed, "local-escape");
    }

    private static void CreditLocal(Progress h, LocalMember parent, Candidate child, bool escape, bool control)
    {
        double loss = child.Loss;
        bool improved = loss < parent.Seed.Loss;
        bool record = loss < (h.BestGroupLoss ?? double.MaxValue);
        if (escape)
        {
            h.EscapeNovel++;
            if (record)
                h.EscapeRecords++;
            if (!h.LocalPool.Any(m => SameError(m.Seed, child)))
                h.EscapeDistinct++;
            if (Shape(child).Share < .95)
                h.EscapeDispersed++;
            if (improved)
                h.EscapeGains++;
            h.BestEscapeLoss = Math.Min(loss, h.BestEscapeLoss ?? loss);
        }
        else
        {
            if (improved)
                h.ContinuedGains++;
            if (control && improved)
                h.TrapControlGains++;
            h.BestContinuedLoss = Math.Min(loss, h.BestContinuedLoss ?? loss);
        }
        if (record)
            h.BestGroupLoss = loss;
        var routes = (Route[])h.Routes.Clone();
        var r = routes[parent.Route];
        routes[parent.Route] = r with
        {
            Best = Math.Min(loss, r.Best ?? loss),
            LocalRecords = r.LocalRecords + (record ? 1 : 0),
            LocalGains = r.LocalGains + (improved ? 1 : 0),
            Escapes = r.Escapes + (escape ? 1 : 0),
            Reward = r.Reward + (record && improved ? Math.Min(1, 1 - loss / parent.Seed.Loss) : 0)
        };
        h.Routes = routes;
        var member = parent with { Seed = child, Age = 0 };
        SelectLocal(h, h.LocalPool.Append(member));
        if (h.PendingLocal == null || loss < h.PendingLocal.Loss ||
            escape && Shape(child).Share < .95 && h.PendingLocal.Loss >= Near && Shape(h.PendingLocal).Share >= .99)
            h.PendingLocal = child;
    }
}
