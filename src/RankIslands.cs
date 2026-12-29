internal static partial class RankGpu
{
    private const int SparseMode = 10, CyclicMode = 11, JacobianMode = 12;
    private const int DenseMode = 14, DyadicMode = 15;
    private const int CyclicPolicy = 512;

    internal sealed record Island
    {
        public long Starts { get; set; }
        public long Crossovers { get; set; }
        public int Stale { get; set; }
        public long Restarts { get; set; }
        public long Visits { get; set; }
        public long Migrations { get; set; }
        public Candidate[] Leaders { get; set; } = [];
        public object Report() => new { Starts, Crossovers, Visits, Migrations, Stale, Restarts, size = Leaders.Length, loss = Leaders.FirstOrDefault()?.Loss };
    }

    private static void SeedColony(Batch batch, int lane, Span<double> values, Progress history, bool dyadic, Random random)
    {
        int i = (lane - batch.MainCount) % batch.ColonyWidth;
        Island home = dyadic ? history.Dyadic : history.Dense;
        Island other = dyadic ? history.Dense : history.Dyadic;
        batch.Families[lane] = dyadic ? DyadicMode : DenseMode;
        batch.Policies[lane] = dyadic ? 4 | 16 | BoundaryPolicy | StagedFraction | DyadicFraction : (i % 2 == 0 ? 1 : 8);
        home.Starts++;
        bool exchange = i == 1 && (home.Visits + 1) % 32 == 0 && other.Leaders.Length > 0;
        if (exchange || home.Leaders.Length != 0 && i % 4 != 3 && (home.Stale < 12 || i % 4 == 0))
        {
            Candidate parent = exchange ? other.Leaders[0] : home.Leaders[(i - i / 4) % home.Leaders.Length];
            parent.Factors.CopyTo(values);
            batch.Parents[lane] = parent;
            if (exchange)
            {
                home.Migrations++;
                batch.Operations[lane] = "migration";
            }
            else if (i % 4 == 1 && home.Leaders.Length > 1)
            {
                Candidate donor = home.Leaders.First(c => c != parent);
                int offset = random.Next(values.Length / Width) * Width;
                donor.Factors.AsSpan(offset, Width).CopyTo(values[offset..]);
                batch.Donors[lane] = donor;
                batch.Operations[lane] = "crossover";
                home.Crossovers++;
            }
            if (i > 0 && !exchange)
            {
                double noise = .00005 * (1 << (i % 11));
                for (int j = 0; j < values.Length; j++)
                    values[j] += noise * (2 * random.NextDouble() - 1);
            }
        }
        else
        {
            for (int j = 0; j < values.Length; j++)
                values[j] = dyadic ? random.Next(-4, 5) / 8.0 : .9 * random.NextDouble() - .45;
        }
    }

    // For tr(ABZ), each cyclic rotation of the three factors represents a rotated product.
    private static void CyclicSeed(Span<double> terms)
    {
        int full = terms.Length / Width / 3 * 3;
        for (int term = 0; term < full; term += 3)
            for (int copy = 1; copy <= 2; copy++)
                for (int i = 0; i < Width; i++)
                    terms[(term + copy) * Width + i] = terms[term * Width + (i + 16 * copy) % Width];
        for (int offset = full * Width; offset < terms.Length; offset += Width)
            for (int i = 16; i < Width; i++)
                terms[offset + i] = terms[offset + i % 16];
    }

    private static void SeedIsland(Batch batch, int lane, Span<double> values, Island pool, bool cyclic, Random random)
    {
        int index = lane - (batch.Masks.Length - (cyclic ? 1 : 2) * batch.IslandWidth);
        batch.Families[lane] = cyclic ? CyclicMode : SparseMode;
        batch.Policies[lane] = (cyclic ? CyclicPolicy : 0) | ((index % 3) switch { 0 => 0, 1 => 4, _ => 8 });
        if (pool.Leaders.Length != 0 && index % 4 != 3 && (pool.Stale < 12 || index % 4 == 0))
        {
            int parentIndex = (index - index / 4) % pool.Leaders.Length;
            Candidate parent = pool.Leaders[parentIndex];
            batch.Parents[lane] = parent;
            parent.Factors.CopyTo(values);
            if (index % 4 == 1 && pool.Leaders.Length >= 2)
            {
                int donor = (parentIndex + random.Next(1, pool.Leaders.Length)) % pool.Leaders.Length;
                batch.Donors[lane] = pool.Leaders[donor];
                batch.Operations[lane] = "crossover";
                int width = cyclic ? 3 * Width : Width;
                int groups = values.Length / width;
                int length = Math.Min(groups, random.Next(1, 4));
                int start = random.Next(groups - length + 1) * width;
                pool.Leaders[donor].Factors.AsSpan(start, length * width).CopyTo(values[start..]);
                pool.Crossovers++;
            }
            if (index > 0)
            {
                double noise = .0005 * (1 << ((index / 2) % 9));
                for (int i = 0; i < values.Length; i++)
                    values[i] += noise * (random.NextDouble() * 2 - 1);
                if (index % 4 == 2)
                    Rebuild(values, random, random.Next(2, 11));
            }
        }
        else if (cyclic)
        {
            for (int i = 0; i < values.Length; i++)
                values[i] = .9 * random.NextDouble() - .45;
        }
        else
        {
            for (int offset = 0; offset < values.Length; offset += 16)
            {
                int entries = random.Next(1, 5);
                for (int i = 0; i < entries; i++)
                {
                    int pos;
                    do
                        pos = offset + random.Next(16);
                    while (values[pos] != 0);
                    values[pos] = random.Next(2) == 0 ? -.5 : .5;
                }
            }
        }
        if (cyclic)
            CyclicSeed(values);
        pool.Starts++;
    }

    private static void RetainIslands(Batch batch, List<Candidate> candidates, Progress state)
    {
        int count = batch.Masks.Length, width = batch.IslandWidth;
        if (width == 0)
            return;
        void Retain(Island pool, int start, int size, int stride = 1)
        {
            pool.Visits++;
            bool restart = pool.Stale >= (stride == 1 ? 12 : 16);
            double previous = pool.Leaders.FirstOrDefault()?.Loss ?? double.PositiveInfinity;
            if (restart)
                pool.Restarts++;
            Candidate[] ordered = pool.Leaders.Take(restart ? (stride == 1 ? 1 : 0) : 4)
                .Concat(candidates.Where(c => c.Lane >= start && c.Lane < start + size && (c.Lane - start) % stride == 0))
                .OrderBy(c => c.Loss).DistinctBy(c => Fingerprint(c.Factors)).ToArray();
            pool.Stale = restart || ordered.Length > 0 && ordered[0].Loss < previous * .9999 ? 0 : pool.Stale + 1;
            List<Candidate> selected = ordered.Take(2).ToList();
            foreach (Candidate c in ordered.Skip(2))
            {
                if (selected.Count == 4)
                    break;
                double ratio = NormRatio(c.Factors);
                if (selected.All(x => Math.Abs(NormRatio(x.Factors) - ratio) > .05 * ratio))
                    selected.Add(c);
            }
            pool.Leaders = selected.Concat(ordered).Distinct().Take(4).OrderBy(c => c.Loss).ToArray();
        }
        Retain(state.Sparse, count - 2 * width, width);
        Retain(state.Cyclic, count - width, width);
        if (batch.MainCount > 24 && batch.Operations[8] == "independent")
        {
            Retain(state.Blocks, 8, batch.MainCount - 8, 32);
            Retain(state.Merged, 24, batch.MainCount - 24, 32);
        }
        if (batch.ColonyWidth > 0)
        {
            Retain(state.Dense, batch.MainCount, batch.ColonyWidth);
            Retain(state.Dyadic, batch.MainCount + batch.ColonyWidth, batch.ColonyWidth);
        }
    }

    private static bool ValidIsland(Island pool, int rank, int mode) =>
        pool.Starts >= 0 && pool.Crossovers >= 0 && pool.Crossovers <= pool.Starts && pool.Stale >= 0 &&
        pool.Restarts >= 0 && pool.Migrations >= 0 && pool.Migrations <= pool.Visits && pool.Leaders.Length <= 4 && pool.Leaders.All(c =>
            c.Mode == Modes[mode] && ValidCandidate(c, rank));
}
