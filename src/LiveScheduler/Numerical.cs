using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_discovery", EntryPoint = "polish_matched")]
    internal static unsafe partial int PolishMatched(double* data, double* stats, int rank, int count, int steps,
        int history, out float ms, double fraction);

    [LibraryImport("matrix_discovery", EntryPoint = "polish_constrained")]
    internal static unsafe partial int PolishConstrained(double* data, double* stats, int rank, int count, int steps,
        int history, out float ms, double* limits);

    sealed partial class LiveState
    {
        // Each tr(A B C) is unchanged by the three linked changes of
        // matrix bases and factor rescalings. Sort away product order.
        internal static double[] TraceProfile(double[] f)
        {
            var traces = new double[f.Length / Width];
            for (int t = 0; t < f.Length; t += Width)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 4; k++)
                            traces[t / Width] += f[t + 4 * i + j] * f[t + 16 + 4 * j + k] * f[t + 32 + 4 * k + i];
            Array.Sort(traces);
            return traces;
        }

        private static readonly Lazy<double[]> LabTraces = new(() =>
        {
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes("tools/Rank47/Lab/curve/trial-4096.json"));
            return TraceProfile(doc.RootElement.GetProperty("corrected").EnumerateArray().Select(v => v.GetDouble()).ToArray());
        });

        internal static bool LabProfile(Candidate c, double norm)
        {
            // Allow finite-norm improvements below the observed curve.
            // Norm times error alone would also demote unrelated families.
            if (c.Rank != 47 || norm < 50 || norm * Math.Sqrt(c.Loss) / 8 < 3)
                return false;
            var reference = LabTraces.Value;
            var profile = TraceProfile(c.Factors);
            double distance = 0;
            for (int i = 0; i < 47; i++)
                distance += Math.Pow(profile[i] - reference[i], 2);
            return distance <= 47 * .11 * .11;
        }

        internal double Remember(int slot, IEnumerable<Candidate> fresh, int engine = -1)
        {
            double improvement = 0;
            Candidate? winner = null;
            foreach (var c in fresh)
            {
                double ratio = NormRatio(c.Factors);
                if (!double.IsFinite(c.Loss) || !(ratio <= 4096))
                    continue;
                Portfolios[slot].RememberPoint(c);
                bool lab = slot == 0 && LabProfile(c, ratio);
                for (int i = 0; i < Caps.Length; i++)
                {
                    int k = Caps.Length * slot + i;
                    if (slot == 0 && !lab && ratio <= Caps[i] && c.Loss < (Alternate[i]?.Loss ?? double.MaxValue))
                    {
                        Alternate[i] = c;
                        AlternateRecords++;
                    }
                    if (ratio <= Caps[i] && c.Loss < (Leaders[k]?.Loss ?? double.MaxValue))
                    {
                        if (Leaders[k] is { } old && old.Loss > 0)
                        {
                            double gain = 1 - c.Loss / old.Loss;
                            if (engine >= 0 && gain >= 1e-6)
                                Allocation.TierRecords[engine]++;
                            if (lab)
                            {
                                LabRecords++;
                                gain *= .1;
                            }
                            if (gain > improvement)
                            {
                                improvement = gain;
                                winner = c;
                            }
                        }
                        Leaders[k] = c;
                        BoundedWins[slot]++;
                    }
                }
                if (c.Loss < RankBest[slot])
                {
                    RankBest[slot] = c.Loss;
                    Records[slot]++;
                }
            }
            if (winner != null)
                Allocation.Attribute(winner, engine, improvement);
            return improvement;
        }

        internal Candidate[] Parents(int slot, Candidate[] population)
        {
            List<Candidate> parents = new(Caps.Length);
            HashSet<ulong> fingerprints = [];

            if (slot == 0)
                foreach (var candidate in Alternate)
                    Add(candidate);
            int end = Math.Min((slot + 1) * Caps.Length, Leaders.Length);
            for (int i = slot * Caps.Length; i < end; i++)
                Add(Leaders[i]);
            foreach (var candidate in Portfolios[slot].Champions)
                Add(candidate);
            foreach (var candidate in Recent[slot])
                Add(candidate);
            Add(ExploreParents[slot]);
            Add(Released[slot]);

            // The quota counts eligible starts before deduplication.
            int remaining = 4;
            foreach (var candidate in population)
            {
                if (NormRatio(candidate.Factors) <= 4096)
                {
                    Add(candidate);
                    if (--remaining == 0)
                        break;
                }
            }
            return parents.ToArray();

            void Add(Candidate? candidate)
            {
                if (candidate == null)
                    return;
                // One donor can win several caps. Avoid hashing its factors
                // again, while still deduplicating equivalent checkpoint copies.
                foreach (var parent in parents)
                    if (ReferenceEquals(parent.Factors, candidate.Factors))
                        return;
                if (fingerprints.Add(Fingerprint(candidate.Factors)))
                    parents.Add(candidate);
            }
        }

        private static void Scatter(Span<double> f, Candidate? basis, Random random, double noise)
        {
            if (basis != null)
                basis.Factors.CopyTo(f);
            for (int j = 0; j < f.Length; j++)
                f[j] += noise * (random.NextDouble() - .5);
        }

        private double Generate(int slot, int round, int seed, Progress h, Candidate[] parents, List<Candidate> fresh)
        {
            const int count = 512;
            int rank = 47 - slot, n = rank * Width;
            var random = new Random(seed);
            Batch batch = Batch.Create(count, rank);
            var portfolio = Portfolios[slot];
            var diverse = portfolio.DiverseParent();
            for (int i = 0; i < count; i++)
            {
                var f = batch.Factors.AsSpan(i * n, n);
                Candidate? parent = i % 3 == 0 || parents.Length == 0 ? null : parents[random.Next(parents.Length)];
                // Reserve eight seeded starts without consuming random restarts.
                bool reserved = diverse != null && i % 60 == 59;
                if (reserved)
                    parent = diverse;
                while (true)
                {
                    f.Clear();
                    Scatter(f, parent, random, parent == null ? .6 : i % 2 == 0 ? .025 : .002);
                    ulong key = Fingerprint(f);
                    if (h.Index?.Insert(rank, key) ?? h.Tested.Add(key))
                    {
                        if (h.Index != null)
                            h.Archived++;
                        break;
                    }
                    h.ArchiveHits++;
                    parent = null;
                }
                batch.Parents[i] = parent;
                if (reserved && parent != null)
                    portfolio.Diversity.ParentUses++;
                batch.Families[i] = parent == null ? 1 : 4;
                batch.Operations[i] = "live ALS seed";
            }
            double ms = Solve(batch, rank, 96, 1e-7);
            h.LastBatch = count;
            h.Starts += count;
            h.Visits++;
            var endpoints = Enumerable.Range(0, count).Where(i => double.IsFinite(batch.Losses[i]) &&
                NormRatio(batch.Factors.AsSpan(i * n, n)) <= 4096).OrderBy(i => batch.Losses[i]).ToArray();
            Recent[slot] = endpoints.Take(4).Concat(endpoints.Where(i => i % 3 == 0).Take(4)).Distinct()
                .Select(i => Inspect(batch, i, rank, round)).ToArray();
            fresh.AddRange(Recent[slot]);
            return ms;
        }

        internal unsafe double Polish(int slot, int round, int seed, Candidate[] parents, List<Candidate> fresh)
        {
            const int count = 256;
            int rank = 47 - slot, n = rank * Width;
            var rng = new Random(seed);
            var data = new double[count * n];
            var stats = new double[count * 5];
            var initial = new double[count];
            var perturb = new[] { 0.0, .0001, .001, .01, .05 };
            for (int i = 0; i < count; i++)
            {
                var f = data.AsSpan(i * n, n);
                Candidate? basis = parents.Length == 0 ? null : parents[i % parents.Length];
                double noise = basis == null ? .6 : i < parents.Length ? 0 : perturb[rng.Next(1, perturb.Length)];
                Scatter(f, basis, rng, noise);
                if (NormRatio(f) > 4096 && basis != null)
                    basis.Factors.CopyTo(f);
                initial[i] = Loss(f);
            }
            double ms = 0;
            bool plain = Batches[4 + slot] % 6 == 5;
            fixed (double* a = data, b = stats)
            {
                foreach (double fraction in new[] { .01, .001 })
                {
                    int rc = PolishMatched(a, b, rank, count, 128, 1, out float elapsed, plain ? 0 : fraction);
                    if (rc != 0)
                        throw new InvalidOperationException($"CUDA L-BFGS error {rc}");
                    ms += elapsed;
                    for (int i = 0; i < count; i++)
                    {
                        double start = stats[5 * i], end = stats[5 * i + 1];
                        if (!double.IsFinite(start + end) || Math.Abs(start - initial[i]) > 1e-8 * (1 + initial[i]))
                            throw new InvalidDataException("L-BFGS initial loss mismatch");
                        initial[i] = end;
                    }
                    Retain();
                }
            }
            MeasureBranchPolish(slot, parents, initial, data, n);
            Polished[slot] += count;
            if (Batches[4 + slot] % 6 == 0)
                ms += PolishLowNorm(slot, round, seed, parents, fresh);
            PolishMs += ms;
            return ms;

            void Retain()
            {
                HashSet<int> winners = [];
                foreach (int cap in Caps)
                {
                    int best = -1;
                    for (int i = 0; i < count; i++)
                    {
                        if (best >= 0 && initial[i] >= initial[best])
                            continue;
                        if (NormRatio(data.AsSpan(i * n, n)) <= cap)
                            best = i;
                    }
                    if (best >= 0)
                        winners.Add(best);
                }
                foreach (int i in winners)
                {
                    Candidate? parent = parents.Length == 0 ? null : parents[i % parents.Length];
                    var result = Make(data.AsSpan(i * n, n).ToArray(), round, parent, "regularized GPU L-BFGS");
                    if (!double.IsFinite(result.Loss) || Math.Abs(result.Loss - initial[i]) > 1e-9 * (1 + initial[i]))
                        throw new InvalidDataException("L-BFGS replay mismatch");
                    if (result.Loss < (parent?.Loss ?? double.MaxValue))
                        Improvements[slot]++;
                    fresh.Add(result);
                }
            }
        }
    }
}
