internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        internal const int LowTiers = 4, LowCount = 188, LowStages = 4, LowSteps = 64;
        // Keep one challenger per cap while the worker runs. A path from a
        // higher cap may need several more solves to overtake the incumbent.
        internal readonly Candidate?[] lowPaths = new Candidate?[2 * LowTiers];

        // Perturb selected legs along their spheres. In particular, a restart
        // at a tight limit need not shrink all the products to make room.
        private static void RotateLegs(Span<double> factors, Random rng, double angle)
        {
            Span<double> d = stackalloc double[16];
            for (int offset = 0; offset < factors.Length; offset += 16)
            {
                if (rng.Next(4) != 0)
                    continue;
                var x = factors.Slice(offset, 16);
                double xx = 0, xd = 0;
                for (int j = 0; j < 16; j++)
                {
                    d[j] = rng.NextDouble() - .5;
                    xx += x[j] * x[j];
                    xd += x[j] * d[j];
                }
                if (!(xx > 0))
                    continue;
                double dd = 0;
                for (int j = 0; j < 16; j++)
                {
                    d[j] -= x[j] * (xd / xx);
                    dd += d[j] * d[j];
                }
                if (!(dd > 0))
                    continue;
                double scale = angle * Math.Sqrt(xx / dd), length = Math.Sqrt(1 + angle * angle);
                for (int j = 0; j < 16; j++)
                    x[j] = (x[j] + scale * d[j]) / length;
            }
        }

        internal sealed class LowBatch(int rank)
        {
            // Every fourth group uses prediction, with one vector per tier.
            private readonly double[] previous = new double[LowCount / (4 * LowTiers) * LowTiers * rank * Width];
            internal readonly double[] Data = new double[LowCount * rank * Width], Stats = new double[LowCount * 5];
            internal readonly double[] Start = new double[LowCount], Limits = new double[LowCount];
            internal readonly Candidate?[] Donors = new Candidate?[LowCount];
            internal readonly bool[] FromHigher = new bool[LowCount];
            internal Span<double> Lane(int i) => Data.AsSpan(i * rank * Width, rank * Width);

            internal void PrepareStage(int stage)
            {
                // Restart L-BFGS after each change of the feasible set. Direct
                // starts stay under the final limit for the entire solve.
                for (int i = 0; i < LowCount; i++)
                {
                    int target = Caps[i % LowTiers];
                    Limits[i] = stage == LowStages ? target :
                        target * Math.Pow(Start[i] / target, (LowStages - stage) / (double)LowStages);
                    // On half the descending paths use a secant predictor
                    // at equal log-cap spacing. CUDA retracts the prediction
                    // to the next feasible set before evaluating its loss.
                    int sample = i / LowTiers;
                    if (Start[i] <= target || sample % 4 != 3)
                        continue;
                    var x = Lane(i);
                    var old = previous.AsSpan((sample / 4 * LowTiers + i % LowTiers) * x.Length, x.Length);
                    for (int j = 0; j < x.Length; j++)
                    {
                        double current = x[j];
                        if (stage > 1)
                            x[j] += current - old[j];
                        old[j] = current;
                    }
                }
            }

            internal unsafe double Step(int stage)
            {
                fixed (double* x = Data, s = Stats, c = Limits)
                {
                    int rc = PolishConstrained(x, s, rank, LowCount, LowSteps, 1, out float elapsed, c);
                    if (rc != 0)
                        throw new InvalidOperationException($"CUDA constrained L-BFGS error {rc}");
                    for (int i = 0; i < LowCount; i++)
                    {
                        double first = Stats[5 * i], last = Stats[5 * i + 1];
                        if (!(double.IsFinite(first) && last >= 0 && last <= first && NormRatio(Lane(i)) <= Limits[i]))
                            throw new InvalidDataException($"Infeasible constrained polish at stage {stage}, lane {i}");
                    }
                    return elapsed;
                }
            }
        }

        internal LowBatch LowStarts(int slot, int seed, Candidate[] parents)
        {
            var batch = new LowBatch(47 - slot);
            var rng = new Random(seed ^ 0x10b0ad);
            Dictionary<(double[] Factors, int Sweeps), double[]> frames = [];
            int first = slot * Caps.Length;
            ReadOnlySpan<double> angles = [.00001, .0001, .001, .005, .02];
            for (int i = 0; i < LowCount; i++)
            {
                int tier = i % LowTiers, sample = i / LowTiers;
                bool continuation = (sample & 1) != 0;
                var current = Leaders[first + tier];
                var higher = Leaders[first + tier + 1];
                var path = sample >= 6 && sample % 4 == 2 ? lowPaths[slot * LowTiers + tier] : null;
                var donor = path ?? (continuation ? higher : current) ?? current ?? higher ??
                    (parents.Length > 0 ? parents[i % parents.Length] : null);
                if (slot == 0 && sample % 4 == 3)
                    donor = Alternate[tier];
                batch.Donors[i] = donor;
                Span<double> x = batch.Lane(i);
                bool unchanged = sample < 2 || (sample == 6 && path != null);
                if (donor == null)
                    Scatter(x, null, rng, .6);
                else if (unchanged)
                    donor.Factors.CopyTo(x);
                else
                {
                    // Reuse the same balanced factors across angular restarts.
                    // Zero sweeps balances individual products only.
                    int sweeps = sample % 8 < 4 ? 0 : 2;
                    if (!frames.TryGetValue((donor.Factors, sweeps), out var balanced))
                    {
                        balanced = (double[])donor.Factors.Clone();
                        if (!RankGaugeFit.Balance(balanced, sweeps))
                            balanced = donor.Factors;
                        frames.Add((donor.Factors, sweeps), balanced);
                    }
                    balanced.CopyTo(x);
                }
                if (sample >= 6 && !unchanged)
                    RotateLegs(x, rng, angles[(sample / 2 - 3) % angles.Length]);
                batch.Start[i] = continuation ? Math.Clamp(NormRatio(x), Caps[tier], Caps[tier + 1]) : Caps[tier];
                batch.FromHigher[i] = path != null || batch.Start[i] > Caps[tier];
            }
            return batch;
        }

        private double PolishLowNorm(int slot, int round, int seed, Candidate[] parents, List<Candidate> fresh)
        {
            var batch = LowStarts(slot, seed, parents);
            double elapsed = 0;
            for (int stage = 1; stage <= LowStages; stage++)
            {
                batch.PrepareStage(stage);
                elapsed += batch.Step(stage);
            }
            Polished[slot] += LowCount;

            int[] best = new int[LowTiers], paths = new int[LowTiers];
            Array.Fill(best, -1);
            Array.Fill(paths, -1);
            for (int i = 0; i < LowCount; i++)
            {
                double norm = NormRatio(batch.Lane(i));
                int own = i % LowTiers, prior = paths[own];
                if (batch.FromHigher[i] && (prior < 0 || batch.Stats[5 * i + 1] < batch.Stats[5 * prior + 1]))
                    paths[own] = i;
                for (int tier = 0; tier < LowTiers; tier++)
                {
                    int old = best[tier];
                    if (norm <= Caps[tier] && (old < 0 || batch.Stats[5 * i + 1] < batch.Stats[5 * old + 1]))
                        best[tier] = i;
                }
            }
            foreach (int i in best.Concat(paths).Where(i => i >= 0).Distinct())
            {
                var donor = batch.Donors[i];
                string operation = batch.FromHigher[i] ? "GPU norm continuation" : "GPU constrained L-BFGS";
                var result = Make(batch.Lane(i).ToArray(), round, donor, operation);
                if (!double.IsFinite(result.Loss) || Math.Abs(result.Loss - batch.Stats[5 * i + 1]) > 1e-9 * (1 + result.Loss))
                    throw new InvalidDataException("Constrained L-BFGS replay mismatch");
                if (result.Trace is { } trace)
                    result = result with { Trace = trace with { Engines = trace.Engines | (1 << 2) } };
                int k = slot * LowTiers + i % LowTiers;
                if (paths[i % LowTiers] == i && result.Loss < (lowPaths[k]?.Loss ?? double.MaxValue))
                    lowPaths[k] = result;
                if (!best.Contains(i))
                    continue;
                if (result.Loss < (donor?.Loss ?? double.MaxValue))
                    Improvements[slot]++;
                fresh.Add(result);
            }
            return elapsed;
        }
    }
}
