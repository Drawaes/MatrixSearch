using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_scaled", EntryPoint = "scaled_repair")]
    internal static unsafe partial int ScaledRepair(sbyte* data, int* result, int rank, int count, int q, int sweeps, int seed, out float ms);

    [LibraryImport("matrix_scaled", EntryPoint = "scaled_population")]
    internal static unsafe partial int ScaledPopulation(sbyte* data, int* plan, int* result, int rank, int count,
        int templates, int cuts, int q, int sweeps, int seed, out float ms);

    [LibraryImport("matrix_scaled", EntryPoint = "scaled_population_coupled")]
    internal static unsafe partial int ScaledPopulationCoupled(sbyte* data, int* plan, int* result, int rank, int count,
        int templates, int cuts, int q, int sweeps, int seed, out float ms, int coupled);

    // Work with integral factors of q*T. Never pass a zero-target identity
    // to the ordinary binary quotient or unscaled Hensel lifter.
    internal sealed partial class LiveScaled
    {
        public sealed class Lane
        {
            public long Trials { get; set; }
            public int Best { get; set; } = 4097;
            public long Improvements { get; set; }
            public long Liftable { get; set; }
            public long Digits { get; set; }
            public long Deletions { get; set; }
            public long SquareStarts { get; set; }
            public int DeletionBest { get; set; } = 4097;
            public int[]? Parent { get; set; }
            public List<Elite> Deleted { get; set; } = [];
            public List<Elite> Depths { get; set; } = [];
            public List<Obstruction> Failed { get; set; } = [];
            public List<Obstruction> DeepFailed { get; set; } = [];
            public List<Node> Pending { get; set; } = [];
            public long DepthAdmissions { get; set; }
            public long PrecisionStarts { get; set; }
            public long Redistributed { get; set; }
            public long Guided { get; set; }
            public long GuidedRepairs { get; set; }
            public long Retries { get; set; }
            public long RetryWins { get; set; }
            public long MultiFailures { get; set; }
            public long MultiCleared { get; set; }
            public long MultiLifts { get; set; }
            public long CompleteRepairs { get; set; }
            public long TwoDigitBlocks { get; set; }
            public long FrontierAttempts { get; set; }
            public long QAttempts { get; set; }
            public long QLifts { get; set; }
            public long QRetryLifts { get; set; }
            public long FeedbackRounds { get; set; }
            public long FeedbackRows { get; set; }
            public long FeedbackLifts { get; set; }
            public long FeedbackLimit { get; set; }
            public long[] AxisAttempts { get; set; } = new long[3];
            public long[] AxisLifts { get; set; } = new long[3];
            public long Breakthroughs { get; set; }
            public long RetryBreakthroughs { get; set; }
            public int ProgressVisits { get; set; }
            public int FrontierBest { get; set; } = 4097;
            public long FrontierRecords { get; set; }
            public long Reused { get; set; }
            public long Admissions { get; set; }
            public long Coordinated { get; set; }
            public long CoupledAttempts { get; set; }
            public long CoupledTemplates { get; set; }
            public long CoupledReadbacks { get; set; }
            public long CoupledDeviceGains { get; set; }
            public int SeedImports { get; set; }
            public long WitnessSelections { get; set; }
            public long DeepTrials { get; set; }
            public long DeepCleared { get; set; }
            public long FiberCleared { get; set; }
            public long DeepFiberCleared { get; set; }
            public long DeepRelifts { get; set; }
            public int ReopenImports { get; set; }
            public int ReopenHits { get; set; }
            public int ReopenBest { get; set; } = 4097;
            public int SeedWindows { get; set; }
            public int SeedBest { get; set; } = 4097;
            public long CoupledGains { get; set; }
            public long DigitRepairs { get; set; }
            public long Obstructions { get; set; }
            public long Branches { get; set; }
            public int HighestModulus { get; set; }
            public long Turns { get; set; }
            public long Templates { get; set; }
            public long Replayed { get; set; }
        }
        public Lane[] Lanes { get; set; } = Enumerable.Range(0, 6).Select(_ => new Lane()).ToArray();
        public object Summary() => Lanes.Select((l, i) => new
        {
            rank = 47 - i / 3,
            q = 2 << (i % 3),
            l.Trials,
            l.Best,
            l.Deletions,
            l.DeletionBest,
            l.Improvements,
            l.Liftable,
            l.Digits,
            retained = l.Deleted.Count,
            retainedBest = l.Deleted.Count == 0 ? (int?)null : l.Deleted[0].Errors,
            pending = l.Pending.Count,
            l.Reused,
            l.Admissions,
            l.Coordinated,
            l.DigitRepairs,
            l.Obstructions,
            l.CoupledAttempts,
            l.CoupledTemplates,
            l.CoupledGains,
            l.CoupledReadbacks,
            l.CoupledDeviceGains,
            l.WitnessSelections,
            l.DeepTrials,
            l.DeepCleared,
            l.FiberCleared,
            l.DeepFiberCleared,
            l.DeepRelifts,
            l.ReopenImports,
            l.ReopenHits,
            reopenBest = l.ReopenBest == 4097 ? (int?)null : l.ReopenBest,
            l.SeedImports,
            l.SeedWindows,
            seedBest = l.SeedBest == 4097 ? (int?)null : l.SeedBest,
            l.Branches,
            l.HighestModulus,
            l.Turns,
            l.Templates,
            l.Replayed,
            l.SquareStarts,
            l.DepthAdmissions,
            l.PrecisionStarts,
            l.Redistributed,
            l.Guided,
            l.GuidedRepairs,
            l.Retries,
            l.RetryWins,
            l.MultiFailures,
            l.MultiCleared,
            l.MultiLifts,
            l.CompleteRepairs,
            l.TwoDigitBlocks,
            l.FrontierAttempts,
            l.Breakthroughs,
            l.RetryBreakthroughs,
            l.ProgressVisits,
            l.FrontierRecords,
            l.QAttempts,
            l.QLifts,
            l.QRetryLifts,
            l.FeedbackRounds,
            l.FeedbackRows,
            l.FeedbackLifts,
            l.FeedbackLimit,
            l.AxisAttempts,
            l.AxisLifts,
            frontierBest = l.FrontierBest == 4097 ? (int?)null : l.FrontierBest,
            frontierSignatures = FrontierSignatures(l, 2 << (i % 3)),
            deepWitnesses = l.DeepFailed.Count,
            witnesses = l.Failed.Select(w => new { w.Modulus, rows = w.Rows.Length, certificates = 1 + w.Additional.Length }),
            depths = l.Depths.GroupBy(e => e.Modulus).Select(g => new
            {
                modulus = g.Key,
                count = g.Count(),
                fail4 = g.First().Precision >> 26,
                fail8 = i % 3 == 0 ? (long?)null : (g.First().Precision >> 13) & 8191,
                fail2q = g.First().Errors
            })
        });

        // Each pair or triple cancels over Z. Mix the three directions,
        // sharing one fibre of T and drawing from its four entries.
        internal static void Start(Span<sbyte> data, int rank, Random rng)
        {
            data.Clear();
            for (int t = 0; t < rank;)
            {
                int count = rank - t == 3 ? 3 : 2;
                int axis = rng.Next(3), a = rng.Next(4), b = rng.Next(4), c = rng.Next(4);
                int other = (c + rng.Next(1, 4)) % 4;
                int u = 48 * t + 16 * axis, v = 48 * t + 16 * ((axis + 1) % 3), w = 48 * t + 16 * ((axis + 2) % 3);
                data[u + 4 * a + b] = 1;
                data[v + 4 * b + c] = 1;
                data[w + 4 * c + a] = 1;
                if (rng.Next(3) == 0)
                    data[v + 4 * b + other] = (sbyte)(rng.Next(2) * 2 - 1);
                if (rng.Next(3) == 0)
                    data[w + 4 * other + a] = (sbyte)(rng.Next(2) * 2 - 1);
                if (rng.Next(3) == 0)
                    data[u + 4 * ((a + 1) % 4) + b] = 1;
                for (int j = 1; j < count; j++)
                    data.Slice(t * 48, 48).CopyTo(data.Slice((t + j) * 48));
                if (count == 3)
                {
                    data.Slice(u + 48, 16).Clear();
                    data[u + 48 + 4 * a + (b + 1) % 4] = 1;
                    data[u + 96 + 4 * a + (b + 1) % 4] = 1;
                }
                for (int k = 0; k < 16; k++)
                    data[u + 48 * (count - 1) + k] *= -1;
                t += count;
            }
        }

        internal static int[] Residual(int[] x, int q, int m)
        {
            var r = FieldResidual(x, m);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        int h = (4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i;
                        r[h] = Mod(r[h] + q - 1, m);
                    }
            return r;
        }

        private sealed record LiftSeed(sbyte[] X, int[] Even);
        private readonly List<LiftSeed>[] bank = [[], [], []];
        private readonly LiftSeed?[] square = new LiftSeed?[3];
        private int sourceCursor;

        // Normalize the three legs separately in Z/(2q). Scale has
        // valuation four. A term can have an even weight even when
        // none of the factors is integral in its original gauge.
        private static LiftSeed? Normalize(int[] raw, int q)
        {
            int m = 2 * q, odd = Scale / 16, inv = 1;
            while ((odd * inv) % m != 1)
                inv += 2;
            int[] y = new int[raw.Length];
            List<int> even = [];
            for (int t = 0; t < raw.Length; t += 48)
            {
                int power = System.Numerics.BitOperations.Log2((uint)q) - 12;
                for (int j = t; j < t + 48; j += 16)
                {
                    int v = 32;
                    for (int k = j; k < j + 16; k++)
                        v = Math.Min(v, System.Numerics.BitOperations.TrailingZeroCount((uint)raw[k]));
                    if (v == 32)
                        return null;
                    for (int k = j; k < j + 16; k++)
                        y[k] = Mod((long)(raw[k] >> v) * inv, m);
                    power += v;
                }
                if (power < 0 || (1 << Math.Min(power, 16)) >= m)
                    return null;
                if (power > 0)
                    even.Add(t / 48);
                for (int j = t + 32; j < t + 48; j++)
                    y[j] = Mod(y[j] << power, m);
            }
            if (even.Count < 2 || even.Count == 48)
                return null;
            if (Residual(y, q, m).Any(v => v != 0))
                throw new InvalidDataException("Scaled family normalization");
            return new(Array.ConvertAll(y, v => (sbyte)(v >= q ? v - m : v)), even.ToArray());
        }

        private void AddFamily()
        {
            if (sourceCursor >= LaurentParameters.Length + 1)
                return;
            var (a, b) = sourceCursor == 0 ? (1, 1) : LaurentParameters[sourceCursor - 1];
            sourceCursor++;
            var point = LaurentPoint(a, b);
            for (int i = 0; i < 3; i++)
                if (Normalize(point, 2 << i) is { } s)
                    bank[i].Add(s);
        }

        // Until a compatible Laurent specialization exists, delete from
        // the exact integral 49-product square, with the weight on W.
        private static LiftSeed Square(int q)
        {
            var x = BorderSubsets.TensorSquare(2 * q);
            for (int i = 0; i < x.Length; i++)
            {
                if (i % 48 >= 32)
                    x[i] = x[i] * q % (2 * q);
                if (x[i] >= q)
                    x[i] -= 2 * q;
            }
            if (Residual(x, q, 2 * q).Any(v => v != 0))
                throw new InvalidDataException("Scaled square");
            return new(Array.ConvertAll(x, v => (sbyte)v), Enumerable.Range(0, 49).ToArray());
        }

        private static void Delete(Span<sbyte> f, int rank, LiftSeed s, Random rng)
        {
            int size = s.X.Length / 48;
            ulong removed = 0;
            for (int j = 0; j < size - rank; j++)
            {
                ulong bit;
                do
                    bit = 1UL << s.Even[rng.Next(s.Even.Length)];
                while ((removed & bit) != 0);
                removed |= bit;
            }
            int dst = 0;
            for (int t = 0; t < size; t++)
            {
                if ((removed & (1UL << t)) != 0)
                    continue;
                s.X.AsSpan(t * 48, 48).CopyTo(f[dst..]);
                dst += 48;
            }
        }

        public unsafe (double Ms, int[]? Proof, double Reward) Step(int slot, long visit, int seed, int count = 1024)
        {
            if ((uint)slot > 1 || visit < 0 || seed < 0 || count is < 1 or > 4096)
                throw new ArgumentOutOfRangeException();
            int idx = SelectIndex(slot, visit), q = 2 << idx, rank = 47 - slot;
            Lane lane = Lanes[slot * 3 + idx];
            if (rank == 47 && q >= 4)
                ImportLift(lane, q);
            var batch = Prepare(lane, rank, idx, count, seed);
            float ms;
            fixed (sbyte* x = batch.Data)
            fixed (int* p = batch.Plan, s = batch.Scores)
            {
                int rc = ScaledPopulationCoupled(x, p, s, rank, count, batch.Templates, batch.Cuts, q, 3, seed, out ms, batch.CoupledIndex);
                if (rc != 0)
                    throw new InvalidOperationException($"Scaled CUDA error {rc}");
            }
            var (proof, reward) = Collect(lane, rank, q, batch, seed);
            return (ms, proof, reward);
        }
    }
}
