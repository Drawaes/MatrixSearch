internal static partial class RankGpu
{
    internal static readonly int[] Shares = [40, 25, 15, 10, 10, 0];
    private static readonly string[] Tracks = ["47", "46", "43-45", "40-42", "structural", "compression"];
    // Preserve the archived 14-slot layout. Only the prefix gets new ordinary
    // portfolio work. Explicit rank lists remain available for experiments.
    internal const int OrdinaryFloor = 40, OrdinarySlots = 48 - OrdinaryFloor;
    internal static readonly int[] PortfolioRanks = Enumerable.Range(34, 14).Reverse().ToArray();
    private static readonly int[] CompressionRanks = [46, 45, 46, 44, 46, 43, 46, 42];

    private static object Summary(Progress state) => new
    {
        state.Injected,
        archived = state.Archived + state.Tested.Count,
        state.ArchiveHits,
        state.DownStarts,
        state.Exchanges,
        state.Arms,
        state.Correlated,
        state.MultiSeeds,
        state.MultiStarts,
        state.FractionStarts,
        state.Recoveries,
        state.DryBatches,
        state.TierCursor,
        state.YieldRate,
        state.Credit,
        state.Breakthroughs,
        state.WaveStarts,
        state.WaveWins,
        state.LongYield,
        state.Extensions,
        state.Escalations,
        state.ReconstructionTrials,
        research = ResearchSummary(state),
        orbitFits = OrbitFitSummary(state),
        orbitFields = OrbitFieldSummary(state),
        wave = state.PendingWave is Wave w ? new { w.Round, w.Gain, w.Remaining, w.Seed.Trace } : null,
        state.PeakAttempts,
        state.PeakConversions,
        state.Secondary,
        state.JacobianBatches,
        state.JacobianMs,
        state.Starts,
        state.Deletions,
        state.Reductions,
        state.Probes,
        state.LearnedMask,
        state.SymmetryScore,
        state.Gain,
        state.LastBatch,
        state.Rebuilds,
        state.Expansions,
        state.RepairStarts,
        state.Traps,
        state.TrappedAlternatives,
        state.Duplicates,
        state.Quartets,
        state.GradientStarts,
        state.RegularizedStarts,
        state.RationalStarts,
        state.Stale,
        state.ConsecutiveTraps,
        state.Stalled,
        state.Visits,
        state.CompressionBatches,
        state.Refined,
        state.Endpoints,
        state.RejectedEndpoints,
        state.WarmCount,
        state.WarmLoss,
        state.WarmBoundedLoss,
        state.WarmContinued,
        state.BoundedStarts,
        state.BoundedTraps,
        state.BoundedRepairs,
        state.BoundaryStarts,
        state.AugmentedStarts,
        state.NormStarts,
        state.WarmNormLoss,
        state.Tiers,
        state.ShearStarts,
        state.ShearReductions,
        sparse = state.Sparse.Report(),
        cyclic = state.Cyclic.Report(),
        state.Jacobian,
        dense = state.Dense.Report(),
        dyadic = state.Dyadic.Report(),
        fields = state.Fields.Select(f => new
        {
            prime = f.Modulus,
            f.Starts,
            errors = f.Best == null ? (int?)null : f.Errors,
            f.Matches,
            f.Lifts,
            f.HighestPower,
            f.JointTrials,
            f.JointWins,
            f.WarmErrors,
            f.PairMoves,
            f.PairEscapes,
            f.AlternateStarts,
            f.Blocks,
            f.BlockGain,
            repair = f.Repair.Report(),
            alternateErrors = f.Alternate == null ? (int?)null : f.AlternateErrors
        }),
        parents = state.Parents.Select(entry => new
        {
            entry.Seed.Rank,
            entry.Seed.Round,
            entry.Seed.Mode,
            entry.Seed.Loss,
            entry.ShrunkLoss,
            entry.ScreenLoss,
            entry.DeletedTerm,
            entry.ChildLoss,
            entry.CompactLoss
        })
    };

    internal sealed class Budget
    {
        public double[] Milliseconds { get; set; } = new double[Shares.Length];
        public long[] Batches { get; set; } = new long[Shares.Length];
        public double[] Targets { get; set; } = new double[Shares.Length];

        public void Restore(int rounds)
        {
            if (Milliseconds.Length == 5 && Batches.Length == 5)
            {
                Milliseconds = [.. Milliseconds, 0];
                Batches = [.. Batches, 0];
                Targets = (double[])Milliseconds.Clone();
            }
            if (Milliseconds.Length != Shares.Length || Batches.Length != Shares.Length || Targets.Length != Shares.Length ||
                Milliseconds.Any(value => !double.IsFinite(value) || value < 0) || Batches.Any(value => value < 0) ||
                Targets.Any(value => !double.IsFinite(value) || value < 0) || Batches.Sum() != rounds)
                throw new InvalidDataException("Invalid GPU schedule");
        }

        public int Pending(Progress[] history, int ceiling = 48)
        {
            for (int offset = 0; offset < CompressionRanks.Length; offset++)
            {
                int rank = CompressionRanks[(Batches[5] + offset) % CompressionRanks.Length];
                if (rank >= ceiling)
                    continue;
                int slot = 47 - rank;
                if (history[slot].Parents.Any(entry => entry.ChildLoss == null))
                    return slot;
            }
            return -1;
        }

        public static int[] Weights(Progress[] history, bool pending)
        {
            int[] weights = (int[])Shares.Clone();
            for (int slot = 0; slot < 2; slot++)
            {
                int shift = history[slot].Stalled ? 15 : pending ? 5 : 0;
                weights[slot] -= shift;
                weights[pending ? 5 : 4] += shift;
            }
            return weights;
        }

        public static int[] AdaptiveWeights(Progress[] history, bool pending)
        {
            int[] weights = [18, 13, 22, 10, 10, pending ? 10 : 0];
            double[] merits = [Merit(history[0]), Merit(history[1]),
                history[2..5].Max(Merit), history[5..].Max(Merit)];
            int[] offered = new int[4];
            int available = 100 - weights.Sum();
            for (int i = 0; i < available; i++)
            {
                int choice = Enumerable.Range(0, 4).MaxBy(j => merits[j] / (1 + offered[j]));
                offered[choice]++;
                weights[choice]++;
            }
            return weights;
        }

        public static double Merit(Progress h)
        {
            double baseMerit = 1 + Math.Min(4, Math.Sqrt(h.YieldRate * 1e6)) +
                Math.Min(2, Math.Sqrt(h.LongYield * 1e6));
            double groupGain = h.GroupLanes.Max(a => a.Yield / (1 + a.Dry / 8.0));
            double discount = h.DryRepairs >= 12 && h.DryBatches >= 12 ? .7 : 1;
            return discount * baseMerit * (h.Throttled ? .65 : 1) +
                Math.Min(1, Math.Sqrt(100 * groupGain)) + 7 * h.StructuralCredit;
        }

        public int AdaptiveSlot(int track, Progress[] history, int pending)
        {
            if (track is not (2 or 3))
                return Slot(track, pending);
            int start = track == 2 ? 2 : 5, end = track == 2 ? 5 : history.Length;
            int choice = start;
            double total = 0;
            for (int i = start; i < end; i++)
            {
                double weight = Merit(history[i]) * (i == 2 ? 1.75 : 1);
                history[i].Credit += weight;
                total += weight;
                if (history[i].Credit > history[choice].Credit)
                    choice = i;
            }
            history[choice].Credit -= total;
            return choice;
        }

        public int Next(int[] weights)
        {
            double total = Milliseconds.Sum();
            double estimate = total == 0 ? 1 : total / Batches.Sum();
            return Enumerable.Range(0, Shares.Length).Where(index => weights[index] > 0)
                .MaxBy(index => Targets[index] + estimate * weights[index] / 100 - Milliseconds[index]);
        }

        public void Record(int track, int[] weights, double elapsed)
        {
            Milliseconds[track] += elapsed;
            Batches[track]++;
            for (int index = 0; index < Shares.Length; index++)
                Targets[index] += elapsed * weights[index] / 100;
        }

        public int Slot(int track, int pending = -1) => track switch
        {
            0 or 1 => track,
            2 => 2 + (int)(Batches[track] % 3),
            3 => 5 + (int)(Batches[track] % (OrdinarySlots - 5)),
            4 => (int)(Batches[track] % 2),
            5 when pending >= 0 => pending,
            _ => throw new InvalidDataException("Invalid GPU budget track")
        };
    }

    private static double[]? MissingProducts(Candidate candidate, bool allLimits = false)
    {
        if (candidate.Loss < 1e-8 || candidate.Rank > 47 || candidate.Rank < (allLimits ? 42 : 46))
            return null;
        double[] residual = new double[4096];
        Loss(candidate.Factors, residual);
        var greedy = ExtractProducts(residual, candidate.Loss, 48 - candidate.Rank);
        if (greedy != null || candidate.Rank != 46)
            return greedy;
        var shape = Shape(candidate);
        return shape.Share > .999999 && shape.Products.Length == 2 * Width ? shape.Products : null;
    }

    private static double[]? ExtractProducts(double[] residual, double loss, int limit)
    {
        double[] repair = new double[limit * Width];
        for (int offset = 0; offset < repair.Length; offset += Width)
        {
            int pivot = 0;
            for (int index = 1; index < residual.Length; index++)
                if (Math.Abs(residual[index]) > Math.Abs(residual[pivot]))
                    pivot = index;
            double divisor = Math.Pow(Math.Abs(residual[pivot]), 2.0 / 3);
            if (divisor < 1e-12)
                return null;
            for (int index = 0; index < 16; index++)
            {
                repair[offset + index] = residual[(pivot & 255) | index << 8] / divisor;
                repair[offset + 16 + index] = residual[(pivot & 3855) | index << 4] / divisor;
                repair[offset + 32 + index] = residual[(pivot & 4080) | index] / divisor;
            }
            double remaining = 0;
            for (int index = 0; index < residual.Length; index++)
            {
                residual[index] -= repair[offset + index / 256] * repair[offset + 16 + index / 16 % 16] * repair[offset + 32 + index % 16];
                remaining += residual[index] * residual[index];
            }
            if (remaining < 1e-6 * loss)
                return repair[..(offset + Width)];
        }
        return null;
    }

    private static void Rebuild(Span<double> factors, Random random, int count)
    {
        int rank = factors.Length / Width;
        Span<int> positions = stackalloc int[rank];
        for (int term = 0; term < rank; term++)
            positions[term] = term;
        for (int term = 0; term < count; term++)
        {
            int chosen = random.Next(term, rank);
            int offset = positions[chosen] * Width;
            positions[chosen] = positions[term];
            for (int index = 0; index < Width; index++)
                factors[offset + index] = .9 * random.NextDouble() - .45;
        }
    }

    private static double Expand(Batch batch, Options options, int rank, int round, Progress progress, double[]? repair)
    {
        int[] lanes = Enumerable.Range(0, batch.Families.Length).Where(lane => batch.Lift[lane]).ToArray();
        if (lanes.Length == 0)
            return 0;
        int extra = repair?.Length / Width ?? (1 + round % 2);
        int temporary = rank + extra;
        Batch lifted = Batch.Create(lanes.Length, temporary);
        Random random = new(unchecked(options.Seed + rank * 65537 + round * 1013));
        for (int index = 0; index < lanes.Length; index++)
        {
            Span<double> values = lifted.Factors.AsSpan(index * temporary * Width, temporary * Width);
            batch.Factors.AsSpan(lanes[index] * rank * Width, rank * Width).CopyTo(values);
            Span<double> tail = values[(rank * Width)..];
            if (repair != null)
                repair.CopyTo(tail);
            else
                Rebuild(tail, random, extra);
            lifted.Policies[index] = 3;
        }
        double time = Solve(lifted, temporary, Math.Clamp(options.Sweeps / 4, 1, 64), options.Penalty);
        for (int index = 0; index < lanes.Length; index++)
        {
            ReadOnlySpan<double> values = lifted.Factors.AsSpan(index * temporary * Width, temporary * Width);
            Span<double> target = batch.Factors.AsSpan(lanes[index] * rank * Width, rank * Width);
            DeleteTerms(values[..(rank * Width)], target[..((rank - extra) * Width)], progress.Expansions++, true);
            values[(rank * Width)..].CopyTo(target[((rank - extra) * Width)..]);
            if (repair != null)
                progress.RepairStarts++;
        }
        return time;
    }

    internal static ulong Fingerprint(ReadOnlySpan<double> factors)
    {
        const ulong multiplier = 1099511628211;
        Span<ulong> hashes = stackalloc ulong[factors.Length / Width];
        for (int offset = 0; offset < factors.Length; offset += Width)
        {
            double carry = 1;
            ulong hash = 14695981039346656037;
            for (int leg = 0; leg < 3; leg++)
            {
                ReadOnlySpan<double> vector = factors.Slice(offset + leg * 16, 16);
                double peak = 0;
                foreach (double value in vector)
                    if (Math.Abs(value) > Math.Abs(peak))
                        peak = value;
                if (peak == 0)
                {
                    hash = 0;
                    break;
                }
                double scale = leg == 2 ? carry : 1 / peak;
                carry *= peak;
                foreach (double value in vector)
                    hash = unchecked((hash ^ (ulong)(long)Math.Round(value * scale * 1e8)) * multiplier);
            }
            hashes[offset / Width] = hash;
        }
        hashes.Sort();
        ulong result = 14695981039346656037;
        foreach (ulong hash in hashes)
            result = unchecked((result ^ hash) * multiplier);
        return result;
    }

    private static void Diversify(Batch batch, int rank, int round, Options options, Progress progress)
    {
        HashSet<ulong> seen = new(progress.Recent);
        Random random = new(unchecked(options.Seed + round * 433 + rank));
        List<ulong> added = [];
        for (int lane = 0; lane < batch.MainCount; lane++)
        {
            if (batch.Operations[lane] == "independent")
                continue;
            if (batch.Masks[lane] != 0 || !batch.Repeatable[lane] && batch.Arms[lane] == 0 &&
                batch.Families[lane] is 1 or 4 && lane % 8 is not (3 or 7))
                continue;
            Span<double> factors = batch.Factors.AsSpan(lane * rank * Width, rank * Width);
            ulong key = Fingerprint(factors);
            if (options.Explore)
                key ^= unchecked((ulong)batch.Policies[lane] * 0x9e3779b97f4a7c15UL);
            else
                key ^= (ulong)(batch.Policies[lane] & 496) << 55;
            bool archived = false;
            if (options.Explore && batch.Repeatable[lane])
            {
                if (progress.Index == null)
                    archived = !progress.Tested.Add(key);
                else if (progress.Index.Insert(rank, key))
                    progress.Archived++;
                else
                    archived = true;
            }
            if (archived)
                progress.ArchiveHits++;
            if (archived || !seen.Add(key))
            {
                if (batch.Operations[lane]?.StartsWith("curve-", StringComparison.Ordinal) == true)
                {
                    progress.Duplicates++;
                    int route = Array.FindIndex(progress.SeedRoutes, x => x.Name == batch.Operations[lane]);
                    bool fresh = false;
                    for (int attempt = 0; attempt < 3 && route is >= 0 and < 4 && progress.CurveArchive.Count > 0; attempt++)
                    {
                        progress.CurveRetry++;
                        SeedCurve(progress, batch, lane, factors, round, route, true);
                        key = Fingerprint(factors) ^ unchecked((ulong)batch.Policies[lane] * 0x9e3779b97f4a7c15UL);
                        if (!seen.Add(key))
                            continue;
                        if (!(progress.Index?.Insert(rank, key) ?? progress.Tested.Add(key)))
                        {
                            progress.ArchiveHits++;
                            continue;
                        }
                        if (progress.Index != null)
                            progress.Archived++;
                        added.Add(key);
                        fresh = true;
                        break;
                    }
                    if (fresh)
                        continue;
                    PerturbStart(factors, random, .003);
                    key = Fingerprint(factors) ^ unchecked((ulong)batch.Policies[lane] * 0x9e3779b97f4a7c15UL);
                    if (seen.Add(key) && (progress.Index?.Insert(rank, key) ?? progress.Tested.Add(key)))
                    {
                        if (progress.Index != null)
                            progress.Archived++;
                        added.Add(key);
                        continue;
                    }
                    progress.CurveFallback++;
                }
                Rebuild(factors, random, random.Next(13, 33));
                batch.Families[lane] = 4;
                batch.Arms[lane] = 0;
                batch.Operations[lane] = batch.Operations[lane] == "bound-pool" ? "bound-rebuild" : "duplicate-rebuild";
                progress.Duplicates++;
                progress.Rebuilds++;
            }
            else
                added.Add(key);
        }
        progress.Recent = progress.Recent.Concat(added).TakeLast(2048).ToArray();
    }
}
