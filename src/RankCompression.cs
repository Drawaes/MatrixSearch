using System.Text.Json;

internal static partial class RankGpu
{
    private const int ParentLimit = 8;
    private const int CompressionMode = 7;
    private const double Near = 1e-4;

    internal sealed record Parent(Candidate Seed)
    {
        public double[]? ShrunkFactors { get; set; }
        public double? ShrunkLoss { get; set; }
        public double? ScreenLoss { get; set; }
        public double? ChildLoss { get; set; }
        public double? CompactLoss { get; set; }
        public int? DeletedTerm { get; set; }
    }

    private static Candidate[] ProvenParents(Progress progress)
    {
        return progress.Parents.Where(entry => entry.ShrunkFactors != null && entry.ChildLoss.HasValue)
            .OrderBy(entry => entry.ChildLoss).Take(2).Select(entry => Link(entry.Seed with
            {
                Factors = entry.ShrunkFactors!,
                Loss = entry.ShrunkLoss!.Value,
                Mask = 0,
                Sweep = 4096,
                Policy = 0
            }, entry.Seed, "shrink")).ToArray();
    }

    private static bool ValidParent(Parent entry, int rank)
    {
        if (rank is < 42 or > 46 || !ValidCandidate(entry.Seed, rank + 1) || entry.ChildLoss < 0)
            return false;
        if (entry.ShrunkFactors == null)
            return true;
        return entry.ChildLoss.HasValue && entry.ShrunkLoss.HasValue &&
            ValidCandidate(entry.Seed with { Factors = entry.ShrunkFactors, Loss = entry.ShrunkLoss.Value, Trace = null }, rank + 1);
    }

    private static double CompactScore(ReadOnlySpan<double> factors, double loss)
    {
        double squared = 0;
        for (int offset = 0; offset < factors.Length; offset += Width)
        {
            double product = 1;
            for (int leg = offset; leg < offset + Width; leg += 16)
            {
                double norm = 0;
                foreach (double value in factors.Slice(leg, 16))
                    norm += value * value;
                product *= norm;
            }
            squared += product;
        }
        return loss + 1e-6 * squared;
    }

    private static bool FitsScale(ReadOnlySpan<double> factors)
    {
        for (int offset = 0; offset < factors.Length; offset += Width)
        {
            double product = PeakProduct(factors.Slice(offset, Width));
            if (!(product > 0 && product <= 64))
                return false;
        }
        return true;
    }

    internal static bool ValidCandidate(Candidate item, int rank) =>
        item.Rank == rank && Modes.Contains(item.Mode) && item.Factors.Length == Width * rank &&
        double.IsFinite(item.Loss) && item.Loss >= 0 && Math.Abs(Loss(item.Factors) - item.Loss) <= 1e-9 * Math.Max(1, item.Loss) &&
        ValidTrace(item);

    // Imports need the elite coefficients and a small part of each rank's history.
    // Skip the live scheduler and worker populations while reading the source stream.
    private sealed class SeedHistory
    {
        public HashSet<ulong> Tested { get; init; } = [];
        public FieldState[] Fields { get; init; } = CreateFieldStates();
    }

    private sealed class SeedFile
    {
        public required Candidate?[][] Elites { get; init; }
        public Options? Options { get; init; }
        public SeedHistory[]? History { get; init; }
        public ArchiveMark? Archive { get; init; }
    }

    private static SeedFile ReadSeedFile(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
        SeedFile? source = JsonSerializer.Deserialize<SeedFile>(stream);
        if (source?.Elites == null || source.Elites.Any(group => group == null))
            throw new InvalidDataException("Missing checkpoint population");
        return source;
    }

    private static Candidate[][] ImportWarmStarts(IReadOnlyList<string> paths, int[] ranks, Progress[] history, bool explore,
        int sweeps = 0, double penalty = 0)
    {
        List<Candidate>[] pools = ranks.Select(_ => new List<Candidate>()).ToArray();
        foreach (string path in paths)
        {
            SeedFile source = ReadSeedFile(path);
            bool matched = false;
            foreach (Candidate item in source.Elites.SelectMany(group => group.OfType<Candidate>()))
            {
                int slot = Array.IndexOf(ranks, item.Rank);
                if (slot < 0)
                    continue;
                if (!ValidCandidate(item, ranks[slot]))
                    throw new InvalidDataException("Invalid warm-start coefficients");
                pools[slot].Add(item with { Round = -1 });
                matched = true;
            }
            if (!matched)
                throw new ArgumentException("Warm-start checkpoint has no matching rank");
            if (!explore || source.History == null)
                continue;
            if (source.Options?.Ranks == null || source.History.Length != source.Options.Ranks.Length ||
                source.History.Any(entry => entry?.Fields == null || entry.Tested == null))
                throw new InvalidDataException("Invalid warm-start history");
            for (int i = 0; i < source.History.Length; i++)
            {
                int slot = Array.IndexOf(ranks, source.Options.Ranks[i]);
                if (slot < 0 || ranks[slot] == 48)
                    continue;
                if (source.Options.Sweeps == sweeps && source.Options.Penalty == penalty)
                {
                    history[slot].Tested.UnionWith(source.History[i].Tested);
                    if (source.Archive != null)
                        history[slot].Imports.Add((Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!,
                            StartIndex.FileName), source.Archive));
                }
                FieldState[] fields = source.History[i].Fields;
                if (!ValidFields(fields, ranks[slot]))
                    throw new InvalidDataException("Invalid warm-start modular population");
                foreach (var (saved, target) in fields.Zip(history[slot].Fields))
                {
                    if (saved.Best == null)
                        continue;
                    KeepField(target, saved.Best, saved.Errors);
                    if (saved.Alternate != null)
                        KeepField(target, saved.Alternate, saved.AlternateErrors);
                    target.WarmErrors = target.Errors;
                }
            }
        }
        Candidate[][] populations = ranks.Select(_ => Array.Empty<Candidate>()).ToArray();
        for (int slot = 0; slot < ranks.Length; slot++)
        {
            if (pools[slot].Count == 0)
                continue;
            Candidate[] retained = populations[slot] = SelectPopulation(pools[slot]);
            Progress state = history[slot];
            state.WarmCount = retained.Length;
            state.WarmLoss = retained[0].Loss;
            state.WarmBoundedLoss = retained.FirstOrDefault(item => FitsScale(item.Factors))?.Loss;
            state.WarmNormLoss = NormLeaders(retained).Select(item => item?.Loss).ToArray();
            (state.LearnedMask, state.SymmetryScore, state.PairOrder) = InferSymmetry(retained[0].Factors);
        }
        return populations;
    }

    private static void ImportParents(string path, int[] ranks, Progress[] history)
    {
        SeedFile source = ReadSeedFile(path);
        bool matched = false;
        foreach (Candidate?[] group in source.Elites)
        {
            Candidate? seed = group.OfType<Candidate>().MinBy(item => item.Loss);
            if (seed == null || seed.Rank is < 43 or > 47)
                continue;
            int slot = Array.IndexOf(ranks, seed.Rank - 1);
            if (slot < 0)
                continue;
            if (!ValidCandidate(seed, seed.Rank))
                throw new InvalidDataException("Invalid parent coefficients");
            if (history[slot].Parents.Count >= ParentLimit)
                throw new ArgumentException("At most eight parent snapshots per target rank");
            Remember(history[slot], seed);
            matched = true;
        }
        if (!matched)
            throw new ArgumentException("Parent checkpoint needs a candidate one rank above a selected target in 42–46");
    }

    private static void Remember(Progress progress, Candidate seed)
    {
        List<Parent> parents = progress.Parents;
        ulong key = Fingerprint(seed.Factors);
        if (parents.Any(entry => Fingerprint(entry.Seed.Factors) == key))
            return;
        if (parents.Count >= ParentLimit)
        {
            Parent[] proven = parents.Where(entry => entry.ChildLoss.HasValue).OrderBy(entry => entry.ChildLoss).Take(2).ToArray();
            Parent? replace = parents.FirstOrDefault(entry => entry.ChildLoss.HasValue && !proven.Contains(entry));
            if (replace == null)
                return;
            parents.Remove(replace);
        }
        parents.Add(new(seed));
    }

    private static void Capture(Options settings, Progress[] history, int slot, Candidate[] survivors)
    {
        int target = settings.Ranks[slot] - 1;
        if (target is < 42 or > 46)
            return;
        int child = Array.IndexOf(settings.Ranks, target);
        if (child < 0)
            return;
        Progress archive = history[child];
        Candidate best = survivors[0];
        Candidate? previous = archive.Parents.LastOrDefault()?.Seed;
        if (previous == null || history[slot].Visits % 32 == 0 || best.Loss < previous.Loss * .90)
            Remember(archive, best);
        if (history[slot].Visits % 64 == 0)
            Remember(archive, survivors.MinBy(item => CompactScore(item.Factors, item.Loss))!);
    }

    private static List<Candidate> InspectBatch(Batch batch, Batch endpoint, int rank, int round, Progress state)
    {
        int count = batch.Masks.Length;
        int invalid = Array.FindIndex(batch.Losses, loss => !double.IsFinite(loss));
        if (invalid >= 0)
            throw new InvalidOperationException($"Nonfinite solver output rank {rank} lane {invalid} mode {Modes[batch.Families[invalid]]} policy {batch.Policies[invalid]} best {batch.Losses[invalid]} at {batch.Steps[invalid]} endpoint {endpoint.Losses[invalid]}");
        if (!endpoint.Losses.Any(double.IsFinite))
            throw new InvalidOperationException("All solver endpoints failed");
        int[] counts = new int[Modes.Length + 6];
        List<Candidate> results = [];
        foreach (int lane in Enumerable.Range(0, count).OrderBy(index => batch.Losses[index]))
        {
            int bucket = lane < batch.MainCount ? batch.Families[lane] :
                lane < count - 2 * batch.IslandWidth ? Modes.Length + 2 + (lane - batch.MainCount) / batch.ColonyWidth :
                lane < count - batch.IslandWidth ? Modes.Length : Modes.Length + 1;
            if (batch.Operations[lane] == "independent")
                bucket = Modes.Length + 4 + (lane / 16 % 2);
            if (++counts[bucket] <= 4 || batch.Losses[lane] <= Near)
                results.Add(Inspect(batch, lane, rank, round));
        }

        List<(int Lane, double Score)> compact = [];
        List<int> bounded = [];
        List<(int Lane, double Ratio)> eligible = [];
        for (int lane = 0; lane < count; lane++)
        {
            // An earlier finite sample can still be verified if this lane diverged later.
            if (!double.IsFinite(endpoint.Losses[lane]))
            {
                state.RejectedEndpoints++;
                continue;
            }
            ReadOnlySpan<double> factors = endpoint.Factors.AsSpan(lane * rank * Width, rank * Width);
            if (rank is >= 42 and <= 47 && FitsScale(factors))
            {
                if ((endpoint.Policies[lane] & 16) != 0)
                    bounded.Add(lane);
                eligible.Add((lane, NormRatio(factors)));
            }
            if (batch.Steps[lane] == endpoint.Steps[lane])
                continue;
            if (endpoint.Losses[lane] <= Near)
            {
                results.Add(Inspect(endpoint, lane, rank, round));
                continue;
            }
            if ((endpoint.Policies[lane] & 26) == 0 && endpoint.Families[lane] != CompressionMode)
                continue;
            double score = CompactScore(endpoint.Factors.AsSpan(lane * rank * Width, rank * Width), endpoint.Losses[lane]);
            compact.Add((lane, score));
        }
        IEnumerable<int> limited = NormLimits.SelectMany(limit => eligible.Where(entry => entry.Ratio <= limit)
            .OrderBy(entry => endpoint.Losses[entry.Lane]).Take(2).Select(entry => entry.Lane));
        IEnumerable<int> adaptive = Enumerable.Range(0, count).Where(i => batch.Arms[i] > 0 && double.IsFinite(endpoint.Losses[i]))
            .GroupBy(i => batch.Arms[i]).SelectMany(g => g.OrderBy(i => endpoint.Losses[i]).Take(2));
        IEnumerable<int> fractions = Enumerable.Range(0, count).Where(i => IsStaged(endpoint.Policies[i]) && double.IsFinite(endpoint.Losses[i]))
            .GroupBy(i => endpoint.Policies[i]).Select(g => g.MinBy(i => endpoint.Losses[i]));
        foreach (int lane in compact.OrderBy(entry => entry.Score).Take(4).Select(item => item.Lane)
            .Union(bounded.OrderBy(index => endpoint.Losses[index]).Take(4)).Union(limited).Union(adaptive).Union(fractions))
        {
            if (results.Any(item => item.Lane == lane && item.Sweep == endpoint.Steps[lane]))
                continue;
            results.Add(Inspect(endpoint, lane, rank, round));
            state.Endpoints++;
        }
        SaveBoundPools(state, batch, endpoint, results, rank, round);
        RecordSeedRoutes(state, batch, rank, round, results);
        return results;
    }

    private static (double Time, int Starts, List<Candidate> Candidates) Compress(Progress state, int rank, int round)
    {
        Parent[] parents = state.Parents.Where(entry => !entry.ChildLoss.HasValue).ToArray();
        if (rank is < 42 or > 46 || parents.Length == 0 || parents.Any(item => item.Seed.Rank != rank + 1))
            throw new InvalidOperationException("Invalid compression batch");
        int count = rank + 1;
        Batch original = Batch.Create(parents.Length, count);
        Batch shrunk = Batch.Create(parents.Length, count);
        for (int index = 0; index < parents.Length; index++)
            parents[index].Seed.Factors.CopyTo(original.Factors, index * count * Width);
        double time = Solve(original, count, 256, 1e-4, shrunk, 16);

        Batch deletions = Batch.Create(parents.Length * count, rank);
        Array.Fill(deletions.Families, CompressionMode);
        for (int index = 0; index < parents.Length; index++)
        {
            Candidate conditioned = Inspect(shrunk, index, count, round);
            parents[index].ShrunkLoss = conditioned.Loss;
            parents[index].ShrunkFactors = conditioned.Factors;
            ReadOnlySpan<double> parent = shrunk.Factors.AsSpan(index * count * Width, count * Width);
            for (int term = 0; term < count; term++)
            {
                Span<double> child = deletions.Factors.AsSpan((index * count + term) * rank * Width, rank * Width);
                deletions.Parents[index * count + term] = parents[index].Seed;
                parent[..(term * Width)].CopyTo(child);
                parent[((term + 1) * Width)..].CopyTo(child[(term * Width)..]);
            }
        }
        time += Solve(deletions, rank, 256);
        if (!deletions.Losses.All(double.IsFinite))
            throw new InvalidOperationException("Nonfinite deletion score");
        List<Candidate> results = [];
        int[] promoted = Enumerable.Range(0, parents.Length).SelectMany(index =>
            Enumerable.Range(index * count, count).OrderBy(lane => deletions.Losses[lane]).Take(2)).ToArray();
        for (int lane = 0; lane < deletions.Losses.Length; lane++)
        {
            if (deletions.Losses[lane] > Near && !promoted.Contains(lane))
                continue;
            Candidate child = Inspect(deletions, lane, rank, round);
            Parent parent = parents[lane / count];
            results.Add(child with { ParentRound = parent.Seed.Round, DeletedTerm = lane % count });
        }

        const int branches = 3;
        Batch finalists = Batch.Create(promoted.Length * branches, rank);
        Batch endpoint = Batch.Create(promoted.Length * branches, rank);
        Array.Fill(finalists.Families, CompressionMode);
        for (int lane = 0; lane < finalists.Masks.Length; lane++)
        {
            int deletion = promoted[lane / branches];
            finalists.Parents[lane] = parents[deletion / count].Seed;
            deletions.Factors.AsSpan(deletion * rank * Width, rank * Width).CopyTo(finalists.Factors.AsSpan(lane * rank * Width));
            finalists.Policies[lane] = (lane % branches) switch { 0 => 0, 1 => 8, _ => 16 };
        }
        time += Solve(finalists, rank, 256, endpoint: endpoint, cycles: 32);
        for (int lane = 0; lane < finalists.Masks.Length; lane++)
        {
            int deletion = promoted[lane / branches];
            Parent parent = parents[deletion / count];
            Candidate child = Inspect(finalists, lane, rank, round) with { ParentRound = parent.Seed.Round, DeletedTerm = deletion % count };
            results.Add(child);
            if (lane % (2 * branches) == 0)
                parent.ScreenLoss = deletions.Losses[deletion];
            if (parent.ChildLoss == null || child.Loss < parent.ChildLoss)
            {
                parent.ChildLoss = child.Loss;
                parent.DeletedTerm = deletion % count;
            }
            if (lane % branches != 0)
            {
                Candidate compact = Inspect(endpoint, lane, rank, round) with { ParentRound = parent.Seed.Round, DeletedTerm = deletion % count };
                results.Add(compact);
                state.Endpoints++;
                if (lane % branches == 1)
                    parent.CompactLoss = Math.Min(parent.CompactLoss ?? double.MaxValue, compact.Loss);
                else
                    state.BoundedStarts++;
            }
        }
        foreach (Parent entry in state.Parents.OrderBy(item => item.ChildLoss).Skip(2))
            entry.ShrunkFactors = null;
        state.CompressionBatches++;
        state.Refined += finalists.Masks.Length;
        return (time, deletions.Masks.Length, results);
    }
}
