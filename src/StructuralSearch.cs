using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

internal record StructuralSeed(string Family, string Hash, Scheme Scheme);
internal record StructuralAnalysis(Scheme Scheme, long Score, int Cost, bool Verified, double VerificationSeconds);
internal record StructuralState(int Version, string BankHash, uint NextSeed, int NextBase, long Batches, long Walks, long Proposals, long LegalMoves,
    int LocalImprovements, int GlobalImprovements, double Seconds, double GpuMilliseconds, double VerificationSeconds,
    Scheme[] LocalBest, Scheme[] RawBest, Scheme[] ScheduleBest, long[] Visits);

internal static class StructuralSearch
{
    private static string Hash(string value) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(value)));
    private static long RawScore(Scheme scheme) => scheme.Terms.Length * 100000L + FlipSearch.Additions(scheme);
    private static int ScheduleCost(Scheme scheme) => Formulas.Generate(scheme, "", "", false);

    private static Scheme Shuffle(Scheme source, uint seed)
    {
        Term[] shuffled = (Term[])source.Terms.Clone();
        uint permutation = seed == 0 ? 1 : seed;
        for (int index = shuffled.Length - 1; index > 0; index--)
        {
            permutation ^= permutation << 13;
            permutation ^= permutation >> 17;
            permutation ^= permutation << 5;
            int other = (int)(permutation % (uint)(index + 1));
            (shuffled[index], shuffled[other]) = (shuffled[other], shuffled[index]);
        }
        return source with { Terms = shuffled, Origin = source.Origin + $" shuffled={seed}" };
    }

    private static bool Packed(Scheme scheme, uint seed) => seed % 4 != 0 && scheme.Terms.All(term => term.U.Concat(term.V).Concat(term.W).All(value => Math.Abs(value) <= 1));

    private static Scheme Schoolbook(int side)
    {
        List<Term> terms = [];
        for (int row = 0; row < side; row++)
            for (int inner = 0; inner < side; inner++)
                for (int column = 0; column < side; column++)
                {
                    int[] left = new int[side * side], right = new int[side * side], output = new int[side * side];
                    left[row * side + inner] = right[inner * side + column] = output[column * side + row] = 1;
                    terms.Add(new(left, right, output));
                }
        return new(side, "schoolbook", terms.ToArray());
    }

    private static int[] TensorFactor(int[] outer, int[] inner)
    {
        int[] result = new int[16];
        for (int outerRow = 0; outerRow < 2; outerRow++)
            for (int outerColumn = 0; outerColumn < 2; outerColumn++)
                for (int innerRow = 0; innerRow < 2; innerRow++)
                    for (int innerColumn = 0; innerColumn < 2; innerColumn++)
                        result[(2 * outerRow + innerRow) * 4 + 2 * outerColumn + innerColumn] = outer[2 * outerRow + outerColumn] * inner[2 * innerRow + innerColumn];
        return result;
    }

    private static Scheme Compose(Scheme outer, Scheme[] innerChoices, int mask)
    {
        List<Term> terms = [];
        for (int index = 0; index < outer.Terms.Length; index++)
        {
            Term outerTerm = outer.Terms[index];
            foreach (Term inner in innerChoices[(mask >> index) & 1].Terms)
                terms.Add(new(TensorFactor(outerTerm.U, inner.U), TensorFactor(outerTerm.V, inner.V), TensorFactor(outerTerm.W, inner.W)));
        }
        return new(4, $"heterogeneous composition outer={outer.Origin} mask={mask}", terms.ToArray());
    }

    private static Scheme Embed(Scheme small, int excludedRow, int excludedInner, int excludedColumn)
    {
        int[] rows = Enumerable.Range(0, 3).Where(index => index != excludedRow).ToArray();
        int[] inners = Enumerable.Range(0, 3).Where(index => index != excludedInner).ToArray();
        int[] columns = Enumerable.Range(0, 3).Where(index => index != excludedColumn).ToArray();
        int[] Insert(int[] factor, int[] first, int[] second)
        {
            int[] result = new int[9];
            for (int row = 0; row < 2; row++)
                for (int column = 0; column < 2; column++)
                    result[first[row] * 3 + second[column]] = factor[row * 2 + column];
            return result;
        }
        List<Term> terms = small.Terms.Select(term => new Term(Insert(term.U, rows, inners), Insert(term.V, inners, columns), Insert(term.W, columns, rows))).ToList();
        foreach (Term term in Schoolbook(3).Terms)
        {
            int left = Array.IndexOf(term.U, 1), right = Array.IndexOf(term.V, 1);
            if (left / 3 == excludedRow || left % 3 == excludedInner || right % 3 == excludedColumn)
                terms.Add(term);
        }
        return new(3, $"embedded rank seven {small.Origin}; excluded={excludedRow},{excludedInner},{excludedColumn}", terms.ToArray());
    }

    private static (Scheme Scheme, string Key) Canonical(Scheme scheme)
    {
        string? bestKey = null;
        Scheme? best = null;
        int[] Transpose(int[] factor) => Enumerable.Range(0, factor.Length).Select(index => factor[index % scheme.Side * scheme.Side + index / scheme.Side]).ToArray();
        for (int reflected = 0; reflected < 2; reflected++)
            for (int rotation = 0; rotation < 3; rotation++)
            {
                List<(string Key, Term Term)> terms = [];
                foreach (Term original in scheme.Terms)
                {
                    int[][] factors = reflected == 0 ? [original.U, original.V, original.W] : [Transpose(original.U), Transpose(original.W), Transpose(original.V)];
                    int[] left = (int[])factors[rotation].Clone(), right = (int[])factors[(rotation + 1) % 3].Clone(), output = (int[])factors[(rotation + 2) % 3].Clone();
                    if (left.All(value => value == 0) || right.All(value => value == 0) || output.All(value => value == 0))
                        continue;
                    int signLeft = Math.Sign(left.First(value => value != 0)), signRight = Math.Sign(right.First(value => value != 0));
                    for (int index = 0; index < left.Length; index++)
                    {
                        left[index] *= signLeft;
                        right[index] *= signRight;
                        output[index] *= signLeft * signRight;
                    }
                    Term normalized = new(left, right, output);
                    terms.Add((string.Join(',', left) + ":" + string.Join(',', right) + ":" + string.Join(',', output), normalized));
                }
                terms.Sort((first, second) => StringComparer.Ordinal.Compare(first.Key, second.Key));
                string key = scheme.Side + ":" + string.Join(';', terms.Select(term => term.Key));
                if (bestKey == null || StringComparer.Ordinal.Compare(key, bestKey) < 0)
                {
                    bestKey = key;
                    best = new(scheme.Side, scheme.Origin + $" canonical={reflected},{rotation}", terms.Select(term => term.Term).ToArray());
                }
            }
        return (best!, bestKey!);
    }

    private static Scheme[] ReadSchemes(string path) => JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText(path))!;

    private static StructuralSeed[] Prepare(string directory)
    {
        Stopwatch timer = Stopwatch.StartNew();
        Scheme[] small = ReadSchemes("results/rank-seven.json").Select((scheme, index) => scheme with { Origin = $"rank-seven-{index}" }).ToArray();
        if (small.Length != 2)
            throw new InvalidOperationException("Expected two rank-seven input formulas");
        foreach (Scheme scheme in small)
            Formulas.Check(scheme);
        Dictionary<string, StructuralSeed> seeds = new(StringComparer.Ordinal);
        Dictionary<string, int> rawCounts = [];
        void Add(string family, Scheme scheme)
        {
            rawCounts[family] = rawCounts.GetValueOrDefault(family) + 1;
            var canonical = Canonical(scheme);
            string hash = Hash(canonical.Key);
            if (seeds.ContainsKey(hash))
                return;
            Formulas.Check(canonical.Scheme);
            seeds.Add(hash, new(family, hash, canonical.Scheme));
        }
        foreach (Scheme outer in small)
            for (int mask = 0; mask < 128; mask++)
                Add("rank49-heterogeneous-composition", Compose(outer, small, mask));
        for (int mask = 0; mask < 256; mask++)
            Add("rank56-classical-outer-composition", Compose(Schoolbook(2), small, mask));
        foreach (Scheme scheme in small)
            for (int excludedRow = 0; excludedRow < 3; excludedRow++)
                for (int excludedInner = 0; excludedInner < 3; excludedInner++)
                    for (int excludedColumn = 0; excludedColumn < 3; excludedColumn++)
                        Add("rank26-embedded-composition", Embed(scheme, excludedRow, excludedInner, excludedColumn));
        foreach (string path in new[] { "results/imported-schemes.json", "results/executable-winners.json", "results/schedule-winners.json" })
            foreach (Scheme scheme in ReadSchemes(path))
                Add("verified-reference", scheme);
        StructuralSeed[] bank = seeds.Values.ToArray();
        Program.Save(Path.Combine(directory, "seeds.json"), bank);
        Program.Save(Path.Combine(directory, "seed-coverage.json"), new
        {
            rawCounts,
            rawTotal = rawCounts.Values.Sum(),
            unique = bank.Length,
            families = bank.GroupBy(seed => seed.Family).ToDictionary(group => group.Key, group => group.Count()),
            seconds = timer.Elapsed.TotalSeconds,
            canonicalization = "term ordering, factor sign transfer, cyclic leg rotations and transpose/reflection; full change-of-basis equivalence is not quotiented",
            verification = "every retained seed checked against every exact tensor coefficient"
        });
        return bank;
    }

    internal static void Test()
    {
        Scheme[] small = ReadSchemes("results/rank-seven.json");
        List<Scheme> fixtures = [Compose(small[0], small, 0), Compose(small[1], small, 85), Compose(Schoolbook(2), small, 165), Embed(small[0], 0, 1, 2)];
        foreach (Scheme scheme in fixtures)
        {
            Formulas.Check(scheme);
            Formulas.TestExecution(scheme);
            var canonical = Canonical(scheme);
            Formulas.Check(canonical.Scheme);
            if (Canonical(canonical.Scheme).Key != canonical.Key)
                throw new InvalidOperationException("Canonicalization is not idempotent");
            Scheme reversed = scheme with { Terms = scheme.Terms.Reverse().Select(term => new Term(term.U.Select(value => -value).ToArray(), term.V, term.W.Select(value => -value).ToArray())).ToArray() };
            if (Canonical(reversed).Key != canonical.Key)
                throw new InvalidOperationException("Equivalent term order/sign escaped deduplication");
        }
        if (fixtures[0].Terms.Length != 49 || fixtures[2].Terms.Length != 56 || fixtures[3].Terms.Length != 26)
            throw new InvalidOperationException("Composition rank mismatch");
        Scheme corrupt = fixtures[0] with { Terms = fixtures[0].Terms.Skip(1).ToArray() };
        bool rejected = false;
        try
        { Formulas.Check(corrupt); }
        catch (InvalidOperationException) { rejected = true; }
        if (!rejected)
            throw new InvalidOperationException("Deleted product was accepted");
        Console.WriteLine("Structural composition, embedding, symmetry and corruption tests passed");
    }

    internal static void Run(string[] args)
    {
        double minutes = 15;
        int count = 65536, workers = Math.Min(4, Environment.ProcessorCount);
        bool pipeline = true;
        long batchLimit = long.MaxValue;
        string directory = "results/structural/main";
        for (int index = 1; index < args.Length; index++)
        {
            if (args[index] == "--minutes")
                minutes = double.Parse(args[++index]);
            else if (args[index] == "--batches")
                batchLimit = long.Parse(args[++index]);
            else if (args[index] == "--output")
                directory = args[++index];
            else if (args[index] == "--prepare")
                batchLimit = 0;
            else if (args[index] == "--walks")
                count = int.Parse(args[++index]);
            else if (args[index] == "--workers")
                workers = int.Parse(args[++index]);
            else if (args[index] == "--no-pipeline")
                pipeline = false;
            else if (args[index] != "--resume")
                throw new ArgumentException($"Unknown structural option {args[index]}");
        }
        if (!double.IsFinite(minutes) || minutes < 0 || batchLimit < 0 || count < 4 || count > 65536 || count % 4 != 0 || workers < 1 || workers > Environment.ProcessorCount)
            throw new ArgumentOutOfRangeException(nameof(args));
        directory = Path.GetFullPath(directory);
        Directory.CreateDirectory(directory);
        using FileStream runLock = new(Path.Combine(directory, "run.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        string checkpoint = Path.Combine(directory, "checkpoint.json"), seedPath = Path.Combine(directory, "seeds.json");
        bool resume = args.Contains("--resume");
        if (!resume && (File.Exists(checkpoint) || File.Exists(seedPath)))
            throw new InvalidOperationException("Existing experiment: use --resume or a new --output directory");
        StructuralSeed[] bank = resume ? JsonSerializer.Deserialize<StructuralSeed[]>(File.ReadAllText(seedPath))! : Prepare(directory);
        string bankHash = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(seedPath)));
        StructuralState state;
        if (resume)
        {
            state = JsonSerializer.Deserialize<StructuralState>(File.ReadAllText(checkpoint))!;
            if (state.Version != 1 || state.BankHash != bankHash || state.LocalBest.Length != bank.Length || state.Visits.Length != bank.Length)
                throw new InvalidOperationException("Checkpoint/seed-bank mismatch");
        }
        else
        {
            Scheme[] baselines = ReadSchemes("results/executable-winners.json").Concat(ReadSchemes("results/schedule-winners.json")).ToArray();
            Scheme[] all = baselines.Concat(bank.Select(seed => seed.Scheme)).ToArray();
            foreach (Scheme scheme in baselines)
                Formulas.Check(scheme);
            state = new(1, bankHash, 20261212, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, bank.Select(seed => seed.Scheme).ToArray(),
                all.GroupBy(scheme => scheme.Side).Select(group => group.MinBy(RawScore)!).ToArray(),
                all.GroupBy(scheme => scheme.Side).Select(group => group.OrderBy(scheme => scheme.Terms.Length).ThenBy(ScheduleCost).First()).ToArray(), new long[bank.Length]);
            Program.Save(Path.Combine(directory, "initial-winners.json"), state.RawBest.Concat(state.ScheduleBest).ToArray());
            Program.Save(Path.Combine(directory, "settings.json"), new
            {
                version = 2,
                seed = state.NextSeed,
                batchWalks = count,
                stepsPerWalk = 1024,
                workers,
                pipeline,
                temporaryRankIncrease = 2,
                coefficientBounds = new[] { 1, 3 },
                scheduleSamplesPerBatch = "four best raw-score walks and one seeded sample",
                grammar = "two verified rank-seven choices independently substituted into each outer rank-seven or classical rank-eight product; rank-seven subcube embedded into classical side three; saved reference formulas",
                classification = "complete bounded seed grammar; heuristic flip exploration; finite rational tensor identities, no asymptotic claim",
                createdUtc = DateTimeOffset.UtcNow,
                requestedMinutes = minutes,
                requestedBatchLimit = batchLimit,
                sourceSha256 = Directory.EnumerateFiles("src", "*.cs", SearchOption.AllDirectories).Order(StringComparer.Ordinal).Concat(Directory.EnumerateFiles("native", "*.cu")).Append("structural_verify.py").Append("replay.py").ToDictionary(path => path, path => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))))
            });
        }
        Scheme[] rawBest = state.RawBest, scheduleBest = state.ScheduleBest, localBest = state.LocalBest;
        int[] scheduleCosts = scheduleBest.Select(ScheduleCost).ToArray();
        long[] visits = state.Visits;
        uint nextSeed = state.NextSeed;
        int nextBase = state.NextBase, localImprovements = state.LocalImprovements, globalImprovements = state.GlobalImprovements;
        long batches = state.Batches, walks = state.Walks, proposals = state.Proposals, legalMoves = state.LegalMoves;
        double gpuMilliseconds = state.GpuMilliseconds, verificationSeconds = state.VerificationSeconds;
        Stopwatch watch = Stopwatch.StartNew();
        double savedAt = 0;
        bool cancelled = false;
        const int steps = 1024;
        Task<SelectedFlipBatch>? pending = null;
        uint pendingSeed = 0;
        List<double> batchTimes = [];
        double hostAnalysisSeconds = 0;
        int discardedPrefetches = 0;
        Program.Save(Path.Combine(directory, $"invocation-{DateTimeOffset.UtcNow:yyyyMMdd-HHmmss-fffffff}.json"), new
        {
            count,
            steps,
            workers,
            pipeline,
            minutes,
            batchLimit,
            resumedAtBatch = batches,
            sourceSha256 = Directory.EnumerateFiles("src", "*.cs", SearchOption.AllDirectories).Order(StringComparer.Ordinal).Append("native/flips.cu").ToDictionary(path => path, path => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))))
        });
        Console.CancelKeyPress += (_, eventArgs) =>
{
    eventArgs.Cancel = true;
    cancelled = true;
};
        long startedBatches = batches;
        Save("running");
        while (watch.Elapsed.TotalMinutes < minutes && batches - startedBatches < batchLimit && !cancelled && !File.Exists(Path.Combine(directory, "stop")))
        {
            Stopwatch batchTimer = Stopwatch.StartNew();
            uint seed = nextSeed;
            int seedIndex = batches % 4 == 3 ? (int)(seed % bank.Length) : nextBase++ % bank.Length;
            Scheme source = batches % 4 == 3 ? localBest[seedIndex] : bank[seedIndex].Scheme;
            Scheme initial = Shuffle(source, seed);
            bool packed = Packed(initial, seed);
            int bound = packed ? 1 : 3;
            SelectedFlipBatch batch;
            if (pending != null)
            {
                if (pendingSeed != seed)
                    throw new InvalidOperationException("GPU prefetch seed mismatch");
                batch = pending.GetAwaiter().GetResult();
                pending = null;
            }
            else
                batch = FlipSearch.RunSelected(initial, count, steps, seed, bound, packed, true);
            batches++;
            walks += count;
            proposals += count * steps;
            visits[seedIndex]++;
            gpuMilliseconds += batch.Milliseconds;
            legalMoves += checked((long)batch.LegalMoves);
            if (pipeline && batches % 4 != 3 && batches - startedBatches < batchLimit && watch.Elapsed.TotalMinutes < minutes && !File.Exists(Path.Combine(directory, "stop")))
            {
                uint futureSeed = seed + 1;
                Scheme futureInitial = Shuffle(bank[nextBase % bank.Length].Scheme, futureSeed);
                bool futurePacked = Packed(futureInitial, futureSeed);
                pendingSeed = futureSeed;
                pending = Task.Run(() => FlipSearch.RunSelected(futureInitial, count, steps, futureSeed, futurePacked ? 1 : 3, futurePacked, true));
            }
            int sampled = (int)(seed % count);
            int[] selected = Enumerable.Range(0, batch.Indices.Length).DistinctBy(slot => batch.Indices[slot]).ToArray();
            int slot = Array.FindIndex(rawBest, scheme => scheme.Side == initial.Side);
            int scheduleSlot = Array.FindIndex(scheduleBest, scheme => scheme.Side == initial.Side);
            long localThreshold = RawScore(localBest[seedIndex]), rawThreshold = RawScore(rawBest[slot]);
            int scheduleRank = scheduleBest[scheduleSlot].Terms.Length, scheduleThreshold = scheduleCosts[scheduleSlot];
            StructuralAnalysis[] analyses = new StructuralAnalysis[selected.Length];
            Stopwatch analysisTimer = Stopwatch.StartNew();
            Parallel.For(0, selected.Length, new ParallelOptions { MaxDegreeOfParallelism = workers }, position =>
            {
                int selectedSlot = selected[position];
                Scheme candidate = FlipSearch.DecodeSelected(batch, selectedSlot, initial.Side, packed, seed, steps);
                long score = RawScore(candidate);
                int cost = candidate.Terms.Length <= scheduleRank ? ScheduleCost(candidate) : int.MaxValue;
                bool improves = score < localThreshold || score < rawThreshold || candidate.Terms.Length < scheduleRank || cost < scheduleThreshold;
                bool verify = improves || batch.Indices[selectedSlot] == sampled;
                Stopwatch verification = Stopwatch.StartNew();
                if (verify)
                    Formulas.Check(candidate);
                if (improves)
                    Formulas.TestExecution(candidate);
                analyses[position] = new(candidate, score, cost, verify, verify ? verification.Elapsed.TotalSeconds : 0);
            });
            hostAnalysisSeconds += analysisTimer.Elapsed.TotalSeconds;
            for (int position = 0; position < analyses.Length; position++)
            {
                StructuralAnalysis analysis = analyses[position];
                Scheme candidate = analysis.Scheme;
                long score = analysis.Score;
                int cost = analysis.Cost, walk = batch.Indices[selected[position]];
                verificationSeconds += analysis.VerificationSeconds;
                bool improvesLocal = score < RawScore(localBest[seedIndex]);
                bool improvesRaw = score < RawScore(rawBest[slot]);
                bool improvesSchedule = candidate.Terms.Length < scheduleBest[scheduleSlot].Terms.Length || candidate.Terms.Length == scheduleBest[scheduleSlot].Terms.Length && cost < scheduleCosts[scheduleSlot];
                if (!improvesLocal && !improvesRaw && !improvesSchedule)
                    continue;
                if (!analysis.Verified)
                    throw new InvalidOperationException("Unchecked candidate reached retention");
                if (improvesLocal)
                {
                    localBest[seedIndex] = candidate;
                    localImprovements++;
                }
                if (improvesRaw)
                    rawBest[slot] = candidate;
                if (improvesSchedule)
                {
                    scheduleBest[scheduleSlot] = candidate;
                    scheduleCosts[scheduleSlot] = cost;
                }
                if (improvesRaw || improvesSchedule)
                {
                    globalImprovements++;
                    Program.Save(Path.Combine(directory, $"improvement-{globalImprovements:D6}.json"), new
                    {
                        initial,
                        candidate,
                        seed,
                        walk,
                        steps,
                        count,
                        packed,
                        bound,
                        plus = true,
                        seedIndex,
                        seedFamily = bank[seedIndex].Family,
                        improvesRaw,
                        improvesSchedule,
                        rawAdditions = FlipSearch.Additions(candidate),
                        scheduleAdditions = cost,
                        elapsedSeconds = state.Seconds + watch.Elapsed.TotalSeconds
                    });
                    Console.WriteLine($"Verified improvement side={candidate.Side} rank={candidate.Terms.Length} raw={FlipSearch.Additions(candidate)} schedule={cost} family={bank[seedIndex].Family}");
                }
            }
            nextSeed++;
            batchTimes.Add(batchTimer.Elapsed.TotalMilliseconds);
            if (batches - startedBatches == 1 || watch.Elapsed.TotalSeconds - savedAt >= 60)
                Save("running");
        }
        if (pending != null)
        {
            pending.GetAwaiter().GetResult();
            discardedPrefetches++;
        }
        Save(batchLimit == 0 ? "prepared" : "verifying");
        if (!IndependentVerifier.VerifyStructural(directory))
        {
            Save("verification-failed");
            throw new InvalidOperationException("Independent structural verification failed");
        }
        Save(batchLimit == 0 ? "prepared" : cancelled || File.Exists(Path.Combine(directory, "stop")) ? "stopped" : "completed", false);

        void Save(string phase, bool writeCheckpoint = true)
        {
            StructuralState checkpointState = new(1, bankHash, nextSeed, nextBase, batches, walks, proposals, legalMoves, localImprovements, globalImprovements,
                state.Seconds + watch.Elapsed.TotalSeconds, gpuMilliseconds, verificationSeconds, localBest, rawBest, scheduleBest, visits);
            if (writeCheckpoint)
            {
                Program.Save(checkpoint, checkpointState);
                Program.Save(Path.Combine(directory, "winners.json"), rawBest.Concat(scheduleBest).ToArray());
            }
            Program.Save(Path.Combine(directory, "status.json"), new
            {
                phase,
                processId = Environment.ProcessId,
                updatedUtc = DateTimeOffset.UtcNow,
                batches,
                walks,
                proposals,
                legalMoves,
                localImprovements,
                globalImprovements,
                seconds = checkpointState.Seconds,
                gpuMilliseconds,
                verificationSeconds,
                currentBatchWalks = count,
                cpuWorkers = workers,
                pipeline,
                hostAnalysisSeconds,
                discardedPrefetches,
                invocationBatches = batches - startedBatches,
                invocationSeconds = watch.Elapsed.TotalSeconds,
                batchMedianMs = batchTimes.Count == 0 ? 0 : Benchmarks.Percentile(batchTimes.ToArray(), .5),
                batchP95Ms = batchTimes.Count == 0 ? 0 : Benchmarks.Percentile(batchTimes.ToArray(), .95),
                uniqueSeeds = bank.Length,
                visitedSeeds = visits.Count(value => value > 0),
                minimumVisits = visits.Min(),
                maximumVisits = visits.Max(),
                best = rawBest.Concat(scheduleBest).Select(scheme => new
                {
                    side = scheme.Side,
                    rank = scheme.Terms.Length,
                    rawAdditions = FlipSearch.Additions(scheme),
                    scheduleAdditions = ScheduleCost(scheme),
                    scheme.Origin
                }),
                scope = "finite exact formula composition and heuristic rational flip walks; interpolation support and an unbounded-depth rule remain open"
            });
            Console.WriteLine($"{phase}: batches={batches} seeds={visits.Count(value => value > 0)}/{bank.Length} walks={walks} verified improvements={globalImprovements} seconds={checkpointState.Seconds:F1}");
            savedAt = watch.Elapsed.TotalSeconds;
        }
    }
}
