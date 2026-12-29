using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;

[StructLayout(LayoutKind.Sequential)]
internal struct DyadicOperation
{
    [InlineArray(48)]
    internal struct Coordinates
    {
        private int _first;
    }

    internal int Kind, First, Second, Leg, Other, Reserved;
    internal long Numerator, Denominator;
    internal Coordinates Auxiliary;
}

internal record DyadicGpuBatch(DyadicTerm[][] Selected, int[] Walks, long[] Steps, long[] Accepted, int PeakSlots, float Milliseconds,
    double MeanSlots, double MeanRank, long AtBestRank, long AtCapacity, int GuidedPeakSlots, long ExploratoryWalks, long RankReductions, long Restarts, long SkippedCandidates);
internal record DyadicGpuWitness(int Grid, uint Seed, int Walk, long Steps, DyadicBounds Bounds, DyadicTerm[] Initial, DyadicTerm[] Candidate, int Policy = 0);

internal static partial class DyadicGpu
{
    private static readonly object Sync = new();
    internal static readonly string[] Kinds = ["split", "merge", "scale", "flip", "drop-zero", "insert-zero"];

    [LibraryImport("matrix_dyadic", EntryPoint = "dyadic_replay")]
    private static unsafe partial int NativeReplay(int* initial, int initialTerms, int capacity, int magnitude, int denominator,
        DyadicOperation* operations, int count, int* expectedBefore, int* expectedAfter,
        int* finalTerms, out int finalCount, int* statuses, out int peakSlots);
    [LibraryImport("matrix_dyadic", EntryPoint = "dyadic_trace")]
    private static unsafe partial int NativeTrace(int* initial, int initialTerms, int capacity, int magnitude, int denominator, int steps,
        uint seed, uint walkOffset, int policy, DyadicOperation* operations, int* statuses,
        int* finalTerms, out int finalCount);
    [LibraryImport("matrix_dyadic", EntryPoint = "dyadic_batch_v3")]
    private static unsafe partial int NativeBatch(int* initial, int initialTerms, int walks, int capacity, int magnitude, int denominator,
        int steps, uint seed, uint walkOffset, int policy, int reset, int audit, uint sample,
        int* selected, int* metadata, long* summary, out float milliseconds);

    internal static int[] Pack(ReadOnlySpan<DyadicTerm> terms)
    {
        var packed = GC.AllocateUninitializedArray<int>(checked(terms.Length * 48));
        for (int i = 0; i < terms.Length; i++)
            PackTerm(terms[i], packed.AsSpan(48 * i, 48));
        return packed;
    }

    private static void PackTerm(DyadicTerm term, Span<int> target)
    {
        if (term.U.Length != 16 || term.V.Length != 16 || term.W.Length != 16)
            throw new ArgumentException("Each GPU term requires three 4-by-4 factors.", nameof(term));
        term.U.CopyTo(target);
        term.V.CopyTo(target[16..]);
        term.W.CopyTo(target[32..]);
    }

    internal static DyadicTerm[] Unpack(ReadOnlySpan<int> values, int count, int offset = 0)
    {
        var packed = values.Slice(offset, checked(count * 48));
        var terms = new DyadicTerm[count];
        for (int i = 0; i < terms.Length; i++)
        {
            var row = packed.Slice(i * 48, 48);
            terms[i] = new(row[..16].ToArray(), row[16..32].ToArray(), row[32..].ToArray());
        }
        return terms;
    }

    internal static bool Equal(IEnumerable<DyadicTerm> first, IEnumerable<DyadicTerm> second) => first.Select(term => term.Key).Order(StringComparer.Ordinal).SequenceEqual(second.Select(term => term.Key).Order(StringComparer.Ordinal));
    private static long Score(IEnumerable<DyadicTerm> terms) => terms.Where(term => !term.IsZero).Sum(term => 1000000L + term.U.Count(value => value != 0) + term.V.Count(value => value != 0) + term.W.Count(value => value != 0));
    private static void CheckStatus(int status) { if (status != 0) throw new InvalidOperationException($"CUDA dyadic error {status}"); }

    internal static unsafe (DyadicTerm[] Terms, int[] Statuses, int Peak) Replay(DyadicTerm[] initial, DyadicBounds bounds, DyadicOperation[] operations, int[]? before = null, int[]? after = null)
    {
        int[] packed = Pack(initial), final = new int[bounds.MaximumTerms * 48], statuses = new int[operations.Length];
        int count, peak;
        lock (Sync)
            fixed (int* source = packed, destination = final, codes = statuses, expectedBefore = before, expectedAfter = after)
            fixed (DyadicOperation* moves = operations)
                CheckStatus(NativeReplay(source, initial.Length, bounds.MaximumTerms, bounds.MaximumMagnitude,
                    bounds.MaximumDenominator, moves, operations.Length, expectedBefore, expectedAfter,
                    destination, out count, codes, out peak));
        return (Unpack(final, count), statuses, peak);
    }

    private static unsafe (DyadicTerm[] Terms, DyadicOperation[] Operations, int[] Statuses) Trace(DyadicTerm[] initial, DyadicBounds bounds, int steps, uint seed, uint walk, int policy = 0)
    {
        int[] packed = Pack(initial), final = new int[bounds.MaximumTerms * 48], statuses = new int[steps];
        DyadicOperation[] operations = new DyadicOperation[steps];
        int count;
        lock (Sync)
            fixed (int* source = packed, destination = final, codes = statuses)
            fixed (DyadicOperation* moves = operations)
                CheckStatus(NativeTrace(source, initial.Length, bounds.MaximumTerms, bounds.MaximumMagnitude,
                    bounds.MaximumDenominator, steps, seed, walk, policy, moves, codes, destination, out count));
        return (Unpack(final, count), operations, statuses);
    }

    internal static unsafe DyadicGpuBatch Batch(DyadicTerm[] initial, DyadicBounds bounds, int walks, int steps, uint seed, bool reset,
        bool audit, uint walkOffset = 0, int policy = 0, uint? auditSample = null)
    {
        int[] packed = Pack(initial), selected = new int[5 * bounds.MaximumTerms * 48], metadata = new int[20];
        long[] summary = new long[16];
        float milliseconds;
        lock (Sync)
            fixed (int* source = packed, target = selected, selectedMetadata = metadata)
            fixed (long* totals = summary)
                CheckStatus(NativeBatch(source, initial.Length, walks, bounds.MaximumTerms, bounds.MaximumMagnitude,
                    bounds.MaximumDenominator, steps, seed, walkOffset, policy, reset ? 1 : 0, audit ? 1 : 0,
                    auditSample ?? seed, target, selectedMetadata, totals, out milliseconds));
        return new(Enumerable.Range(0, 5).Select(slot => Unpack(selected, metadata[slot * 4 + 1], slot * bounds.MaximumTerms * 48)).ToArray(),
            Enumerable.Range(0, 5).Select(slot => metadata[slot * 4]).ToArray(),
            Enumerable.Range(0, 5).Select(slot => (long)(uint)metadata[slot * 4 + 2] | (long)metadata[slot * 4 + 3] << 32).ToArray(),
            summary.Take(6).ToArray(), checked((int)summary[6]), milliseconds, summary[7] / (double)walks, summary[8] / (double)walks,
            summary[9], summary[10], checked((int)summary[11]), summary[12], summary[13], summary[14], summary[15]);
    }

    internal static DyadicOperation Encode(DyadicMove move, IndexedDyadicState state)
    {
        DyadicOperation operation = new()
        {
            Kind = Array.IndexOf(Kinds, move.Kind),
            Leg = move.Leg,
            Other = move.OtherLeg,
            Numerator = move.Numerator,
            Denominator = move.Denominator,
            First = -1,
            Second = -1
        };
        if (move.Before.Length > 0)
            operation.First = state.Find(move.Before[0]);
        if (move.Before.Length > 1)
            operation.Second = state.Find(move.Before[1], operation.First);
        if (move.Kind == "split")
            move.After[0].Factor(move.Leg).CopyTo(operation.Auxiliary[..16]);
        if (move.Kind == "insert-zero")
            PackTerm(move.After[0], operation.Auxiliary);
        return operation;
    }

    internal static void Test()
    {
        if (Unsafe.SizeOf<DyadicOperation>() != 232)
            throw new InvalidOperationException("CUDA operation ABI mismatch");
        DyadicReachability.Test();
        string directory = "results/dyadic-gpu-test";
        Directory.CreateDirectory(directory);
        int[] Basis(int coordinate)
        {
            int[] values = new int[16];
            values[coordinate] = 512;
            return values;
        }
        DyadicTerm term = new(Basis(0), Basis(1), Basis(2));
        List<DyadicMove> unitMoves = [];
        for (int leg = 0; leg < 3; leg++)
            foreach (int numerator in new[] { -8, -4, -2, -1, 1, 2, 4, 8 })
                foreach (int denominator in new[] { 1, 2, 4, 8 })
                {
                    DyadicMove move = DyadicRules.Flip(term, term, leg, numerator, denominator);
                    unitMoves.Add(move);
                    unitMoves.Add(move.Inverse());
                }
        DyadicMove split = DyadicRules.Split(term, 0, term.U.Select(value => value / 2).ToArray());
        unitMoves.Add(split);
        unitMoves.Add(split.Inverse());
        DyadicMove scale = DyadicRules.Scale(term, 0, 2, 1, 2);
        unitMoves.Add(scale);
        unitMoves.Add(scale.Inverse());
        DyadicTerm zero = term with { W = new int[16] };
        DyadicMove insert = new("insert-zero", 0, 0, 0, 1, [], [zero]);
        unitMoves.Add(insert);
        unitMoves.Add(insert.Inverse());
        var units = EncodePath([term, term], new(8), unitMoves.ToArray());
        var unitResult = Replay([term, term], new(8), units.Operations, units.Before, units.After);
        if (unitResult.Statuses.Any(status => status != 1) || !Equal(unitResult.Terms, [term, term]))
            throw new InvalidOperationException("CUDA primitive identity/inverse mismatch");
        int rejected = 0;
        void Reject(DyadicOperation operation, DyadicBounds bounds, DyadicTerm[]? source = null)
        {
            source ??= [term, term];
            var result = Replay(source, bounds, [operation]);
            if (result.Statuses[0] != 0 || !Equal(result.Terms, source))
                throw new InvalidOperationException("CUDA invalid move changed the state");
            rejected++;
        }
        IndexedDyadicState pair = new([term, term], new());
        DyadicOperation splitOperation = Encode(split, pair);
        Reject(splitOperation, new(2));
        DyadicOperation scaleOperation = Encode(scale, pair);
        Reject(scaleOperation, new(8, 64, 1));
        Reject(Encode(DyadicRules.Scale(term, 0, 2, 2, 1), pair), new(8, 1));
        scaleOperation.Denominator = 0;
        Reject(scaleOperation, new(8));
        scaleOperation.Denominator = 2;
        scaleOperation.Numerator = long.MaxValue;
        Reject(scaleOperation, new(8));
        scaleOperation.Numerator = 1;
        scaleOperation.First = 99;
        Reject(scaleOperation, new(8));
        DyadicOperation sameSlot = Encode(DyadicRules.Flip(term, term, 0, 1, 2), pair);
        sameSlot.Second = sameSlot.First;
        Reject(sameSlot, new(8));
        DyadicOperation nonzeroDrop = new() { Kind = 4, First = 0, Leg = 0, Denominator = 1 };
        Reject(nonzeroDrop, new(8));
        DyadicOperation badInsert = Encode(insert, pair);
        badInsert.Auxiliary[32] = 512;
        Reject(badInsert, new(8));
        DyadicTerm distinct = new(Basis(3), Basis(4), Basis(5));
        Reject(new() { Kind = 3, First = 0, Second = 1, Leg = 0, Numerator = 1, Denominator = 2 }, new(8), [term, distinct]);
        Reject(new() { Kind = 1, First = 0, Second = 1, Leg = 0, Denominator = 1 }, new(8), [term, distinct]);
        DyadicTerm[] initial = DyadicReachability.StartingFormula();
        int traceSteps = 0;
        int[] checkedOutcomes = new int[5], repeatedOutcomes = new int[5];
        foreach (int policy in new[] { 0, 1, 2, 3, 4 })
            foreach (uint walk in new uint[] { 7, 31 })
                foreach (DyadicBounds bounds in new[] { new DyadicBounds(128, 2, 8), new DyadicBounds(8192, 64, 512) })
                    foreach (uint seed in new uint[] { 20261211, 20261212 })
                    {
                        int steps = policy != 0 && walk == 7 && bounds.MaximumTerms == 128 && seed == 20261211 ? 8192 : 1024;
                        var trace = Trace(initial, bounds, steps, seed, walk, policy);
                        IndexedDyadicState oracle = new(initial, bounds);
                        DyadicTerm[] traceBest = initial;
                        Dictionary<string, int> termIds = [];
                        HashSet<string> visited = [];
                        bool auditHistory = policy is 3 or 4;
                        bool RememberFormula()
                        {
                            int[] ids = oracle.Terms.Select(term =>
                            {
                                string key = term.Key;
                                if (!termIds.TryGetValue(key, out int id))
                                    termIds.Add(key, id = termIds.Count);
                                return id;
                            }).ToArray();
                            Array.Sort(ids);
                            return visited.Add(string.Join(',', ids));
                        }
                        if (auditHistory)
                            RememberFormula();
                        long bestScore = Score(initial);
                        int restarts = 0;
                        for (int index = 0; index < trace.Operations.Length; index++)
                        {
                            if (trace.Operations[index].Kind == 6)
                            {
                                if (trace.Statuses[index] != 2 || policy == 0 || (policy == 2 && walk % 32 == 31))
                                    throw new InvalidOperationException("Invalid restart marker");
                                oracle = new(traceBest, bounds);
                                restarts++;
                                if (auditHistory)
                                    RememberFormula();
                                continue;
                            }
                            bool accepted = oracle.TryApply(trace.Operations[index], out _);
                            if (accepted != (trace.Statuses[index] == 1))
                                throw new InvalidOperationException($"CPU/CUDA acceptance mismatch at {index}");
                            if (accepted && auditHistory)
                            {
                                bool novel = RememberFormula();
                                if (trace.Operations[index].Kind is 0 or 3)
                                {
                                    checkedOutcomes[policy]++;
                                    if (!novel)
                                        repeatedOutcomes[policy]++;
                                }
                            }
                            long score = Score(oracle.Terms);
                            if (score < bestScore)
                            {
                                bestScore = score;
                                traceBest = oracle.Terms.Where(term => !term.IsZero).ToArray();
                            }
                        }
                        if (steps == 8192 && restarts == 0)
                            throw new InvalidOperationException("Long trace did not exercise a restart");
                        if (!Pack(oracle.Terms).SequenceEqual(Pack(trace.Terms)))
                            throw new InvalidOperationException("CPU/CUDA final state mismatch");
                        DyadicRules.Check(trace.Terms, 4);
                        traceSteps += trace.Operations.Length;
                    }
        if (checkedOutcomes[4] == 0 || repeatedOutcomes[4] * (long)checkedOutcomes[3] >= repeatedOutcomes[3] * (long)checkedOutcomes[4])
            throw new InvalidOperationException("History filter failed to reduce repeated split and flip outcomes on fixed traces");
        DyadicBounds continuationBounds = new(128, 2, 8);
        foreach (int walks in new[] { 1, 7, 32, 8191, 8192 })
            if (Enumerable.Range(0, walks).Select(index => DyadicGpuSearch.AuditSample(uint.MaxValue, index, walks)).Distinct().Count() != walks)
                throw new InvalidOperationException("Incomplete audit rotation");
        for (int index = 0; index < 32; index++)
        {
            uint sample = DyadicGpuSearch.AuditSample(20261211, index, 32);
            DyadicGpuBatch audit = Batch(initial, continuationBounds, 32, 1, 20261211, index == 0, true, policy: 4, auditSample: sample);
            if (audit.Walks[4] != sample)
                throw new InvalidOperationException("Incorrect audit index");
            DyadicRules.Check(audit.Selected[4], 4);
        }
        DyadicGpuBatch splitBatch = Batch(initial, continuationBounds, 32, 1, 20261211, true, true, policy: 3);
        DyadicGpuBatch flipBatch = Batch(initial, continuationBounds, 32, 1, 20261211, false, true, policy: 3);
        DyadicGpuBatch pairedBatch = Batch(initial, continuationBounds, 32, 2, 20261211, true, true, policy: 3);
        if (splitBatch.Accepted[0] != 32 || flipBatch.Accepted[3] != 32 || !Equal(flipBatch.Selected[4], pairedBatch.Selected[4]))
            throw new InvalidOperationException("Bridge split and flip did not survive a batch boundary");
        foreach (int policy in new[] { 0, 1, 2, 3, 4 })
        {
            DyadicGpuBatch firstBatch = Batch(initial, continuationBounds, 32, 4096, 20261211, true, true, policy: policy);
            DyadicGpuBatch continued = Batch(initial, continuationBounds, 32, 4096, 20261211, false, true, policy: policy);
            DyadicGpuBatch combined = Batch(initial, continuationBounds, 32, 8192, 20261211, true, true, policy: policy);
            if (!firstBatch.Accepted.Zip(continued.Accepted, (first, second) => first + second).SequenceEqual(combined.Accepted))
                throw new InvalidOperationException("CUDA continuation counters mismatch");
            if (firstBatch.RankReductions + continued.RankReductions != combined.RankReductions || firstBatch.Restarts + continued.Restarts != combined.Restarts || continued.MeanRank != combined.MeanRank || continued.MeanSlots != combined.MeanSlots || continued.AtBestRank != combined.AtBestRank || continued.AtCapacity != combined.AtCapacity)
                throw new InvalidOperationException("CUDA policy statistics mismatch");
            if (firstBatch.SkippedCandidates + continued.SkippedCandidates != combined.SkippedCandidates || (combined.SkippedCandidates > 0) != (policy == 4))
                throw new InvalidOperationException("CUDA history counter mismatch");
            if (combined.ExploratoryWalks != (policy == 0 ? 32 : policy == 2 ? 1 : 0) || (policy != 0 && (combined.GuidedPeakSlots > initial.Length + 4 || combined.Restarts == 0)))
                throw new InvalidOperationException("CUDA policy lane routing mismatch");
            for (int slot = 0; slot < 5; slot++)
            {
                if (continued.Walks[slot] != combined.Walks[slot] || continued.Steps[slot] != combined.Steps[slot] || !Equal(continued.Selected[slot], combined.Selected[slot]))
                    throw new InvalidOperationException("CUDA continuation state mismatch");
                DyadicRules.Check(combined.Selected[slot], 4);
            }
        }
        DyadicMove expanded = DyadicRules.Split(initial[0], 0, initial[0].U.Select(value => value / 2).ToArray());
        DyadicTerm[] expandedInitial = expanded.After.Concat(initial.Skip(1)).ToArray();
        foreach (int policy in new[] { 0, 1, 2, 3, 4 })
        {
            DyadicGpuBatch replayFixture = Batch(expandedInitial, continuationBounds, 128, 512, 20261211, true, false, policy: policy);
            if (replayFixture.Steps[0] == 0 || replayFixture.Selected[0].Length >= expandedInitial.Length)
                throw new InvalidOperationException("Replay fixture did not improve");
            string witnessPath = Path.Combine(directory, $"improvement-replay-fixture-policy{policy}.json");
            Program.Save(witnessPath,
                new DyadicGpuWitness(512, 20261211, replayFixture.Walks[0], replayFixture.Steps[0], continuationBounds, expandedInitial, replayFixture.Selected[0], policy));
            ReplayWitness(witnessPath);
        }
        string certificatePath = "results/dyadic-reachability/certificate.json";
        if (!File.Exists(certificatePath))
            DyadicReachability.Run();
        DyadicCertificate certificate = JsonSerializer.Deserialize<DyadicCertificate>(File.ReadAllText(certificatePath))!;
        var encoded = EncodePath(certificate.Initial, certificate.Bounds, certificate.Moves);
        Stopwatch timer = Stopwatch.StartNew();
        var replay = Replay(certificate.Initial, certificate.Bounds, encoded.Operations, encoded.Before, encoded.After);
        if (replay.Statuses.Any(status => status != 1) || !Equal(replay.Terms, certificate.Target))
            throw new InvalidOperationException("CUDA reachability certificate replay mismatch");
        DyadicRules.Check(replay.Terms, 4);
        Program.Save(Path.Combine(directory, "best.json"),
            DyadicReachability.Export(replay.Terms, "CUDA replay of published rank-48 reachability target; not discovery"));
        Program.Save(Path.Combine(directory, "report.json"), new
        {
            verified = true,
            primitiveMoves = unitResult.Statuses.Length,
            invalidMovesRejected = rejected,
            differentialTraceSteps = traceSteps,
            exactWithinTraceRepeats = new
            {
                bridge = new { outcomes = checkedOutcomes[3], repeats = repeatedOutcomes[3] },
                bridgeTabu = new { outcomes = checkedOutcomes[4], repeats = repeatedOutcomes[4] }
            },
            policiesTested = new[] { "explore", "guided", "mixed", "bridge", "bridge-tabu" },
            continuationMatches = true,
            nonzeroStepWitnessReplay = true,
            certificateMoves = replay.Statuses.Length,
            everyConsumedAndProducedCoefficientMatchesCpu = true,
            peakSlots = replay.Peak,
            finalRank = replay.Terms.Length,
            certificateSha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(certificatePath))),
            replayWallSeconds = timer.Elapsed.TotalSeconds,
            scope = "CUDA rule implementation, exact CPU differential traces and target-informed rank-49 to rank-48 path replay; not blind rediscovery"
        });
        Console.WriteLine($"CUDA dyadic tests passed: {unitResult.Statuses.Length} primitive moves, {rejected} rejected moves, {traceSteps} differential steps, {replay.Statuses.Length} certificate moves; peak {replay.Peak}, final rank {replay.Terms.Length}");
    }

    private static (DyadicOperation[] Operations, int[] Before, int[] After) EncodePath(DyadicTerm[] initial, DyadicBounds bounds, DyadicMove[] moves)
    {
        IndexedDyadicState state = new(initial, bounds);
        DyadicOperation[] operations = new DyadicOperation[moves.Length];
        int[] before = new int[moves.Length * 96], after = new int[moves.Length * 96];
        for (int index = 0; index < moves.Length; index++)
        {
            DyadicMove move = moves[index];
            operations[index] = Encode(move, state);
            if (!state.TryApply(operations[index], out DyadicMove? actual) || actual == null || !Pack(actual.Before).SequenceEqual(Pack(move.Before)) || !Pack(actual.After).SequenceEqual(Pack(move.After)))
                throw new InvalidOperationException("CPU indexed encoding mismatch");
            Pack(move.Before).CopyTo(before, index * 96);
            Pack(move.After).CopyTo(after, index * 96);
        }
        return (operations, before, after);
    }

    internal static void RecoveryBenchmark()
    {
        const int trials = 96, walks = 128, steps = 64;
        const uint seed = 20261213;
        DyadicBounds bounds = new(64, 2, 8);
        DyadicTerm[] reference = DyadicReachability.Reference();
        DyadicRules.Check(reference, 4);
        Random random = new((int)seed);
        List<object> records = [];
        int[] recovered = new int[5];
        double[] milliseconds = new double[5];
        string directory = $"results/dyadic-gpu-recovery-{seed}";
        Directory.CreateDirectory(directory);
        for (int trial = 0; trial < trials; trial++)
        {
            int leg = trial % 3, first = random.Next(reference.Length);
            int second = (first + 1 + random.Next(reference.Length - 1)) % reference.Length;
            DyadicMove split = DyadicRules.Split(reference[first], leg, reference[second].Factor(leg));
            DyadicMove flip = DyadicRules.Flip(split.After[0], reference[second], leg, trial % 2 == 0 ? 1 : -1, 1);
            DyadicTerm[] scrambled = [.. reference, split.After[1]];
            scrambled[first] = flip.After[0];
            scrambled[second] = flip.After[1];
            if (trial >= trials / 2)
            {
                DyadicMove extra = DyadicRules.Flip(scrambled[first], scrambled[^1], (leg + 2) % 3, 1, 1);
                scrambled[first] = extra.After[0];
                scrambled[^1] = extra.After[1];
            }
            random.Shuffle(scrambled);
            _ = new DyadicState(scrambled, 4, bounds);
            DyadicRules.Check(scrambled, 4);
            if (scrambled.Any(term => term.IsZero) || scrambled.Any(left => scrambled.Any(right =>
                !ReferenceEquals(left, right) && Enumerable.Range(0, 3).Count(axis => left.Factor(axis).SequenceEqual(right.Factor(axis))) >= 2)))
                throw new InvalidOperationException($"Trivial rank-recovery fixture {trial}");
            foreach (int policy in new[] { 1, 3, 4 })
            {
                DyadicGpuBatch batch = Batch(scrambled, bounds, walks, steps, seed + (uint)trial, true, false, policy: policy);
                DyadicTerm[] candidate = batch.Selected[0];
                DyadicRules.Check(candidate, 4);
                if (candidate.Length <= reference.Length)
                    recovered[policy]++;
                milliseconds[policy] += batch.Milliseconds;
                string name = policy switch { 1 => "guided", 3 => "bridge", _ => "bridge-tabu" };
                string path = Path.Combine(directory, $"improvement-{name}-{trial:D2}.json");
                Program.Save(path, new DyadicGpuWitness(512, seed + (uint)trial, batch.Walks[0], batch.Steps[0], bounds, scrambled, candidate, policy));
                ReplayWitness(path);
                records.Add(new { trial, flips = trial < trials / 2 ? 1 : 2, policy = name, rank = candidate.Length, batch.Milliseconds });
            }
        }
        Program.Save(Path.Combine(directory, "report.json"), new
        {
            trials,
            walks,
            steps,
            seed,
            guided = recovered[1],
            bridge = recovered[3],
            bridgeTabu = recovered[4],
            guidedGpuMs = milliseconds[1],
            bridgeGpuMs = milliseconds[3],
            bridgeTabuGpuMs = milliseconds[4],
            records,
            scope = "Target-informed rank-49 fixtures from the published rank-48 formula. Recovery measures local reductions only."
        });
        Console.WriteLine($"Rank-48 recovery on {trials} target-informed trials: guided {recovered[1]}, bridge {recovered[3]}, bridge-tabu {recovered[4]}");
    }

    internal static void Benchmark()
    {
        DyadicTerm[] initial = DyadicReachability.StartingFormula();
        DyadicBounds bounds = new(4096, 2, 8);
        List<object> results = [];
        foreach (int walks in new[] { 256, 1024, 4096 })
        {
            List<double> gpu = [], wall = [];
            for (int trial = 0; trial < 5; trial++)
            {
                Stopwatch timer = Stopwatch.StartNew();
                DyadicGpuBatch batch = Batch(initial, bounds, walks, 256, 20261211 + (uint)trial, true, true);
                foreach (DyadicTerm[] selected in batch.Selected)
                    if (selected.Length > 0)
                        DyadicRules.Check(selected, 4);
                if (trial > 0)
                {
                    gpu.Add(batch.Milliseconds);
                    wall.Add(timer.Elapsed.TotalMilliseconds);
                }
            }
            double median = Benchmarks.Percentile(wall.ToArray(), .5);
            results.Add(new
            {
                walks,
                steps = 256,
                capacity = bounds.MaximumTerms,
                magnitude = bounds.MaximumMagnitude,
                denominator = bounds.MaximumDenominator,
                gpuMedianMs = Benchmarks.Percentile(gpu.ToArray(), .5),
                checkedWallMedianMs = median,
                proposalsPerSecond = walks * 256.0 * 1000 / median,
                deviceStateBytes = (long)walks * (bounds.MaximumTerms * (48 * 4 + 3 * 8) + initial.Length * 48 * 4),
                warmups = 1,
                trials = 4
            });
        }
        Program.Save("results/dyadic-gpu-benchmarks.json", results);
        Console.WriteLine(JsonSerializer.Serialize(results, Program.Json));
    }

    internal static void ReplayWitness(string path)
    {
        DyadicGpuWitness witness = JsonSerializer.Deserialize<DyadicGpuWitness>(File.ReadAllText(path))!;
        if (witness.Grid != 512 || witness.Walk < 0 || witness.Walk >= 8192 || witness.Steps < 0 || witness.Steps > 1048576 || witness.Policy < 0 || witness.Policy > 4)
            throw new InvalidOperationException("Unsupported GPU witness");
        _ = new DyadicState(witness.Initial, 4, witness.Bounds);
        _ = new DyadicState(witness.Candidate, 4, witness.Bounds);
        DyadicRules.Check(witness.Initial, 4);
        DyadicRules.Check(witness.Candidate, 4);
        if (witness.Steps == 0)
        {
            if (!Equal(witness.Initial.Where(term => !term.IsZero), witness.Candidate))
                throw new InvalidOperationException("Zero-step witness mismatch");
        }
        else
        {
            long consumed = 0;
            DyadicGpuBatch? batch = null;
            while (consumed < witness.Steps)
            {
                int steps = (int)Math.Min(1024, witness.Steps - consumed);
                batch = Batch(witness.Initial, witness.Bounds, 1, steps, witness.Seed, consumed == 0, false, (uint)witness.Walk, witness.Policy);
                consumed += steps;
            }
            if (batch == null || !Equal(batch.Selected[0], witness.Candidate))
                throw new InvalidOperationException("CUDA witness replay mismatch");
        }
        Console.WriteLine($"CUDA dyadic witness replay passed: rank {witness.Candidate.Length}, {witness.Steps} steps");
    }
}

internal sealed class IndexedDyadicState
{
    private readonly List<DyadicTerm> terms;
    private readonly Dictionary<string, SortedSet<int>> positions = [];
    private readonly DyadicState state;
    internal DyadicTerm[] Terms => terms.ToArray();

    internal IndexedDyadicState(DyadicTerm[] initial, DyadicBounds bounds)
    {
        state = new(initial, 4, bounds);
        terms = [];
        foreach (DyadicTerm term in initial)
            Append(term);
    }
    internal int Find(DyadicTerm term, int except = -1) => positions[term.Key].First(index => index != except);
    private void AddPosition(DyadicTerm term, int index)
    {
        if (!positions.TryGetValue(term.Key, out SortedSet<int>? entries))
            positions[term.Key] = entries = [];
        entries.Add(index);
    }
    private void DeletePosition(DyadicTerm term, int index)
    {
        SortedSet<int> entries = positions[term.Key];
        entries.Remove(index);
        if (entries.Count == 0)
            positions.Remove(term.Key);
    }
    private void Append(DyadicTerm term)
    {
        AddPosition(term, terms.Count);
        terms.Add(term);
    }
    private void Set(int index, DyadicTerm term)
    {
        DeletePosition(terms[index], index);
        terms[index] = term;
        AddPosition(term, index);
    }
    private void Remove(int index)
    {
        int last = terms.Count - 1;
        if (index != last)
            Set(index, terms[last]);
        DeletePosition(terms[last], last);
        terms.RemoveAt(last);
    }

    internal bool TryApply(DyadicOperation operation, out DyadicMove? move)
    {
        move = null;
        if (operation.Kind < 0 || operation.Kind > 5 || operation.Leg < 0 || operation.Leg > 2)
            return false;
        if (operation.Kind != 5 && (operation.First < 0 || operation.First >= terms.Count))
            return false;
        if ((operation.Kind == 1 || operation.Kind == 3) && (operation.Second < 0 || operation.Second >= terms.Count || operation.Second == operation.First))
            return false;
        if ((operation.Kind == 2 || operation.Kind == 3) && (operation.Numerator > int.MaxValue || operation.Numerator < -int.MaxValue || operation.Denominator > int.MaxValue || operation.Denominator < -int.MaxValue || operation.Denominator == 0))
            return false;
        try
        {
            move = operation.Kind switch
            {
                0 => DyadicRules.Split(terms[operation.First], operation.Leg, operation.Auxiliary[..16].ToArray()),
                1 => DyadicRules.Merge(terms[operation.First], terms[operation.Second], operation.Leg),
                2 => DyadicRules.Scale(terms[operation.First], operation.Leg, operation.Other, operation.Numerator, operation.Denominator),
                3 => DyadicRules.Flip(terms[operation.First], terms[operation.Second], operation.Leg, operation.Numerator, operation.Denominator),
                4 => new("drop-zero", operation.Leg, 0, 0, 1, [terms[operation.First]], []),
                5 => new("insert-zero", operation.Leg, 0, 0, 1, [], DyadicGpu.Unpack(operation.Auxiliary, 1)),
                _ => throw new InvalidOperationException("Unsupported rule")
            };
            state.Apply(move);
        }
        catch (InvalidOperationException)
        {
            move = null;
            return false;
        }
        catch (ArgumentOutOfRangeException)
        {
            move = null;
            return false;
        }
        catch (OverflowException)
        {
            move = null;
            return false;
        }
        switch (operation.Kind)
        {
            case 0:
                Set(operation.First, move.After[0]);
                Append(move.After[1]);
                break;
            case 1:
                Set(operation.First, move.After[0]);
                Remove(operation.Second);
                break;
            case 2:
                Set(operation.First, move.After[0]);
                break;
            case 3:
                Set(operation.First, move.After[0]);
                Set(operation.Second, move.After[1]);
                break;
            case 4:
                Remove(operation.First);
                break;
            case 5:
                Append(move.After[0]);
                break;
        }
        return true;
    }
}
