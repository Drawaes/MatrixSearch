using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

[StructLayout(LayoutKind.Sequential)]
internal record struct PackedTerm(ulong First, ulong Second, ulong Third);
internal record FlipState(int Version, uint NextSeed, long Walks, long Steps, long LegalMoves, int VerifiedImprovements, double Seconds, Scheme[] Best, int ScheduleImprovements = 0);
internal record SelectedFlipBatch(PackedTerm[] Winners, int[] Indices, ulong LegalMoves, float Milliseconds, double WallSeconds);

internal static partial class FlipSearch
{
    [LibraryImport("matrix_flips", EntryPoint = "flip_batch")]
    private static unsafe partial int Batch(PackedTerm* initial, PackedTerm* winners, ulong* statistics, int rank, int dimension,
        int steps, int count, uint seed, int bound, int packed, int plus, out float milliseconds);
    [LibraryImport("matrix_flips", EntryPoint = "flip_batch_selected")]
    private static unsafe partial int SelectedBatch(PackedTerm* initial, PackedTerm* winners, int* indices, ulong* summary, int rank,
        int dimension, int steps, int count, uint seed, int bound, int packed, int plus,
        out float milliseconds);
    [LibraryImport("matrix_flips", EntryPoint = "flip_device_info")]
    internal static partial int DeviceInfo(out int multiprocessors, out int maximumThreads);

    internal static ulong Encode(int[] factor, bool packed)
    {
        ulong result = 0;
        for (int index = 0; index < factor.Length; index++)
        {
            if (packed && Math.Abs(factor[index]) > 1)
                throw new InvalidOperationException("Ternary encoding overflow");
            result |= packed ? factor[index] == 0 ? 0 : 1UL << (index + (factor[index] < 0 ? 16 : 0)) : (ulong)(factor[index] & 15) << (4 * index);
        }
        return result;
    }

    private static int[] Decode(ulong factor, int dimension, bool packed) => Enumerable.Range(0, dimension).Select(index => packed ? (int)((factor >> index) & 1) - (int)((factor >> (index + 16)) & 1) : (int)((factor >> (4 * index)) & 15) is int value && value >= 8 ? value - 16 : value).ToArray();

    internal static Scheme Decode(PackedTerm[] terms, int walk, int side, bool packed, uint seed, int steps) => new(side, $"GPU walk seed={seed} index={walk} steps={steps} packed={packed}",
        terms.Skip(walk * 64).Take(64).Where(term => term.First != 0 && term.Second != 0 && term.Third != 0).Select(term => new Term(Decode(term.First, side * side, packed), Decode(term.Second, side * side, packed), Decode(term.Third, side * side, packed))).ToArray());

    internal static unsafe (PackedTerm[] Winners, ulong[] Statistics, float Milliseconds, double WallSeconds) RunBatch(Scheme scheme, int count, int steps, uint seed, int bound, bool packed, bool plus)
    {
        PackedTerm[] initial = new PackedTerm[64], winners = new PackedTerm[count * 64];
        ulong[] statistics = new ulong[count * 2];
        for (int index = 0; index < scheme.Terms.Length; index++)
            initial[index] = new(Encode(scheme.Terms[index].U, packed), Encode(scheme.Terms[index].V, packed), Encode(scheme.Terms[index].W, packed));
        Stopwatch timer = Stopwatch.StartNew();
        fixed (PackedTerm* source = initial, destination = winners)
        fixed (ulong* stats = statistics)
        {
            int status = Batch(source, destination, stats, scheme.Terms.Length, scheme.Side * scheme.Side, steps, count,
                seed, bound, packed ? 1 : 0, plus ? 1 : 0, out float milliseconds);
            if (status != 0)
                throw new InvalidOperationException($"CUDA flip error {status}");
            return (winners, statistics, milliseconds, timer.Elapsed.TotalSeconds);
        }
    }

    internal static int Additions(Scheme scheme) => scheme.Terms.Sum(term => term.U.Count(value => value != 0) + term.V.Count(value => value != 0) + term.W.Count(value => value != 0)) - 2 * scheme.Terms.Length - scheme.Side * scheme.Side;

    internal static unsafe SelectedFlipBatch RunSelected(Scheme scheme, int count, int steps, uint seed, int bound, bool packed, bool plus)
    {
        PackedTerm[] initial = new PackedTerm[64], winners = new PackedTerm[320];
        int[] indices = new int[5];
        ulong legalMoves = 0;
        for (int index = 0; index < scheme.Terms.Length; index++)
            initial[index] = new(Encode(scheme.Terms[index].U, packed), Encode(scheme.Terms[index].V, packed), Encode(scheme.Terms[index].W, packed));
        Stopwatch timer = Stopwatch.StartNew();
        fixed (PackedTerm* source = initial, target = winners)
        fixed (int* selectedIndices = indices)
        {
            int status = SelectedBatch(source, target, selectedIndices, &legalMoves, scheme.Terms.Length,
                scheme.Side * scheme.Side, steps, count, seed, bound, packed ? 1 : 0, plus ? 1 : 0,
                out float milliseconds);
            if (status != 0)
                throw new InvalidOperationException($"CUDA selected flip error {status}");
            return new(winners, indices, legalMoves, milliseconds, timer.Elapsed.TotalSeconds);
        }
    }

    internal static Scheme DecodeSelected(SelectedFlipBatch batch, int slot, int side, bool packed, uint seed, int steps) => Decode(batch.Winners, slot, side, packed, seed, steps) with { Origin = $"GPU walk seed={seed} index={batch.Indices[slot]} steps={steps} packed={packed}" };
    private static int Score(Scheme scheme) => scheme.Terms.Length * 100000 + Additions(scheme);

    internal static void Run(string[] args)
    {
        double minutes = 15;
        for (int index = 1; index < args.Length; index++)
            if (args[index] == "--minutes")
                minutes = double.Parse(args[++index]);
        Scheme[] imported = JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText("results/imported-schemes.json"))!;
        Dictionary<int, Scheme> best = imported.GroupBy(scheme => scheme.Side).ToDictionary(group => group.Key, group => group.MinBy(Score)!);
        Dictionary<int, Scheme> schedules = imported.GroupBy(scheme => scheme.Side).ToDictionary(group => group.Key, group => group.MinBy(scheme => Formulas.Generate(scheme, "", "", false))!);
        uint seed = 20261211;
        long walks = 0, stepsTotal = 0, legalMoves = 0;
        int improvements = 0, scheduleImprovements = 0;
        double priorSeconds = 0;
        if (args.Contains("--resume"))
        {
            FlipState state = JsonSerializer.Deserialize<FlipState>(File.ReadAllText("results/flip-checkpoint.json"))!;
            seed = state.NextSeed;
            walks = state.Walks;
            stepsTotal = state.Steps;
            legalMoves = state.LegalMoves;
            improvements = state.VerifiedImprovements;
            priorSeconds = state.Seconds;
            scheduleImprovements = state.ScheduleImprovements;
            best = state.Best.ToDictionary(scheme => scheme.Side);
            if (File.Exists("results/schedule-winners.json"))
                schedules = JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText("results/schedule-winners.json"))!.ToDictionary(scheme => scheme.Side);
        }
        Dictionary<int, int> scheduleCosts = schedules.ToDictionary(pair => pair.Key, pair => Formulas.Generate(pair.Value, "", "", false));
        Stopwatch watch = Stopwatch.StartNew();
        bool cancelled = false;
        Console.CancelKeyPress += (_, eventArgs) =>
{
    eventArgs.Cancel = true;
    cancelled = true;
};
        List<object> tuning = [];
        foreach (Scheme scheme in imported.Take(1))
        {
            var first = RunBatch(scheme, 4, 256, seed, 1, true, true);
            var replay = RunBatch(scheme, 4, 256, seed, 1, true, true);
            var unpacked = RunBatch(scheme, 4, 256, seed, 1, false, true);
            if (!first.Winners.SequenceEqual(replay.Winners))
                throw new InvalidOperationException("GPU deterministic replay failed");
            for (int index = 0; index < 4; index++)
            {
                Scheme packedScheme = Decode(first.Winners, index, scheme.Side, true, seed, 256);
                Scheme unpackedScheme = Decode(unpacked.Winners, index, scheme.Side, false, seed, 256);
                Formulas.Check(packedScheme);
                Formulas.Check(unpackedScheme);
                if (JsonSerializer.Serialize(packedScheme.Terms) != JsonSerializer.Serialize(unpackedScheme.Terms))
                    throw new InvalidOperationException("Packed/nibble replay mismatch");
            }
        }
        foreach (bool packed in new[] { false, true })
            foreach (int steps in new[] { 256, 1024 })
            {
                Scheme scheme = imported[0];
                RunBatch(scheme, 256, steps, seed, 1, packed, true);
                List<double> kernel = [], wall = [];
                long moves = 0;
                for (int trial = 0; trial < 5; trial++)
                {
                    var batch = RunBatch(scheme, 256, steps, seed + (uint)trial, 1, packed, true);
                    kernel.Add(batch.Milliseconds);
                    wall.Add(batch.WallSeconds * 1000);
                    moves += (long)batch.Statistics.Where((_, index) => index % 2 == 0).Aggregate(0UL, (sum, value) => sum + value);
                    for (int index = 0; index < 4; index++)
                        Formulas.Check(Decode(batch.Winners, index, scheme.Side, packed, seed + (uint)trial, steps));
                }
                tuning.Add(new { packed, steps, walks = 256, kernelMilliseconds = kernel, wallMilliseconds = wall, legalMoves = moves });
            }
        Program.Save("results/flip-tuning.json", tuning);
        double savedAt = 0;
        while (watch.Elapsed.TotalMinutes < minutes && !cancelled && !File.Exists("results/stop-flips"))
        {
            int side = seed % 2 == 0 ? 3 : 4;
            Scheme initial = seed % 5 == 0 ? imported[(int)(seed % (uint)imported.Length)] : best[side];
            side = initial.Side;
            bool packed = initial.Terms.All(term => term.U.Concat(term.V).Concat(term.W).All(value => Math.Abs(value) <= 1)) && seed % 4 != 0;
            int bound = packed ? 1 : 3;
            const int count = 256, steps = 1024;
            var batch = RunBatch(initial, count, steps, seed, bound, packed, true);
            walks += count;
            stepsTotal += count * steps;
            legalMoves += (long)batch.Statistics.Where((_, index) => index % 2 == 0).Aggregate(0UL, (sum, value) => sum + value);
            for (int index = 0; index < count; index++)
            {
                long proposedScore = (long)batch.Statistics[index * 2 + 1];
                long currentScore = best[side].Terms.Length * 100000L + Additions(best[side]) + 2 * best[side].Terms.Length + side * side;
                if (proposedScore < currentScore)
                {
                    Scheme candidate = Decode(batch.Winners, index, side, packed, seed, steps);
                    Formulas.Check(candidate);
                    Formulas.TestExecution(candidate);
                    if (Score(candidate) < Score(best[side]))
                    {
                        best[side] = candidate;
                        improvements++;
                        RetainSchedule(candidate, index);
                        string path = $"results/flip-improvement-{improvements}.json";
                        Program.Save(path,
                            new
                            {
                                initial,
                                candidate,
                                seed,
                                walk = index,
                                steps,
                                packed,
                                bound,
                                plus = true,
                                elapsedSeconds = priorSeconds + watch.Elapsed.TotalSeconds
                            });
                        Console.WriteLine($"Verified side={side} rank={candidate.Terms.Length} additions={Additions(candidate)} seed={seed} walk={index}");
                    }
                }
            }
            int sampledWalk = (int)(seed % count);
            RetainSchedule(Decode(batch.Winners, sampledWalk, side, packed, seed, steps), sampledWalk);
            seed++;
            if (watch.Elapsed.TotalSeconds - savedAt >= 60)
                Save();

            void RetainSchedule(Scheme candidate, int walk)
            {
                if (candidate.Terms.Length > schedules[side].Terms.Length)
                    return;
                int cost = Formulas.Generate(candidate, "", "", false);
                if (candidate.Terms.Length == schedules[side].Terms.Length && cost >= scheduleCosts[side])
                    return;
                Formulas.Check(candidate);
                Formulas.TestExecution(candidate);
                schedules[side] = candidate;
                scheduleCosts[side] = cost;
                scheduleImprovements++;
                Program.Save($"results/flip-schedule-improvement-{scheduleImprovements}.json",
                    new
                    {
                        initial,
                        candidate,
                        seed,
                        walk,
                        steps,
                        packed,
                        bound,
                        plus = true,
                        elapsedSeconds = priorSeconds + watch.Elapsed.TotalSeconds,
                        additions = cost
                    });
                Console.WriteLine($"Verified schedule side={side} rank={candidate.Terms.Length} additions={cost} seed={seed} walk={walk}");
            }
        }
        Save();

        void Save()
        {
            Program.Save("results/flip-checkpoint.json",
                new FlipState(2, seed, walks, stepsTotal, legalMoves, improvements, priorSeconds + watch.Elapsed.TotalSeconds, best.Values.ToArray(), scheduleImprovements));
            Program.Save("results/executable-winners.json", best.Values.ToArray());
            Program.Save("results/schedule-winners.json", schedules.Values.ToArray());
            Console.WriteLine($"Checkpoint walks={walks} proposals={stepsTotal} legalMoves={legalMoves} verified={improvements} schedules={scheduleImprovements} seconds={priorSeconds + watch.Elapsed.TotalSeconds:F1}");
            savedAt = watch.Elapsed.TotalSeconds;
        }
    }

    internal static void Replay(string path)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = document.RootElement;
        Scheme initial = root.GetProperty("initial").Deserialize<Scheme>()!, expected = root.GetProperty("candidate").Deserialize<Scheme>()!;
        uint seed = root.GetProperty("seed").GetUInt32();
        int steps = root.GetProperty("steps").GetInt32(), walk = root.GetProperty("walk").GetInt32(), bound = root.GetProperty("bound").GetInt32();
        bool packed = root.GetProperty("packed").GetBoolean();
        int count = root.TryGetProperty("count", out JsonElement countElement) ? countElement.GetInt32() : 256;
        var batch = RunBatch(initial, count, steps, seed, bound, packed, true);
        Scheme actual = Decode(batch.Winners, walk, initial.Side, packed, seed, steps);
        Formulas.Check(actual);
        if (JsonSerializer.Serialize(actual.Terms) != JsonSerializer.Serialize(expected.Terms))
            throw new InvalidOperationException("Saved flip replay mismatch");
        Console.WriteLine($"Replayed {path}, rank={actual.Terms.Length}");
    }
}
