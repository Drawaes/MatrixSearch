using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class Native
{
    [LibraryImport("matrix_cuda", EntryPoint = "gpu_info")]
    internal static partial int Info(out int major, out int minor, out nuint freeBytes, out nuint totalBytes);
    [LibraryImport("matrix_cuda", EntryPoint = "score_batch")]
    internal static unsafe partial int Score(ScoreInput* inputs, ScoreOutput* outputs, int count, double target, out float milliseconds);
    [LibraryImport("matrix_cuda", EntryPoint = "score_batch_pinned")]
    internal static unsafe partial int ScorePinned(ScoreInput* inputs, ScoreOutput* outputs, int count, double target, out float milliseconds);
}

[StructLayout(LayoutKind.Sequential)]
internal record struct ScoreInput(double Alpha, double Beta, double SumLogM, double Stages);
[StructLayout(LayoutKind.Sequential)]
internal record struct ScoreOutput(double K, double LogR, double LogM, double Phi);
internal record Spec(string name, string target, int t, int[][] runs, int ramp_R, int N, long k);
internal record ScheduleCandidate(int D, int L, int R, int[] Sequence, int N, double Target, ScoreInput Input, ScoreOutput Output)
{
    internal string StructureKey => $"{D}:{R}:" + string.Join(',', Sequence.SkipWhile(arity => arity == D));
    internal Spec Spec
    {
        get
        {
            List<int[]> runs = [new[] { D, L }];
            foreach (int arity in Sequence)
                if (runs[^1][0] == arity) runs[^1][1]++;
                else runs.Add([arity, 1]);
            return new("search", Target.ToString("G", CultureInfo.InvariantCulture), 1, runs.ToArray(), R, N, checked((long)Output.K));
        }
    }
}
internal record PathState(int R, int[] Sequence, long C, long B);
internal record SearchState(int Version, ulong RandomState, long Iterations, double ElapsedSeconds, ScheduleCandidate[] Best, int Accepted, double GpuMilliseconds = 0, double CertificationSeconds = 0, long GpuMeasuredSinceIteration = 0, ScheduleCandidate[]? Frontier = null, long FrontierStartedAtIteration = 0);

internal static class Program
{
    internal static readonly JsonSerializerOptions Json = new() { WriteIndented = true, NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals };
    private static readonly Dictionary<int, double[]> LogModes = new();
    private static bool cancelled;
    private static ulong randomState = 20261211;

    private static int Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        Console.CancelKeyPress += (_, eventArgs) => { eventArgs.Cancel = true; cancelled = true; };
        Directory.CreateDirectory("results");
        try
        {
            string command = args.FirstOrDefault() ?? "test";
            if (command == "test") Test();
            else if (command == "search") Search(args);
            else if (command == "verify") Verify(args[1], args.Length > 2 ? args[2] : "results/verified.json");
            else if (command == "formulas") Formulas.Run(args);
            else if (command == "benchmark") Benchmarks.Run(args);
            else if (command == "recurrence") Recurrence.Test();
            else if (command == "flips") FlipSearch.Run(args);
            else if (command == "structural") StructuralSearch.Run(args);
            else if (command == "structural-test") StructuralSearch.Test();
            else if (command == "flip-parallel-bench") FlipParallelBench.Run();
            else if (command == "dyadic-test") DyadicReachability.Test();
            else if (command == "dyadic-reachability") DyadicReachability.Run();
            else if (command == "dyadic-search") DyadicSearch.Run(args);
            else if (command == "dyadic-gpu") DyadicGpuSearch.Run(args);
            else if (command == "dyadic-gpu-test") DyadicGpu.Test();
            else if (command == "dyadic-gpu-bench") DyadicGpu.Benchmark();
            else if (command == "dyadic-gpu-recovery") DyadicGpu.RecoveryBenchmark();
            else if (command == "orbit-search") OrbitSearch.Run(args);
            else if (command == "rank-orbit-test") RankGpu.OrbitTests();
            else if (command == "rank-screen-audit") RankGpu.ReplayRestrictions(args[1]);
            else if (command == "rank-singular-audit") RankGpu.SingularAudit(args[1..]);
            else if (command == "rank-discovery") RankGpu.Discovery(args);
            else if (command == "rank-polish") RankGpu.DiscoveryPolish(args);
            else if (command == "rank-gpu-test") RankGpu.Test(args);
            else if (command == "rank-structural-test") RankGpu.TestStructural();
            else if (command == "rank-space-bench") RankGpu.SpaceBenchmark();
            else if (command == "rank-analytic") RankGpu.Analytic(args);
            else if (command == "rank-repair-bench") RankGpu.RepairBenchmark(args);
            else if (command == "rank-discovery-bench") RankGpu.DiscoveryBench(args);
            else if (command == "rank-group-bench") RankGpu.GroupBenchmark(args);
            else if (command == "rank-campaign") RankCampaign.Run(args);
            else if (command is "rank-gpu" or "rank-gpu-blind") RankGpu.Run(args);
            else if (command == "orbit-benchmark") Benchmarks.RunOrbit(args);
            else if (command == "dyadic-gpu-replay") DyadicGpu.ReplayWitness(args[1]);
            else if (command == "orderbench") OrderBench.Execute();
            else if (command == "scorebench") ScoreBench();
            else if (command == "generate")
                foreach (Scheme scheme in JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText("results/schedule-winners.json"))!) Formulas.Generate(scheme, $"src/GeneratedSide{scheme.Side}.cs", $"GeneratedSide{scheme.Side}");
            else if (command == "generated-test") GeneratedTest();
            else if (command == "cpu-flips") CpuFlips.Run();
            else if (command == "replay-flip") FlipSearch.Replay(args[1]);
            else if (command == "order-dp") OrderOptimizer.Test();
            else if (command == "report") Report.Run();
            else throw new ArgumentException("Commands: test, search, verify, formulas, benchmark");
            return 0;
        }
        catch (Exception exception) { Console.Error.WriteLine(exception); return 1; }
    }

    internal static void Save(string path, object value, string? backup = null) =>
        Publish(path, output => JsonSerializer.Serialize(output, value, Json), backup, optionalUpdate: false);

    internal static void SaveCheckpoint(string path, ReadOnlyMemory<byte> snapshot, string? backup) =>
        Publish(path, output => output.Write(snapshot.Span), backup, optionalUpdate: false);

    // A monitoring reader on Windows can temporarily prevent replacement.
    // Only an intermediate report can be skipped. The initial and terminal
    // reports, checkpoints, manifests and certificates must be published.
    internal static bool SaveStatus(string path, object value, bool intermediate)
        => Publish(path, output => JsonSerializer.Serialize(output, value, Json), null, intermediate, status: true);

    private static bool Publish(string path, Action<Stream> write, string? backup, bool optionalUpdate, bool status = false)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        // Persist the contents before publishing the replacement name after a power loss.
        using (var output = new FileStream(path + ".tmp", FileMode.Create, FileAccess.Write, FileShare.None))
        {
            write(output);
            output.Flush(flushToDisk: !optionalUpdate);
        }
        // A delete-sharing reader can follow a checkpoint into the backup.
        // Windows then reports ERROR_UNABLE_TO_REMOVE_REPLACED (1175) on
        // the next rotation. Retry the same flushed file, preserving both names.
        int retries = optionalUpdate ? 3 : backup != null || status ? 125 : 8;
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                if (backup != null && File.Exists(path)) File.Replace(path + ".tmp",path,backup,true);
                else File.Move(path + ".tmp", path, true);
                return true;
            }
            catch (Exception error) when (OperatingSystem.IsWindows() &&
                error is UnauthorizedAccessException or IOException && (error.HResult & 0xffff) is 5 or 32 or 33 or 1175)
            {
                if (attempt >= retries)
                {
                    if (optionalUpdate && File.Exists(path)) return false;
                    throw;
                }
                Thread.Sleep(attempt < 5 ? 10 << attempt : backup == null ? 160 : 250);
            }
        }
    }

    // The independent verifiers are invoked as python3 on Linux hosts.
    internal static string Python => OperatingSystem.IsWindows() ? "python" : "python3";

    internal static void Verify(string input, string output)
    {
        ProcessStartInfo info = new(Python) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (string argument in new[] { "-I", "-B", "verify.py", input, "--output", output }) info.ArgumentList.Add(argument);
        using Process process = Process.Start(info)!;
        string text = process.StandardOutput.ReadToEnd();
        string error = process.StandardError.ReadToEnd();
        process.WaitForExit();
        if (process.ExitCode != 0) throw new InvalidOperationException(error);
        Console.WriteLine(text.Trim());
    }

    internal static (BigInteger C, BigInteger B) Step(BigInteger first, BigInteger second, int arity) => (second, ((arity + 2) * first + second + arity - 2) / arity);

    internal static BigInteger Side(int arity, int length, int ramp, int[] sequence)
    {
        BigInteger first = ramp, second = ramp;
        foreach (int variable in sequence.Reverse()) (first, second) = Step(first, second, variable);
        for (int stage = 0; stage < length; stage++) (first, second) = Step(first, second, arity);
        return first + second - 1;
    }

    internal static int[] Mode(int width, int arity)
    {
        int[] weights = [arity - 1, 2, 1];
        int[] counts = weights.Select(weight => Math.Max(0, width * weight / (arity + 2) - 1)).ToArray();
        for (int left = width - counts.Sum(); left > 0; left--)
        {
            int best = 0;
            for (int index = 1; index < 3; index++)
                if ((long)weights[index] * (counts[best] + 1) > (long)weights[best] * (counts[index] + 1)) best = index;
            counts[best]++;
        }
        for (int first = 0; first < 3; first++)
            for (int second = 0; second < 3; second++)
                if (counts[second] > 0 && (long)weights[first] * counts[second] > (long)weights[second] * (counts[first] + 1))
                    throw new InvalidOperationException("Mode exchange test failed");
        return counts;
    }

    private static double[] Modes(int width)
    {
        if (LogModes.TryGetValue(width, out double[]? cached)) return cached;
        double[] modes = new double[256];
        for (int arity = 2; arity < modes.Length; arity++)
        {
            int[] counts = Mode(width, arity);
            modes[arity] = LogFactorial(width) - counts.Sum(LogFactorial) + counts[0] * Math.Log(arity - 1) + counts[1] * Math.Log(2);
        }
        if (LogModes.Count > 512) LogModes.Clear();
        LogModes[width] = modes;
        return modes;
    }

    private static double LogFactorial(int value)
    {
        if (value < 32) { double result = 0; for (int index = 2; index <= value; index++) result += Math.Log(index); return result; }
        double inverse = 1.0 / value, square = inverse * inverse;
        return (value + 0.5) * Math.Log(value) - value + 0.91893853320467274178 + inverse * (1.0 / 12 + square * (-1.0 / 360 + square * (1.0 / 1260 + square * (-1.0 / 1680 + square / 1188))));
    }

    private static ScoreInput Input(int arity, int length, int ramp, int[] sequence, int width, BigInteger side) => InputLog(arity, length, ramp, sequence, width, BigInteger.Log(side));

    private static ScoreInput InputLog(int arity, int length, int ramp, int[] sequence, int width, double logSide)
    {
        double[] modes = Modes(width);
        double logM = length * modes[arity], logD = length * Math.Log(arity);
        foreach (int variable in sequence) { logM += modes[variable]; logD += Math.Log(variable); }
        for (int index = 1; index < ramp; index++)
            foreach (int variable in new[] { 3 * index, 3 * index - 1 }) { logM += modes[variable]; logD += Math.Log(variable); }
        int stages = length + sequence.Length + 2 * (ramp - 1);
        return new(6 * width * logSide + 6 * stages * Math.Log(2), 2 * (logM - width * logD), logM, stages);
    }

    internal static ScoreOutput Evaluate(ScoreInput input, double target)
    {
        if (input.Beta <= 0 || input.Alpha / input.Beta >= target) return new(0, double.PositiveInfinity, double.PositiveInfinity, double.PositiveInfinity);
        double Phi(double power) => input.Alpha / input.Beta + (Math.Log(2) + input.SumLogM + input.Stages * Math.Log(6 * power)) / (power * input.Beta);
        long lower = 0, upper = 1;
        while (Phi(upper) >= target && upper < 1L << 50) upper *= 2;
        if (upper >= 1L << 50) return new(0, double.PositiveInfinity, double.PositiveInfinity, double.PositiveInfinity);
        while (upper - lower > 1)
        {
            long middle = (upper + lower) / 2;
            if (Phi(middle) < target) upper = middle; else lower = middle;
        }
        double logM = 6 * upper * input.SumLogM;
        return new(upper, upper * input.Alpha + logM + input.SumLogM + input.Stages * Math.Log(6 * upper), logM, Phi(upper));
    }

    private static unsafe (ScoreOutput[] Outputs, float Milliseconds) Gpu(ScoreInput[] inputs, double target, bool pinned = false)
    {
        ScoreOutput[] outputs = new ScoreOutput[inputs.Length];
        fixed (ScoreInput* source = inputs)
        fixed (ScoreOutput* destination = outputs)
        {
            int status = pinned ? Native.ScorePinned(source, destination, inputs.Length, target, out float milliseconds) : Native.Score(source, destination, inputs.Length, target, out milliseconds);
            if (status != 0) throw new InvalidOperationException($"CUDA score error {status}");
            return (outputs, milliseconds);
        }
    }

    private static (ScoreOutput[] Outputs, float Milliseconds) Dispatch(ScoreInput[] inputs, double target) => inputs.Length < 2048
        ? (inputs.Select(input => Evaluate(input, target)).ToArray(), 0)
        : Gpu(inputs, target, true);

    private static void Retain(List<ScheduleCandidate> frontier, ScheduleCandidate candidate)
    {
        if (candidate.Output.K == 0) return;
        bool Dominates(ScheduleCandidate first, ScheduleCandidate second) => first.Output.LogR <= second.Output.LogR && first.Output.LogM <= second.Output.LogM && first.Output.Phi <= second.Output.Phi;
        if (frontier.Any(other => Dominates(other, candidate))) return;
        frontier.RemoveAll(other => Dominates(candidate, other));
        frontier.Add(candidate);
    }

    internal static List<PathState> Paths(int maxLength = 3, int minRamp = 2, int maxRamp = 18, int maxArity = 16)
    {
        List<PathState> paths = [];
        void Add(int ramp, int[] sequence)
        {
            BigInteger first = ramp, second = ramp;
            foreach (int arity in sequence.Reverse()) (first, second) = Step(first, second, arity);
            paths.Add(new(ramp, sequence, checked((long)first), checked((long)second)));
            if (sequence.Length < maxLength)
                for (int arity = 2; arity <= maxArity; arity++) Add(ramp, [.. sequence, arity]);
        }
        for (int ramp = minRamp; ramp <= maxRamp; ramp++) Add(ramp, []);
        return paths;
    }

    private static string GroupKey(PathState path) => $"{path.R}:" + string.Join(',', path.Sequence.Order());

    private static ScheduleCandidate[] InitialGrid(out object coverage)
    {
        Stopwatch watch = Stopwatch.StartNew();
        List<PathState> paths = Paths();
        var pairs = paths.Select(path => (path.C, path.B)).Distinct().ToArray();
        var groups = paths.GroupBy(GroupKey).ToArray();
        if (paths.Count != 61472 || pairs.Length != 2084 || groups.Length != 13872) throw new InvalidOperationException("Initial coverage mismatch");
        Dictionary<(long, long), BigInteger[]> cache = new();
        foreach ((long initialFirst, long initialSecond) in pairs)
        {
            BigInteger first = initialFirst, second = initialSecond;
            BigInteger[] sides = new BigInteger[17];
            for (int stage = 1; stage <= 1260; stage++)
            {
                (first, second) = Step(first, second, 4);
                if (stage >= 1180 && stage % 5 == 0) sides[(stage - 1180) / 5] = first + second - 1;
            }
            cache.Add((initialFirst, initialSecond), sides);
        }
        double recurrenceSeconds = watch.Elapsed.TotalSeconds;
        ScheduleCandidate[] candidates = new ScheduleCandidate[groups.Length * 17];
        int candidateIndex = 0;
        int paretoPairs = 0;
        foreach (var group in groups)
        {
            PathState[] distinct = group.DistinctBy(path => (path.C, path.B)).ToArray();
            PathState[] survivors = distinct.Where(path => !distinct.Any(other => (other.C < path.C || other.B < path.B) && other.C <= path.C && other.B <= path.B)).ToArray();
            paretoPairs += survivors.Length;
            for (int lengthIndex = 0; lengthIndex < 17; lengthIndex++)
            {
                PathState best = survivors.MinBy(path => cache[(path.C, path.B)][lengthIndex])!;
                int length = 1180 + 5 * lengthIndex;
                candidates[candidateIndex++] = new(4, length, best.R, best.Sequence, 28336, 2.26,
                    Input(4, length, best.R, best.Sequence, 28336, cache[(best.C, best.B)][lengthIndex]), default);
            }
        }
        coverage = new { rawPaths = paths.Count, rawSettings = paths.Count * 17, distinctPairs = pairs.Length, groups = groups.Length,
            scores = candidates.Length, paretoPairs, recurrenceSeconds, preprocessingSeconds = watch.Elapsed.TotalSeconds,
            D = 4, t = 1, ramp = "2..18", sequenceLength = "0..3", sequenceArity = "2..16", L = "1180..1260 step 5", N = 28336,
            classification = "complete combinatorial coverage; floating point scoring is heuristic; survivors independently certified" };
        return candidates;
    }

    private static void Test()
    {
        if (Side(3, 1, 1, [2]) != 3) throw new InvalidOperationException("Small chain side");
        if (!Mode(3, 3).SequenceEqual(new[] { 2, 1, 0 })) throw new InvalidOperationException("Small mode");
        ScheduleCandidate encoded = new(4, 1210, 7, [4, 3, 3], 28336, 2.26, default, new(1, 0, 0, 0));
        if (JsonSerializer.Serialize(encoded.Spec.runs) != "[[4,1211],[3,2]]" || encoded.StructureKey != "4:7:3,3") throw new InvalidOperationException("Run normalization failed");
        BigInteger side = Side(4, 1210, 7, [9, 3, 5]);
        ScoreInput input = Input(4, 1210, 7, [9, 3, 5], 28336, side);
        ScoreOutput output = Evaluate(input, 2.26);
        if (output.K != 1120 || Math.Abs(output.Phi - 2.259999816224) > 1e-10) throw new InvalidOperationException("Improved fixture score");
        int status = Native.Info(out int major, out int minor, out nuint freeBytes, out nuint totalBytes);
        if (status != 0) throw new InvalidOperationException($"CUDA device error {status}");
        var gpu = Gpu([input], 2.26);
        if (gpu.Outputs[0].K != output.K || Math.Abs(gpu.Outputs[0].Phi - output.Phi) > 1e-12) throw new InvalidOperationException("GPU mismatch");
        foreach (var group in Paths(3, 2, 5, 5).GroupBy(GroupKey))
        {
            PathState[] states = group.DistinctBy(path => (path.C, path.B)).ToArray();
            PathState[] frontier = states.Where(path => !states.Any(other => (other.C < path.C || other.B < path.B) && other.C <= path.C && other.B <= path.B)).ToArray();
            for (int length = 0; length <= 12; length++)
                if (group.Min(path => Side(4, length, path.R, path.Sequence)) != frontier.Min(path => Side(4, length, path.R, path.Sequence)))
                    throw new InvalidOperationException("Partial componentwise frontier mismatch");
        }
        Console.WriteLine(JsonSerializer.Serialize(new { passed = true, major, minor, freeBytes = (ulong)freeBytes, totalBytes = (ulong)totalBytes, fixture = output }, Json));
        Save("results/smoke.json", new { passed = true, major, minor, freeBytes = (ulong)freeBytes, totalBytes = (ulong)totalBytes, fixture = output });
    }

    private static void ScoreBench()
    {
        ScheduleCandidate[] grid = InitialGrid(out object coverage);
        ScoreInput[] inputs = grid.Select(candidate => candidate.Input).ToArray();
        ScoreOutput[] cpu = new ScoreOutput[inputs.Length];
        for (int warmup = 0; warmup < 12; warmup++) for (int index = 0; index < inputs.Length; index++) cpu[index] = Evaluate(inputs[index], 2.26);
        Gpu(inputs, 2.26);
        List<double> cpuMs = [], gpuMs = [], kernelMs = [];
        for (int trial = 0; trial < 9; trial++)
        {
            Stopwatch timer = Stopwatch.StartNew();
            for (int index = 0; index < inputs.Length; index++) cpu[index] = Evaluate(inputs[index], 2.26);
            cpuMs.Add(timer.Elapsed.TotalMilliseconds);
            timer.Restart(); var gpu = Gpu(inputs, 2.26); gpuMs.Add(timer.Elapsed.TotalMilliseconds); kernelMs.Add(gpu.Milliseconds);
            for (int index = 0; index < inputs.Length; index++) if (cpu[index].K != gpu.Outputs[index].K) throw new InvalidOperationException("CPU/GPU score mismatch");
        }
        Save("results/score-benchmarks.json", new { coverage, cpuMs, gpuMs, kernelMs, cpuMedianMs = Benchmarks.Percentile(cpuMs.ToArray(), .5), gpuMedianMs = Benchmarks.Percentile(gpuMs.ToArray(), .5), kernelMedianMs = Benchmarks.Percentile(kernelMs.ToArray(), .5) });
        List<object> dispatch = [];
        foreach (int count in new[] { 64, 512, 4096, inputs.Length })
        {
            ScoreInput[] sample = inputs.Take(count).ToArray();
            Gpu(sample, 2.26, true);
            List<double> cpuSmall = [], pageable = [], pinned = [];
            for (int trial = 0; trial < 11; trial++)
            {
                Stopwatch timer = Stopwatch.StartNew();
                for (int index = 0; index < count; index++) cpu[index] = Evaluate(sample[index], 2.26);
                cpuSmall.Add(timer.Elapsed.TotalMilliseconds);
                timer.Restart(); Gpu(sample, 2.26); pageable.Add(timer.Elapsed.TotalMilliseconds);
                timer.Restart(); var result = Gpu(sample, 2.26, true); pinned.Add(timer.Elapsed.TotalMilliseconds);
                for (int index = 0; index < count; index++) if (cpu[index].K != result.Outputs[index].K) throw new InvalidOperationException("Pinned score mismatch");
            }
            dispatch.Add(new { count, cpuMs = cpuSmall, pageableMs = pageable, pinnedMs = pinned });
        }
        Save("results/score-dispatch.json", dispatch);
    }

    private static void GeneratedTest()
    {
        Random random = new(20261211);
        foreach (int side in new[] { 2, 3, 4 })
            for (int trial = 0; trial < 1000; trial++)
            {
                long[] left = Enumerable.Range(0, side * side).Select(_ => (long)random.Next(-100, 101)).ToArray();
                long[] right = Enumerable.Range(0, side * side).Select(_ => (long)random.Next(-100, 101)).ToArray();
                long[] output = new long[side * side];
                if (side == 2) GeneratedRankSeven.Multiply(left, right, output);
                else if (side == 3) GeneratedSide3.Multiply(left, right, output);
                else GeneratedSide4.Multiply(left, right, output);
                for (int row = 0; row < side; row++)
                    for (int column = 0; column < side; column++)
                    {
                        BigInteger expected = 0;
                        for (int inner = 0; inner < side; inner++) expected += (BigInteger)left[row * side + inner] * right[inner * side + column];
                        if (output[row * side + column] != expected) throw new InvalidOperationException("Generated execution mismatch");
                    }
            }
        Save("results/generated-execution-tests.json", new { passed = true, cases = 3000, oracle = "BigInteger schoolbook", seed = 20261211 });
        Console.WriteLine("3,000 generated-path products match the BigInteger oracle");
    }

    private static ulong Next()
    {
        randomState ^= randomState >> 12; randomState ^= randomState << 25; randomState ^= randomState >> 27;
        return randomState * 2685821657736338717UL;
    }
    private static int Random(int minimum, int maximum) => minimum + (int)(Next() % (uint)(maximum - minimum));

    private static void Search(string[] args)
    {
        double minutes = 45;
        string checkpoint = "results/family-checkpoint.json";
        for (int index = 1; index < args.Length; index++)
        {
            if (args[index] == "--minutes") minutes = double.Parse(args[++index]);
            else if (args[index] == "--checkpoint") checkpoint = args[++index];
        }
        Stopwatch watch = Stopwatch.StartNew();
        Dictionary<double, List<ScheduleCandidate>> best = new() { [2.26] = [], [2.255] = [], [2.2525] = [] };
        double priorSeconds = 0, lastSave = 0;
        long iterations = 0;
        int accepted = 0;
        Dictionary<double, List<ScheduleCandidate>> frontiers = new() { [2.26] = [], [2.255] = [], [2.2525] = [] };
        long frontierStartedAtIteration = 0;
        double gpuMilliseconds = 0, certificationSeconds = 0;
        long gpuMeasuredSinceIteration = 0;
        if (args.Contains("--resume") && File.Exists(checkpoint))
        {
            SearchState state = JsonSerializer.Deserialize<SearchState>(File.ReadAllText(checkpoint), Json)!;
            randomState = state.RandomState; iterations = state.Iterations; priorSeconds = state.ElapsedSeconds; accepted = state.Accepted;
            gpuMilliseconds = state.GpuMilliseconds; certificationSeconds = state.CertificationSeconds;
            gpuMeasuredSinceIteration = state.GpuMeasuredSinceIteration == 0 ? iterations : state.GpuMeasuredSinceIteration;
            foreach (ScheduleCandidate candidate in state.Best) best[candidate.Target].Add(candidate);
            frontierStartedAtIteration = state.Frontier == null ? iterations : state.FrontierStartedAtIteration;
            foreach (ScheduleCandidate candidate in state.Frontier ?? state.Best) Retain(frontiers[candidate.Target], candidate);
            if (state.Frontier == null)
            {
                ScheduleCandidate[] grid = InitialGrid(out _);
                foreach (ScheduleCandidate candidate in grid) Retain(frontiers[candidate.Target], candidate with { Output = Evaluate(candidate.Input, candidate.Target) });
            }
            Console.WriteLine($"Resumed {iterations} candidates, {priorSeconds:F2} prior seconds");
        }
        else
        {
            ScheduleCandidate[] grid = InitialGrid(out object coverage);
            Save("results/coverage.json", coverage);
            Console.WriteLine(JsonSerializer.Serialize(coverage));
            ScoreInput[] inputs = grid.Select(candidate => candidate.Input).ToArray();
            Gpu(inputs, 2.26);
            List<double> cpuTimes = [], gpuTimes = [], kernelTimes = [];
            ScoreOutput[] cpu = new ScoreOutput[inputs.Length];
            ScoreOutput[] gpu = [];
            for (int trial = 0; trial < 7; trial++)
            {
                Stopwatch timer = Stopwatch.StartNew();
                for (int index = 0; index < inputs.Length; index++) cpu[index] = Evaluate(inputs[index], 2.26);
                cpuTimes.Add(timer.Elapsed.TotalMilliseconds);
                timer.Restart();
                var result = Gpu(inputs, 2.26);
                gpu = result.Outputs; gpuTimes.Add(timer.Elapsed.TotalMilliseconds); kernelTimes.Add(result.Milliseconds);
            }
            for (int index = 0; index < grid.Length; index++)
            {
                if (cpu[index].K != gpu[index].K) throw new InvalidOperationException($"CPU/GPU mismatch at {index}");
                grid[index] = grid[index] with { Output = gpu[index] };
                Retain(frontiers[2.26], grid[index]);
            }
            best[2.26] = grid.Where(candidate => candidate.Output.K > 0).OrderBy(candidate => candidate.Output.LogR).Take(32).ToList();
            iterations += grid.Length;
            Save("results/initial-performance.json", new { cpuMilliseconds = cpuTimes, gpuEndToEndMilliseconds = gpuTimes, gpuKernelMilliseconds = kernelTimes,
                feasible = grid.Count(candidate => candidate.Output.K > 0), processPeakBytes = Process.GetCurrentProcess().PeakWorkingSet64, endToEndSeconds = watch.Elapsed.TotalSeconds });
            Save("results/initial-best.json", best[2.26].Take(8).Select(candidate => candidate.Spec).ToArray());
            Verify("results/initial-best.json", "results/initial-certificates.json");
            Console.WriteLine($"Initial best {JsonSerializer.Serialize(best[2.26][0].Spec)} logR={best[2.26][0].Output.LogR:R}");
            Checkpoint();
        }

        while (!cancelled && watch.Elapsed.TotalMinutes < minutes && !File.Exists("results/stop-family"))
        {
            double target = new[] { 2.26, 2.255, 2.2525 }[Random(0, 3)];
            ScheduleCandidate[] batch = new ScheduleCandidate[512];
            for (int index = 0; index < batch.Length; index++)
            {
                int arity, length, ramp, width;
                int[] sequence;
                if (best[target].Count > 0 && Random(0, 10) < 8)
                {
                    ScheduleCandidate parent = best[target][Random(0, Math.Min(64, best[target].Count))];
                    arity = parent.D; length = parent.L; ramp = parent.R; width = parent.N; sequence = (int[])parent.Sequence.Clone();
                    switch (Random(0, 8))
                    {
                        case 0: length = Math.Max(10, length + Random(-30, 31)); break;
                        case 1: width = Math.Clamp(width + Random(-1000, 1001), 1000, 500000); break;
                        case 2: ramp = Math.Clamp(ramp + Random(-3, 4), 2, 64); break;
                        case 3: if (sequence.Length < 8) sequence = [.. sequence, Random(2, 33)]; break;
                        case 4: if (sequence.Length > 0) sequence[Random(0, sequence.Length)] = Random(2, 33); break;
                        case 5: if (sequence.Length > 1) { int slot = Random(0, sequence.Length - 1); (sequence[slot], sequence[slot + 1]) = (sequence[slot + 1], sequence[slot]); } break;
                        case 6: width = Math.Clamp(width + Random(-8, 9), 1000, 500000); length = Math.Max(10, length + Random(-3, 4)); break;
                        default: if (sequence.Length > 0) { int removed = Random(0, sequence.Length); sequence = sequence.Where((_, slot) => slot != removed).ToArray(); } break;
                    }
                }
                else
                {
                    double scale = .01 / (target - 2.25);
                    arity = Random(Math.Max(2, (int)(3 * Math.Sqrt(scale))), (int)(8 * Math.Sqrt(scale)) + 1);
                    length = Random((int)(700 * scale), (int)(3000 * scale));
                    ramp = Random(2, 40); width = Random((int)(14000 * scale), (int)(60000 * scale));
                    sequence = Enumerable.Range(0, Random(0, 9)).Select(_ => Random(2, 33)).ToArray();
                }
                if (sequence.Length > 3 && index % 16 == 0) sequence = OrderOptimizer.Optimize(arity, length, ramp, sequence).Sequence;
                ScoreInput input = InputLog(arity, length, ramp, sequence, width, Recurrence.LogSide(arity, length, ramp, sequence));
                batch[index] = new(arity, length, ramp, sequence, width, target, input, default);
            }
            var gpuBatch = Dispatch(batch.Select(candidate => candidate.Input).ToArray(), target);
            ScoreOutput[] outputs = gpuBatch.Outputs;
            gpuMilliseconds += gpuBatch.Milliseconds;
            double previousBest = best[target].Count == 0 ? double.PositiveInfinity : best[target][0].Output.LogR;
            for (int index = 0; index < batch.Length; index++)
                if (outputs[index].K > 0) { ScheduleCandidate candidate = batch[index] with { Output = outputs[index] }; best[target].Add(candidate); Retain(frontiers[target], candidate); }
            best[target] = best[target].OrderBy(candidate => candidate.Output.LogR).DistinctBy(candidate => candidate.StructureKey).Take(96).ToList();
            iterations += batch.Length;
            if (best[target].Count > 0 && best[target][0].Output.LogR < previousBest)
            {
                accepted++;
                ScheduleCandidate winner = best[target][0];
                File.AppendAllText("results/improvements.jsonl", JsonSerializer.Serialize(new { elapsed = priorSeconds + watch.Elapsed.TotalSeconds, iterations, candidate = winner }) + Environment.NewLine);
                Console.WriteLine($"Improvement target={target} iteration={iterations} logR={winner.Output.LogR:R} D={winner.D} L={winner.L} R={winner.R} N={winner.N} k={winner.Output.K} seq={string.Join(',', winner.Sequence)}");
            }
            if (watch.Elapsed.TotalSeconds - lastSave >= 60) Checkpoint();
        }
        Checkpoint();

        void Checkpoint()
        {
            ScheduleCandidate[] winners = best.Values.SelectMany(candidates => candidates).ToArray();
            lastSave = watch.Elapsed.TotalSeconds;
            Save(checkpoint, new SearchState(3, randomState, iterations, priorSeconds + lastSave, winners, accepted, gpuMilliseconds, certificationSeconds, gpuMeasuredSinceIteration, frontiers.Values.SelectMany(value => value).ToArray(), frontierStartedAtIteration));
            Spec[] specs = best.Values.Where(candidates => candidates.Count > 0).Select(candidates => candidates[0].Spec).ToArray();
            string serialized = JsonSerializer.Serialize(specs, Json);
            bool changed = !File.Exists("results/best-specs.json") || File.ReadAllText("results/best-specs.json") != serialized;
            Save("results/best-specs.json", specs);
            if (changed || !File.Exists("results/best-certificates.json"))
            {
                Stopwatch certification = Stopwatch.StartNew();
                Verify("results/best-specs.json", "results/best-certificates.json");
                certificationSeconds += certification.Elapsed.TotalSeconds;
                Directory.CreateDirectory("results/certificates");
                File.Copy("results/best-certificates.json", $"results/certificates/family-{iterations}.json", true);
                File.AppendAllText("results/certified-progress.jsonl", JsonSerializer.Serialize(new { iterations, elapsedSeconds = priorSeconds + watch.Elapsed.TotalSeconds, path = $"results/certificates/family-{iterations}.json" }) + Environment.NewLine);
            }
            Save(checkpoint, new SearchState(3, randomState, iterations, priorSeconds + watch.Elapsed.TotalSeconds, winners, accepted, gpuMilliseconds, certificationSeconds, gpuMeasuredSinceIteration, frontiers.Values.SelectMany(value => value).ToArray(), frontierStartedAtIteration));
            Save("results/pareto-screened.json", new { classification = "heuristic floating-point frontier; only independently certified points are verified results", frontierStartedAtIteration, initialGridIncluded = true, points = frontiers.Values.SelectMany(value => value).ToArray() });
            Console.WriteLine($"Checkpoint {iterations} candidates, {priorSeconds + lastSave:F1}s, {accepted} screened improvements");
        }
    }
}
