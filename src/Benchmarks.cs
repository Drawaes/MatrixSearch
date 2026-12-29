using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class Benchmarks
{
    [LibraryImport("matrix_bench", EntryPoint = "multiply_benchmark")]
    private static unsafe partial int Multiply(float* left, float* right, float* output, int side, int mode, int block, int rank,
        int* coefficients, int depth, int trials, double* resident, double* host, double* errors,
        out nuint workspace);

    internal static void RunOrbit(string[] args)
    {
        if (args.Length < 2)
            throw new ArgumentException("Specify the orbit-search output directory");
        string directory = args[1];
        DyadicTerm[] result = OrbitSearch.Read(Path.Combine(directory, "best.json"));
        DyadicTerm[] control = DyadicReachability.StartingFormula();
        Scheme Scaled(string origin, DyadicTerm[] terms)
        {
            DyadicRules.Check(terms, 4);
            return new(4, origin, terms.Select(term => new Term(term.U, term.V, term.W)).ToArray());
        }
        RunCases([args[0], .. args.Skip(2)], [("cuBLAS-FP32-pedantic", 0, null, 0),
            ("rank49-fused", 6, Scaled("Imported rank-49 control", control), 1),
            ("rank48-fused", 6, Scaled("Symmetry search", result), 1)], directory);
    }

    internal static void Run(string[] args)
    {
        Scheme[] rankSeven = JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText("results/rank-seven.json"))!;
        List<(string Name, int Mode, Scheme? Scheme, int Depth)> methods = [("cuBLAS-FP32-pedantic", 0, null, 0), ("cuBLAS-TF32", 1, null, 0), ("tiled16", 3, null, 0), ("tiled32", 4, null, 0), ("rank7-depth1", 2, rankSeven[0], 1), ("rank7-depth2", 2, rankSeven[0], 2)];
        methods.Add(("rank7-fused-depth1", 5, rankSeven[0], 1));
        methods.Add(("rank7-fused-depth2", 5, rankSeven[0], 2));
        foreach (string path in new[] { "results/imported-schemes.json", "results/executable-winners.json", "results/schedule-winners.json" })
            if (File.Exists(path))
                foreach (Scheme scheme in JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText(path))!)
                    if (!methods.Any(method => method.Scheme != null && JsonSerializer.Serialize(method.Scheme.Terms) == JsonSerializer.Serialize(scheme.Terms)))
                        methods.Add(($"rank{scheme.Terms.Length}-side{scheme.Side}-{methods.Count}", 2, scheme, 1));
        RunCases(args, methods);
    }

    private static void RunCases(string[] args, List<(string Name, int Mode, Scheme? Scheme, int Depth)> methods, string? directory = null)
    {
        List<object> results = [];
        int[] sides = args.Contains("--smoke") ? [31, 32, 33] : [255, 256, 257, 1024, 4096];
        int[] patterns = args.Contains("--smoke") ? [0, 1, 2, 3, 4] : [0, 1, 2, 3];
        int trials = args.Contains("--smoke") ? 3 : 15;
        string outputPath = args.Contains("--smoke") ? "results/multiply-smoke.json" : "results/multiply-benchmarks.json";
        if (directory != null)
            outputPath = Path.Combine(directory, Path.GetFileName(outputPath));
        for (int index = 1; index < args.Length; index++)
        {
            if (args[index] == "--size")
                sides = [int.Parse(args[++index])];
            else if (args[index] == "--pattern")
                patterns = [Array.IndexOf(new[] { "random", "sparse", "identity", "cancellation", "small-integer-exact" }, args[++index])];
            else if (args[index] == "--trials")
                trials = int.Parse(args[++index]);
            else if (args[index] == "--output")
                outputPath = args[++index];
        }
        if (sides.Any(side => side is < 1 or > 4096) || patterns.Contains(-1) || trials is < 1 or > 100)
            throw new ArgumentException("Invalid size, pattern or trial count");
        foreach (int side in sides)
            foreach (int pattern in patterns)
            {
                Random random = new(20261211 + side + pattern);
                float[] left = new float[side * side], right = new float[side * side];
                for (int index = 0; index < left.Length; index++)
                {
                    left[index] = (float)(random.NextDouble() * 2 - 1);
                    right[index] = (float)(random.NextDouble() * 2 - 1);
                    if (pattern == 1 && index % 19 != 0)
                        left[index] = 0;
                    if (pattern == 2)
                        left[index] = index / side == index % side ? 1 : 0;
                    if (pattern == 3)
                    {
                        left[index] = index % 2 == 0 ? 1 : -1;
                        right[index] = 1 + (float)(random.NextDouble() * 1e-5);
                    }
                    if (pattern == 4)
                    {
                        left[index] = random.Next(-2, 3);
                        right[index] = random.Next(-2, 3);
                    }
                }
                foreach (var method in methods)
                {
                    var result = Measure(left, right, side, method.Name, method.Mode, method.Scheme, method.Depth, pattern, trials);
                    results.Add(result);
                    Program.Save(outputPath, results);
                    Console.WriteLine(JsonSerializer.Serialize(result));
                }
            }
    }

    private static unsafe object Measure(float[] left, float[] right, int side, string name, int mode, Scheme? scheme, int depth, int pattern, int trials)
    {
        int[] coefficients = scheme?.Terms.SelectMany(term => term.U.Concat(term.V).Concat(term.W)).ToArray() ?? [0];
        float[] output = new float[left.Length];
        double[] resident = new double[trials], host = new double[trials], errors = new double[4];
        Stopwatch timer = Stopwatch.StartNew();
        nuint workspace;
        fixed (float* leftPointer = left, rightPointer = right, outputPointer = output)
        fixed (int* coefficientPointer = coefficients)
        fixed (double* residentPointer = resident, hostPointer = host, errorPointer = errors)
        {
            int status = Multiply(leftPointer, rightPointer, outputPointer, side, mode, scheme?.Side ?? 2,
                scheme?.Terms.Length ?? 0, coefficientPointer, depth, trials, residentPointer, hostPointer,
                errorPointer, out workspace);
            if (status != 0)
                throw new InvalidOperationException($"Benchmark {name} failed: {status}");
        }
        if (mode == 6 && workspace <= (nuint)(12L * side * side))
            throw new InvalidOperationException("Rebuild the matrix_bench CUDA library with fused 4x4 support");
        double tolerance = 0.000001;
        if (pattern == 4)
            for (int row = 0; row < side; row++)
                for (int column = 0; column < side; column++)
                {
                    long expected = 0;
                    for (int inner = 0; inner < side; inner++)
                        expected += (long)left[row * side + inner] * (long)right[inner * side + column];
                    if (output[row * side + column] != expected)
                        throw new InvalidOperationException("CUDA integer execution mismatch");
                }
        double inputScale = left.Select(value => Math.Abs((double)value)).Max() * right.Select(value => Math.Abs((double)value)).Max() * side;
        bool accepted = errors[0] <= tolerance * inputScale;
        int grid = mode == 6 ? DyadicRules.Grid : 1;
        int leafSide = side;
        long leafBatches = 1, linearAdditions = 0, coefficientMultiplications = 0, packingBytes = 0;
        if (scheme != null)
            for (int level = 0; level < depth; level++)
            {
                int small = (leafSide + scheme.Side - 1) / scheme.Side;
                int inputAdds = scheme.Terms.Sum(term => Math.Max(0, term.U.Count(value => value != 0) - 1) + Math.Max(0, term.V.Count(value => value != 0) - 1));
                int outputAdds = Enumerable.Range(0, scheme.Side * scheme.Side).Sum(index => Math.Max(0, scheme.Terms.Count(term => term.W[index] != 0) - 1));
                linearAdditions += leafBatches * small * small * (inputAdds + outputAdds);
                coefficientMultiplications += leafBatches * small * small * scheme.Terms.Sum(term => term.U.Concat(term.V).Concat(term.W).Count(value => value != 0 && Math.Abs(value) != grid));
                long inputReads = 2 * leafBatches * leafSide * leafSide * (mode is 5 or 6 ? 1 : scheme.Terms.Length);
                long packingWrites = 2 * leafBatches * scheme.Terms.Length * small * small;
                long outputReads = mode is 5 or 6 ? leafBatches * scheme.Terms.Length * small * small : leafBatches * leafSide * leafSide * scheme.Terms.Length;
                packingBytes += 4 * (inputReads + packingWrites + outputReads + leafBatches * leafSide * leafSide);
                leafBatches *= scheme.Terms.Length;
                leafSide = small;
            }
        long scalarProducts = leafBatches * leafSide * leafSide * leafSide;
        long scalarAdditions = linearAdditions + leafBatches * leafSide * leafSide * (leafSide - 1);
        double maximumCoefficient = (scheme?.Terms.Max(term => term.U.Concat(term.V).Concat(term.W).Max(Math.Abs)) ?? 1) / (double)grid;
        return new
        {
            side,
            pattern = new[] { "random", "sparse", "identity", "cancellation", "small-integer-exact" }[pattern],
            name,
            depth,
            residentMedianMs = Percentile(resident, .5),
            residentP95Ms = Percentile(resident, .95),
            hostMedianMs = Percentile(host, .5),
            hostP95Ms = Percentile(host, .95),
            residentMs = resident,
            hostMs = host,
            maxAbsoluteError = errors[0],
            relativeFrobeniusError = errors[1],
            relativeMaxError = errors[2],
            meetsBothTolerances = accepted && errors[1] <= 1e-5,
            relativeFrobeniusTolerance = 1e-5,
            inputScaledError = errors[0] / inputScale,
            tolerance,
            accepted,
            relaxedTolerance = 0.0001,
            relaxedAccepted = errors[0] <= 0.0001 * inputScale,
            coldHostToHostMs = errors[3],
            workspaceBytes = (ulong)workspace,
            totalCallSeconds = timer.Elapsed.TotalSeconds,
            temporaryBytesExcludingInputOutputAndLibrary = (ulong)workspace - 12UL * (ulong)side * (ulong)side,
            coefficientBytes = scheme == null ? 0 : 4L * coefficients.Length,
            referenceDeviceBytes = 24L * side * side,
            workspaceDefinition = "FP32 inputs, output and explicit temporary matrices; coefficient storage, FP64 reference and cuBLAS-internal allocations reported separately or unmeasured",
            blockSide = scheme?.Side,
            blockRank = scheme?.Terms.Length,
            schemeOrigin = scheme?.Origin,
            leafSide,
            leafBatches,
            scalarProducts,
            scalarAdditions,
            linearAdditions,
            coefficientMultiplications,
            maximumCoefficient,
            packingRecombinationLogicalBytes = packingBytes,
            hostTransferBytes = 12L * side * side,
            leafMatrixTrafficLowerBoundBytes = 12L * leafBatches * leafSide * leafSide,
            reference = "full cuBLAS FP64 product of the same FP32 inputs",
            hostTiming = "pageable H2D + output/workspace initialization + padding/packing + compute + recombination + D2H; allocation and input generation excluded"
        };
    }

    internal static double Percentile(double[] values, double quantile) => values.Order().ElementAt(Math.Min(values.Length - 1, (int)Math.Ceiling(values.Length * quantile) - 1));
}
