using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;

[StructLayout(LayoutKind.Sequential)]
internal record struct OrderInput(ulong First, ulong Second, int Length, int Padding = 0);
[StructLayout(LayoutKind.Sequential)]
internal record struct OrderBounds(double Lower, double Upper);

internal static partial class OrderBench
{
    [LibraryImport("matrix_orders", EntryPoint = "orders_batch")]
    private static unsafe partial int Batch(OrderInput* input, OrderBounds* output, int count, int variant, out float milliseconds);
    private static unsafe (OrderBounds[] Bounds, float Kernel, double Wall) Run(OrderInput[] inputs, int variant)
    {
        Stopwatch timer = Stopwatch.StartNew();
        OrderBounds[] outputs = new OrderBounds[inputs.Length];
        fixed (OrderInput* source = inputs)
        fixed (OrderBounds* target = outputs)
        {
            int status = Batch(source, target, inputs.Length, variant, out float milliseconds);
            if (status != 0)
                throw new InvalidOperationException($"Order kernel {status}");
            return (outputs, milliseconds, timer.Elapsed.TotalMilliseconds);
        }
    }

    internal static void Execute()
    {
        List<object> results = [];
        foreach (bool small in new[] { true, false })
        {
            List<PathState> paths = small ? Program.Paths(2, 2, 5, 5) : Program.Paths();
            int[] lengths = small ? [16, 32, 48] : Enumerable.Range(0, 17).Select(index => 1180 + 5 * index).ToArray();
            OrderInput[] inputs = paths.SelectMany(path => lengths.Select(length => new OrderInput((ulong)path.C, (ulong)path.B, length))).ToArray();
            Dictionary<(long, long, int), BigInteger> Compute()
            {
                Dictionary<(long, long, int), BigInteger> values = new();
                foreach (var pair in paths.Select(path => (path.C, path.B)).Distinct())
                {
                    BigInteger first = pair.C, second = pair.B;
                    for (int length = 1; length <= lengths[^1]; length++)
                    {
                        (first, second) = Program.Step(first, second, 4);
                        if (lengths.Contains(length))
                            values[(pair.C, pair.B, length)] = first + second - 1;
                    }
                }
                return values;
            }
            Compute();
            Compute();
            List<double> cacheTimes = [];
            Dictionary<(long, long, int), BigInteger> exact = [];
            for (int trial = 0; trial < 5; trial++)
            {
                Stopwatch timer = Stopwatch.StartNew();
                exact = Compute();
                cacheTimes.Add(timer.Elapsed.TotalMilliseconds);
            }
            double cachedCpuMs = Benchmarks.Percentile(cacheTimes.ToArray(), .5);
            double? referenceCpuMs = null;
            if (small)
            {
                List<double> referenceTimes = [];
                for (int trial = 0; trial < 8; trial++)
                {
                    Stopwatch timer = Stopwatch.StartNew();
                    foreach (OrderInput input in inputs)
                    {
                        BigInteger first = input.First, second = input.Second;
                        for (int stage = 0; stage < input.Length; stage++)
                            (first, second) = Program.Step(first, second, 4);
                        if (first + second - 1 != exact[((long)input.First, (long)input.Second, input.Length)])
                            throw new InvalidOperationException("Reference recurrence mismatch");
                    }
                    if (trial >= 3)
                        referenceTimes.Add(timer.Elapsed.TotalMilliseconds);
                }
                referenceCpuMs = Benchmarks.Percentile(referenceTimes.ToArray(), .5);
            }
            for (int variant = 0; variant < 2; variant++)
            {
                Run(inputs, variant);
                List<double> kernel = [], wall = [];
                OrderBounds[] bounds = [];
                for (int trial = 0; trial < 5; trial++)
                {
                    var batch = Run(inputs, variant);
                    bounds = batch.Bounds;
                    kernel.Add(batch.Kernel);
                    wall.Add(batch.Wall);
                }
                Stopwatch verification = Stopwatch.StartNew();
                for (int index = 0; index < inputs.Length; index++)
                {
                    OrderInput input = inputs[index];
                    BigInteger value = exact[((long)input.First, (long)input.Second, input.Length)];
                    if (!double.IsFinite(bounds[index].Lower) || new BigInteger(Math.Ceiling(bounds[index].Lower)) > value || new BigInteger(Math.Floor(bounds[index].Upper)) < value)
                        throw new InvalidOperationException($"GPU enclosure failed at {index}");
                }
                results.Add(new
                {
                    small,
                    variant,
                    settings = inputs.Length,
                    referenceCpuMs,
                    cachedCpuMs,
                    kernelMs = kernel,
                    gpuEndToEndMs = wall,
                    verificationMs = verification.Elapsed.TotalMilliseconds,
                    allExactSidesEnclosed = true
                });
            }
        }
        Program.Save("results/order-benchmarks.json", results);
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(results, Program.Json));
    }
}
