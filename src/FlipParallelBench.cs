using System.Diagnostics;
using System.Text.Json;

internal static class FlipParallelBench
{
    internal static void Run()
    {
        Scheme[] schemes = JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText("results/imported-schemes.json"))!;
        if (FlipSearch.DeviceInfo(out int multiprocessors, out int maximumThreads) != 0)
            throw new InvalidOperationException("CUDA device properties unavailable");
        int verified = 0;
        foreach (Scheme scheme in schemes.Where((_, index) => index == 0 || index == 2))
            foreach (bool packed in new[] { true, false })
                foreach (int count in new[] { 4, 256, 4096, 65536 })
                {
                    const uint seed = 20261212;
                    int bound = packed ? 1 : 3;
                    var full = FlipSearch.RunBatch(scheme, count, 256, seed, bound, packed, true);
                    SelectedFlipBatch selected = FlipSearch.RunSelected(scheme, count, 256, seed, bound, packed, true);
                    int[] expected = Enumerable.Range(0, count).OrderBy(index => full.Statistics[index * 2 + 1]).Take(4).Append((int)(seed % count)).ToArray();
                    if (!expected.SequenceEqual(selected.Indices) || selected.LegalMoves != full.Statistics.Where((_, index) => index % 2 == 0).Aggregate(0UL, (sum, value) => sum + value))
                        throw new InvalidOperationException("GPU selection mismatch");
                    for (int slot = 0; slot < 5; slot++)
                    {
                        if (!full.Winners.Skip(expected[slot] * 64).Take(64).SequenceEqual(selected.Winners.Skip(slot * 64).Take(64)))
                            throw new InvalidOperationException("Compacted candidate mismatch");
                        Formulas.Check(FlipSearch.DecodeSelected(selected, slot, scheme.Side, packed, seed, 256));
                        verified++;
                    }
                }
        List<object> results = [];
        foreach (bool packed in new[] { true, false })
            foreach (int count in new[] { 256, 1024, 4096, 16384, 65536 })
            {
                Scheme scheme = schemes[2];
                int bound = packed ? 1 : 3;
                List<double> kernel = [], wall = [], checkedTimes = [];
                ulong legalMoves = 0;
                for (int trial = 0; trial < 12; trial++)
                {
                    uint seed = 20261212 + (uint)trial;
                    Stopwatch timer = Stopwatch.StartNew();
                    SelectedFlipBatch batch = FlipSearch.RunSelected(scheme, count, 1024, seed, bound, packed, true);
                    double gpuWall = timer.Elapsed.TotalMilliseconds;
                    Parallel.For(0, 5, new ParallelOptions { MaxDegreeOfParallelism = 4 }, slot =>
                    {
                        Scheme candidate = FlipSearch.DecodeSelected(batch, slot, scheme.Side, packed, seed, 1024);
                        Formulas.Generate(candidate, "", "", false);
                        if (slot == 4)
                            Formulas.Check(candidate);
                    });
                    if (trial >= 3)
                    {
                        kernel.Add(batch.Milliseconds);
                        wall.Add(gpuWall);
                        checkedTimes.Add(timer.Elapsed.TotalMilliseconds);
                        legalMoves += batch.LegalMoves;
                    }
                }
                results.Add(new
                {
                    packed,
                    bound,
                    count,
                    steps = 1024,
                    warmups = 3,
                    trials = 9,
                    gpuMedianMs = Benchmarks.Percentile(kernel.ToArray(), .5),
                    gpuP95Ms = Benchmarks.Percentile(kernel.ToArray(), .95),
                    transferInclusiveMedianMs = Benchmarks.Percentile(wall.ToArray(), .5),
                    checkedMedianMs = Benchmarks.Percentile(checkedTimes.ToArray(), .5),
                    checkedP95Ms = Benchmarks.Percentile(checkedTimes.ToArray(), .95),
                    proposalsPerSecond = count * 1024.0 * 1000 / Benchmarks.Percentile(checkedTimes.ToArray(), .5),
                    legalMoves,
                    returnedBytes = 5 * 64 * 24 + 5 * 4 + 8,
                    deviceCandidateBytes = count * (64L * 24 + 16),
                    note = "same fixed side-four seed; four parallel schedule checks plus one exact audit; no GPU/CPU overlap in this microbenchmark"
                });
                Program.Save("results/parallel-flip-benchmarks.json", new { multiprocessors, maximumThreads, exactSelectionCases = verified, results });
            }
        Console.WriteLine(JsonSerializer.Serialize(new { multiprocessors, maximumThreads, exactSelectionCases = verified, results }, Program.Json));
    }
}
