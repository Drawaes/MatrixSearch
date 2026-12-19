using System.Diagnostics;

// Run from the repository root. The discovery harness supplies blinded doubles,
// the priority baseline and an independent BigInteger matrix-unit verifier.
LiveGauge.CheckRelations();
var cases = Inputs.Controls(12).ToList();
cases.AddRange(cases.Where(c => c.Group == "delete")
    .Select(c => c with { Group = "deleteTwo", X = c.X[..^48] }).ToArray());
if (args is ["--leads"]) cases.AddRange(Inputs.Leads());

foreach (var value in new[] { 0d, double.NaN, double.PositiveInfinity, double.NegativeInfinity })
{
    var invalid = cases[0].X.ToArray();
    invalid.AsSpan(16, 16).Fill(value);
    if (LiveGauge.Recover(invalid) != null) throw new Exception("Accepted invalid leg");
}
if (LiveGauge.Recover(cases[0].X[..^1]) != null) throw new Exception("Accepted invalid length");

foreach (var group in cases.GroupBy(c => c.Group))
{
    var times = new List<double>();
    int hits = 0;
    foreach (var input in group)
    {
        bool blinded = input.Group is "dense" or "orthogonal" or "cond10" or "cond100" or "cond10000" or "familyDense";
        if (blinded && RankGpu.Priority(input.X).Coefficients != null)
            throw new Exception($"Baseline already solved {input.Key}");
        var x = input.X.ToArray();
        long start = Stopwatch.GetTimestamp();
        var result = LiveGauge.Recover(x);
        times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        if (!x.SequenceEqual(input.X)) throw new Exception($"Input changed for {input.Key}");
        if (result == null)
        {
            if (input.Rank == 48 && input.Group is not ("corrupt" or "random"))
                throw new Exception($"Missed {input.Key}");
            continue;
        }

        if (input.Rank > 48 || input.Group is "corrupt" or "delete" or "deleteTwo" or "random")
            throw new Exception($"Unexpected hit for {input.Key}");
        if (result.Length != x.Length || !Verify.Check(Certificate.FromGrid(result).Serialize(), input.Rank))
            throw new Exception($"Invalid formula for {input.Key}");
        hits++;
    }
    times.Sort();
    double median = (times[(times.Count - 1) / 2] + times[times.Count / 2]) / 2;
    Console.WriteLine($"{group.Key}: {hits}/{times.Count} verified, median {median:F2} ms, max {times[^1]:F2} ms");
}

internal static partial class LiveGauge
{
    internal static void CheckRelations()
    {
        if (Lattice([1, 1d / 17, -1d / 19, 2d / 23], 1e-10) != 7429)
            throw new Exception("Incorrect simultaneous denominator");

        // Noisy multiples of 1/316. Independent convergents exceed the height limit.
        double[] ratios = [1, .34493212852756405, .4145547773212692, .46835480934725426, .6487298000214645];
        int budget = 1;
        if (Height(ratios, 1e-5, ref budget) != 316 || budget != 0 || Height(ratios, 1e-5, ref budget) != 0)
            throw new Exception("Lattice fallback or budget failed");
    }
}
