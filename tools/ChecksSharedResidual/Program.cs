using System.Diagnostics;
using System.Text.Json;
using static RankGpu;

internal static unsafe class SharedResidualChecks
{
    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }

    private static LiveSharedResidual.Result Check(double[][] input, int seed)
    {
        var original = input.Select(x => (double[])x.Clone()).ToArray();
        var result = LiveSharedResidual.Search(input, seed) ?? throw new Exception("Missing proposal");
        var parent = original[result.Parent];
        Require(input.Zip(original).All(p => p.First.AsSpan().SequenceEqual(p.Second)), "Mutated leader");
        Require(result.Factors.Length == parent.Length && result.Factors.All(double.IsFinite) &&
            double.IsFinite(Loss(result.Factors)) && NormRatio(result.Factors) <= 4096, "Invalid factors");
        int changed = Enumerable.Range(0, parent.Length / 48).Count(t =>
            !parent.AsSpan(t * 48, 48).SequenceEqual(result.Factors.AsSpan(t * 48, 48)));
        Require(changed >= 2 && changed <= result.GroupSize && result.GroupSize is >= 2 and <= 5, "Group");
        Require(result.Trials <= 108 && result.SecondOrder > 0 && result.SecondOrder < result.Trials, "Budget");
        return result;
    }

    private static void Controls(int rank)
    {
        // Two copies of half of T[0,0,0]. All other target entries differ
        // in at least two axes, so the Jacobian has zero residual projection.
        var x = new double[48 * rank];
        for (int t = 0; t < 96; t += 48)
        {
            x[t] = x[t + 16] = 1;
            x[t + 32] = .5;
        }
        var residual = new double[4096];
        Require(Loss(x, residual) == 63, "Target");
        var gradient = new double[x.Length];
        Adjoint(x, residual, gradient);
        Require(gradient.All(v => v == 0), "Stationarity");
        var bad = (double[])x.Clone();
        bad[0] = double.NaN;
        double[][] input = [bad, new double[48], x];
        var result = Check(input, 45);
        Require(result.Parent == 2 && result.GroupSize == 2 && result.Cosine == 0, "Original index");
        Require(Loss(result.Factors) < 62.99, "Failed to escape stationary point");
        var repeat = Check(input, 45);
        Require(repeat.Factors.AsSpan().SequenceEqual(result.Factors), "Non-deterministic search");
        var peer = (double[])x.Clone();
        peer[32] = .25;
        var pair = Check([x, peer, x], 77);
        double expected = Math.Sqrt(63 / (63 + .25 * .25));
        Require(Math.Abs(pair.Cosine - expected) < 1e-12, "Residual cosine");
        var otherRank = new double[(93 - rank) * 48];
        x.AsSpan(0, Math.Min(x.Length, otherRank.Length)).CopyTo(otherRank);
        Require(Check([x, otherRank], -3).Cosine == 0, "Cross-rank pairing");
        // Two disjoint diagonal products. Allow roundoff along flat rotations.
        var fixedPoint = new double[x.Length];
        fixedPoint[0] = fixedPoint[16] = fixedPoint[32] = 1;
        fixedPoint[53] = fixedPoint[69] = fixedPoint[85] = 1;
        var proposal = Check([fixedPoint], 101);
        double loss = Loss(proposal.Factors);
        Require(loss >= Loss(fixedPoint) - 1e-12, $"Expected a non-record proposal, got {loss:R}");
        bad[0] = double.PositiveInfinity;
        Require(LiveSharedResidual.Search([bad, new double[20], new double[x.Length]], 0) == null, "Malformed");
        Console.WriteLine($"rank {rank} stationary loss 63 -> {Loss(result.Factors):G10}");
    }

    private static void Replay(string path)
    {
        using var file = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var doc = JsonDocument.Parse(file);
        var live = doc.RootElement.GetProperty("Live");
        Console.WriteLine($"Round {doc.RootElement.GetProperty("Rounds")}");
        foreach (int rank in new[] { 47, 46 })
        {
            var leaders = live.GetProperty("Leaders").EnumerateArray()
                .Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
                .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!).ToArray();
            foreach (double[][] pool in new[] { leaders, leaders[1..4], leaders[4..] })
            {
                var watch = Stopwatch.StartNew();
                var r = Check(pool, 705);
                watch.Stop();
                var x = pool[r.Parent];
                var balanced = (double[])r.Factors.Clone();
                Require(BalanceLengths(balanced) && NormRatio(balanced) <= 4096 &&
                    Fingerprint(balanced) != Fingerprint(x) && Loss(balanced) <= 16 * Loss(x), "Live admission");
                var residual = new double[4096];
                double before = Loss(x, residual), after = Loss(r.Factors);
                double cosine = 0;
                foreach (var peer in pool)
                {
                    if (peer.AsSpan().SequenceEqual(x))
                        continue;
                    var other = new double[4096];
                    double error = Loss(peer, other);
                    cosine = Math.Max(cosine, Inner(residual, other) / Math.Sqrt(before * error));
                }
                Require(Math.Abs(r.Cosine - (cosine >= .9 ? cosine : 0)) < 1e-10, "Checkpoint alignment");
                Console.WriteLine($"rank {rank} n={pool.Length} parent={r.Parent} cosine={r.Cosine:F6} " +
                    $"norm={NormRatio(x):F7}->{NormRatio(r.Factors):F7} relative={Math.Sqrt(before) / 8:G12}->{Math.Sqrt(after) / 8:G12} " +
                    $"trials={r.Trials} curved={r.SecondOrder} group={r.GroupSize} ms={watch.Elapsed.TotalMilliseconds:F2}");
            }
        }
    }

    private static void Main(string[] args)
    {
        Require(LiveSharedResidual.Search([], 0) == null, "Empty pool");
        Controls(47);
        Controls(46);
        if (args.Length == 1)
            Replay(args[0]);
    }
}
