using System.Diagnostics;
using System.Text.Json;
using static Reference;

static void Require(bool condition, string detail)
{
    if (!condition)
        throw new Exception(detail);
}

static double[] Synthetic(int rank)
{
    var random = new Random(705 + rank);
    var x = new double[48 * rank];
    for (int i = 0; i < x.Length; i++)
        x[i] = (random.NextDouble() - .5) * .8;
    x[48] = -0.0;
    return x;
}

static void Batch(double[] seed, int lanes, int steps, bool match)
{
    int n = seed.Length, rank = n / 48;
    var x = new double[n * lanes];
    var masks = new ulong[lanes];
    var targets = new double[lanes];
    double norm = Norm(seed);
    for (int lane = 0; lane < lanes; ++lane)
    {
        seed.CopyTo(x, lane * n);
        masks[lane] = (lane % 6) switch
        {
            2 or 3 => 0x5555555555555555UL,
            4 => 1UL << (rank - 1),
            5 when match => 0,
            _ => ulong.MaxValue
        };
        targets[lane] = (lane % 6) switch
        {
            0 => norm * (1.02 + lane * .00001),
            1 => norm * .999,
            2 => norm * .9999,
            _ => 0
        };
    }
    var timer = Stopwatch.StartNew();
    double ms = LiveTrajectoryDevice.Refine(rank, steps, x, targets, masks);
    timer.Stop();
    Require(ms >= 0 && double.IsFinite(ms), "Invalid CUDA timing");
    int wins = 0;
    double maxNorm = 0, maxDiff = 0, maxLossDiff = 0;
    for (int lane = 0; lane < lanes; lane++)
    {
        var y = x.AsSpan(lane * n, n).ToArray();
        ulong mask = masks[lane];
        double target = targets[lane];
        for (int i = 0; i < n; i++)
            if ((mask >> (i / 48) & 1) == 0)
                Require(BitConverter.DoubleToInt64Bits(seed[i]) == BitConverter.DoubleToInt64Bits(y[i]),
                    $"Frozen change at lane {lane}, index {i}");
        if (target > 0)
            maxNorm = Math.Max(maxNorm, Math.Abs(Norm(y) - target));
        var start = seed.ToArray();
        Retract(start, target, mask);
        double before = Loss(start), after = Loss(y);
        Require(after <= before + 1e-10 * (1 + before), $"Regression {lane} {before:G12} -> {after:G12}");
        if (after < before * (1 - 1e-10))
            wins++;
        if (match && lane < 6 && mask != 0)
        {
            var expected = seed.ToArray();
            for (int j = 0; j < steps; ++j)
                expected = Step(expected, target, mask);
            double diff = y.Zip(expected, (a, b) => Math.Abs(a - b)).Max();
            maxDiff = Math.Max(maxDiff, diff);
            double cpuLoss = Loss(expected);
            double relative = Math.Abs(cpuLoss - after) / Math.Max(cpuLoss, 1e-15);
            maxLossDiff = Math.Max(maxLossDiff, relative);
            // The second Krylov solve uses different rounded factors on CPU and GPU.
            Require(steps == 1 ? diff < 1e-7 && relative < 1e-8 : diff < 1e-5 && relative < 1e-6,
                $"CPU/GPU lane {lane} difference {diff:G9}, loss {cpuLoss:G12} vs {after:G12}");
        }
        if (!match && lane < 6)
            Console.WriteLine($"  lane {lane} norm {norm:G9} -> {Norm(y):G9}, projected loss {before:G9} -> {after:G9}");
    }
    Console.WriteLine($"rank {rank} lanes {lanes} steps {steps} CUDA {ms:F3} ms wall {timer.Elapsed.TotalMilliseconds:F3} ms " +
        $"wins {wins}/{lanes} max norm error {maxNorm:G4}" +
        (match ? $" max CPU/GPU difference {maxDiff:G4}, relative loss difference {maxLossDiff:G4}" : ""));
    Require(maxNorm < 1e-9, "Norm error");
    Require(wins > 0, "No improvements");
}

static void Boundaries()
{
    var exact = new double[64 * 48];
    for (int t = 0; t < 64; t++)
        exact[48 * t + t / 4] = exact[48 * t + 16 + t % 16] = exact[48 * t + 32 + 4 * (t % 4) + t / 16] = 1;
    Require(Loss(exact) == 0, "Invalid exact fixture");
    double[] x = [.. exact, .. exact, .. exact, .. exact];
    x[^1] = 1.1;
    double[] norms = [8, 1, 0, 0];
    ulong[] masks = [ulong.MaxValue, 1, 0, 1UL << 63];
    var saved = x.ToArray();
    Require(LiveTrajectoryDevice.Refine(64, 0, x, norms, masks) == 0 &&
        x.AsSpan().SequenceEqual(saved), "Zero steps changed input");
    LiveTrajectoryDevice.Refine(64, 3, x, norms, masks);
    Require(x.AsSpan(0, x.Length - 48).SequenceEqual(saved.AsSpan(0, x.Length - 48)),
        "Stationary, infeasible or frozen term changed");
    Require(Loss(x[(3 * exact.Length)..]) < 1e-18, "Bit 63 correction failed");

    // Opposing terms with large, unequal leg lengths and a constrained sum.
    var pair = new double[96];
    pair[0] = pair[16] = pair[48] = pair[64] = 1;
    pair[32] = 8.9;
    pair[80] = -8;
    double target = Norm(pair) - .01;
    var expected = Step(pair.ToArray(), target, 3);
    LiveTrajectoryDevice.Refine(2, 1, pair, [target], [3]);
    Require(Math.Abs(Norm(pair) - target) < 1e-12 && Loss(pair) < 63.001 &&
        pair.Zip(expected, (a, b) => Math.Abs(a - b)).Max() < 1e-9, "Cancellation correction failed");
}

Boundaries();
Batch(Synthetic(12), 6, 1, true);
Batch(Synthetic(46), 64, 1, true);
Batch(Synthetic(47), 128, 1, true);
Batch(Synthetic(47), 6, 2, true);
Batch(Synthetic(64), 6, 1, true);
if (args.Length == 0) return;
using var file = File.Open(args[0], FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
using var doc = JsonDocument.Parse(file);
int tested = 0;
foreach (var leader in doc.RootElement.GetProperty("Live").GetProperty("Leaders").EnumerateArray())
{
    if (leader.ValueKind != JsonValueKind.Object || leader.GetProperty("Rank").GetInt32() is not (46 or 47))
        continue;
    var seed = leader.GetProperty("Factors").Deserialize<double[]>()!;
    double loss = Loss(seed);
    Require(Math.Abs(loss - leader.GetProperty("Loss").GetDouble()) < 1e-9, "Checkpoint loss mismatch");
    Console.WriteLine($"Leader loss {loss:G10}");
    if (tested++ % 2 == 0)
        Batch(seed, 128, 2, false);
    else
        Batch(seed, 256, 3, false);
}
Require(tested > 0, "Missing rank 46/47 leaders");
