using System.Diagnostics;
using System.Text.Json;
using static RankGpu;

internal static unsafe partial class ScaledChecks
{
    private static void CheckFeedback(int q)
    {
        CheckPairResponse(q);
        if (q == 4)
            CheckZeroParity();
        // Every product is even on U and W. The only responses to
        // the 64 missing target entries come from changing U's low bit.
        var x = SchoolScaled(q);
        for (int t = 0; t < 64; t++)
            x[t * 48 + t / 4] = q == 8 ? 4 : 2;
        var lane = new LiveScaled.Lane { RetryWins = 1000, HighestModulus = q };
        LiveScaled.Enqueue(lane, x, q, q);
        for (int i = 0; i < 2; i++)
        {
            LiveScaled.Advance(lane, q, i);
            var next = lane.Pending.Single();
            RequireScaled(next.Certificates == 32 * (i + 1) && next.Plan?.Round == i &&
                next.Plan.Root.Data.Select(b => (int)b).SequenceEqual(x), "lost original repair constraints");
            RequireScaled(lane.QLifts == 0 && lane.AxisLifts.Sum() == 0 && lane.Breakthroughs == 0,
                "premature frontier credit");
            lane = JsonSerializer.Deserialize<LiveScaled.Lane>(JsonSerializer.Serialize(lane))!;
        }
        var corrupt = JsonSerializer.Deserialize<LiveScaled.Lane>(JsonSerializer.Serialize(lane))!;
        corrupt.Pending.Single().Plan!.Extra[0][0] = 4096;
        try
        {
            LiveScaled.Advance(corrupt, q, 5);
            throw new Exception("corrupt feedback accepted");
        }
        catch (InvalidDataException) { }
        LiveScaled.Advance(lane, q, 5);
        RequireScaled(lane.QAttempts == 3 && lane.QLifts == 1 && lane.QRetryLifts == 1 &&
            lane.FeedbackRounds == 1 && lane.FeedbackRows == 32 && lane.FeedbackLifts == 1 &&
            lane.AxisLifts[0] == 1 && lane.AxisAttempts.Sum() == 1 &&
            lane.Pending.Count > 0 && lane.Pending.All(n => n.Modulus == 2 * q &&
                LiveScaled.Residual(n.X, q, 2 * q).All(v => v == 0)), "incomplete frontier lift");
        RequireScaled(LiveScaled.SelectAxis(lane) == 0, "verified route ignored");
        lane.AxisAttempts = [4, 4, 4];
        lane.AxisLifts = [1, 2, 3];
        RequireScaled(LiveScaled.SelectAxis(lane) == 2, "rate selection");
        lane.AxisAttempts = [5, 5, 5];
        RequireScaled(LiveScaled.SelectAxis(lane) == 0, "route exploration");
        Console.WriteLine($"q={q} reached {2 * q} after {lane.FeedbackRounds} feedback rounds and {lane.FeedbackRows} additional constraints.");
    }

    private static void CheckPairResponse(int q)
    {
        var x = SchoolScaled(q);
        x[0] = x[16] = 0;
        x[15] = x[31] = 1;
        var w = new LiveScaled.Obstruction(q, Array.ConvertAll(x, v => (byte)v), [0]);
        RequireScaled(LiveScaled.VerifyObstruction(w, q) &&
            LiveScaled.ChangeDigit(w, q, new(1)) == null, "pair fixture admits a linear response");
        var y = LiveScaled.ChangeDigit(w, q, new(1), firstAxis: 0);
        RequireScaled(y != null && LiveScaled.Residual(y, q, 2 * q)[0] == 0 &&
            LiveScaled.Residual(y, q, q).All(v => v == 0), "missing paired response");
    }

    private static void CheckZeroParity()
    {
        // The first move changes U by two. Both nonzero entries of W
        // then contribute four, exposing a previously satisfied equation.
        var x = SchoolScaled(4);
        x[0] = 4;
        x[32] = x[33] = 2;
        var lane = new LiveScaled.Lane();
        LiveScaled.Enqueue(lane, x, 4, 4);
        LiveScaled.Advance(lane, 4, 0);
        var first = LiveScaled.Residual(lane.Pending.Single().X, 4, 8);
        RequireScaled(first[0] == 0 && first[1] == 4, "missing induced defect");
        LiveScaled.Advance(lane, 4, 1);
        var second = LiveScaled.Residual(lane.Pending.Single().X, 4, 8);
        RequireScaled(second[0] == 0 && second[1] == 0 && lane.FeedbackRows == 1, "wrong parent parity");
        LiveScaled.Advance(lane, 4, 2);
        RequireScaled(lane.FeedbackLifts == 1, "zero parity feedback did not lift");
    }

    // Replay retained q-parents without starting the device or modifying
    // the source checkpoint. Count each parent and seed once per trial.
    private static void ReplayFrontier(string path)
    {
        using var file = File.OpenRead(path);
        using var json = JsonDocument.Parse(file);
        var scaled = json.RootElement.GetProperty("Live").GetProperty("Scaled").Deserialize<LiveScaled>()!;
        for (int i = 0; i < scaled.Lanes.Length; i++)
        {
            var saved = scaled.Lanes[i];
            int q = 2 << (i % 3), rank = 47 - i / 3;
            var parents = saved.Depths.Concat(saved.Deleted).Where(e => e.Modulus == q)
                .Select(e => Array.ConvertAll(e.Data, b => b & (2 * q - 1)))
                .Concat(saved.Failed.Where(w => w.Modulus == q).Select(w => Array.ConvertAll(w.Data, b => (int)b)))
                .DistinctBy(x => string.Join(',', x)).ToArray();
            var lane = new LiveScaled.Lane();
            int attempts = 0;
            var watch = Stopwatch.StartNew();
            for (int seed = 0; seed < 6; seed++)
                foreach (var x in parents)
                {
                    LiveScaled.Enqueue(lane, x, q, q);
                    attempts++;
                    int steps = 0;
                    while (lane.Pending.Count > 0 && lane.Pending[0].Modulus == q)
                    {
                        RequireScaled(++steps <= 5, "unbounded retry");
                        LiveScaled.Advance(lane, q, seed);
                    }
                    foreach (var child in lane.Pending)
                        RequireScaled(child.Modulus == 2 * q && LiveScaled.Residual(child.X, q, 2 * q).All(v => v == 0),
                            "invalid replay lift");
                    lane.Pending.Clear();
                }
            Console.WriteLine($"rank={rank} q={q} savedSignatures={LiveScaled.FrontierSignatures(saved, q)} " +
                $"parents={parents.Length} trials={attempts} solves={lane.QAttempts} " +
                $"lifts={lane.QLifts} retryLifts={lane.QRetryLifts} feedback={lane.FeedbackLifts}/{lane.FeedbackRounds} " +
                $"added={lane.FeedbackRows} capped={lane.FeedbackLimit} ms={watch.Elapsed.TotalMilliseconds:F1}");
        }
    }
}
