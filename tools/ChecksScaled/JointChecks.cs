using System.Diagnostics;
using System.Text.Json;
using static RankGpu;

internal static unsafe partial class ScaledChecks
{
    private static LiveScaled.Batch EmptyBatch()
    {
        var batch = new LiveScaled.Batch(1, 64 * 48);
        batch.Scores[0] = 4097;
        return batch;
    }

    private static void CheckFullLower(int rank)
    {
        // Plant simultaneous perturbations of all three legs. W is even
        // throughout, so changing U and V by four preserves the low
        // digit. Compare the final tensor with a direct 4096-entry replay.
        var rng = new Random(rank + 194);
        var x = new int[48 * rank];
        var target = new int[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            bool output = i % 48 >= 32;
            x[i] = rng.Next(5) == 0 ? rng.Next(1, 4) * (output ? 2 : 1) : 0;
            target[i] = x[i] + rng.Next(2) * (output ? 8 : 4);
        }
        var goal = LiveScaled.Residual(target, 8, 16);
        int[] Difference(int[] z) => LiveScaled.Residual(z, 8, 16).Zip(goal, (a, b) => (a - b) & 15).ToArray();
        var rhs = Difference(x);
        var timer = Stopwatch.StartNew();
        var single = LiveScaled.JointCorrections(x, rhs, 8, 17, out var conflicts, out var lower, out bool complete, true);
        timer.Stop();
        RequireScaled(single == null && complete && conflicts.Count > 1 && lower != null, "full lower system");
        for (int bit = 1; bit <= 4; bit <<= 1)
        {
            var z = x.Select((v, j) => v + ((lower![j] & bit) == 0 ? 0 : 4)).ToArray();
            var remaining = Difference(z);
            RequireScaled(remaining.All(v => v % 8 == 0), "preceding digit changed");
            var high = LiveScaled.JointCorrections(z, remaining, 8, 42)!;
            RequireScaled(high != null, "incomplete projection");
            for (int j = 0; j < z.Length; j++)
                z[j] += 8 * (high![j] & 1);
            RequireScaled(Difference(z).All(v => v == 0), "two-digit tensor replay");
        }
        int[] impossible = new int[4096];
        impossible[0] = 8;
        LiveScaled.JointCorrections(new int[48], impossible, 8, 0, out _, out _, out bool feasible, true);
        RequireScaled(!feasible, "inconsistent projection");
        Console.WriteLine($"Rank {rank} full lower solve {timer.Elapsed.TotalMilliseconds:F3} ms, {conflicts.Count} saved certificates, 3 replays passed.");
    }

    private static void CheckSimultaneous(int q)
    {
        int[] x = SchoolScaled(q);
        // Three independent missing diagonal products. At q=8, the
        // (q/2)-steps must act on W, U, and V respectively.
        for (int i = 0; i < 3; i++)
        {
            int t = 48 * 21 * i + 5 * i;
            x[t] = i == 0 ? 2 : i == 1 ? q : 1;
            x[t + 16] = i == 0 ? 1 : i == 1 ? 2 : q;
            x[t + 32] = i == 0 ? q : i == 1 ? 1 : 2;
        }
        var lane = new LiveScaled.Lane { HighestModulus = q, RetryWins = 1000 };
        LiveScaled.Enqueue(lane, x, q, q);
        LiveScaled.Advance(lane, q, 81);
        var w = lane.Failed.Single();
        RequireScaled(w.Additional.Length == 2 && LiveScaled.VerifyObstruction(w, q), "three simultaneous witnesses");
        var reordered = new LiveScaled.Obstruction(q, w.Data.ToArray(), w.Additional[0])
        {
            Additional = [w.Additional[1], w.Rows]
        };
        for (int j = 0; j < 48; j++)
            (reordered.Data[j], reordered.Data[j + 48]) = (reordered.Data[j + 48], reordered.Data[j]);
        RequireScaled(LiveScaled.VerifyObstruction(reordered, q) && LiveScaled.SameObstruction(w, reordered),
            "gauge or ordering changed obstruction signature");
        var archive = new LiveScaled.Lane { Failed = [w, w, w, w] };
        LiveScaled.RememberFailure(archive, reordered);
        RequireScaled(archive.Failed.Single() == reordered, "duplicate witness bundle retained");
        var singleton = w with { Additional = [] };
        LiveScaled.RememberFailure(archive, singleton);
        RequireScaled(archive.Failed.Count == 2, "different obstruction bundles merged");
        var old = JsonSerializer.Deserialize<LiveScaled.Obstruction>(JsonSerializer.Serialize(new { w.Modulus, w.Data, w.Rows }))!;
        RequireScaled(old.Additional.Length == 0 && LiveScaled.VerifyObstruction(old, q), "legacy witness");
        RequireScaled(LiveScaled.Combine(singleton, q, [w]).Additional.Length == 2, "compatible reuse");
        RequireScaled(!LiveScaled.VerifyObstruction(w with { Additional = [w.Rows] }, q) &&
            !LiveScaled.VerifyObstruction(w with { Additional = [[4096]] }, q), "duplicate or damaged secondary witness");
        var changed = w.Data.ToArray();
        changed[0] = 1;
        changed[32] = 0;
        changed[33] = (byte)q;
        RequireScaled(!LiveScaled.VerifyObstruction(w with { Data = changed }, q), "foreign Jacobian reused");
        var other = SchoolScaled(q);
        other[0] = 2;
        var one = singleton with { Data = Array.ConvertAll(other, v => (byte)v) };
        RequireScaled(LiveScaled.VerifyObstruction(one, q) && LiveScaled.Combine(one, q, [w]).Additional.Length == 0,
            "foreign residual reused");
        RequireScaled(lane.MultiFailures == 1 && lane.MultiCleared == 1 && lane.Pending.Single().Certificates == 3,
            "missing multi retry");
        RequireScaled(lane.CompleteRepairs == (q == 8 ? 1 : 0), "two-digit feasibility");
        var child = lane.Pending[0].X;
        var residual = LiveScaled.Residual(child, q, 2 * q);
        RequireScaled(residual.All(v => v % q == 0) && w.Supports.All(s => s.Aggregate(0, (a, h) => a ^ residual[h]) == 0),
            "not all parities cleared");
        RequireScaled(x.Zip(child).Count(p => p.First != p.Second) >= 3, "uncoupled update");
        lane = JsonSerializer.Deserialize<LiveScaled.Lane>(JsonSerializer.Serialize(lane))!;
        var (_, reward) = LiveScaled.Collect(lane, 64, q, EmptyBatch(), 42);
        RequireScaled(lane.MultiLifts == 1 && lane.RetryBreakthroughs == 1 && lane.Breakthroughs == 1 &&
            lane.HighestModulus == 2 * q && lane.Liftable > 0 && reward >= 2, "missing frontier crossing");
        foreach (var node in lane.Pending)
            RequireScaled(LiveScaled.Residual(node.X, q, node.Modulus).All(v => v == 0), "child digit replay");
        Console.WriteLine($"q={q} jointly cleared three independent obstructions and reached modulus {2 * q}.");
    }

    private static void CheckScaledSchedule()
    {
        // With U=4 and W=8 the previous digit cannot affect this defect.
        // A change earlier than the factor's 4-bit is necessary.
        var blocked = new LiveScaled.Lane();
        var damaged = SchoolScaled(8);
        damaged[0] = 4;
        LiveScaled.Enqueue(blocked, damaged, 8, 8);
        LiveScaled.Advance(blocked, 8, 1);
        RequireScaled(blocked.TwoDigitBlocks == 1 && blocked.Pending.Single().X.Zip(damaged)
            .Any(p => ((p.First ^ p.Second) & 3) != 0), "infeasible prefix repeated");
        LiveScaled.Advance(blocked, 8, 3);
        RequireScaled(blocked.RetryBreakthroughs == 1 && blocked.HighestModulus == 16, "earlier digit repair");

        var scaled = new LiveScaled();
        var lane = scaled.Lanes[2];
        lane.HighestModulus = 8;
        lane.RetryWins = 1000;
        var x = SchoolScaled(8);
        x[0] = 2;
        x[48 + 36] += 2;
        lane.Pending.Add(new(x, 2) { Retry = true });
        var (_, reward) = LiveScaled.Collect(lane, 64, 8, EmptyBatch(), 23);
        RequireScaled(lane.RetryWins == 1001 && lane.HighestModulus == 8 && lane.Breakthroughs == 0 &&
            lane.QLifts == 0 && lane.QAttempts == 0 && lane.AxisAttempts.Sum() == 0 &&
            reward == 0 && lane.ProgressVisits == 0 && lane.Liftable == 0, "shallow retry counted as a record");
        lane.Pending.Clear();
        RequireScaled(scaled.SelectIndex(0, 3) == 0, "historical retries biased allocation");
        LiveScaled.Enqueue(lane, SchoolScaled(8), 16, 8);
        RequireScaled(scaled.SelectIndex(0, 3) == 2 && scaled.SelectIndex(1, 3) == 0, "pending work not prioritized");
        var (proof, bonus) = LiveScaled.Collect(lane, 64, 8, EmptyBatch(), 99);
        RequireScaled(proof != null && Exact(proof) && bonus >= 2 && lane.ProgressVisits == 6, "progress bonus");
        var budget = JsonSerializer.Deserialize<LiveAllocation>(
            """{"Windows":100,"Targets":[18,10,23,10,2,27,10],"Credit":[0,0,0,0,0,0,17],"Rate":[0,0,0,0,0,0,2]}""")!;
        RequireScaled(budget.Targets.SequenceEqual(new double[] { 15, 20, 1.5, 1.5, .5, 1.5, 5, 25, 30 }) &&
            budget.Credit[6] == 17, "legacy scaled allocation");
        budget.Charge(6, 20, 30, reward);
        RequireScaled(budget.Targets[6] == 5, "shallow promotion");
        budget.Charge(6, 20, 30, bonus);
        budget = JsonSerializer.Deserialize<LiveAllocation>(JsonSerializer.Serialize(budget))!;
        RequireScaled(budget.Targets[6] == 10 && budget.ScaledUntilWindow == 106, "lost promotion");
        RequireScaled(Enumerable.Range(0, 6).Select(i => scaled.SelectIndex(0, i)).SequenceEqual(new[] { 0, 1, 2, 2, 2, 2 }),
            "exploration floor");
        for (int i = 0; i < 6; i++)
        {
            LiveScaled.Enqueue(lane, SchoolScaled(8), 16, 8);
            var (_, again) = LiveScaled.Collect(lane, 64, 8, EmptyBatch(), 42);
            RequireScaled(again == 0 && lane.Breakthroughs == 1, "repeated lift rewarded");
            budget.Charge(6, 8000, 8000, again);
            RequireScaled(budget.Targets[6] == (i < 5 ? 10 : 5), "promotion expiry");
        }
        for (int i = 0; i < 6000; i++)
        {
            int engine = budget.Next(true);
            RequireScaled(engine > 0, "promoted walk");
            budget.Charge(engine, 10 + engine, 20 + engine, engine == 2 ? .5 : 0);
        }
        RequireScaled(budget.Targets[6] == 5 && budget.Targets[2] > 1.5 && budget.Targets[0] == 0 &&
            budget.Work.Skip(1).All(v => v > 0) && Math.Abs(budget.Targets.Sum() - 100) < 1e-8, "allocation floor");
        RequireScaled(lane.ProgressVisits == 0 && scaled.SelectIndex(0, 3) == 0, "expired progress");
        lane.QLifts = 1;
        lane.QAttempts = 10;
        RequireScaled(scaled.SelectIndex(0, 3) == 2 && scaled.SelectIndex(0, 0) == 0, "verified yield priority");
        var record = new LiveScaled.Lane { FrontierBest = 2 };
        var batch = new LiveScaled.Batch(1, 64 * 48) { Cuts = 1 };
        x = SchoolScaled(8);
        x[0] = 2;
        for (int i = 0; i < x.Length; i++)
            batch.Data[i] = (sbyte)x[i];
        batch.Scores[0] = 1;
        var (_, credit) = LiveScaled.Collect(record, 64, 8, batch, 2);
        RequireScaled(credit == 0 && record.FrontierRecords == 1 && record.ProgressVisits == 0, "near miss rewarded");
        LiveScaled.RetainDepth(record, new(new byte[64 * 48], 0, 0, 16), 8);
        RequireScaled(LiveScaled.SelectParent(record, 0, 8).Modulus == 8, "completed parent blocked frontier");
        Console.WriteLine("Verified shallow retry, ceiling crossing, repeat suppression and exploration floor.");
    }
}
