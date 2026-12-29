using System.Text.Json;
using static RankGpu;

internal static unsafe partial class ScaledChecks
{
    private static void CheckRedistribution(int q)
    {
        var rng = new Random(365 + q);
        var x = Array.ConvertAll(SchoolScaled(q), v => (sbyte)(v == q ? -q : v));
        for (int i = 0; i < 64; i++)
        {
            x[48 * i + (i / 4 + 1) % 16] = (sbyte)rng.Next(-q, q);
            x[48 * i + 16 + (i + 1) % 16] = (sbyte)rng.Next(-q, q);
        }
        for (int pass = 0; pass < 4; pass++)
        {
            var old = x.ToArray();
            RequireScaled(LiveScaled.Redistribute(x, q, rng) == 64, "missing transfers");
            for (int t = 0; t < x.Length; t += 48)
            {
                for (int a = 0; a < 48; a += 16)
                    RequireScaled(x.AsSpan(t + a, 16).ContainsAnyExcept((sbyte)0), "zero gauge leg");
                var u = Array.ConvertAll(old[t..(t + 48)], v => (int)v);
                var v = Array.ConvertAll(x[t..(t + 48)], z => (int)z);
                RequireScaled(!u.SequenceEqual(v) &&
                    LiveScaled.Residual(u, q, 2 * q).SequenceEqual(LiveScaled.Residual(v, q, 2 * q)), "product changed");
            }
        }
        var odd = Enumerable.Repeat((sbyte)1, 48).ToArray();
        RequireScaled(LiveScaled.Redistribute(odd, q, rng) == 0, "odd transfer");
        var full = Enumerable.Repeat((sbyte)-q, 48).ToArray();
        RequireScaled(LiveScaled.Redistribute(full, q, rng) == 0, "zero-leg transfer");

        // A checkpoint predating the depth pools has only an ordinary
        // deletion parent. Its unmodified and redistributed forms both run.
        const int n = 47 * 48;
        int[] parent = SchoolScaled(q)[..n];
        int errors = LiveScaled.Inspect(parent, q, out ulong support, out int modulus);
        var bytes = Array.ConvertAll(parent, v => unchecked((byte)(v == q ? -q : v)));
        var legacy = new LiveScaled.Lane { Deleted = [new(bytes, errors, support, modulus)] };
        var scaled = new LiveScaled();
        var prepared = scaled.Prepare(legacy, 47, q == 2 ? 0 : q == 4 ? 1 : 2, 64, 15);
        var rotated = Array.ConvertAll(prepared.Data.AsSpan(n, n).ToArray(), z => (int)z);
        RequireScaled(prepared.Plan[0] == 0 && prepared.Plan.Contains(1) &&
            (rotated[0] % 2 == 0 || rotated[16] % 2 == 0), "retained gauges");
        RequireScaled(LiveScaled.Residual(parent, q, 2 * q).SequenceEqual(LiveScaled.Residual(rotated, q, 2 * q)),
            "checkpoint parent changed tensor");
    }

    private static void CheckObstructions(int q)
    {
        var x = SchoolScaled(q);
        x[0] = 2;
        var lane = new LiveScaled.Lane();
        LiveScaled.Enqueue(lane, x, q, q);
        RequireScaled(LiveScaled.Advance(lane, q, 47) == null && lane.Failed.Count == 1 &&
            lane.Pending.Count == 1 && lane.Pending[0].Retry, "missing lower-digit retry");
        lane = JsonSerializer.Deserialize<LiveScaled.Lane>(JsonSerializer.Serialize(lane))!;
        var w = lane.Failed[0];
        RequireScaled(LiveScaled.VerifyObstruction(w, q), "witness replay");
        RequireScaled(!LiveScaled.VerifyObstruction(w with { Rows = [] }, q) &&
            !LiveScaled.VerifyObstruction(w with { Rows = [4096] }, q), "invalid support");
        var wrong = w.Data.ToArray();
        wrong[0] = 1;
        RequireScaled(!LiveScaled.VerifyObstruction(w with { Data = wrong }, q), "damaged witness parent");
        LiveScaled.Advance(lane, q, 42);
        RequireScaled(lane.RetryWins == 1 && lane.HighestModulus >= 2 * q, "retry did not lift");

        // The first two equations have identical binary Jacobian rows.
        // Either U change alone breaks the lower digit. Together they
        // correct the failed row combination while preserving that digit.
        if (q != 4)
            return;
        x = new int[96];
        x[0] = x[48] = 4;
        x[16] = x[64] = x[32] = x[33] = x[80] = 1;
        x[81] = 7;
        lane = new();
        LiveScaled.Enqueue(lane, x, 4, q);
        LiveScaled.Advance(lane, q, 9);
        w = lane.Failed.Single();
        RequireScaled(w.Rows.SequenceEqual(new[] { 0, 1 }) && LiveScaled.VerifyObstruction(w, q), "joint witness");
        RequireScaled(!LiveScaled.VerifyObstruction(w with { Rows = [0] }, q), "left-null corruption");
        // The tiny fixture has no products for the other targets. A
        // correction of this first pair alone cannot clear the full set.
        RequireScaled(w.Additional.Length > 0 && LiveScaled.ChangeDigit(w, q, new(92)) == null, "partial repair accepted");
        var y = LiveScaled.ChangeDigit(w with { Additional = [] }, q, new(92))!;
        RequireScaled(y != null && x.Zip(y).Count(p => p.First != p.Second) == 2 &&
            LiveScaled.Residual(y, q, 4).All(v => v == 0), "joint null direction");
        var r = LiveScaled.Residual(y!, q, 8);
        RequireScaled(r[0] == r[1], "witness parity unchanged");
    }

    private static void CheckWitnessSelection()
    {
        // Products with weights (2,2,1) have zero binary derivative.
        var x = SchoolScaled(4);
        for (int t = 0; t < x.Length; t += 48)
            for (int j = 0; j < 48; j++)
                x[t + j] = j < 32 ? 2 * x[t + j] : x[t + j] / 4;
        x[15] = 2;
        var y = x.ToArray();
        y[15] = 0;
        y[13] = y[14] = 2;
        var blocked = new LiveScaled.Elite(Array.ConvertAll(x, v => (byte)v), 1, 0, 4);
        var open = new LiveScaled.Elite(Array.ConvertAll(y, v => (byte)v), 2, 0, 4) { Precision = 2 };
        var failure = new LiveScaled.Obstruction(4, blocked.Data, [15 * 256]);
        var lane = new LiveScaled.Lane { Depths = [blocked, open], Failed = [failure] };
        for (int a = 0; a < 3; a++)
        {
            var repair = LiveScaled.FiberRepair(failure, 4, a, new Random(123));
            if (a == 0)
                RequireScaled(repair != null, "missing planted fibre direction");
            if (repair != null)
                RequireScaled(LiveScaled.Residual(repair, 4, 8)[15 * 256] == 0 &&
                LiveScaled.Residual(repair, 4, 4).All(v => v == 0), "invalid fibre repair");
        }
        RequireScaled(LiveScaled.VerifyObstruction(failure, 4) && LiveScaled.WitnessCost(blocked, lane, 4) == 1 &&
            LiveScaled.WitnessCost(open, lane, 4) == 0 && LiveScaled.SelectParent(lane, 0, 4) == open,
            "active witness should outweigh a one-error advantage");
    }

    private static void JointFibres()
    {
        // Put the factor 4 in different modes on three independent terms.
        // Each extra contribution is 8 at a previously empty coordinate.
        var x = SchoolScaled(8);
        for (int t = 0; t < 64; t++)
        {
            int axis = t == 21 ? 1 : t == 42 ? 2 : 0;
            for (int j = 0; j < 48; j++)
                if (x[48 * t + j] != 0)
                    x[48 * t + j] = j / 16 == axis ? 4 : j / 16 == (axis + 1) % 3 ? 2 : 1;
        }
        x[15] = x[21 * 48 + 16 + 14] = x[42 * 48 + 32 + 13] = 4;
        int[][] rows = [[15 * 256], [256 * 5 + 16 * 14 + 5], [256 * 10 + 16 * 10 + 13]];
        var failure = new LiveScaled.Obstruction(8, Array.ConvertAll(x, v => (byte)v), rows[0]) { Additional = rows[1..] };
        RequireScaled(LiveScaled.VerifyObstruction(failure, 8), "planted three-axis obstruction");
        var y = LiveScaled.ProjectFiber(x, rows, 8, 0, new Random(81), 7, true);
        RequireScaled(y != null && LiveScaled.Residual(y, 8, 16).All(v => v == 0), "joint three-axis correction");
        Console.WriteLine("Three-axis fibre correction verified modulo 16.");
    }

    private static void CheckPrecision()
    {
        JointFibres();
        CheckWitnessSelection();
        const int q = 8, n = 64 * 48;
        var diverse = new LiveScaled.Lane();
        LiveScaled.Elite MakeElite(int factor, int other = -1)
        {
            var seed = SchoolScaled(q);
            seed[0] = factor;
            if (other >= 0)
                seed[48 * other + other / 4] = 2;
            int errors = LiveScaled.Inspect(seed, q, out ulong support, out int m, out long precision);
            return new(Array.ConvertAll(seed, v => (byte)v), errors, support, m) { Precision = precision };
        }
        foreach (int factor in new[] { 2, 4, 6 })
            LiveScaled.RetainDepth(diverse, MakeElite(factor), q);
        var novel = MakeElite(2, 1);
        LiveScaled.RetainDepth(diverse, novel, q);
        // Missing products 0 and 63 give the same residual as duplicating
        // product 0 in place of 63. Only the duplicate has an odd U,V
        // pair and hence a usable derivative on equation 0.
        var missing = MakeElite(2, 63);
        var twice = SchoolScaled(q);
        Array.Copy(twice, 0, twice, 63 * 48, 48);
        int count = LiveScaled.Inspect(twice, q, out ulong support, out int modulus);
        var duplicate = new LiveScaled.Elite(Array.ConvertAll(twice, v => (byte)v), count, support, modulus);
        RequireScaled(missing.Support == duplicate.Support &&
            LiveScaled.Blocked(missing).SequenceEqual(new[] { 0, 4095 }) &&
            LiveScaled.Blocked(duplicate).SequenceEqual(new[] { 4095 }), "signature reduced to residual support");
        diverse = JsonSerializer.Deserialize<LiveScaled.Lane>(JsonSerializer.Serialize(diverse))!;
        LiveScaled.RetainDepth(diverse, MakeElite(8), q);
        RequireScaled(diverse.Depths.Count == 3 && diverse.Depths[0].Errors == 1 &&
            LiveScaled.Blocked(diverse.Depths[2]).SequenceEqual(new[] { 0, 20 }) &&
            LiveScaled.SelectParent(diverse, 2, q) == diverse.Depths[2], "lost diverse q parent");
        var lane = new LiveScaled.Lane();
        var batch = new LiveScaled.Batch(15, n) { Cuts = 15 };
        // Twelve one-error candidates fill the raw pool. A row with
        // three high-bit errors must survive even when it loses on count.
        for (int i = 0; i < 15; i++)
        {
            var x = SchoolScaled(q);
            if (i < 12)
                x[33 + i] = 2;
            else if (i == 12)
                x[33] = x[34] = 4;
            else if (i == 13)
                x[33] = x[34] = x[35] = 8;
            else
            {
                x[33] = 2;
                x[34] = 8;
            }
            for (int j = 0; j < n; j++)
                batch.Data[n * i + j] = (sbyte)(x[j] == q ? -q : x[j]);
            batch.Scores[i] = LiveScaled.Residual(x, q, 16).Count(v => v != 0);
        }
        LiveScaled.Collect(lane, 64, q, batch, 123);
        RequireScaled(lane.Deleted.Count == 12 && lane.Deleted.All(e => e.Errors == 1), "raw pool");
        var best = lane.Depths.GroupBy(e => e.Modulus).Select(g => g.First()).ToArray();
        RequireScaled(best.Select(e => e.Modulus).SequenceEqual(new[] { 8, 4, 2 }) && best[0].Errors == 3 &&
            best[0].Precision < best[1].Precision && best[1].Precision < best[2].Precision, "depth ranking");
        Console.WriteLine("Transfers, obstruction certificates, coordinated retries and precision survivors passed.");
    }

    private static void CheckPrecisionDevice()
    {
        // Place all three unperturbed winners inside one raw stratum.
        // Only the per-depth gather can return both higher-error rows.
        const int count = 192, q = 8, n = 64 * 48;
        var data = new sbyte[count * n];
        var plan = new int[count];
        var scores = new int[count];
        for (int k = 0; k < 4; k++)
        {
            var x = SchoolScaled(q);
            if (k == 0)
            {
                for (int t = 0; t < 64; t++)
                    x[t * 48 + 32 + (4 * (t % 4) + t / 16 + 1) % 16] = 2;
            }
            else
            {
                plan[(k - 1) * 8] = k;
                for (int j = 0; j < k; j++)
                    x[33 + j] = 1 << k;
            }
            for (int j = 0; j < n; j++)
                data[k * n + j] = (sbyte)(x[j] == q ? -q : x[j]);
        }
        // A dominated intact template shares its stratum and depth with row 0.
        plan[24] = 4;
        data.AsSpan(n, n).CopyTo(data.AsSpan(4 * n, n));
        for (int j = 0; j < 9; j++)
            data[4 * n + 34 + j] = 2;
        var templates = data.ToArray();
        fixed (sbyte* d = data)
        fixed (int* p = plan, s = scores)
            RequireScaled(ScaledPopulation(d, p, s, 64, count, 5, count, q, 0, 32, out _) == 0, "device shortlist");
        RequireScaled(scores.Count(v => v != 4097) <= 11, "unexpected complete readback");
        RequireScaled(scores[24] == 4097, "dominated control unexpectedly survived");
        data = templates;
        fixed (sbyte* d = data)
        fixed (int* p = plan, s = scores)
            RequireScaled(ScaledPopulationCoupled(d, p, s, 64, count, 5, count, q, 0, 32, out _, 4) == 0, "coupled shortlist");
        RequireScaled(scores[24] == 10 && scores.Count(v => v != 4097) <= 12, "reserved coupled readback");
        for (int k = 0; k < 3; k++)
        {
            var x = Array.ConvertAll(data.AsSpan(8 * k * n, n).ToArray(), v => (int)v);
            RequireScaled(LiveScaled.Inspect(x, q, out _, out int m) == k + 1 &&
                scores[8 * k] == k + 1 && m == (2 << k), "missing depth winner");
        }
    }
}
