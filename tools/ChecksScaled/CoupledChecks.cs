using System.IO.Compression;
using System.Text.Json;
using static RankGpu;

internal static unsafe partial class ScaledChecks
{
    private static void CheckWindow(int q)
    {
        int m = 2 * q;
        var rng = new Random(q);
        for (int trial = 0; trial < 100; trial++)
        {
            var system = new LiveScaled.WindowSystem(2, q);
            var solutions = Enumerable.Range(0, m * m).ToHashSet();
            for (int i = 0; i < 10; i++)
            {
                int a = rng.Next(m), b = rng.Next(m), rhs = rng.Next(m);
                var keep = solutions.Where(t => (a * (t / m) + b * (t % m)) % m == rhs).ToHashSet();
                RequireScaled(system.Constrain([a, b], rhs) == (keep.Count > 0), "wrong modular consistency");
                if (keep.Count > 0)
                    solutions = keep;
                var sample = system.Sample(rng);
                RequireScaled(solutions.Contains(m * sample[0] + sample[1]), "broken affine sample");
            }
        }
    }

    // Independently expand each product and count actual changes and
    // mixed effects. An edit of a gauge alone must not count.
    private static void CheckProposal(int[] x, int[] y, int q, bool strict = false)
    {
        int m = 2 * q;
        var old = LiveScaled.Residual(x, q, m);
        var next = LiveScaled.Residual(y, q, m);
        RequireScaled(HasProducts(y) && next.All(v => v % q == 0), "lost lower digit");
        int changed = 0;
        var mixed = new int[4096];
        for (int t = 0; t < x.Length; t += 48)
        {
            bool different = false;
            for (int h = 0; h < 4096; h++)
            {
                int a = t + h / 256, b = t + 16 + h / 16 % 16, c = t + 32 + h % 16;
                int d = y[a] * y[b] * y[c] - x[a] * x[b] * x[c];
                different |= d % m != 0;
                mixed[h] += d - (y[a] - x[a]) * x[b] * x[c] - x[a] * (y[b] - x[b]) * x[c] - x[a] * x[b] * (y[c] - x[c]);
            }
            if (different)
                changed++;
        }
        RequireScaled((changed >= 8 || next.All(v => v == 0)) && Enumerable.Range(0, 4096).Any(h =>
            old[h] == q && next[h] == 0 && (!strict || (mixed[h] & (m - 1)) == q)), "missing coupled correction");
    }

    private static void CheckIntersection()
    {
        // At h=0 replace 4 by 1+7. A and B can change this sum by 4
        // even when changing A alone breaks a previously satisfied bit.
        int[] x = [.. SchoolScaled(4), .. new int[48]];
        x[32] = 1;
        x[^48] = x[^32] = 1;
        x[^16] = 7;
        var r = LiveScaled.Residual(x, 4, 8);
        var random = new Random(47);
        for (int trial = 0; trial < 128; trial++)
        {
            if (LiveScaled.Coupled(x, 4, r, 0, 0, 1, random) is not { } y)
                continue;
            var intermediate = x.ToArray();
            for (int i = 0; i < x.Length; i += 48)
                intermediate[i] = y[i];
            if (LiveScaled.Residual(intermediate, 4, 8)[0] % 4 == 0)
                continue;
            CheckProposal(x, y, 4);
            RequireScaled(LiveScaled.Residual(y, 4, 8)[0] == 0, "intersection left open");
            return;
        }
        throw new InvalidDataException("First leg never released a lower intersection bit");
    }

    private static void CheckCoupled(int q)
    {
        // Corrupt A[0] and B[0] in eight distinct school products. The
        // intersection at (0,0,0) needs the product of the two changes.
        var x = SchoolScaled(q);
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 2; k++)
            {
                int t = 48 * (16 * i + 4 + k);
                x[t] = x[t + 16] = 1;
            }
        var original = x.ToArray();
        var residual = LiveScaled.Residual(x, q, 2 * q);
        RequireScaled(residual[0] == q, "missing coupled fixture");
        var rng = new Random(47);
        for (int trial = 0; trial < 64; trial++)
        {
            var y = LiveScaled.Coupled(x, q, residual, 0, 0, 1, rng, strict: true);
            if (y == null)
                continue;
            CheckProposal(x, y, q, true);
            if (LiveScaled.Inspect(y, q, out _, out _) != 0)
                continue;
            RequireScaled(x.SequenceEqual(original), "overwrote coupled parent");
            Console.WriteLine($"q={q} repaired eight damaged products modulo {2 * q}");
            return;
        }
        throw new InvalidDataException("missed coupled control");
    }

    private static void CompareShortlists(LiveScaled scaled)
    {
        const int count = 1024, rank = 47, n = rank * 48;
        for (int idx = 0; idx < 3; idx++)
        {
            int q = 2 << idx;
            var parents = scaled.Lanes[idx].Deleted.Where(e => e.Modulus == q).ToList();
            if (parents.Count == 0)
                continue;
            var lane = new LiveScaled.Lane { Deleted = parents, Turns = 2 };
            int old = 0, read = 0, gains = 0, best = 4097;
            for (int i = 0; i < parents.Count * 4; i++)
            {
                int seed = 4700 + i;
                var batch = scaled.Prepare(lane, rank, idx, count, seed);
                if (batch.CoupledIndex < 0)
                    continue;
                var original = batch.Data.AsSpan(0, n * batch.Templates).ToArray();
                var scores = batch.Scores;
                bool Selected(int j) => batch.Plan[j] == batch.CoupledIndex && scores[j] != 4097;
                fixed (sbyte* x = batch.Data)
                fixed (int* plan = batch.Plan, output = scores)
                {
                    RequireScaled(ScaledPopulation(x, plan, output, rank, count, batch.Templates, batch.Cuts, q, 3, seed, out _) == 0,
                        "legacy shortlist");
                    if (Enumerable.Range(0, count).Any(Selected))
                        old++;
                    var prior = scores.ToArray();
                    original.CopyTo(batch.Data, 0);
                    RequireScaled(ScaledPopulationCoupled(x, plan, output, rank, count, batch.Templates, batch.Cuts, q, 3, seed,
                        out _, batch.CoupledIndex) == 0, "reserved shortlist");
                    RequireScaled(Enumerable.Range(0, count).All(j => prior[j] == 4097 || scores[j] == prior[j]),
                        "reserved slot displaced an existing winner");
                }
                int row = Enumerable.Range(0, count).Where(Selected).DefaultIfEmpty(-1).MinBy(j => j < 0 ? 4097 : scores[j]);
                RequireScaled(row >= 0, "missing coupled readback");
                var f = Array.ConvertAll(batch.Data.AsSpan(row * n, n).ToArray(), v => (int)v);
                int errors = LiveScaled.Residual(f, q, 2 * q).Count(v => v != 0);
                RequireScaled(errors == scores[row], "wrong coupled device score");
                if (errors < batch.ParentScore)
                    gains++;
                best = Math.Min(best, errors);
                read++;
            }
            RequireScaled(read == lane.CoupledTemplates && read > 0, "coupled coverage");
            Console.WriteLine($"q={q} templates={lane.CoupledTemplates} old={old} reserved={read} gains={gains} best={best}");
        }
    }

    private static void ReplayCoupled(string path, bool device = false)
    {
        using var zip = path.EndsWith(".zip", StringComparison.OrdinalIgnoreCase) ? ZipFile.OpenRead(path) : null;
        using var file = zip == null ? File.OpenRead(path) : (zip.GetEntry("candidates.json") ??
            zip.GetEntry("obstructions.json") ?? throw new InvalidDataException("Missing scaled fixture")).Open();
        using var doc = JsonDocument.Parse(file);
        LiveScaled scaled;
        if (doc.RootElement.ValueKind == JsonValueKind.Array)
        {
            scaled = new();
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                int q = row.GetProperty("target").GetInt32();
                if (q == 1)
                    continue;
                int idx = q switch { 2 => 0, 4 => 1, 8 => 2, _ => throw new InvalidDataException("Unknown scale") };
                byte[] data = row.GetProperty("data").GetBytesFromBase64();
                RequireScaled(data.Length == 47 * 48, "wrong scaled fixture size");
                int errors = LiveScaled.Inspect(Array.ConvertAll(data, v => (int)(sbyte)v), q,
                    out ulong support, out int m, out long precision);
                RequireScaled(m == q && errors == row.GetProperty("errors").GetInt32(), "scaled fixture mismatch");
                scaled.Lanes[idx].Deleted.Add(new(data, errors, support, m) { Precision = precision });
            }
            RequireScaled(scaled.Lanes.Take(3).All(l => l.Deleted.Count > 0), "missing deletion pools");
        }
        else
            scaled = doc.RootElement.GetProperty("Live").GetProperty("Scaled").Deserialize<LiveScaled>()!;
        if (device)
        {
            CompareShortlists(scaled);
            return;
        }
        for (int l = 0; l < 6; l++)
        {
            int q = 2 << (l % 3), rank = 47 - l / 3;
            var entries = scaled.Lanes[l].Deleted.Where(e => e.Modulus == q).ToList();
            if (entries.Count == 0)
                continue;
            var lane = new LiveScaled.Lane { Deleted = entries };
            int original = entries.Count;
            LiveScaled.TrimBlank(lane, q);
            RequireScaled(entries.Count(e => LiveScaled.BlankSlice(e, q)) <= 1, "duplicate blank slices");
            Console.WriteLine($"rank={rank} q={q} blank parents demoted={original - entries.Count}");
            int covered = 0, best = 4097;
            var seen = new HashSet<int>();
            for (int n = 0; n < 32 * entries.Count; n++)
            {
                int index = n % entries.Count;
                var parent = entries[index];
                var y = LiveScaled.CoupledTemplate(lane, q, new Random(4700 + n));
                if (y == null)
                    continue;
                CheckProposal(Array.ConvertAll(parent.Data, b => (int)(sbyte)b), y, q);
                if (lane.CoupledTemplates == 1)
                {
                    var control = new LiveScaled.Lane { Deleted = entries, Turns = 2, CoupledAttempts = n };
                    var batch = scaled.Prepare(control, rank, l % 3, 64, 4700 + n);
                    RequireScaled(batch.Plan[0] == 0 && batch.Plan[8] == batch.CoupledIndex &&
                        batch.ParentScore == parent.Errors && batch.Plan[8] < batch.Templates &&
                        batch.Data.AsSpan(48 * rank * batch.Plan[8], 48 * rank).SequenceEqual(Array.ConvertAll(y, v => (sbyte)v)),
                        "missing intact coupled template");
                    var restored = JsonSerializer.Deserialize<LiveScaled.Lane>(JsonSerializer.Serialize(control))!;
                    RequireScaled(restored.CoupledTemplates == 1 && restored.CoupledAttempts == n + 1 &&
                        restored.CoupledGains == lane.CoupledGains, "lost coupled counters");
                    // Simulate a shortlist containing only the intact coupled row.
                    Array.Fill(batch.Scores, 4097);
                    batch.Scores[8] = LiveScaled.Inspect(y, q, out _, out _);
                    batch.Data.AsSpan(rank * 48 * batch.Plan[8], rank * 48).CopyTo(batch.Data.AsSpan(rank * 48 * 8));
                    LiveScaled.Collect(restored, rank, q, batch, 4700 + n);
                    RequireScaled(restored.CoupledReadbacks == 1 &&
                        restored.CoupledDeviceGains == (batch.Scores[8] < parent.Errors ? 1 : 0), "wrong coupled attribution");
                }
                best = Math.Min(best, LiveScaled.Inspect(y, q, out _, out _));
                if (parent.Errors == 4 && seen.Add(index))
                    covered++;
            }
            if (zip != null)
                RequireScaled(lane.CoupledTemplates > 0 && covered == entries.Count(e => e.Errors == 4),
                "lost a four-error parent in the fixture");
            Console.WriteLine($"rank={rank} q={q} templates={lane.CoupledTemplates}/{lane.CoupledAttempts} " +
                $"gains={lane.CoupledGains} best={best} four-error parents reached={covered}/{entries.Count(e => e.Errors == 4)}");
        }
    }
}
