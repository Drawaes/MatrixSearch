using System.Diagnostics;
using System.Text.Json;
using State = LiveContinuation.State;

var timings = new List<double>();
int[] caps = [3300, 3450, 3525, 3600, 3750, 3900];

static void Check(bool ok, string why)
{
    if (!ok)
        throw new InvalidDataException(why);
}

State Dispatch(State prior, double[] anchor, string lineage)
{
    var saved = JsonSerializer.Serialize(prior);
    var latest = prior.Latest?.ToArray();
    var original = anchor.ToArray();
    var timer = Stopwatch.StartNew();
    var s = LiveContinuation.Advance(prior, anchor, lineage, 1);
    timer.Stop();
    timings.Add(timer.Elapsed.TotalMilliseconds);
    Check(saved == JsonSerializer.Serialize(prior) && original.SequenceEqual(anchor)
        && (latest == null ? prior.Latest == null : latest.SequenceEqual(prior.Latest!)), "input mutation");
    Check(!ReferenceEquals(s, prior) && !ReferenceEquals(anchor, s.Anchor), "alias");
    Check(s.Lineage == lineage && s.Dispatches == prior.Dispatches + 1, "dispatch");
    long attempts = s.Attempts - prior.Attempts, accepted = s.Accepted - prior.Accepted;
    Check(attempts is >= 0 and <= 6 && accepted >= 0 && accepted <= attempts, "work budget");
    var samples = s.Samples;
    Check(samples.Length <= 21 && s.Anchor.SequenceEqual(samples[s.Lower.Points.Length]), "sample bounds");
    Check(accepted == 0 ? s.Latest == null : s.Latest != null && samples.Any(p => p.SequenceEqual(s.Latest))
        && !prior.Samples.Any(p => p.SequenceEqual(s.Latest)), "stale latest");
    double last = 0, baseline = LiveBorder.FamilyError(s.Anchor), best = baseline;
    var zeros = new double[s.Anchor.Length];
    for (int index = 0; index < samples.Length; index++)
    {
        var y = samples[index];
        double norm = LiveFamily.Norm(y);
        Check(y.Length == anchor.Length && norm > last && norm <= 4096, "norm bounds or order");
        last = norm;
        double e = LiveQR.Replay(y, zeros);
        Check(e <= 3.9 * baseline + 1e-11 && Math.Abs(e - LiveBorder.FamilyError(y)) < 1e-10, "residual replay");
        best = Math.Min(best, e);
        if (y == s.Anchor)
            continue;
        // A leg can rotate across a long sweep. Check each signed direction
        // against the preceding point on its track, including the first step
        // from an unbalanced anchor.
        var x = samples[index < s.Lower.Points.Length ? index + 1 : index - 1];
        for (int i = 0; i < y.Length; i += 16)
        {
            double xx = 0, yy = 0, xy = 0, anchorDot = 0;
            for (int j = i; j < i + 16; j++)
            {
                xx += x[j] * x[j];
                yy += y[j] * y[j];
                xy += x[j] * y[j];
                anchorDot += s.Anchor[j] * y[j];
            }
            Check(xy > .95 * Math.Sqrt(xx * yy) && anchorDot > 0, "term order or sign");
            Check(Math.Abs(Math.Pow(yy, 1.5) / LiveFamily.Weight(y, i / 48 * 48) - 1) < 1e-10, "balance");
        }
    }
    Console.WriteLine($"rank {anchor.Length / 48}, {timer.ElapsedMilliseconds} ms, {accepted}/{attempts} accepted, " +
        $"norms {string.Join(", ", samples.Select(p => LiveFamily.Norm(p).ToString("F1")))}, best relative {best:G6}");
    return s;
}

State CollectTiers(State s)
{
    // A slower CPU may need several dispatches under the wall-clock cap.
    for (int j = 0; j < 5; j++)
    {
        double previous = double.PositiveInfinity;
        int tiers = 0;
        foreach (var y in s.Samples.Reverse())
        {
            double norm = LiveFamily.Norm(y);
            if (previous > 1.075 * norm)
            {
                previous = norm;
                tiers++;
            }
        }
        if (tiers >= 5)
            return s;
        if (s.Lower.Done && s.Upper.Done)
            break;
        s = Dispatch(s, s.Anchor, s.Lineage);
    }
    throw new InvalidDataException("insufficient distinct scales for degree three");
}

static double[] At(State s, int cap) => s.Samples.Single(y => Math.Abs(LiveFamily.Norm(y) - cap) < 1e-8);

State Sweep(State s)
{
    for (int i = 0; i < 20 && !(s.Lower.Done && s.Upper.Done); i++)
    {
        if (s.Samples.Any(x => LiveFamily.Norm(x) <= 3072) && s.Samples.Any(x => LiveFamily.Norm(x) >= 4096 / 1.0005))
            break;
        var restored = JsonSerializer.Deserialize<State>(JsonSerializer.Serialize(s))!;
        s = Dispatch(restored, s.Anchor, s.Lineage);
    }
    foreach (var cap in caps)
        Check(LiveFamily.Norm(At(s, cap)) <= cap, "cap overshoot");
    if (LiveFamily.Norm(s.Anchor) > 3072 * 1.0005)
        Check(LiveFamily.Norm(At(s, 3072)) <= 3072, "lower endpoint");
    if (LiveFamily.Norm(s.Anchor) < 4096 / 1.0005)
        Check(LiveFamily.Norm(At(s, 4096)) <= 4096, "upper endpoint");
    var high = s.Samples.Where(y => LiveFamily.Norm(y) >= 3072 - 1e-8).Select(LiveFamily.Norm).ToArray();
    Check(high.Zip(high.Skip(1)).All(p => Math.Log(p.Second / p.First) <= .050001), "coarse high-norm step");
    Console.WriteLine($"{s.Lineage} from {LiveFamily.Norm(s.Anchor):F3} " +
        string.Join(", ", caps.Select(c => $"{c} {LiveBorder.FamilyError(At(s, c)):P7}")));
    return s;
}

static void CheckPrediction(double[] anchor, double[] neighbor, double target)
{
    var original = anchor.ToArray();
    var previous = neighbor.ToArray();
    var y = LiveContinuation.PredictAt(anchor, neighbor, target);
    Check(original.SequenceEqual(anchor) && previous.SequenceEqual(neighbor)
        && y != anchor && y != neighbor, "prediction mutation");
    Check(Math.Abs(LiveFamily.Norm(y) - target) < 1e-9 && LiveFamily.Norm(y) <= target, "prediction norm");
    var scaled = LiveContinuation.PredictAt(anchor, null, target);
    Check(!scaled.SequenceEqual(y), "unused secant");
    var bad = neighbor.ToArray();
    bad[0] = double.NaN;
    foreach (var other in new[] { anchor.ToArray(), bad, neighbor[..48], neighbor.Select(v => -v).ToArray() })
        Check(scaled.SequenceEqual(LiveContinuation.PredictAt(anchor, other, target)), "unsafe secant");
    Check(original.SequenceEqual(anchor), "fallback mutation");
}

if (args.Length == 0)
{
    var empty = new State();
    var restored = JsonSerializer.Deserialize<State>(JsonSerializer.Serialize(empty))!;
    Check(restored.Samples.Length == 0 && restored.Latest == null, "empty track");
    try
    {
        LiveContinuation.Advance(restored, new double[46 * 48], "empty", 1);
        throw new InvalidDataException("zero anchor accepted");
    }
    catch (ArgumentException) { }
    var anchor = Enumerable.Repeat(.25, 47 * 48).ToArray();
    var neighbor = anchor.Select(v => v * 1.02).ToArray();
    neighbor[0] *= 1.02;
    CheckPrediction(anchor, neighbor, LiveFamily.Norm(anchor) * .98);
    foreach (double target in new[] { 1, 3300, 4096 })
    {
        var scaled = LiveContinuation.PredictAt(anchor, null, target);
        Check(Math.Abs(LiveFamily.Norm(scaled) - target) < 1e-9 && LiveFamily.Norm(scaled) is >= 1 and <= 4096, "scale bounds");
    }
    foreach (double target in new[] { 0, double.NaN, double.PositiveInfinity, 4097 })
    {
        try
        {
            LiveContinuation.PredictAt(anchor, null, target);
            throw new InvalidDataException("invalid target");
        }
        catch (ArgumentOutOfRangeException) { }
    }
    Console.WriteLine("Empty track, prediction and invalid input checks passed. Supply checkpoints to test trajectories.");
    return;
}
foreach (var path in args)
{
    using var input = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    using var checkpoint = JsonDocument.Parse(input);
    Console.WriteLine($"Checkpoint {path}, round {checkpoint.RootElement.GetProperty("Rounds")}");
    var live = checkpoint.RootElement.GetProperty("Live");
    if (live.TryGetProperty("Tracks", out var tracks))
    {
        foreach (var saved in tracks.Deserialize<State[]>()!.Where(t => t.Anchor.Length > 0))
            Dispatch(saved, saved.Anchor, saved.Lineage);
    }
    State prior = new();
    foreach (int rank in new[] { 47, 46 })
    {
        var leaders = live.GetProperty("Leaders").EnumerateArray()
            .Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
            .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!).OrderBy(LiveFamily.Norm).ToArray();
        var interior = leaders.MinBy(x => Math.Abs(LiveFamily.Norm(x) - 768))!;
        var first = CollectTiers(Dispatch(prior, interior, "interior"));
        Check(first.Anchor.SequenceEqual(interior) && first.Lower.Points.Length > 0 && first.Upper.Points.Length > 0, "bidirectional");
        var cubic = LiveFamily.Search(first.Samples, 1, 3, 0, 2, tracked: true);
        Check(cubic != null && double.IsFinite(cubic.Diagnostics.ValidationError), "cubic family fit");
        var restored = JsonSerializer.Deserialize<State>(JsonSerializer.Serialize(first))!;
        Check(restored.Latest == null && first.Samples.Zip(restored.Samples).All(p => p.First.SequenceEqual(p.Second)), "checkpoint");
        var resumed = Dispatch(restored, leaders[0], "interior");
        Check(resumed.Accepted > first.Accepted && resumed.Reanchors == first.Reanchors
            && first.Samples.All(x => resumed.Samples.Any(y => y.SequenceEqual(x))), "resume from weaker leader");
        var strongest = leaders.MinBy(LiveBorder.FamilyError)!;
        var restarted = Sweep(Dispatch(resumed, strongest, "interior"));
        Check(restarted.Reanchors == resumed.Reanchors + 1 && restarted.Anchor.SequenceEqual(strongest), "stronger anchor");
        if (LiveFamily.Norm(strongest) > 4095)
            Check(restarted.Upper.Done && restarted.Upper.Points.Length == 0, "upper cap");
        var lower = leaders.MinBy(x => Math.Abs(LiveFamily.Norm(x) - 3072))!;
        var upward = Sweep(Dispatch(new(), lower, "upward"));
        double Difference(int cap) => LiveBorder.FamilyError(At(restarted, cap)) - LiveBorder.FamilyError(At(upward, cap));
        foreach (var (a, b) in caps.Zip(caps.Skip(1)))
            if (Difference(a) * Difference(b) < 0)
                Console.WriteLine($"rank {rank} crossover between {a} and {b}");
        CheckPrediction(At(upward, 3600), At(upward, 3450), 3750);
        CheckPrediction(At(restarted, 3750), At(restarted, 3900), 3600);
        var reverse = Sweep(Dispatch(new(), At(restarted, 3300), "reverse"));
        Check(LiveBorder.FamilyError(At(reverse, 3900)) < 1.1 * LiveBorder.FamilyError(At(restarted, 3900)), "reverse drift");

        var changed = new double[interior.Length];
        for (int t = 0; t < rank; t++)
            for (int i = 0; i < 48; i++)
                changed[48 * t + i] = interior[48 * (rank - 1 - t) + i] * (i < 16 ? -4 : i < 32 ? .5 : -.5);
        var other = CollectTiers(Dispatch(restarted, changed, "permuted"));
        Check(other.Anchor.SequenceEqual(changed) && other.Reanchors == restarted.Reanchors + 1, "lineage reset");
        other.Upper.Step = other.Lower.Step = .001;
        var blocked = Dispatch(other, changed, "permuted");
        Check(blocked.Latest == null && blocked.Upper.Done && blocked.Lower.Done, "no feasible step");
        var retry = Dispatch(blocked, leaders[0], "permuted");
        Check(retry.Anchor.SequenceEqual(leaders[0]) && retry.Reanchors == blocked.Reanchors + 1, "stagnant reset");
        prior = first;
        var corrupt = interior.ToArray();
        corrupt[0] = double.NaN;
        foreach (var bad in new[] { interior[..(45 * 48)], new double[rank * 48], corrupt })
        {
            try
            {
                LiveContinuation.Advance(first, bad, "bad", 0);
                throw new InvalidDataException("accepted invalid input");
            }
            catch (ArgumentException) { }
        }
    }
}
Console.WriteLine($"{timings.Count} dispatches, mean {timings.Average():F1} ms, max {timings.Max():F1} ms, {timings.Count(t => t >= 400)} over budget");
Console.WriteLine("Continuation checks passed.");
