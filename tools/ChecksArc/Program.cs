using System.Diagnostics;
using System.Text.Json;
using State = LiveArc.State;

static void Check(bool condition, string message)
{
    if (!condition)
        throw new InvalidDataException(message);
}

static double Dot(double[] x, double[] y) => x.Zip(y, (a, b) => a * b).Sum();
static State Restart(State s) => JsonSerializer.Deserialize<State>(JsonSerializer.Serialize(s))!;

var times = new List<double>();
State Dispatch(State prior, double[] anchor, double[]? neighbor, int seed, string label)
{
    var saved = JsonSerializer.Serialize(prior);
    var original = anchor.ToArray();
    var nearby = neighbor?.ToArray();
    var watch = Stopwatch.StartNew();
    var s = LiveArc.Advance(prior, anchor, neighbor, seed);
    watch.Stop();
    times.Add(watch.Elapsed.TotalMilliseconds);
    Check(saved == JsonSerializer.Serialize(prior) && original.SequenceEqual(anchor) &&
        (nearby == null || nearby.SequenceEqual(neighbor!)), "mutated input");
    Check(s.Point != prior.Point && s.Tangent != prior.Tangent && s.Point != anchor && s.Point != neighbor, "alias");
    Check(s.Point.Length == anchor.Length && s.Tangent.Length == anchor.Length &&
        Math.Abs(Dot(s.Tangent, s.Tangent) - 1) < 1e-11, "unit tangent");
    Check(s.Step > 0 && double.IsFinite(s.Step) && s.Attempts - prior.Attempts is >= 1 and <= 3 &&
        s.Accepted - prior.Accepted is 0 or 1, "step or counters");
    double norm = LiveFamily.Norm(s.Point);
    Check(norm is > 0 and <= 4096, "mass cap");
    for (int t = 0; t < s.Point.Length; t += 48)
    {
        double length = Math.Cbrt(LiveFamily.Weight(s.Point, t));
        double[] radial = new double[3];
        for (int l = 0; l < 3; l++)
        {
            var leg = s.Point.AsSpan(t + 16 * l, 16).ToArray();
            Check(Math.Abs(Math.Sqrt(Dot(leg, leg)) - length) < 1e-11, "point gauge");
            radial[l] = Dot(leg, s.Tangent.AsSpan(t + 16 * l, 16).ToArray());
        }
        Check(radial.Max() - radial.Min() < 1e-10, "tangent gauge");
    }
    double plane = 0;
    if (prior.Point.Length > 0)
    {
        Check(Dot(s.Tangent, prior.Tangent) > 0, "tangent reversal");
        if (s.Accepted > prior.Accepted)
        {
            double step = Math.Max(1e-5 * Math.Sqrt(Dot(prior.Point, prior.Point)),
                prior.Step * Math.Pow(.4, s.Attempts - prior.Attempts - 1));
            var move = s.Point.Zip(prior.Point, (a, b) => a - b).ToArray();
            plane = Dot(move, prior.Tangent) - step;
            Check(Math.Abs(plane) < 1e-10, "hyperplane");
            var predictor = prior.Point.Zip(prior.Tangent, (a, b) => a + step * b).ToArray();
            Check(LiveBorder.FamilyError(s.Point) <= LiveBorder.FamilyError(predictor) + 1e-11, "corrector regression");
        }
        else
            Check(prior.Point.SequenceEqual(s.Point) && Dot(prior.Tangent, s.Tangent) > 1 - 1e-12, "failed step moved");
    }
    double error = LiveQR.Replay(s.Point, new double[anchor.Length]);
    Check(error <= Math.Max(1e-10, 3 * LiveBorder.FamilyError(anchor)), "residual replay");
    Console.WriteLine($"{label} r{anchor.Length / 48} {times[^1]:F1}ms {s.Accepted}/{s.Attempts} turns={s.Turns} " +
        $"norm={norm:G10} rel={error:G7} next={s.Step:G5} plane={plane:G3}");
    return s;
}

// Split e0 x e0 x e0 into (.5 e0 +/- u e5) x e0 x e0.
// The tensor stays constant, while the pair's mass is sqrt(1 + 4u^2).
// Each missing target entry is orthogonal to all first derivatives.
static double[] Fold(int rank, double u)
{
    var x = new double[rank * 48];
    for (int t = 0; t < rank - 1; t++)
    {
        int p = t * 48;
        x[p + t / 4] = x[p + 16 + t % 16] = x[p + 32 + 4 * (t % 4) + t / 16] = 1;
    }
    int end = x.Length - 48;
    x[0] = x[end] = .5;
    x[5] = u;
    x[end + 5] = -u;
    x[end + 16] = x[end + 32] = 1;
    Check(RankGaugeFit.Balance(x, 0), "fold gauge");
    return x;
}

foreach (int sign in new[] { -1, 1 })
{
    int rank = sign == 1 ? 47 : 46;
    var anchor = Fold(rank, -.11 * sign);
    var neighbor = Fold(rank, -.13 * sign);
    for (int i = 0; i < neighbor.Length; i++)
        neighbor[i] *= i % 48 < 16 ? 4 : .5;
    var s = Dispatch(new(), anchor, neighbor, 0, "fold");
    Check(s.Accepted == 1 && s.Tangent[5] * sign > 0 && s.Slope < 0, "warm orientation");
    var resumed = Dispatch(Restart(s), anchor, null, 1, "restart");
    var direct = Dispatch(s, anchor, neighbor, 0, "direct");
    Check(JsonSerializer.Serialize(resumed) == JsonSerializer.Serialize(direct), "restart divergence");
    s = resumed;
    for (int i = 0; i < 3; i++)
        s = Dispatch(s, anchor, null, i, "fold");
    Check(s.Turns == 1 && s.Slope > 0 && s.Point[5] * sign > 0 && s.Tangent[5] * sign > 0, "fold crossing");
    Check(Math.Abs(LiveBorder.FamilyError(s.Point) - LiveBorder.FamilyError(anchor)) < 1e-11, "fold residual");
    var reverse = Restart(s);
    for (int i = 0; i < reverse.Tangent.Length; i++)
        reverse.Tangent[i] *= -1;
    var back = Dispatch(reverse, anchor, neighbor, 0, "backward");
    Check(back.Accepted > reverse.Accepted && (back.Point[5] - s.Point[5]) * sign < 0, "backward step");
}

// The outward plane lies entirely outside the cap for equal length legs.
var boundary = new double[46 * 48];
for (int i = 0; i < boundary.Length; i += 16) boundary[i] = Math.Cbrt(4095.999999 * 8 / 46);
double size = Math.Sqrt(Dot(boundary, boundary));
var blocked = new State { Point = boundary, Tangent = boundary.Select(a => a / size).ToArray(), Step = .01 * size };
var rejected = Dispatch(blocked, boundary, null, 0, "cap");
Check(rejected.Accepted == 0 && rejected.Attempts == 3 && rejected.Step < blocked.Step, "cap backtracking");

var oversized = Fold(46, .1);
oversized[0] = 1e8;
var nonfinite = Fold(47, .1);
nonfinite[0] = double.NaN;
foreach (var bad in new[] { new double[46 * 48], Fold(45, .1), oversized, nonfinite })
{
    try
    {
        LiveArc.Advance(new(), bad, null, 0);
        throw new InvalidDataException("invalid anchor accepted");
    }
    catch (ArgumentException) { }
}

foreach (string path in args)
{
    int start = times.Count;
    Console.WriteLine(path);
    using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    using var doc = JsonDocument.Parse(stream);
    foreach (int rank in new[] { 46, 47 })
    {
        var leaders = doc.RootElement.GetProperty("Live").GetProperty("Leaders").EnumerateArray()
            .Where(c => c.ValueKind == JsonValueKind.Object && c.GetProperty("Rank").GetInt32() == rank)
            .Select(c => c.GetProperty("Factors").Deserialize<double[]>()!)
            .Where(x => LiveFamily.Norm(x) is > 0 and <= 4096).OrderBy(LiveFamily.Norm).ToArray();
        Check(leaders.Length > 0, "missing checkpoint leaders");
        foreach (var anchor in leaders)
        {
            Console.WriteLine($"anchor r{rank} norm={LiveFamily.Norm(anchor):G10} rel={LiveBorder.FamilyError(anchor):G7}");
            var first = Dispatch(new(), anchor, null, 0, "cold");
            Check(first.Accepted == 1, "cold start");
            var second = Dispatch(Restart(first), anchor, null, 1, "restart");
            Check(second.Accepted == 2, "checkpoint resume");
            var warm = Dispatch(new(), first.Point, anchor, 1, "warm");
            Check(warm.Accepted == 1 && Dot(warm.Tangent, first.Tangent) > 0, "checkpoint secant");
            if (anchor == leaders[leaders.Length / 2])
            {
                var direct = Dispatch(first, anchor, null, 1, "direct");
                Check(JsonSerializer.Serialize(second) == JsonSerializer.Serialize(direct), "checkpoint restart divergence");
                var outward = Dispatch(new(), anchor, null, 1, "outward");
                Check(outward.Accepted == 1 && Dot(first.Tangent, outward.Tangent) < 0, "seed orientation");
                for (int i = 0; i < 5; i++)
                {
                    var next = Dispatch(Restart(second), anchor, null, i, "track");
                    Check(next.Accepted > second.Accepted, "stalled arc");
                    second = next;
                }
            }
        }
    }
    var elapsed = times.Skip(start).Order().ToArray();
    Console.WriteLine($"Checkpoint {elapsed.Length} dispatches, median {elapsed[elapsed.Length / 2]:F1} ms, max {elapsed[^1]:F1} ms");
}
Console.WriteLine($"Passed {times.Count} CPU dispatches, median {times.Order().ElementAt(times.Count / 2):F1} ms, max {times.Max():F1} ms");
