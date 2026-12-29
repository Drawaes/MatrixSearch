using System.Runtime.InteropServices;

// The caller owns the CUDA context. The GPU accumulates the total deficit
// and all single-entry changes over the full ternary projective space.
internal static partial class RankSupport47
{
    internal sealed class ExchangePass(bool greedy)
    {
        internal int Limit { get; } = greedy ? 0 : 3;
        internal int Changes;
    }
    private const int Stride = 1506;
    private static readonly object Gate = new();
    [LibraryImport("matrix_support", EntryPoint = "rank_support_gradient")]
    private static unsafe partial int Gradient(ulong* words, int count, int* result);
    [LibraryImport("matrix_support", EntryPoint = "rank_support_scan")]
    private static unsafe partial int Scan(ulong* words, int count, int* result, int axis, int step);

    [LibraryImport("matrix_support", EntryPoint = "rank_support_shear")]
    private static unsafe partial int Shear(ulong* words, int count, int* result, int axis);

    internal static int[] Inspect(int[][] states, int axis) => Query(states, axis, false);

    private static unsafe int[] Query(int[][] states, int axis, bool cache, int step = 0, bool shear = false)
    {
        if (cache && (states.Length > 16 || states.Any(s => s.Length != 2256)))
            throw new ArgumentException("Expected up to 16 ternary rank-47 states");
        int source = (axis + step) % 3;
        if (states.Length is < 1 or > 128 || (uint)axis >= 3)
            throw new ArgumentOutOfRangeException();
        var packed = new ulong[32 * states.Length];
        for (int k = 0; k < states.Length; k++)
        {
            var x = states[k];
            if (x.Length is not (2256 or 2304))
                throw new InvalidDataException("Support shape");
            for (int t = 0; t < x.Length / 48; t++)
                for (int i = 0; i < 16; i++)
                {
                    int c = x[t * 48 + source * 16 + i];
                    if ((uint)c > 2)
                        throw new InvalidDataException("Support field");
                    if (c != 0)
                        packed[32 * k + 2 * i + c - 1] |= 1UL << t;
                }
        }
        if (shear && step != 0)
            throw new ArgumentException("Shear mask requires a fresh scan");
        var result = new int[(Stride + (shear ? 188 : 0)) * states.Length];
        lock (Gate)
        {
            fixed (ulong* p = packed)
            fixed (int* r = result)
            {
                int code = shear ? Shear(p, states.Length, r, cache ? axis : -1) : cache ? Scan(p, states.Length, r, axis, step) : Gradient(p, states.Length, r);
                if (code != 0)
                    throw new InvalidOperationException($"CUDA support scan failed {code}");
            }
        }
        return result;
    }

    // With the other two legs fixed, the two inclusion gradients
    // count missing dimensions on their respective critical directions.
    private static int[] PairGradient(int[][] states, int axis, ref int skipped)
    {
        int[] left = Query(states, (axis + 1) % 3, true, 2), right = Query(states, (axis + 2) % 3, true, 1);
        for (int k = 0; k < states.Length; k++)
        {
            int offset = k * Stride;
            if (left[offset] < 0 || right[offset] < 0)
            {
                // A direction list overflowed. Fall back to support alone.
                Array.Clear(left, offset, Stride);
                skipped++;
                continue;
            }
            for (int j = offset; j < offset + Stride; j++)
                left[j] += right[j];
        }
        return left;
    }

    internal static int[] Deficits(int[][] states)
    {
        lock (Gate)
        {
            var total = new int[states.Length];
            for (int a = 0; a < 3; a++)
            {
                Query(states, a, true);
                for (int step = 1; step <= 2; step++)
                {
                    int[] q = Query(states, a, true, step);
                    for (int k = 0; k < states.Length; k++)
                    {
                        if (q[k * Stride] < 0)
                            total[k] = -1;
                        else if (total[k] >= 0)
                            total[k] += q[k * Stride + 1];
                    }
                }
            }
            return total;
        }
    }

    internal static void CheckShears(int[] state)
    {
        if (state.Length != 2256)
            throw new ArgumentException("Expected a deletion");
        int blocked = 0, allowed = 0;
        for (int a = 0; a < 3; a++)
        {
            var scan = Query([state], a, false, 0, true);
            int[] control = Inspect([state], a), cached;
            lock (Gate)
                cached = Query([state], a, true, 0, true);
            if (control[0] != 0 || !scan.AsSpan(0, Stride).SequenceEqual(control) || !scan.AsSpan().SequenceEqual(cached))
                throw new InvalidDataException("Shear baseline");
            var masks = MemoryMarshal.Cast<int, ulong>(scan.AsSpan(Stride));
            var trial = new int[94][];
            var expected = new bool[94];
            for (int t = 0; t < 47; t++)
                for (int d = 1; d <= 2; d++)
                {
                    int partner = (t * 17 + 9) % 47;
                    if (partner == t)
                        partner = (t + 1) % 47;
                    int p = t * 2 + d - 1;
                    expected[p] = ((masks[p] >> partner) & 1) != 0;
                    int[] y = trial[p] = state.ToArray();
                    for (int i = 0; i < 16; i++)
                    {
                        int offset = 16 * a + i;
                        y[48 * t + offset] = (y[48 * t + offset] + (3 - d) * y[48 * partner + offset]) % 3;
                    }
                }
            var full = Inspect(trial, a);
            for (int p = 0; p < trial.Length; p++)
            {
                if (expected[p] != (full[p * Stride] != 0))
                    throw new InvalidDataException("Incorrect tight direction");
                if (expected[p])
                    blocked++;
                else
                    allowed++;
            }
        }
        if (blocked == 0 || allowed == 0)
            throw new InvalidDataException("Insufficient shear controls");
    }

    internal sealed record Outcome(int[] Terms, int Errors, int Initial, int Step, int[]? Reference = null);
    internal static Outcome?[] Explore(int[][] starts, int seed, int steps = 54, int period = 9, int temperature = 3,
        SupportDisplacement?[]? bias = null, ExchangePass? pass = null, bool cuts = false)
        => Walk(starts, seed, steps, period, temperature, 0, out _, bias, pass, cuts);

    internal static Outcome?[] Guided(int[][] starts, int seed, int period, int weight, out int skipped,
        SupportDisplacement?[]? bias = null, ExchangePass? pass = null, bool cuts = false)
    {
        // The native active-set cache belongs to this walk until it returns.
        lock (Gate)
            return Walk(starts, seed, 54, period, 3, weight, out skipped, bias, pass, cuts);
    }

    private static Outcome?[] Walk(int[][] starts, int seed, int steps, int period, int temperature, int pairWeight,
        out int skipped, SupportDisplacement?[]? bias, ExchangePass? pass, bool cuts)
    {
        bool shear = pass != null;
        skipped = 0;
        bool paired = pairWeight > 0;
        int n = starts.Length;
        if (starts.Any(x => x.Length != 2256))
            throw new ArgumentException("Expected 47 ternary products");
        int[][] x = starts.Select(v => v.ToArray()).ToArray();
        int[][] blocked = x.Select(v => new int[v.Length]).ToArray();
        int[] Refresh(int axis) => Query(x, axis, paired, 0, shear);
        int[][] g = Enumerable.Range(0, 3).Select(Refresh).ToArray();
        int[] scores = x.Select(v => RankGauge47.Error(v, 3).Count(z => z != 0)).ToArray();
        int[] initial = scores.ToArray(), predict = new int[n];
        var saved = new Outcome?[n];
        int[] prices = Enumerable.Repeat(int.MaxValue, n).ToArray();
        var options = new ParallelOptions { MaxDegreeOfParallelism = 4 };
        void Save(int step)
        {
            for (int k = 0; k < n; k++)
            {
                var guard = bias?[k];
                int deficit = guard?.Deficit(x[k]) ?? 0;
                // Short schedules stop steering moves before the final refinement.
                // A weak preference for diversity remains when keeping a candidate.
                int price = scores[k] == 0 ? -1 : 10 * scores[k] + (guard is { Duration: < 54 } ? 4 : 20) * deficit;
                if (price >= prices[k])
                    continue;
                if (cuts && scores[k] > 0)
                    price += 150 * SupportCuts.Total(x[k]);
                if (price >= prices[k] || g.Any(t => t[Stride * k] != 0))
                    continue;
                var frame = guard?.Parent.Length == 2304 ? guard.Parent.ToArray() : null;
                saved[k] = new(x[k].ToArray(), scores[k], initial[k], step, frame);
                prices[k] = price;
            }
        }
        Save(0);
        for (int step = 1; step <= steps; step++)
        {
            int a = (step + seed % 3 + 3) % 3, b = (a + 1) % 3, c = (a + 2) % 3;
            int sa = 1 << (8 - 4 * a), sb = 1 << (8 - 4 * b), sc = 1 << (8 - 4 * c);
            var grad = g[a];
            var joint = paired ? PairGradient(x, a, ref skipped) : null;
            Parallel.For(0, n, options, k =>
            {
                int h = k * Stride, gap = grad[h + 1], weight = gap == 0 ? 512 : gap < 12 ? 12 : 3;
                predict[k] = gap;
                if (scores[k] == 0)
                    return;
                var v = x[k];
                var e = RankGauge47.Error(v, 3);
                int selected = -1, scalar = 0, delta = 0;
                long low = long.MaxValue;
                var random = new Random(unchecked(seed + 77 * step + k));
                var cut = cuts ? SupportCuts.Prices(v, a) : null;
                for (int t = 0; t < 47; t++)
                {
                    int u = 48 * t + 16 * b, w = 48 * t + 16 * c;
                    for (int i = 0; i < 16; i++)
                    {
                        int id = 48 * t + 16 * a + i;
                        if (blocked[k][id] >= step)
                            continue;
                        int one = 0, two = 0;
                        for (int j = 0; j < 16; j++)
                            if (v[u + j] != 0)
                                for (int l = 0; l < 16; l++)
                                    if (v[w + l] != 0)
                                    {
                                        int diff = e[i * sa + j * sb + l * sc];
                                        if (diff == 0)
                                        {
                                            one++;
                                            two++;
                                        }
                                        else if (diff == v[u + j] * v[w + l] % 3)
                                            one--;
                                        else
                                            two--;
                                    }
                        for (int d = 1; d <= 2; d++)
                        {
                            int change = d == 1 ? one : two;
                            int pos = h + 2 + 94 * i + 47 * (d - 1) + t, gain = grad[pos];
                            if (gap == 0 && gain != 0)
                                continue;
                            long price = 100L * (gain * (long)weight + change) + random.Next(100);
                            if (cut != null)
                                price += (step <= 24 ? 410 : 1520) * cut[pos - h - 2];
                            if (joint != null)
                                price += (long)pairWeight * joint[pos];
                            if (bias?[k] is { } guard && step <= guard.Duration)
                                price += 200L * guard.Delta(t, a, i, (v[id] + d) % 3);
                            if (price >= low)
                                continue;
                            low = price;
                            selected = id;
                            scalar = d;
                            delta = change;
                            predict[k] = gap + gain;
                        }
                    }
                }
                // Once a leg passes, keep every direction valid and allow a
                // few uphill moves before cooling for the last third.
                if (gap == 0 && (predict[k] != 0 || paired && delta > 6 || low >= 100 * (step > steps * 2 / 3 ? 0 : temperature + 1)))
                {
                    predict[k] = 0;
                    return;
                }
                if (selected < 0)
                    throw new InvalidDataException("No support move");
                v[selected] = (v[selected] + scalar) % 3;
                blocked[k][selected] = step + 6;
                scores[k] += delta;
                if (scores[k] != RankGauge47.Error(v, 3).Count(z => z != 0))
                    throw new InvalidDataException("Tensor delta");
            });
            g[a] = Refresh(a);
            for (int k = 0; k < n; k++)
                if (predict[k] != g[a][Stride * k + 1])
                    throw new InvalidDataException("Support delta");
            Save(step);
            if (step == steps || period > 0 && step % period == 0)
            {
                // The two modified legs keep zero deficit on every tight
                // direction. Gauge reduction below already rescans all legs.
                if (pass != null && step <= 45)
                {
                    int firstAxis = (step / 9 + seed % 3 + 3) % 3, secondAxis = (firstAxis + 1) % 3;
                    var changed = new bool[n];
                    Parallel.For(0, n, options, k =>
                    {
                        if (scores[k] == 0 || g[firstAxis][Stride * k] != 0 || g[secondAxis][Stride * k] != 0)
                            return;
                        var random = new Random(unchecked(seed + 983 * step + 37 * k));
                        var first = MemoryMarshal.Cast<int, ulong>(g[firstAxis].AsSpan(Stride * n + 188 * k, 188));
                        var second = MemoryMarshal.Cast<int, ulong>(g[secondAxis].AsSpan(Stride * n + 188 * k, 188));
                        var next = SupportExchange.Move(x[k], random, pass.Limit, pass.Limit, firstAxis, first, second);
                        if (ReferenceEquals(next, x[k]))
                            return;
                        changed[k] = true;
                        Interlocked.Increment(ref pass.Changes);
                        x[k] = next;
                        scores[k] = RankGauge47.Error(next, 3).Count(z => z != 0);
                    });
                    if (changed.Contains(true))
                        Save(step);
                }
                Parallel.For(0, n, options, k =>
                {
                    var random = new Random(unchecked(seed + step * 37 + k));
                    var q = RankGauge47.Reduce(x[k], 3, random, step == steps ? 24 : 12, true, out int changes, bias?[k]?.Parent);
                    if (changes == 0)
                        return;
                    bias?[k]?.Reload();
                    x[k] = q;
                    Array.Clear(blocked[k]);
                    scores[k] = RankGauge47.Error(q, 3).Count(z => z != 0);
                });
                for (int axis = 0; axis < 3; axis++)
                {
                    var fresh = Refresh(axis);
                    for (int k = 0; k < n; k++)
                        if (g[axis][Stride * k + 1] != fresh[Stride * k + 1])
                            throw new InvalidDataException("Basis changed deficit");
                    g[axis] = fresh;
                }
                Save(step);
            }
        }
        return saved;
    }
}
