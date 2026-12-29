internal static partial class RankGpu
{
    private sealed record Tangent(int Rank, int Gauge, int Free, int[][] Directions, int[] Orders, int[][] Seeds,
        int MixedTrials, int MixedContinued, int MixedPoints, int[][] Rational, CurveStats Stats);

    // Fix one coordinate per independent infinitesimal symmetry. With these
    // columns removed the Jacobian has the same rank: the dropped columns
    // are linear combinations of the retained columns, even over Q.
    private static Tangent AnalyzeTangent(int[] f, int variant = 0, long pairOffset = 0, CurveStats? prior = null)
    {
        int n = f.Length;
        int[] order = Enumerable.Range(0, n).ToArray();
        if (variant != 0)
        {
            var random = new Random(variant + 903);
            random.Shuffle(order);
            if (variant % 3 != 0)
                order = order.OrderBy(i => (f[i] == 0) == (variant % 3 == 1) ? 0 : 1).ToArray();
        }
        var pivots = new GridEntry[]?[n];
        long[] input = new long[n], row = new long[n];
        int rank = 0;
        var elimination = new GridEntry[4096][];
        var pivotIndex = new int[4096];
        var scaleRow = new int[4096];
        List<GridEntry> ops = [];
        void Insert(int cell = -1)
        {
            ops.Clear();
            for (int j = 0; j < n; j++)
                row[j] = input[order[j]];
            for (int i = 0; i < n; i++)
            {
                long x = row[i] % Prime;
                if (x == 0)
                    continue;
                if (pivots[i] is { } pivot)
                {
                    if (cell >= 0)
                        ops.Add(new(i, (int)x));
                    foreach (var item in pivot)
                        row[item.Id] -= x * item.Weight;
                    continue;
                }
                long inv = Inverse((int)x);
                List<GridEntry> entries = [];
                for (int j = i + 1; j < n; j++)
                {
                    int value = (int)((row[j] % Prime) * inv % Prime);
                    if (value != 0)
                        entries.Add(new(j, value));
                }
                pivots[i] = entries.ToArray();
                if (cell >= 0)
                {
                    pivotIndex[cell] = i;
                    scaleRow[cell] = (int)inv;
                }
                rank++;
                break;
            }
        }
        for (int t = 0; t < n; t += Width)
            for (int leg = 0; leg < 2; leg++)
            {
                Array.Clear(input);
                for (int i = 0; i < 16; i++)
                {
                    input[t + leg * 16 + i] = f[t + leg * 16 + i];
                    input[t + 32 + i] = -f[t + 32 + i];
                }
                Insert();
            }
        // d(U,V,W) = (U E, -E V, 0), and the other two trace junctions.
        for (int l = 0; l < 3; l++)
            for (int x = 0; x < 16; x++)
            {
                Array.Clear(input);
                for (int t = 0; t < n; t += Width)
                    for (int i = 0; i < 4; i++)
                    {
                        int u = t + 16 * l, v = t + 16 * ((l + 1) % 3);
                        input[u + 4 * i + x % 4] = f[u + 4 * i + x / 4];
                        input[v + 4 * (x / 4) + i] = -f[v + 4 * (x % 4) + i];
                    }
                Insert();
            }
        int gauge = rank;
        int[] locked = Enumerable.Range(0, n).Where(j => pivots[j] != null).ToArray();
        Array.Clear(pivots);
        rank = 0;
        for (int cell = 0; cell < 4096 && rank + gauge < n; cell++)
        {
            Array.Clear(input);
            for (int t = 0; t < n; t += Width)
            {
                int i = t + (cell >> 8), j = t + 16 + ((cell >> 4) & 15), k = t + 32 + (cell & 15);
                input[i] = f[j] * f[k];
                input[j] = f[i] * f[k];
                input[k] = f[i] * f[j];
            }
            foreach (int i in locked)
                input[order[i]] = 0;
            Insert(cell);
            elimination[cell] = ops.ToArray();
        }
        List<int[]> directions = [];
        foreach (int free in Enumerable.Range(0, n).Where(i => pivots[i] == null).Except(locked))
        {
            int[] vector = new int[n];
            vector[free] = 1;
            for (int i = free - 1; i >= 0; i--)
                if (pivots[i] is { } pivot)
                {
                    long sum = 0;
                    foreach (var entry in pivot)
                        sum -= (long)vector[entry.Id] * entry.Weight;
                    vector[i] = Mod(sum, Prime);
                }
            // Lift small rational directions and check the entire differential
            // in integer arithmetic. A modular null vector alone is insufficient.
            for (int scale = 1; scale <= 256; scale++)
            {
                var v = Array.ConvertAll(vector, x => Mod((long)x * scale + Prime / 2, Prime) - Prime / 2);
                if (v.Any(x => Math.Abs(x) > 8192))
                    continue;
                int[] mapped = new int[n];
                for (int i = 0; i < n; i++)
                    mapped[order[i]] = v[i];
                v = mapped;
                var image = new double[4096];
                Differential(Array.ConvertAll(f, x => (double)x), Array.ConvertAll(v, x => (double)x), image);
                // Products and sums with these bounds are exact in binary64.
                if (!image.AsSpan().ContainsAnyExcept(0.0))
                {
                    directions.Add(v);
                    break;
                }
            }
            if (directions.Count == 32)
                break;
        }
        List<int[]> seeds = [], rational = [];
        var stats = prior ?? new CurveStats();
        List<int> orders = [];
        // Some directions only continue together. Test signed pairs against
        // the same factored equations, rotating through the pair list.
        var singles = directions.Take(10).ToArray();
        var pairs = (from i in Enumerable.Range(0, singles.Length)
                     from j in Enumerable.Range(i + 1, singles.Length - i - 1)
                     from sign in new[] { 1, -1 }
                     select (i, j, sign)).ToArray();
        int mixed = Math.Min(12, pairs.Length), continued = 0, mixedPoints = 0;
        for (int index = 0; index < singles.Length + mixed; index++)
        {
            int[] dir;
            if (index < singles.Length)
                dir = singles[index];
            else
            {
                var (i, j, sign) = pairs[(pairOffset + index - singles.Length) % pairs.Length];
                dir = singles[i].Zip(singles[j], (a, b) => a + sign * b).ToArray();
            }
            List<int[]> series = [f, dir];
            while (series.Count <= 8)
            {
                var terms = SeriesResidual(series);
                int[] rhs = new int[n];
                bool consistent = true;
                for (int cell = 0; cell < 4096; cell++)
                {
                    long value = terms[cell];
                    foreach (var op in elimination[cell])
                        value -= (long)op.Weight * rhs[op.Id];
                    value %= Prime;
                    if (scaleRow[cell] != 0)
                        rhs[pivotIndex[cell]] = (int)(value * scaleRow[cell] % Prime);
                    else if (value != 0)
                    {
                        consistent = false;
                        break;
                    }
                }
                if (!consistent)
                    break;
                int[] correction = new int[n];
                for (int i = n - 1; i >= 0; i--)
                {
                    long value = rhs[i];
                    if (pivots[i] is { } pivot)
                        foreach (var op in pivot)
                            value -= (long)op.Weight * correction[order[op.Id]];
                    correction[order[i]] = Mod(value, Prime);
                }
                series.Add(correction);
            }
            if (index < singles.Length)
                orders.Add(series.Count - 1);
            if (series.Count == 9)
            {
                int before = rational.Count;
                var points = SeriesPoints(series, rational, ref stats);
                if (index >= singles.Length)
                {
                    continued++;
                    mixedPoints += points.Count + rational.Count - before;
                }
                seeds.AddRange(points);
            }
        }
        return new(rank, gauge, n - rank - gauge, directions.ToArray(), orders.ToArray(), seeds.ToArray(),
            mixed, continued, mixedPoints, rational.ToArray(), stats);
    }
}
