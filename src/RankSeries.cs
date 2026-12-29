internal static partial class RankGpu
{
    // Degree-m residual from the already known terms, excluding J times
    // the unknown next coefficient. Reuse the same factored Jacobian.
    private static int[] SeriesResidual(List<int[]> series)
    {
        int m = series.Count;
        long[] rhs = new long[4096];
        for (int a = 0; a < m; a++)
            for (int b = 0; b < m; b++)
            {
                int c = m - a - b;
                if (c < 0 || c >= m)
                    continue;
                var x = series[a];
                var y = series[b];
                var z = series[c];
                for (int t = 0; t < x.Length; t += Width)
                    for (int i = 0; i < 16; i++)
                    {
                        if (x[t + i] == 0)
                            continue;
                        for (int j = 0; j < 16; j++)
                        {
                            long v = (long)x[t + i] * y[t + 16 + j] % Prime;
                            if (v == 0)
                                continue;
                            for (int k = 0; k < 16; k++)
                                rhs[256 * i + 16 * j + k] -= v * z[t + 32 + k];
                        }
                    }
            }
        return Array.ConvertAll(rhs, v => Mod(v, Prime));
    }

    // Recover a rational function of the step by a short linear recurrence
    // on its Taylor coefficients. Use degree at most four on either side.
    private static (int[] Top, int[] Bottom) ApproximateCurve(int[] s)
    {
        for (int d = 0; d <= 4; d++)
        {
            int[,] m = new int[4, d + 1];
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < d; j++)
                    m[i, j] = s[i + 4 - j];
                m[i, d] = -s[i + 5];
            }
            int r = 0;
            for (; r < d; r++)
            {
                int p = r;
                while (p < 4 && m[p, r] == 0)
                    p++;
                if (p == 4)
                    break;
                long inv = Inverse(m[p, r]);
                for (int j = r; j <= d; j++)
                {
                    (m[p, j], m[r, j]) = (m[r, j], m[p, j]);
                    m[r, j] = Mod(inv * m[r, j], Prime);
                }
                for (int i = 0; i < 4; i++)
                    if (i != r)
                    {
                        long a = m[i, r];
                        for (int j = r; j <= d; j++)
                            m[i, j] = Mod(m[i, j] - a * m[r, j], Prime);
                    }
            }
            if (r != d || Enumerable.Range(d, 4 - d).Any(i => m[i, d] != 0))
                continue;
            int[] den = [1, .. Enumerable.Range(0, d).Select(i => m[i, d])];
            int[] num = new int[5];
            for (int i = 0; i <= 4; i++)
                for (int j = 0; j <= Math.Min(d, i); j++)
                    num[i] = Mod(num[i] + (long)s[i - j] * den[j], Prime);
            return (num, den);
        }
        return (s, [1]);
    }

    internal sealed record CurveStats(long Samples = 0, long Poles = 0, long OutsideBounds = 0, long Unchanged = 0,
        long WrongRank = 0, long SecondPrimeRejected = 0, long ExactRejected = 0, long GridPoints = 0, long RationalPoints = 0,
        long RescaleTrials = 0, long RescaleRecoveries = 0, long RescaledPoints = 0, long VanishingSteps = 0,
        long PolynomialPairs = 0, long MergeSteps = 0, long ExtraSteps = 0, long PreliftTrials = 0, long PreliftMerges = 0);
    internal sealed partial class Progress
    {
        public CurveStats Reconstruction { get; set; } = new();
        public int[][] RationalSeeds { get; set; } = [];
        public long CurveDeletionStarts { get; set; }
    }

    private static readonly Lazy<int[]> ParameterSteps = new(() =>
    {
        HashSet<int> seen = [];
        foreach (int d in new[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64, 128 })
            for (int n = 1; n <= (d == 1 ? 16 : d <= 16 ? 5 : 1); n++)
                foreach (int sign in new[] { 1, -1 })
                    seen.Add(Mod((long)sign * n * Inverse(d), Prime));
        return seen.ToArray();
    });

    // Series coordinates are in units of 1/16. For d<=16 and |n|<=64d
    // the cross-products differ by less than Prime, so the lift is unique.
    private static readonly Lazy<Dictionary<int, int>> CurveValues = new(() =>
    {
        Dictionary<int, int> values = [];
        for (int d = 1; d <= 16; d++)
        {
            int inv = Inverse(d);
            for (int n = -64 * d; n <= 64 * d; n++)
                values[Mod((long)n * WalkGrid * inv, Prime)] = n * (Scale / d);
        }
        return values;
    });

    private static bool LiftCurveValue(int value, out int scaled) =>
        CurveValues.Value.TryGetValue(Mod(value, Prime), out scaled);

    // Change the scale of two legs reciprocally. This preserves the product
    // in the working field. All proposals still need the full rational audit.
    private static readonly Lazy<(int A, int B)[]> CurveRatios = new(() =>
        (from d in Enumerable.Range(1, 16)
         from n in Enumerable.Range(d + 1, 16 - d)
         where System.Numerics.BigInteger.GreatestCommonDivisor(n, d) == 1
         orderby n + d
         select (Mod((long)n * Inverse(d), Prime), Mod((long)d * Inverse(n), Prime))).ToArray());

    private static bool LiftCurveTerm(ReadOnlySpan<int> term, Span<int> scaled, ref bool rescaled)
    {
        static bool Leg(ReadOnlySpan<int> input, Span<int> result, int scale)
        {
            for (int i = 0; i < 16; i++)
            {
                if (input[i] == 0)
                {
                    result[i] = 0;
                    continue;
                }
                if (!LiftCurveValue(Mod((long)input[i] * scale, Prime), out result[i]))
                    return false;
            }
            return true;
        }
        int bad = 0;
        for (int i = 0; i < 3; i++)
        {
            var leg = term.Slice(i * 16, 16);
            if (!leg.ContainsAnyExcept(0))
            {
                scaled.Clear();
                return true;
            }
            if (!Leg(leg, scaled.Slice(i * 16, 16), 1))
                bad |= 1 << i;
        }
        if (bad == 0)
            return true;
        rescaled = true;
        if (bad == 7)
            return false;
        // Preserve the untouched leg even after unsuccessful pair trials.
        Span<int> trial = stackalloc int[32];
        int first = System.Numerics.BitOperations.TrailingZeroCount((uint)bad);
        foreach (var pair in CurveRatios.Value)
            for (int order = 0; order < 2; order++)
            {
                int a = order == 0 ? pair.A : pair.B, b = order == 0 ? pair.B : pair.A;
                if (!Leg(term.Slice(16 * first, 16), trial[..16], a))
                    continue;
                for (int other = 0; other < 3; other++)
                {
                    if (other == first || (bad & ~((1 << first) | (1 << other))) != 0)
                        continue;
                    if (!Leg(term.Slice(16 * other, 16), trial[16..], b))
                        continue;
                    trial[..16].CopyTo(scaled.Slice(16 * first, 16));
                    trial[16..].CopyTo(scaled.Slice(16 * other, 16));
                    return true;
                }
            }
        return false;
    }

    private static bool CurveCrossCheck(int[] scaled)
    {
        const int second = 65537;
        int inverse = 1;
        for (int k = 0; k < 16; k++)
            inverse = Mod((long)inverse * inverse * (Scale % second), second);
        // 2^16-1 is the inverse exponent modulo 65537.
        int[] mapped = Array.ConvertAll(scaled, x => Mod((long)x * inverse, second));
        return !FieldResidual(mapped, second).AsSpan().ContainsAnyExcept(0);
    }

    private static List<int[]> SeriesPoints(List<int[]> series, List<int[]> rational, ref CurveStats stats)
    {
        static int Eval(int[] p, int t)
        {
            long y = 0;
            for (int j = p.Length - 1; j >= 0; j--)
                y = (y * t + p[j]) % Prime;
            return (int)y;
        }
        var f = series[0];
        var curves = Enumerable.Range(0, f.Length).Select(i => ApproximateCurve(series.Select(x => x[i]).ToArray())).ToArray();
        int unit = Scale / WalkGrid;
        var active = Enumerable.Range(0, f.Length).Where(i => curves[i].Bottom.Length > 1 ||
            curves[i].Top.AsSpan(1).ContainsAnyExcept(0)).GroupBy(i => i / Width)
            .Select(g => (Offset: g.Key * Width, Slots: g.ToArray())).ToArray();
        var roots = ReductionSteps(curves, active.Select(b => b.Offset).Order().ToArray(), ref stats);
        stats = stats with { ExtraSteps = stats.ExtraSteps + roots.Except(ParameterSteps.Value).Count() };
        var source = Array.ConvertAll(f, x => x * unit);
        List<int[]> points = [];
        var field = (int[])f.Clone();
        foreach (int t in roots.Union(ParameterSteps.Value))
        {
            stats = stats with { Samples = stats.Samples + 1 };
            var scaled = (int[])source.Clone();
            bool ok = true, rescaled = false;
            foreach (var block in active)
            {
                foreach (int i in block.Slots)
                {
                    int v = Eval(curves[i].Bottom, t);
                    if (v == 0)
                    {
                        stats = stats with { Poles = stats.Poles + 1 };
                        ok = false;
                        break;
                    }
                    int value = Eval(curves[i].Top, t);
                    field[i] = v == 1 ? value : Mod((long)value * Inverse(v), Prime);
                }
                if (!ok)
                    break;
            }
            if (!ok)
                continue;
            foreach (var block in active)
            {
                if (LiftCurveTerm(field.AsSpan(block.Offset, Width), scaled.AsSpan(block.Offset, Width), ref rescaled))
                    continue;
                if (roots.Contains(t))
                {
                    stats = stats with { PreliftTrials = stats.PreliftTrials + 1 };
                    if (MergeBeforeLift(field, block.Offset) is { } reduced)
                    {
                        stats = stats with { PreliftMerges = stats.PreliftMerges + 1 };
                        scaled = reduced;
                        break;
                    }
                }
                stats = stats with { OutsideBounds = stats.OutsideBounds + 1 };
                ok = false;
                break;
            }
            if (rescaled)
                stats = stats with
                {
                    RescaleTrials = stats.RescaleTrials + 1,
                    RescaleRecoveries = stats.RescaleRecoveries + (ok ? 1 : 0)
                };
            if (!ok)
                continue;
            if (source.AsSpan().SequenceEqual(scaled))
            {
                stats = stats with { Unchanged = stats.Unchanged + 1 };
                continue;
            }
            if (!HasProducts(scaled))
                scaled = scaled.Chunk(Width).Where(HasProducts).SelectMany(term => term).ToArray();
            if (scaled.Length < 34 * Width)
            {
                stats = stats with { WrongRank = stats.WrongRank + 1 };
                continue;
            }
            if (!CurveCrossCheck(scaled))
            {
                stats = stats with { SecondPrimeRejected = stats.SecondPrimeRejected + 1 };
                continue;
            }
            if (scaled.All(x => x % unit == 0))
            {
                int[] g = Array.ConvertAll(scaled, x => x / unit);
                for (int j = 0; j < g.Length; j += Width)
                    if (!BalanceTerm(g, j))
                    {
                        ok = false;
                        break;
                    }
                if (ok && (g.Length < 48 * Width ? VerifiedGrid(g, WalkGrid) != null : ValidNode(g)))
                {
                    points.Add(g);
                    stats = stats with { GridPoints = stats.GridPoints + 1, RescaledPoints = stats.RescaledPoints + (rescaled ? 1 : 0) };
                    continue;
                }
            }
            if (!Exact(scaled))
            {
                stats = stats with { ExactRejected = stats.ExactRejected + 1 };
                continue;
            }
            stats = stats with { RationalPoints = stats.RationalPoints + 1, RescaledPoints = stats.RescaledPoints + (rescaled ? 1 : 0) };
            rational.Add(scaled);
        }
        return points;
    }

}
