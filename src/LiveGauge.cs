using System.Numerics;

internal static partial class LiveGauge
{
    private const int Scale = 720720;

    // Adapted from tools/Discovery/Gauge for the background CPU worker. All state is
    // local to this call. Input is rank consecutive row-major U,V,W triples.
    internal static int[]? Recover(double[] factors)
    {
        if (factors.Length % 48 != 0 || factors.Length / 48 is < 46 or > 48)
            return null;
        Vec[][] legs = new Vec[factors.Length / 16][];
        double[] peaks = new double[legs.Length];
        for (int k = 0; k < legs.Length; k++)
        {
            var x = factors.AsSpan(16 * k, 16);
            double peak = 0;
            foreach (double v in x)
                peak = Math.Max(peak, Math.Abs(v));
            if (!(peak > 0 && double.IsFinite(peak)))
                return null;
            peaks[k] = peak;
            legs[k] = new Vec[4];
            for (int i = 0; i < 4; i++)
                legs[k][i] = new(x[i] / peak, x[i + 4] / peak, x[i + 8] / peak, x[i + 12] / peak);
        }

        int latticeBudget = 48, solveBudget = 18;
        int[]? Search(double[]? x, bool grid)
        {
            if (x == null)
                return null;
            var ratios = x.Chunk(16).ToArray();
            var weights = new double[ratios.Length / 3];
            Array.Fill(weights, 1d);
            for (int k = 0; k < ratios.Length; k++)
            {
                double peak = ratios[k].Max(Math.Abs);
                if (!(peak > 0 && double.IsFinite(peak)))
                    return null;
                weights[k / 3] *= peak;
                for (int j = 0; j < 16; j++)
                    ratios[k][j] /= peak;
            }

            int[][] terms = weights.Select(_ => new int[48]).ToArray();
            int[][]? previous = null;
            int previousMissing = -1;
            int[] candidate = new int[x.Length];
            int[]? Complete(int missing)
            {
                if (previous != null && previousMissing == missing &&
                    terms.Zip(previous).All(pair => pair.First.AsSpan().SequenceEqual(pair.Second)))
                    return null;
                previous = terms.Select(term => term.ToArray()).ToArray();
                previousMissing = missing;
                for (int i = 0; i < 3 && solveBudget > 0; i++)
                {
                    if (missing >= 0 && missing != i)
                        continue;
                    solveBudget--;
                    if (Solve(terms, i) is { } answer)
                        return answer;
                }
                return null;
            }

            foreach (double epsilon in new[] { 1e-10, 1e-7, 1e-5, .001, .01 })
            {
                int missing = -1;
                bool packed = true, failed = false;
                for (int t = 0; t < terms.Length && !failed; t++)
                {
                    long divisor = 1;
                    for (int i = 0; i < 3; i++)
                    {
                        if (missing == i)
                            continue;
                        var leg = ratios[3 * t + i];
                        int q = Height(leg, epsilon, ref latticeBudget);
                        if (q == 0)
                        {
                            if (missing >= 0)
                            {
                                failed = true;
                                break;
                            }
                            missing = i;
                            continue;
                        }
                        divisor *= q;
                        for (int j = 0; j < 16; j++)
                            terms[t][16 * i + j] = (int)Math.Round(q * leg[j]);
                    }
                    if (missing >= 0 || !packed)
                        continue;
                    var (p, den) = Fraction(weights[t], epsilon * Math.Max(weights[t], 1), 1000000);
                    packed = Pack(terms[t], p, (BigInteger)den * divisor, candidate.AsSpan(t * 48, 48));
                }
                if (failed)
                    continue;
                if (missing < 0 && packed && Exact(candidate))
                    return candidate;
                if (Complete(missing) is { } hit)
                    return hit;
            }

            // A nearby simple grid can give two exact modes even when the
            // supplied representative has weights outside the output grid.
            if (!grid || solveBudget == 0)
                return null;
            foreach (int q in new[] { 1, 2, 4 })
            {
                for (int k = 0; k < ratios.Length; k++)
                    for (int j = 0; j < 16; j++)
                        terms[k / 3][16 * (k % 3) + j] = (int)Math.Round(q * ratios[k][j]);
                if (Complete(-1) is { } hit)
                    return hit;
            }
            return null;
        }

        return Search(new Frames(legs, products: false).Canonical(legs, peaks), grid: true)
            ?? Search(factors, grid: false)
            ?? Search(new Frames(legs, products: true).Canonical(legs, peaks), grid: true);
    }

    // At most 48 products of three signed 32-bit values fit in Int128.
    private static bool Exact(int[] factors)
    {
        const long unit = (long)Scale * Scale * Scale;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
                for (int c = 0; c < 16; c++)
                {
                    Int128 sum = 0;
                    for (int t = 0; t < factors.Length; t += 48)
                        sum += (Int128)factors[t + a] * factors[t + 16 + b] * factors[t + 32 + c];
                    bool one = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4;
                    if (sum != (one ? unit : 0))
                        return false;
                }
        return true;
    }
}
