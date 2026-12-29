using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

internal static partial class LiveGauge
{
    private const int Scale = 720720;

    [InlineArray(4)]
    private struct Leg
    {
        private Vec first;
    }

    // Input is 46 to 48 consecutive row-major U,V,W triples. All three frames
    // share one set of scratch buffers. Only a verified hit escapes the call.
    internal static int[]? Recover(double[] factors)
    {
        if (factors.Length % 48 != 0 || factors.Length / 48 is < 46 or > 48)
            return null;
        int count = factors.Length / 16;
        var columns = ArrayPool<Leg>.Shared.Rent(count);
        var values = ArrayPool<double>.Shared.Rent(factors.Length);
        var scratch = ArrayPool<int>.Shared.Rent(3 * factors.Length);
        try
        {
            Span<Leg> legs = columns.AsSpan(0, count);
            Span<double> peaks = stackalloc double[count];
            for (int k = 0; k < count; k++)
            {
                var x = factors.AsSpan(16 * k, 16);
                double peak = Peak(x);
                if (!(peak > 0 && double.IsFinite(peak)))
                    return null;
                peaks[k] = peak;
                for (int i = 0; i < 4; i++)
                    legs[k][i] = new(x[i] / peak, x[i + 4] / peak, x[i + 8] / peak, x[i + 12] / peak);
            }

            var fit = new Fit(scratch, factors.Length);
            Span<double> ratios = values.AsSpan(0, factors.Length);
            if (new Frames(legs, products: false).TryCanonical(legs, peaks, ratios) && fit.Search(ratios, grid: true))
                return fit.Result();
            factors.CopyTo(ratios);
            if (fit.Search(ratios, grid: false))
                return fit.Result();
            return new Frames(legs, products: true).TryCanonical(legs, peaks, ratios) && fit.Search(ratios, grid: true)
                ? fit.Result() : null;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(scratch);
            ArrayPool<double>.Shared.Return(values);
            ArrayPool<Leg>.Shared.Return(columns);
        }
    }

    private static double Peak(ReadOnlySpan<double> values)
    {
        double peak = 0;
        foreach (double v in values)
            peak = Math.Max(peak, Math.Abs(v));
        return peak;
    }

    private ref struct Fit(Span<int> scratch, int length)
    {
        private readonly Span<int> terms = scratch[..length];
        private readonly Span<int> previous = scratch.Slice(length, length);
        private readonly Span<int> candidate = scratch.Slice(2 * length, length);
        private int latticeBudget = 48, solveBudget = 18;
        private int previousMissing;

        internal readonly int[] Result() => candidate.ToArray();

        internal bool Search(Span<double> ratios, bool grid)
        {
            Span<double> weights = stackalloc double[ratios.Length / 48];
            weights.Fill(1);
            for (int k = 0; k < ratios.Length; k += 16)
            {
                var leg = ratios.Slice(k, 16);
                double peak = Peak(leg);
                if (!(peak > 0 && double.IsFinite(peak)))
                    return false;
                weights[k / 48] *= peak;
                for (int j = 0; j < 16; j++)
                    leg[j] /= peak;
            }

            // Missing legs can stay unwritten across tolerance passes. Match
            // the previous complete input only within the current frame.
            terms.Clear();
            previousMissing = -2;
            ReadOnlySpan<double> tolerances = [1e-10, 1e-7, 1e-5, .001, .01];
            foreach (double epsilon in tolerances)
            {
                int missing = -1;
                bool packed = true, failed = false;
                for (int t = 0; t < weights.Length && !failed; t++)
                {
                    long divisor = 1;
                    var term = terms.Slice(t * 48, 48);
                    for (int i = 0; i < 3; i++)
                    {
                        if (missing == i)
                            continue;
                        var leg = ratios.Slice(48 * t + 16 * i, 16);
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
                            term[16 * i + j] = (int)Math.Round(q * leg[j]);
                    }
                    if (missing >= 0 || !packed)
                        continue;
                    var (p, den) = Fraction(weights[t], epsilon * Math.Max(weights[t], 1), 1000000);
                    packed = Pack(term, p, (BigInteger)den * divisor, candidate.Slice(t * 48, 48));
                }
                if (failed)
                    continue;
                if (missing < 0 && packed && Exact(candidate))
                    return true;
                if (Complete(missing))
                    return true;
            }

            // A nearby simple grid can give two exact modes even when the
            // supplied representative has weights outside the output grid.
            if (!grid || solveBudget == 0)
                return false;
            for (int q = 1; q <= 4; q *= 2)
            {
                for (int k = 0; k < ratios.Length; k++)
                    terms[k] = (int)Math.Round(q * ratios[k]);
                if (Complete(-1))
                    return true;
            }
            return false;
        }

        private bool Complete(int missing)
        {
            if (previousMissing == missing && terms.SequenceEqual(previous))
                return false;
            terms.CopyTo(previous);
            previousMissing = missing;
            for (int i = 0; i < 3 && solveBudget > 0; i++)
            {
                if (missing >= 0 && missing != i)
                    continue;
                solveBudget--;
                if (Solve(terms, i, candidate))
                    return true;
            }
            return false;
        }
    }

    // At most 48 products of three signed 32-bit values fit in Int128.
    private static bool Exact(ReadOnlySpan<int> factors)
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
