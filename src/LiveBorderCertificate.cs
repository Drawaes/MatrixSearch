using System.Globalization;
using System.Numerics;
using System.Text.Json;

internal static partial class LiveBorder
{
    // One positive common denominator per polynomial leg (all powers).
    private sealed record RationalFactors(BigInteger[] X, BigInteger[] Den);

    internal static string? Certificate(Fit fit)
    {
        int d = fit.Degree;
        if (!Valid(fit.Coefficients, d)) return null;
        int length = fit.Coefficients.Length;
        var f = new RationalFactors(new BigInteger[length], new BigInteger[length / (16 * (d + 1))]);
        // Numerical diagnostics, including those read from checkpoints,
        // play no role in accepting a rational identity.
        foreach (var chart in Charts(fit.Coefficients, d))
            foreach (var (bound, tolerance) in new[] { (65536, 1e-11), (1024, 2e-8), (128, 2e-5), (32, 5e-4) })
            {
                if (!Reconstruct(chart, d, bound, tolerance, f) || !Verify(f, d)) continue;
                string[][] Leg(int index) => Enumerable.Range(0, d + 1).Select(k => Strings(f, d, index, k)).ToArray();
                var terms = Enumerable.Range(0, f.Den.Length / 3).Select(t => new
                {
                    U = Leg(3 * t), V = Leg(3 * t + 1), W = Leg(3 * t + 2)
                }).ToArray();
                return JsonSerializer.Serialize(new
                {
                    Side = 4, Field = "Q", Kind = "FormalBorder", Degree = d, TargetOrder = d,
                    Origin = "Exact polynomial coefficients in ascending powers of epsilon",
                    Terms = terms, Extraction = Extract(f, d)
                });
            }
        return null;
    }

    // Remove arbitrary leg multipliers. Ratios of adjacent power pivots
    // can also undo an irrational dilation introduced by balancing.
    private static IEnumerable<double[]> Charts(double[] x, int d)
    {
        yield return x;
        int stride = 48 * (d + 1);
        List<double> scales = [1];
        for (int gap = 1; gap <= d && scales.Count < 7; gap++)
            for (int t = 0; t < x.Length && scales.Count < 7; t += stride)
                for (int a = 0; a < 48 && scales.Count < 7; a += 16)
                    for (int k = 0; k + gap <= d && scales.Count < 7; k++)
                    {
                        int i = t + a + 48 * k;
                        double lo = Math.Abs(Pivot(x, i, 0)), hi = Math.Abs(Pivot(x, i + 48 * gap, 0));
                        if (!(lo > 0 && hi > 0)) continue;
                        double scale = Math.Pow(lo / hi, 1.0 / gap);
                        if (double.IsFinite(scale) && scale > 0 && !scales.Any(s => Math.Abs(s / scale - 1) < 1e-9))
                            scales.Add(scale);
                    }
        foreach (double s in scales)
        {
            var y = new double[x.Length];
            double[] powers = [1, s, s * s, s * s * s];
            for (int t = 0; t < x.Length; t += stride)
            {
                for (int k = 0; k <= d; k++)
                    for (int j = t + 48 * k; j < t + 48 * k + 48; j++) y[j] = x[j] * powers[k];
                double u = Pivot(y, t, d), v = Pivot(y, t + 16, d);
                if (u == 0 || v == 0) yield break;
                double weight = u * v / powers[d];
                for (int i = t; i < t + stride; i += 48)
                    for (int j = 0; j < 16; j++)
                    {
                        y[i + j] /= u;
                        y[i + 16 + j] /= v;
                        y[i + 32 + j] *= weight;
                    }
            }
            if (y.All(double.IsFinite)) yield return y;
        }
    }

    private static double Pivot(double[] x, int offset, int d)
    {
        double best = 0;
        for (int k = 0; k <= d; k++)
            for (int j = 0; j < 16; j++)
            {
                double v = x[offset + 48 * k + j];
                if (Math.Abs(v) > Math.Abs(best)) best = v;
            }
        return best;
    }

    private static int Denominator(double x, int limit, double tolerance)
    {
        double epsilon = tolerance * Math.Max(1, Math.Abs(x));
        if (Math.Abs(x - Math.Round(x)) <= epsilon) return 1;
        double tail = 1 / (Math.Abs(x) - Math.Floor(Math.Abs(x)));
        int previous = 0, q = 1;
        while (tail < limit + 1)
        {
            long next = previous + (long)tail * q;
            if (next > limit) break;
            previous = q;
            q = (int)next;
            if (Math.Abs(x - Math.Round(x * q) / q) <= epsilon) return q;
            tail = 1 / (tail - Math.Floor(tail));
        }
        return 0;
    }

    private static BigInteger Lcm(BigInteger a, BigInteger b) =>
        a / BigInteger.GreatestCommonDivisor(a, b) * b;

    private static int Offset(int leg, int d) => (leg / 3) * 48 * (d + 1) + leg % 3 * 16;

    private static bool Reconstruct(double[] x, int d, int bound, double tolerance, RationalFactors f)
    {
        Span<int> q = stackalloc int[64];
        for (int leg = 0; leg < f.Den.Length; leg++)
        {
            int first = Offset(leg, d);
            BigInteger common = 1;
            for (int k = 0; k <= d; k++)
                for (int j = 0; j < 16; j++)
                {
                    int divisor = Denominator(x[first + 48 * k + j], bound, tolerance);
                    if (divisor == 0) return false;
                    q[16 * k + j] = divisor;
                    common = Lcm(common, divisor);
                }
            f.Den[leg] = common;
            bool nonzero = false;
            for (int k = 0; k <= d; k++)
                for (int j = 0; j < 16; j++)
                {
                    int i = first + 48 * k + j, divisor = q[16 * k + j];
                    f.X[i] = (BigInteger)Math.Round(x[i] * divisor) * (common / divisor);
                    nonzero |= !f.X[i].IsZero;
                }
            if (!nonzero) return false;
        }
        return true;
    }

    // d = 0 is the ordinary multiplication identity. For d > 0 test
    // every pole and the target coefficient. Higher powers are unrestricted.
    private static bool Verify(RationalFactors f, int d)
    {
        int stride = 48 * (d + 1);
        BigInteger denominator = 1;
        var products = new BigInteger[f.Den.Length / 3];
        for (int t = 0; t < products.Length; t++)
        {
            products[t] = f.Den[3 * t] * f.Den[3 * t + 1] * f.Den[3 * t + 2];
            denominator = Lcm(denominator, products[t]);
        }
        var tensor = new BigInteger[4096];
        var x = f.X;
        for (int k = 0; k <= d; k++)
        {
            Array.Clear(tensor);
            for (int t = 0; t < products.Length; t++)
            {
                BigInteger scale = denominator / products[t];
                for (int i = 0; i <= k; i++)
                    for (int j = 0; j <= k - i; j++)
                    {
                        int u = stride * t + 48 * i, v = stride * t + 48 * j + 16;
                        int w = stride * t + 48 * (k - i - j) + 32;
                        for (int a = 0; a < 16; a++)
                        {
                            if (x[u + a].IsZero) continue;
                            BigInteger left = x[u + a] * scale;
                            for (int b = 0; b < 16; b++)
                            {
                                if (x[v + b].IsZero) continue;
                                BigInteger pair = left * x[v + b];
                                for (int c = 0; c < 16; c++)
                                    if (!x[w + c].IsZero) tensor[256 * a + 16 * b + c] += pair * x[w + c];
                            }
                        }
                    }
            }
            for (int h = 0; h < 4096; h++)
            {
                int a = h >> 8, b = h >> 4 & 15, c = h & 15;
                bool one = k == d && a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4;
                if (tensor[h] != (one ? denominator : 0)) return false;
            }
        }
        return true;
    }

    private static string[] Strings(RationalFactors f, int d, int leg, int power)
    {
        int first = Offset(leg, d) + 48 * power;
        var values = new string[16];
        for (int j = 0; j < 16; j++)
        {
            BigInteger n = f.X[first + j], q = f.Den[leg], gcd = BigInteger.GreatestCommonDivisor(n, q);
            values[j] = (n / gcd).ToString(CultureInfo.InvariantCulture);
            if (gcd != q) values[j] += "/" + (q / gcd).ToString(CultureInfo.InvariantCulture);
        }
        return values;
    }

    // At epsilon = sign/h, clear h^d in each leg, then divide W by
    // epsilon^d. A formal certificate alone never authorizes extraction.
    private static object? Extract(RationalFactors f, int d)
    {
        foreach (int h in new[] { 1, 2 })
            foreach (int sign in new[] { 1, -1 })
            {
                var y = new BigInteger[16 * f.Den.Length];
                var den = new BigInteger[f.Den.Length];
                bool valid = true;
                for (int leg = 0; leg < den.Length; leg++)
                {
                    int first = Offset(leg, d);
                    den[leg] = f.Den[leg] * (leg % 3 == 2 ? 1 : BigInteger.Pow(h, d));
                    bool nonzero = false;
                    for (int j = 0; j < 16; j++)
                    {
                        BigInteger v = 0;
                        for (int k = 0; k <= d; k++)
                            v += f.X[first + 48 * k + j] * BigInteger.Pow(h, d - k) * BigInteger.Pow(sign, k);
                        if (leg % 3 == 2 && d % 2 == 1) v *= sign;
                        y[16 * leg + j] = v;
                        nonzero |= !v.IsZero;
                    }
                    valid &= nonzero;
                }
                var finite = new RationalFactors(y, den);
                if (!valid || !Verify(finite, 0)) continue;
                var terms = Enumerable.Range(0, den.Length / 3).Select(t => new
                {
                    U = Strings(finite, 0, 3 * t, 0), V = Strings(finite, 0, 3 * t + 1, 0),
                    W = Strings(finite, 0, 3 * t + 2, 0)
                }).ToArray();
                return new { Side = 4, Field = "Q", Origin = $"Exact polynomial evaluation at {sign}/{h}", Terms = terms };
            }
        return null;
    }
}
