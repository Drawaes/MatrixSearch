using System.Globalization;
using System.Numerics;
using System.Text.Json;

internal static partial class LiveReconstruction
{
    // A + B sqrt(d). The field belongs to the call, so different workers
    // can verify different embeddings at the same time.
    private readonly record struct Pair(BigInteger A, BigInteger B)
    {
        internal Pair Times(Pair y, int d) => B.IsZero && y.B.IsZero
            ? new(A * y.A, 0)
            : new(A * y.A + d * B * y.B, A * y.B + B * y.A);
        internal Pair Scale(BigInteger n) => new(A * n, B * n);
    }

    private readonly record struct Number(Pair Value, BigInteger Den)
    {
        internal static Number Create(BigInteger a, BigInteger b, BigInteger den)
        {
            BigInteger g = BigInteger.GreatestCommonDivisor(den, BigInteger.GreatestCommonDivisor(a, b));
            return new(new(a / g, b / g), den / g);
        }

        internal Number Times(Number y, int d)
        {
            var z = Value.Times(y.Value, d);
            return Create(z.A, z.B, Den * y.Den);
        }

        internal Complex Approximate(Complex root) =>
            ((double)Value.A + (double)Value.B * root) / (double)Den;

        internal string Fraction(BigInteger numerator)
        {
            BigInteger g = BigInteger.GreatestCommonDivisor(numerator, Den);
            string n = (numerator / g).ToString(CultureInfo.InvariantCulture);
            return g == Den ? n : n + "/" + (Den / g).ToString(CultureInfo.InvariantCulture);
        }
    }

    private static BigInteger Lcm(BigInteger a, BigInteger b) =>
        a / BigInteger.GreatestCommonDivisor(a, b) * b;

    // Clear denominators one product at a time, then lift each product to
    // the common tensor denominator. W is the trace leg indexed by (k,i).
    private static bool Exact(Number[] f, int d)
    {
        var numerators = new Pair[f.Length];
        var divisors = new BigInteger[f.Length / 48];
        BigInteger common = 1;
        for (int t = 0; t < f.Length; t += 48)
        {
            BigInteger divisor = 1;
            for (int k = t; k < t + 48; k += 16)
            {
                BigInteger q = 1;
                bool nonzero = false;
                for (int i = k; i < k + 16; i++)
                {
                    if (f[i].Den.Sign <= 0 || d == 0 && !f[i].Value.B.IsZero) return false;
                    nonzero |= f[i].Value != default;
                    q = Lcm(q, f[i].Den);
                }
                if (!nonzero) return false;
                for (int i = k; i < k + 16; i++) numerators[i] = f[i].Value.Scale(q / f[i].Den);
                divisor *= q;
            }
            divisors[t / 48] = divisor;
            common = Lcm(common, divisor);
        }

        // Reject bad approximations before expanding dense products with a
        // large common denominator. On the probe M[i,j] = 2^(4i+j) each
        // target term contributes 2^(5(i+j+k)). Passing still requires replay.
        Pair Probe(int offset)
        {
            BigInteger a = 0, b = 0;
            for (int j = 0; j < 16; j++)
            {
                a += numerators[offset + j].A << j;
                b += numerators[offset + j].B << j;
            }
            return new(a, b);
        }
        BigInteger real = 0, extension = 0;
        for (int t = 0; t < f.Length; t += 48)
        {
            Pair term = Probe(t).Times(Probe(t + 16), d).Times(Probe(t + 32), d).Scale(common / divisors[t / 48]);
            real += term.A;
            extension += term.B;
        }
        if (extension != 0 || real != common * BigInteger.Pow(1 + 32 + 1024 + 32768, 3)) return false;

        var tensor = new Pair[4096];
        for (int t = 0; t < f.Length; t += 48)
        {
            BigInteger scale = common / divisors[t / 48];
            for (int a = 0; a < 16; a++)
            {
                if (numerators[t + a] == default) continue;
                Pair u = numerators[t + a].Scale(scale);
                for (int b = 0; b < 16; b++)
                {
                    if (numerators[t + 16 + b] == default) continue;
                    Pair uv = u.Times(numerators[t + 16 + b], d);
                    for (int c = 0; c < 16; c++)
                    {
                        Pair w = numerators[t + 32 + c];
                        if (w == default) continue;
                        Pair add = uv.Times(w, d);
                        ref Pair sum = ref tensor[256 * a + 16 * b + c];
                        sum = new(sum.A + add.A, sum.B + add.B);
                    }
                }
            }
        }
        for (int i = 0; i < tensor.Length; i++)
        {
            int a = i >> 8, b = i >> 4 & 15, c = i & 15;
            bool one = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4;
            if (!tensor[i].B.IsZero || tensor[i].A != (one ? common : BigInteger.Zero)) return false;
        }
        return true;
    }

    private static string? Certificate(Number[] f, int d, string route)
    {
        if (!Exact(f, d)) return null;
        if (f.All(z => z.Value.B.IsZero)) d = 0;
        string field = d switch
        {
            0 => "Q",
            -1 => "Q(i)",
            _ => FormattableString.Invariant($"Q(sqrt({d}))")
        };

        object Leg(int start)
        {
            if (d == 0) return Array.ConvertAll(f[start..(start + 16)], z => z.Fraction(z.Value.A));
            return Array.ConvertAll(f[start..(start + 16)], z => new[] { z.Fraction(z.Value.A), z.Fraction(z.Value.B) });
        }
        var terms = Enumerable.Range(0, f.Length / 48).Select(t => new
        {
            U = Leg(48 * t), V = Leg(48 * t + 16), W = Leg(48 * t + 32)
        }).ToArray();
        string origin = $"Exact reconstruction over {field} from {route}";
        return d == 0
            ? JsonSerializer.Serialize(new { Side = 4, Origin = origin, Field = field, Terms = terms })
            : JsonSerializer.Serialize(new { Side = 4, Origin = origin, Field = field, Radicand = d, Terms = terms });
    }
}
