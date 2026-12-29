using System.Numerics;
using static System.Math;

static partial class Audit
{
    static readonly List<string> CrossChecks = ["rank,model,times256,loss,relativeError,exactLossNumerator,exactLossDenominator"];

    // Independent evaluation at t=n/256 with integers throughout. At zero
    // differentiate the degree-three numerator by the exact five-point rule.
    static double ExactLoss(Arc arc, int n, string name)
    {
        Check(arc.Coeff.Length == arc.Pole + 1 && arc.Pole <= 1, "exact grid degree");
        int bits = arc.Coeff.SelectMany(row => row).Where(x => x != 0).Max(x => Max(0, 52 - ILogB(x)));
        var f = arc.Coeff.Select(row => row.Select(x => (BigInteger)ScaleB(x, bits)).ToArray()).ToArray();
        var acc = new BigInteger[4096];
        void Add(int a, int b, int w)
        {
            var y = f[0].Select((v, i) => b * v + (arc.Pole == 0 ? 0 : a * f[1][i])).ToArray();
            for (int s = y.Length - 48; s >= 0; s -= 48)
                for (int k = 0; k < 16; k++)
                    for (int j = 0; j < 16; j++)
                    {
                        var bc = w * y[s + 32 + k] * y[s + 16 + j];
                        for (int i = 0; i < 16; i++)
                            acc[256 * i + 16 * j + k] += bc * y[s + i];
                    }
        }
        BigInteger den = BigInteger.One << (3 * bits);
        if (arc.Pole == 0)
            Add(0, 1, 1);
        else if (n == 0)
        {
            Add(-2, 1, 1);
            Add(-1, 1, -8);
            Add(1, 1, 8);
            Add(2, 1, -1);
            den *= 12;
        }
        else
        {
            Add(n, 256, 1);
            den *= 65536 * n;
        }
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    acc[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] -= den;
        BigInteger sq = acc.Aggregate(BigInteger.Zero, (z, v) => z + v * v);
        den *= den;
        var gcd = BigInteger.GreatestCommonDivisor(sq, den);
        sq /= gcd;
        den /= gcd;
        double loss = (double)sq / (double)den;
        int rank = f[0].Length / 48;
        CrossChecks.Add($"{rank},{name},{n},{loss},{Sqrt(loss) / 8},{sq},{den}");
        return loss;
    }

    static void Grid(Arc arc, string name, double original)
    {
        var (poly, _) = Expand(arc);
        Check(new Verifier(arc).Witness(0, poly[0], null) == -1, "pole mismatch");
        double Loss(int n)
        {
            double t = n / 256d, sum = 0;
            for (int k = 0; k < 4096; k++)
            {
                double v = (poly[3][k] * t + poly[2][k]) * t + poly[1][k] - Target[k];
                sum += v * v;
            }
            return sum;
        }
        int best = Enumerable.Range(-512, 1025).Where(n => n != 0).MinBy(Loss);
        foreach (int n in new[] { 0, best, 256 }.Distinct())
        {
            var loss = ExactLoss(arc, n, name);
            Check(Abs(loss - Loss(n)) < 1e-10, "grid check");
            if (n != 0)
                Check(Abs(loss - Pow(Error(Evaluate(arc.At(n / 256d)), Target), 2)) < 1e-10, "direct check");
            Console.WriteLine($"{name} {n}/256 loss={loss:G12} ratio={loss / original:G8}");
        }
    }
}
