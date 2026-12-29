using System.Numerics;
using static System.Math;

// Interpret the stored double coefficients as exact dyadic rationals.
// For failures check one large coordinate. For numerical zeros check all.
sealed class Verifier
{
    readonly BigInteger[][] coeff;
    readonly int bits;

    public Verifier(Arc arc)
    {
        bits = arc.Coeff.SelectMany(x => x).Where(x => x != 0).Max(x => Max(0, 52 - ILogB(x)));
        coeff = arc.Coeff.Select(x => x.Select(v => new BigInteger(ScaleB(v, bits))).ToArray()).ToArray();
    }

    public int Witness(int order, double[] approximate, double[]? target)
    {
        double Residual(int k) => approximate[k] - (target?[k] ?? 0);
        int worst = Enumerable.Range(0, 4096).MaxBy(k => Abs(Residual(k)));
        bool Mismatch(int index)
        {
            BigInteger exact = 0;
            for (int i = coeff[0].Length - 48; i >= 0; i -= 48)
                for (int h = 0; h <= order && h < coeff.Length; h++)
                {
                    var c = coeff[h][i + 32 + index % 16];
                    if (c == 0)
                        continue;
                    BigInteger ab = 0;
                    for (int k = Max(0, order - h - coeff.Length + 1); k <= Min(coeff.Length - 1, order - h); k++)
                        ab += coeff[k][i + 16 + index / 16 % 16] * coeff[order - h - k][i + index / 256];
                    exact += ab * c;
                }
            if (target != null)
                exact -= new BigInteger(target[index]) << (3 * bits);
            double value = ScaleB((double)exact, -3 * bits);
            if (!(Abs(value - Residual(index)) < 2e-8 * Max(1, Abs(value))))
                throw new InvalidDataException("coefficient check");
            return !exact.IsZero;
        }
        if (Mismatch(worst))
            return worst;
        for (int k = 0; k < 4096; k++)
            if (Mismatch(k))
                return k;
        return -1;
    }
}
