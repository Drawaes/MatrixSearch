using System.Numerics;
using System.Runtime.CompilerServices;

internal static partial class LiveComplex
{
    // Independently accumulate U tensor V tensor W without conjugation.
    private static double Replay(Complex[] x, Complex[] tensor)
    {
        Array.Clear(tensor);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    tensor[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = -Complex.One;

        // Triples from ill-conditioned frames can individually exceed 1e10.
        // Keep the low parts of products and sums for large cancellations.
        double norm = 0;
        for (int t = 0; t < x.Length; t += 48)
        {
            double product = 1;
            for (int a = t; a < t + 48; a += 16)
            {
                double squared = 0;
                for (int j = a; j < a + 16; j++)
                    squared += Square(x[j]);
                product *= Math.Sqrt(squared);
            }
            norm += product;
        }
        if (norm > 8 * 4096)
            Compensated(x, tensor);
        else
        {
            for (int t = 0; t < x.Length; t += 48)
                for (int a = 0; a < 16; a++)
                    for (int b = 0; b < 16; b++)
                    {
                        Complex uv = x[t + a] * x[t + 16 + b];
                        for (int c = 0; c < 16; c++)
                            tensor[a * 256 + b * 16 + c] += uv * x[t + 32 + c];
                    }
        }
        double loss = 0;
        foreach (Complex z in tensor)
            loss += Square(z);
        return Math.Sqrt(loss) / 8;
    }

    // TwoSum and the FMA product remainder retain the first-order rounding error.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Add(double a, double b, ref double low)
    {
        double s = a + b, d = s - a;
        low += (a - (s - d)) + (b - d);
        return s;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Pair(double a, double b, double c, double d, ref double low)
    {
        double p = a * b, q = c * d;
        low += Math.FusedMultiplyAdd(a, b, -p) + Math.FusedMultiplyAdd(c, d, -q);
        return Add(p, q, ref low);
    }

    private static void Compensated(Complex[] x, Complex[] tensor)
    {
        var low = new Complex[4096];
        for (int t = 0; t < x.Length; t += 48)
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                {
                    Complex u = x[t + a], v = x[t + 16 + b];
                    double dr = 0, di = 0;
                    double r = Pair(u.Real, v.Real, -u.Imaginary, v.Imaginary, ref dr);
                    double i = Pair(u.Real, v.Imaginary, u.Imaginary, v.Real, ref di);
                    for (int c = 0; c < 16; c++)
                    {
                        int k = 256 * a + 16 * b + c;
                        Complex w = x[t + 32 + c];
                        Complex tail = low[k] + new Complex(dr, di) * w;
                        double er = tail.Real, ei = tail.Imaginary;
                        double re = Pair(r, w.Real, -i, w.Imaginary, ref er);
                        double im = Pair(r, w.Imaginary, i, w.Real, ref ei);
                        tensor[k] = new(Add(tensor[k].Real, re, ref er), Add(tensor[k].Imaginary, im, ref ei));
                        low[k] = new(er, ei);
                    }
                }
        for (int k = 0; k < tensor.Length; k++)
            tensor[k] += low[k];
    }
}
