using System.Numerics;

internal static unsafe partial class RankGpu
{
    private const int Width = 48;
    private sealed class Progress { public int Escalations, ReconstructionTrials; }

    internal static (string Method, int[]? Coefficients) Priority(double[] x)
    {
        if (Reconstruct(x) is { } direct)
            return ("direct", direct);
        if (Complete(x) is { } completed)
            return ("complete", completed);
        return ("miss", null);
    }

    internal static (string Method, int[]? Coefficients) Escalation(double[] x)
    {
        if (Escalate(x, new Progress()) is { } extra)
            return ("escalate", extra);
        return ("miss", null);
    }

    // From src/RankGpu.cs
    private const int Scale = 720720;

    private static int RoundFraction(double value)
    {
        double distance = double.PositiveInfinity;
        int best = 0;
        for (int denominator = 1; denominator <= 16; denominator++)
        {
            int numerator = (int)Math.Round(value * denominator);
            double error = Math.Abs(value - numerator / (double)denominator);
            if (error >= distance)
                continue;
            best = numerator * (Scale / denominator);
            distance = error;
        }
        return best;
    }

    private static bool Exact(int[] factors)
    {
        BigInteger scale = BigInteger.Pow(Scale, 3);
        int[] target = Formulas.Target(4);
        for (int index = 0; index < 4096; index++)
        {
            BigInteger value = 0;
            for (int offset = 0; offset < factors.Length; offset += Width)
                value += (BigInteger)factors[offset + index / 256] * factors[offset + 16 + index / 16 % 16] * factors[offset + 32 + index % 16];
            if (value != scale * target[index])
                return false;
        }
        return true;
    }

    private static int[]? Reconstruct(double[] factors)
    {
        int[] rounded = new int[factors.Length];
        for (int normalize = 0; normalize <= 3; normalize++)
        {
            bool valid = true;
            for (int offset = 0; offset < factors.Length && valid; offset += Width)
            {
                double[] multipliers = [1, 1, 1];
                if (normalize > 0)
                {
                    int carry = normalize - 1;
                    for (int leg = 0; leg < 3; leg++)
                    {
                        if (leg == carry)
                            continue;
                        double peak = 0;
                        for (int index = 0; index < 16; index++)
                            peak = Math.Max(peak, Math.Abs(factors[offset + leg * 16 + index]));
                        if (!(peak > 0))
                            return null;
                        multipliers[leg] = 1 / peak;
                        multipliers[carry] *= peak;
                    }
                }
                for (int leg = 0; leg < 3 && valid; leg++)
                {
                    bool nonzero = false;
                    for (int index = 0; index < 16; index++)
                    {
                        int position = offset + leg * 16 + index;
                        double value = factors[position] * multipliers[leg];
                        if (!double.IsFinite(value) || Math.Abs(value) > 64)
                        { valid = false; break; }
                        rounded[position] = RoundFraction(value);
                        nonzero |= rounded[position] != 0;
                    }
                    valid &= nonzero;
                }
            }
            if (valid && Exact(rounded))
                return rounded;
        }
        return null;
    }
}

// From src/Formulas.cs
internal static class Formulas
{
    internal static int[] Target(int side)
    {
        int dimension = side * side;
        int[] target = new int[dimension * dimension * dimension];
        for (int row = 0; row < side; row++)
            for (int inner = 0; inner < side; inner++)
                for (int column = 0; column < side; column++)
                    target[(row * side + inner) * dimension * dimension + (inner * side + column) * dimension + column * side + row] = 1;
        return target;
    }
}
