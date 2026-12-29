internal static partial class RankGpu
{
    internal static double TermNorm(ReadOnlySpan<double> factors, int offset)
    {
        double product = 1;
        for (int leg = 0; leg < 3; leg++)
        {
            double squared = 0;
            for (int index = 0; index < 16; index++)
            {
                double value = factors[offset + 16 * leg + index];
                squared += value * value;
            }
            product *= squared;
        }
        return Math.Sqrt(product);
    }

    internal static double NormRatio(ReadOnlySpan<double> factors)
    {
        double sum = 0;
        for (int offset = 0; offset < factors.Length; offset += Width)
            sum += TermNorm(factors, offset);
        return sum / 8;
    }
}
