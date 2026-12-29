internal static partial class RankGpu
{
    private const int Prime = 1000003;

    private static int Inverse(int value)
    {
        long result = 1, power = value;
        for (int exponent = Prime - 2; exponent > 0; exponent >>= 1)
        {
            if ((exponent & 1) != 0)
                result = result * power % Prime;
            power = power * power % Prime;
        }
        return (int)result;
    }

    private static bool CompleteLeg(int[] factors, int leg)
    {
        int rank = factors.Length / Width, columns = rank + 16;
        int next = (leg + 1) % 3 * 16, last = (leg + 2) % 3 * 16;
        int[] system = new int[256 * columns];
        for (int row = 0; row < 256; row++)
        {
            int first = row / 16, second = row % 16;
            for (int term = 0; term < rank; term++)
            {
                int offset = term * Width;
                long product = (long)factors[offset + next + first] * factors[offset + last + second];
                system[row * columns + term] = (int)(product % Prime);
            }
            if (first % 4 == second / 4)
                system[row * columns + rank + 4 * (second % 4) + first / 4] = (int)((long)Scale * Scale % Prime);
        }
        for (int pivot = 0; pivot < rank; pivot++)
        {
            int row = pivot;
            while (row < 256 && system[row * columns + pivot] == 0)
                row++;
            if (row == 256)
                return false;
            int top = pivot * columns;
            if (row != pivot)
                for (int column = pivot; column < columns; column++)
                    (system[top + column], system[row * columns + column]) = (system[row * columns + column], system[top + column]);
            int inverse = Inverse(system[top + pivot]);
            for (int column = pivot; column < columns; column++)
                system[top + column] = (int)((long)system[top + column] * inverse % Prime);
            for (int other = 0; other < 256; other++)
            {
                if (other == pivot)
                    continue;
                int offset = other * columns;
                int multiplier = system[offset + pivot];
                if (multiplier == 0)
                    continue;
                for (int column = pivot; column < columns; column++)
                    system[offset + column] = (int)((system[offset + column] - (long)multiplier * system[top + column]) % Prime);
            }
        }
        for (int row = rank; row < 256; row++)
            for (int column = rank; column < columns; column++)
                if (system[row * columns + column] != 0)
                    return false;
        for (int term = 0; term < rank; term++)
        {
            bool nonzero = false;
            for (int index = 0; index < 16; index++)
            {
                int residue = system[term * columns + rank + index];
                int denominator = 1;
                for (; denominator <= 16; denominator++)
                {
                    int numerator = residue * denominator % Prime;
                    if (numerator > Prime / 2)
                        numerator -= Prime;
                    if (numerator < -Prime / 2)
                        numerator += Prime;
                    if (Math.Abs(numerator) > 64 * denominator)
                        continue;
                    factors[term * Width + 16 * leg + index] = numerator * (Scale / denominator);
                    nonzero |= numerator != 0;
                    break;
                }
                if (denominator > 16)
                    return false;
            }
            if (!nonzero)
                return false;
        }
        return Exact(factors);
    }

    private static int[]? Escalate(double[] factors, Progress progress)
    {
        if (!(NormRatio(factors) <= 4096))
            return null;
        progress.Escalations++;
        double[] normalized = new double[factors.Length];
        for (int start = 0; start < factors.Length; start += 16)
        {
            double peak = 0;
            for (int i = start; i < start + 16; i++)
                peak = Math.Max(peak, Math.Abs(factors[i]));
            if (!(peak > 0 && double.IsFinite(peak)))
                return null;
            for (int i = start; i < start + 16; i++)
                normalized[i] = factors[i] / peak;
        }
        // Constrain the two known legs to the same simple grid before solving the third.
        foreach (int d in new[] { 1, 2, 4, 8, 16, 3, 6, 12 })
        {
            int[] rounded = Array.ConvertAll(normalized, x => (int)Math.Round(x * d) * (Scale / d));
            for (int leg = 0; leg < 3; leg++)
            {
                int[] trial = (int[])rounded.Clone();
                progress.ReconstructionTrials++;
                if (CompleteLeg(trial, leg))
                    return trial;
            }
        }

        // Try the runner-up fraction where a single rounded coefficient is ambiguous.
        int[] nearest = Array.ConvertAll(normalized, RoundFraction);
        List<(int Index, int Value, double Margin)> alternatives = [];
        for (int i = 0; i < normalized.Length; i++)
        {
            double x = normalized[i], second = double.PositiveInfinity;
            int other = 0;
            for (int d = 1; d <= 16; d++)
            {
                int n = (int)Math.Floor(x * d);
                for (int k = n; k <= n + 1; k++)
                {
                    int choice = k * (Scale / d);
                    double error = Math.Abs(x - (double)k / d);
                    if (choice == nearest[i] || error >= second)
                        continue;
                    (other, second) = (choice, error);
                }
            }
            if (double.IsFinite(second))
                alternatives.Add((i, other, second - Math.Abs(x - (double)nearest[i] / Scale)));
        }
        for (int leg = 0; leg < 3; leg++)
            foreach (var (index, value, _) in alternatives.Where(a => a.Index / 16 % 3 != leg).OrderBy(a => a.Margin).Take(12))
            {
                int[] trial = (int[])nearest.Clone();
                trial[index] = value;
                progress.ReconstructionTrials++;
                if (CompleteLeg(trial, leg))
                    return trial;
            }
        return null;
    }

    internal static int[]? Complete(double[] factors)
    {
        int[] rounded = new int[factors.Length];
        for (int leg = 0; leg < 3; leg++)
        {
            bool valid = true;
            for (int offset = 0; offset < factors.Length && valid; offset += 16)
            {
                if (offset / 16 % 3 == leg)
                    continue;
                double peak = 0;
                for (int index = 0; index < 16; index++)
                    peak = Math.Max(peak, Math.Abs(factors[offset + index]));
                if (!double.IsFinite(peak) || peak == 0)
                {
                    valid = false;
                    break;
                }
                for (int index = 0; index < 16; index++)
                    rounded[offset + index] = RoundFraction(factors[offset + index] / peak);
            }
            if (valid && CompleteLeg(rounded, leg))
                return rounded;
        }
        return null;
    }
}
