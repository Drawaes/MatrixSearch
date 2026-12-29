internal static partial class RankGpu
{
    private static double PeakProduct(ReadOnlySpan<double> term)
    {
        double product = 1;
        for (int leg = 0; leg < Width; leg += 16)
        {
            double peak = 0;
            foreach (double x in term.Slice(leg, 16))
                peak = Math.Max(peak, Math.Abs(x));
            product *= peak;
        }
        return product;
    }

    private static double LargestPeak(ReadOnlySpan<double> factors)
    {
        double largest = 0;
        for (int t = 0; t < factors.Length; t += Width)
            largest = Math.Max(largest, PeakProduct(factors.Slice(t, Width)));
        return largest;
    }

    // In tr(U V W), rotate rows of one factor and columns of its predecessor.
    // The paired orthogonal maps preserve the target and Frobenius residual norm.
    private static void RotateBasis(double[] factors, int leg, int a, int b, double angle)
    {
        (double s, double c) = Math.SinCos(angle);
        void Rotate(int i, int j)
        {
            double x = factors[i], y = factors[j];
            factors[i] = c * x - s * y;
            factors[j] = s * x + c * y;
        }
        for (int t = 0; t < factors.Length; t += Width)
            for (int k = 0; k < 4; k++)
            {
                int row = t + 16 * leg + k;
                int column = t + 16 * ((leg + 2) % 3) + 4 * k;
                Rotate(row + 4 * a, row + 4 * b);
                Rotate(column + a, column + b);
            }
    }

    private static readonly (int Leg, int A, int B)[] Planes =
        (from leg in Enumerable.Range(0, 3)
         from a in Enumerable.Range(0, 3)
         from b in Enumerable.Range(a + 1, 3 - a)
         select (leg, a, b)).ToArray();

    private static double Excess(double[] factors, double target)
    {
        double sum = 0;
        for (int i = 0; i < factors.Length; i += Width)
        {
            double d = Math.Max(0, PeakProduct(factors.AsSpan(i, Width)) - target);
            sum += d * d;
        }
        return sum;
    }

    // Minimize all active violations together, including ties at the coefficient boundary.
    private static Candidate? OptimizeBasis(Candidate seed, int round, int starts)
    {
        double peak = LargestPeak(seed.Factors);
        double[][] variants = new double[starts][];
        Parallel.For(0, starts, index =>
        {
            Random random = new(1000 + index);
            double[] current = (double[])seed.Factors.Clone(), trial = new double[current.Length];
            var order = Planes.ToArray();
            if (index > 0)
                foreach (var (leg, a, b) in order)
                    RotateBasis(current, leg, a, b, (random.NextDouble() - .5) * (.02 + .04 * (index % 6)));
            double target = peak > 64 ? 63.8 : 61;
            for (int cycle = 0; cycle < 4; cycle++)
            {
                double cost = Excess(current, target);
                for (double scale = .06; scale > 1e-6; scale *= .5)
                    for (int repeat = 0; repeat < 5; repeat++)
                    {
                        bool moved = false;
                        random.Shuffle(order);
                        foreach (var (leg, a, b) in order)
                            for (int sign = -1; sign <= 1; sign += 2)
                            {
                                current.CopyTo(trial, 0);
                                RotateBasis(trial, leg, a, b, scale * sign);
                                double next = Excess(trial, target);
                                if (next >= cost)
                                    continue;
                                (current, trial) = (trial, current);
                                cost = next;
                                moved = true;
                            }
                        if (!moved)
                            break;
                    }
                target = Math.Min(target, LargestPeak(current) - .2);
            }
            variants[index] = current;
        });
        double[] best = variants.MinBy(x => LargestPeak(x))!;
        if (LargestPeak(best) >= peak || !FitsScale(best))
            return null;
        double loss = Loss(best);
        if (!double.IsFinite(loss) || Math.Abs(loss - seed.Loss) > Math.Max(1, seed.Loss) * 1e-9)
            return null;
        return Link(new(seed.Rank, round, -1, 0, 0, Modes[JacobianMode], loss, best), seed, "basis");
    }

    private static double[] RelaxPeaks(double[] input)
    {
        double best = LargestPeak(input);
        if (best < 63)
            return input;
        double[] current = input, trial = new double[input.Length];
        for (double size = .25; size >= .001 && best > 61; size *= .25)
            for (int leg = 0; leg < 3; leg++)
                for (int a = 0; a < 3; a++)
                    for (int b = a + 1; b < 4; b++)
                        for (int sign = -1; sign <= 1; sign += 2)
                        {
                            current.CopyTo(trial, 0);
                            RotateBasis(trial, leg, a, b, sign * size);
                            double peak = LargestPeak(trial);
                            if (!(peak < best - 1e-10))
                                continue;
                            best = peak;
                            (current, trial) = (trial, current == input ? new double[input.Length] : current);
                        }
        return current;
    }
}
