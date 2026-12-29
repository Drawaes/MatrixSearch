internal static partial class RankGpu
{
    // Two signed products at finite t. At t=0 their poles cancel and three
    // first derivatives remain. Only finite rank-r evaluations can enter verification.
    internal sealed record BorderFamily(int Round, int First, int Second, double[] Rest, double[] Center,
        double[] Direction, double BaseLoss, double LimitLoss);

    private static double[] BorderAt(BorderFamily b, double t)
    {
        int n = b.Rest.Length;
        double[] f = new double[n + (t == 0 ? 3 : 2) * Width];
        b.Rest.CopyTo(f, 0);
        if (t == 0)
        {
            for (int leg = 0; leg < 3; leg++)
                for (int k = 0; k < Width; k++)
                    f[n + leg * Width + k] = k / 16 == leg ? b.Direction[k] : b.Center[k];
        }
        else
        {
            double scale = Math.Cbrt(.5 / t);
            for (int k = 0; k < Width; k++)
            {
                f[n + k] = scale * (b.Center[k] + t * b.Direction[k]);
                f[n + Width + k] = (k < 16 ? -scale : scale) * (b.Center[k] - t * b.Direction[k]);
            }
        }
        return f;
    }

    private static bool ValidBorder(BorderFamily b, int rank) =>
        b.First >= 0 && b.Second > b.First && b.Second < rank &&
        b.Rest.Length == (rank - 2) * Width && b.Center.Length == Width && b.Direction.Length == Width &&
        b.BaseLoss >= 0 && double.IsFinite(b.BaseLoss) && b.LimitLoss >= 0 && double.IsFinite(b.LimitLoss) &&
        Math.Abs(Loss(BorderAt(b, 0)) - b.LimitLoss) <= 1e-9 * Math.Max(1, b.LimitLoss);

    private static void ProbeBorder(Candidate seed, Progress h, int round, List<Candidate> results)
    {
        double[] unit = new double[seed.Factors.Length];
        if (!NormalizeLegs(seed.Factors, unit, new double[unit.Length / 16]))
            return;
        List<(double Score, int A, int B)> pairs = [];
        for (int a = 0; a < seed.Rank; a++)
            for (int b = a + 1; b < seed.Rank; b++)
            {
                double cosine = 1;
                for (int k = 0; k < Width; k += 16)
                    cosine *= Inner(unit.AsSpan(a * Width + k, 16), unit.AsSpan(b * Width + k, 16));
                if (cosine < 0)
                    pairs.Add((cosine, a, b));
            }
        if (pairs.Count == 0)
            return;
        var pick = pairs.OrderBy(x => x.Score).ElementAt((int)(h.BorderTrials % Math.Min(6, pairs.Count)));
        h.BorderTrials++;
        double[] rest = new double[unit.Length - 2 * Width], center = new double[Width], d = new double[Width];
        for (int i = 0, j = 0; i < seed.Rank; i++)
            if (i != pick.A && i != pick.B)
                Array.Copy(seed.Factors, i * Width, rest, j++ * Width, Width);
        for (int leg = 0; leg < Width; leg += 16)
        {
            var x = unit.AsSpan(pick.A * Width + leg, 16);
            var y = unit.AsSpan(pick.B * Width + leg, 16);
            double dot = Inner(x, y), norm = Math.Sqrt(2 + 2 * Math.Abs(dot));
            for (int i = 0; i < 16; i++)
                center[leg + i] = (x[i] + Math.Sign(dot) * y[i]) / norm;
        }
        // Project the remaining residual onto the tangent space at the unit center.
        // The radial component is shared by all three contractions, so retain it only once.
        double[] residual = new double[4096];
        Loss(rest, residual);
        for (int ijk = 0; ijk < residual.Length; ijk++)
        {
            int i = ijk / 256, j = 16 + ijk / 16 % 16, k = 32 + ijk % 16;
            double r = residual[ijk];
            d[i] += r * center[j] * center[k];
            d[j] += r * center[i] * center[k];
            d[k] += r * center[i] * center[j];
        }
        double radial = Inner(d.AsSpan(0, 16), center.AsSpan(0, 16));
        for (int i = 0; i < Width; i++)
            d[i] -= (2.0 / 3) * radial * center[i];
        BorderFamily family = new(round, pick.A, pick.B, rest, center, d, seed.Loss, 0);
        double limit = Loss(BorderAt(family, 0));
        if (!double.IsFinite(limit))
            return;
        family = family with { LimitLoss = limit };
        h.PeakRatio = Math.Max(h.PeakRatio, NormRatio(seed.Factors));
        ProbeLimit(h, family);
        if (h.Border == null || limit < h.Border.LimitLoss)
            h.Border = family;
        double step = 1 / Math.Max(1, Math.Sqrt(Inner(d, d)));
        Candidate? winner = null;
        foreach (double multiplier in new[] { 1.0, .25, .0625, .015625 })
        {
            double[] f = BorderAt(family, step * multiplier);
            double loss = Loss(f);
            if (!double.IsFinite(loss) || loss >= (winner?.Loss ?? seed.Loss))
                continue;
            winner = Link(new(seed.Rank, round, -1, 0, 0, "exchange", loss, f), seed, "border");
        }
        if (winner == null)
            return;
        h.BorderGains++;
        results.Add(winner);
    }
}
