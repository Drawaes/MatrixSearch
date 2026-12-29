// R = sum(A x B x C) - T, in the original trace coordinates. The tensor
// regression and the aligned factor expansion test independent hypotheses.
internal static class LiveExpansion
{
    internal sealed record Diagnostic(double[] Norms, double Exponent, double LeadingScale,
        double PredictionMismatch, double PredictionCosine, double[] LegEnergy,
        int PeakIndex, double PeakValue, int Carrier, int Pole, string Parameter,
        double Match, double ValidationError, double ValidationBaseline, double[] Orders, double[] RefinedOrders, int Fits);
    internal sealed record Result(Diagnostic Report, double[] Leading, LiveBorder.Fit Fit,
        LiveBorder.Fit Refined, double[]? Finite, string? Certificate);

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
            sum += a[i] * b[i];
        return sum;
    }

    // Fraction of the leading tensor energy accessible by changing one
    // entire leg at fixed other legs. This is a numerical projection, with
    // no norm constraint. The three subspaces can overlap.
    private static double Accessible(double[] factors, double[] leading, int axis)
    {
        var basis = new List<double[]>();
        double energy = 0;
        int a = (axis + 1) % 3, b = (axis + 2) % 3;
        for (int t = 0; t < factors.Length; t += 48)
        {
            var v = new double[256];
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    v[16 * i + j] = factors[t + a * 16 + i] * factors[t + b * 16 + j];
            double initial = Dot(v, v);
            for (int pass = 0; pass < 2; pass++)
                foreach (var q in basis)
                {
                    double d = Dot(v, q);
                    for (int i = 0; i < 256; i++)
                        v[i] -= d * q[i];
                }
            double norm = Dot(v, v);
            if (!(norm > initial * 1e-22))
                continue;
            double scale = 1 / Math.Sqrt(norm);
            for (int i = 0; i < 256; i++)
                v[i] *= scale;
            basis.Add(v);
            for (int k = 0; k < 16; k++)
            {
                double value = 0;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        value += v[16 * i + j] * leading[(k << (8 - 4 * axis)) + (i << (8 - 4 * a)) + (j << (8 - 4 * b))];
                energy += value * value;
            }
        }
        return Math.Clamp(energy / Dot(leading, leading), 0, 1);
    }

    internal static Result? Search(double[][] samples, int carrier, int seed = 735)
    {
        if (carrier is < 0 or > 2)
            throw new ArgumentOutOfRangeException(nameof(carrier));
        if (samples.Length < 5 || samples[0].Length is 0 or > 3072 ||
            samples.Any(x => x.Length != samples[0].Length || x.Length % 48 != 0 || !x.All(double.IsFinite)))
            return null;
        var points = samples.Select(x => (X: x, N: LiveFamily.Norm(x))).OrderBy(s => s.N).ToArray();
        var norms = points.Select(s => s.N).ToArray();
        if (!(norms[0] > 0 && norms[^1] <= 4096 && norms[^1] > 1.08 * norms[0]))
            return null;
        for (int i = 1; i < norms.Length; i++)
            if (norms[i] < norms[i - 1] * 1.0005)
                return null;
        int n = points.Length - 1;
        var reference = points[n - 1].X;
        var residuals = points.Select(p => LiveBorder.ResidualTensor(p.X)).ToArray();
        var logs = norms.Take(n).Select(x => Math.Log(x)).ToArray();
        double mean = logs.Average(), denom = 0, exponent = 0;
        var leading = new double[4096];
        // Least squares through zero in inverse norm, excluding the last
        // observation. Fit the log slope separately as a diagnostic.
        for (int s = 0; s < n; s++)
        {
            double size = Dot(residuals[s], residuals[s]);
            if (!(size > 0 && double.IsFinite(size)))
                return null;
            exponent -= (logs[s] - mean) * .5 * Math.Log(size);
            denom += 1 / (norms[s] * norms[s]);
            for (int i = 0; i < 4096; i++)
                leading[i] += residuals[s][i] / norms[s];
        }
        exponent /= logs.Sum(x => (x - mean) * (x - mean));
        double distance = 0;
        for (int i = 0; i < 4096; i++)
        {
            leading[i] /= denom;
            double delta = leading[i] / norms[n] - residuals[n][i];
            distance += delta * delta;
        }
        double held = Dot(residuals[n], residuals[n]), power = Dot(leading, leading);
        if (!(power > 0 && held > 0 && double.IsFinite(power + held + distance + exponent)))
            return null;
        double cosine = Dot(leading, residuals[n]) / Math.Sqrt(power * held);
        int peak = Enumerable.Range(0, 4096).MaxBy(i => Math.Abs(leading[i]));
        var energy = Enumerable.Range(0, 3).Select(a => Accessible(points[n].X, leading, a)).ToArray();

        var aligned = new double[n][];
        double match = 1;
        for (int i = 0; i < n; i++)
        {
            aligned[i] = LiveFamily.Align(reference, points[i].X, 1, carrier, out double score);
            match = Math.Min(match, score);
        }
        if (match < .90)
            return null;
        // A dominant affine coordinate can make a rational pole visible
        // even when the sum of product norms is not a rational parameter.
        int pivot = -1;
        double growth = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            if (i % 48 / 16 != carrier)
                continue;
            double change = Math.Abs(aligned[^1][i]) - Math.Abs(aligned[0][i]);
            if (change <= growth || aligned[0][i] == 0)
                continue;
            if (!Enumerable.Range(1, n - 1).All(j => aligned[j][i] / aligned[j - 1][i] > 1.0005))
                continue;
            growth = change;
            pivot = i;
        }
        var intrinsic = pivot < 0 ? [] : aligned.Select(x => aligned[^1][pivot] / x[pivot]).ToArray();
        double bestFormal = double.PositiveInfinity, validation = double.PositiveInfinity;
        int fits = 0;
        LiveBorder.Fit? selected = null;
        string? proof = null;
        string parameter = "";
        double[]? finite = null;
        double lowest = double.PositiveInfinity;
        for (int pole = 1; pole <= 3; pole++)
        {
            // The held-out parameter uses only the norm for the norm chart.
            // In the coordinate chart condition on one matching scalar.
            Try(norms.Take(n).Select(x => norms[n - 1] / x).ToArray(), norms[n - 1] / norms[n], "norm");
            if (pivot >= 0 && intrinsic.All(x => x > 0 && double.IsFinite(x)))
            {
                var test = LiveFamily.Align(reference, points[n].X, 1, carrier, out double testScore);
                double ratio = aligned[^1][pivot] / test[pivot];
                if (testScore >= .9 && ratio is > 0 and < 1)
                    Try(intrinsic, ratio, "coordinate-" + pivot);
            }

            void Try(double[] ratios, double hold, string label)
            {
                var eps = ratios.Select(r => Math.Pow(r, 1.0 / pole)).ToArray();
                var y = new double[n][];
                for (int i = 0; i < n; i++)
                {
                    y[i] = aligned[i].ToArray();
                    for (int k = 0; k < y[i].Length; k++)
                        if (k % 48 / 16 == carrier)
                            y[i][k] *= ratios[i];
                }
                var coefficients = LiveFamily.Interpolate(y, eps, pole);
                if (!coefficients.All(double.IsFinite))
                    return;
                var predicted = LiveFamily.Evaluate(coefficients, pole, Math.Pow(hold, 1.0 / pole), carrier);
                double error = LiveBorder.FamilyError(predicted);
                if (!double.IsFinite(error))
                    return;
                var fit = LiveBorder.Replay(coefficients, pole);
                var orders = LiveBorder.FamilyOrders(fit);
                if (!orders.All(double.IsFinite))
                    return;
                fits++;
                string? certificate = LiveBorder.Certificate(fit);
                // A cubic that interpolates four nearby points can have
                // enormous spurious poles. Choose by the equations at zero,
                // independently of the finite candidate competition.
                double formal = Math.Sqrt(orders.Take(pole + 1).Sum(e => e * e));
                if (proof == null && (certificate != null || formal < bestFormal))
                {
                    bestFormal = formal;
                    validation = error;
                    selected = fit;
                    parameter = label;
                    proof = certificate;
                }
                Consider(predicted);
                // Keep the finite extrapolation independent of exact checks.
                Consider(LiveFamily.Evaluate(coefficients, pole,
                    Math.Pow(hold * Math.Min(1, norms[n] / 4095.5), 1.0 / pole), carrier));
            }
        }
        if (selected == null)
            return null;
        var refined = selected;
        if (proof == null)
        {
            try
            {
                refined = LiveBorder.Search(reference, selected, seed, sweeps: 8, degree: selected.Degree);
                proof = LiveBorder.Certificate(refined);
            }
            catch (ArithmeticException) { refined = selected; }
        }
        if (finite != null && finite.Length <= 48 * 48)
        {
            try
            { Consider(LiveQR.Refine(finite.ToArray(), null, 3, 1e-12).Real); }
            catch (ArithmeticException) { /* Keep the bounded extrapolation. */ }
        }
        var report = new Diagnostic(norms, exponent, Math.Sqrt(power) / 8, Math.Sqrt(distance / held), cosine,
            energy, peak, leading[peak], carrier, selected.Degree, parameter, match, validation, Math.Sqrt(held) / 8,
            LiveBorder.FamilyOrders(selected), LiveBorder.FamilyOrders(refined), fits);
        return new(report, leading, selected, refined, finite, proof);

        void Consider(double[] x)
        {
            if (!(LiveFamily.Norm(x) is > 0 and <= 4096))
                return;
            double error = LiveBorder.FamilyError(x);
            if (error < lowest)
            {
                finite = x;
                lowest = error;
            }
        }
    }
}

internal static partial class LiveBorder
{
    internal static double[] ResidualTensor(double[] factors)
    {
        var r = new double[4096];
        for (int t = 0; t < factors.Length; t += 48)
            Outer(factors, t, t + 16, t + 32, r);
        SubtractTarget(r, 1);
        return r;
    }
}
