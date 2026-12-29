// All coordinates used by the pole solver come from one continuation
// trajectory. Cross-cap fits are kept as a separate comparison.
internal static class LiveBranch
{
    internal sealed record Result(LiveContinuation.State Track, LiveFamily.Model? Model,
        LiveCollective.Result Collective, LiveNullEscape.Result Escape,
        LivePoles.Result? Poles, double[]? Evaluation, int Skipped, double Milliseconds);

    internal static Result Advance(LiveContinuation.State prior, double[] anchor, string lineage,
        int seed, int degree, int carrier)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var track = LiveContinuation.Advance(prior, anchor, lineage, seed);
        int skipped = 0;
        LiveFamily.Model? model = null;
        // A short track can support a linear fit before the higher orders.
        for (int d = degree; d >= 1 && model == null; d--)
        {
            try
            { model = LiveFamily.Search(track.Samples, seed, d, 0, carrier, tracked: true); }
            catch (ArithmeticException) { skipped++; }
        }
        // Group indices must refer to the exact term order of the model's
        // reference sample, even if a continuation step permuted its terms.
        var basis = model == null ? track.Anchor : track.Samples[model.Parent];
        var collective = LiveCollective.Search(basis, seed);
        var escape = LiveNullEscape.Search(anchor, seed);
        LivePoles.Result? poles = null;
        double[]? finite = null;
        if (model != null)
        {
            try
            {
                poles = LivePoles.Search(model.Raw, collective.Group, carrier, seed);
                finite = Probe(poles.Fit, carrier);
            }
            catch (ArithmeticException) { skipped++; }
        }
        return new(track, model, collective, escape, poles, finite, skipped, timer.Elapsed.TotalMilliseconds);
    }

    internal static double FormalError(LiveBorder.Fit fit) =>
        Math.Sqrt(LiveBorder.FamilyOrders(fit).Take(fit.Degree + 1).Sum(e => e * e));

    // The expansion has a common denominator epsilon^d. A finite
    // evaluation must pass the ordinary tensor checks independently.
    internal static double[]? Probe(LiveBorder.Fit fit, int carrier)
    {
        double[]? best = null;
        double error = double.PositiveInfinity;
        foreach (double t in new[] { 1, .995, 1.005, 1.025, 1.1, .9, .5 })
        {
            var f = LiveFamily.Evaluate(fit.Coefficients, fit.Degree, t, carrier);
            if (!f.All(double.IsFinite))
                continue;
            Consider(f);
        }
        if (best != null)
        {
            try
            { Consider(LiveQR.Refine(best.ToArray(), null, 4, 1e-12).Real); }
            catch (ArithmeticException) { /* Keep the unprojected evaluation. */ }
        }
        return best;

        void Consider(double[] f)
        {
            if (LiveFamily.Norm(f) is not (> 0 and <= 4096))
                return;
            var e = LiveBorder.FamilyError(f);
            if (!(e < error))
                return;
            error = e;
            best = f;
        }
    }
}
