using static System.Math;

static partial class Audit
{
    static readonly List<string> Predictions = ["rank,model,snapshot,epsilon,relativeStackError,tensorPredictionError,errorToTarget"];
    static readonly List<string> Growth = ["rank,term,logSlope,order2,order3"];
    static void AdditionalFits(string label, Frame[] series)
    {
        var last = series[^1];
        var data = series[..^1];
        var x = data.Select(s => Log(s.Ratio)).ToArray();
        double mean = x.Average();
        var dx = x.Select(v => v - mean).ToArray();
        double[] slope = Indices(last.C.Rank).Select(i =>
            Dot(dx, data.Select(s => Log(s.Norms[i])).ToArray()) / Dot(dx, dx)).ToArray();
        int[] OrdersFor(int p) => slope.Select(v => Clamp((int)Round(p * v), 0, p)).ToArray();
        var o2 = OrdersFor(2);
        var o3 = OrdersFor(3);
        for (int j = 0; j < slope.Length; j++)
            Growth.Add($"{last.C.Rank},{j},{slope[j]},{o2[j]},{o3[j]}");

        // Condition held-out predictions only on the scalar norm ratio.
        // Anchor the simple magnification comparison at the last training frame.
        double[] scaled = data[^1].F.ToArray();
        for (int i = 0; i < scaled.Length; i++)
            if (i % 48 < 16)
                scaled[i] *= last.Ratio / data[^1].Ratio;
        Report("holdout-magnify", new(1, [scaled, new double[scaled.Length]]), true);
        foreach (bool anchored in new[] { false, true })
            foreach (int p in new[] { 1, 2, 3 })
            {
                var train = anchored ? series : data;
                double[] eps = train.Select(s => Pow(last.Ratio / s.Ratio, 1d / p)).ToArray();
                var orders = p == 1 ? null : OrdersFor(p);
                string type = p == 1 ? "pivot" : "mixed";
                var arc = Fit(train, eps, p, p, anchored, p == 1, orders);
                Report($"{(anchored ? "anchored" : "holdout")}-{type}-p{p}", arc, true);
            }
        Report("holdout-p1-d1", Fit(data, data.Select(s => last.Ratio / s.Ratio).ToArray(), 1, 1, false), false);

        void Report(string model, Arc arc, bool measure)
        {
            double train = 0;
            bool anchor = model.StartsWith("anchored", StringComparison.Ordinal);
            foreach (var sample in series)
            {
                double t = Pow(last.Ratio / sample.Ratio, 1d / arc.Pole);
                var f = arc.At(t);
                var predicted = Evaluate(f);
                double stack = StackError(f, sample);
                if (anchor || sample != last)
                    train += stack * stack;
                Predictions.Add($"{last.C.Rank},{model},{sample.Name},{t},{stack},{Error(predicted, Evaluate(sample.F))},{Error(predicted, Target)}");
            }
            if (measure)
                Measure(label, model, arc, Target, last, 1, "", Sqrt(train / (anchor ? series.Length : data.Length)));
        }
    }
}
