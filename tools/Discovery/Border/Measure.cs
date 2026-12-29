using static System.Math;

static partial class Audit
{
    static readonly List<string> Results = ["sample,model,pole,degree,trainStackRms,endpointEps,endpointStackError,endpointTensorError,leadingMass,leadingNorm,constantError,polesZero,constantExact,groups"];
    static readonly List<string> Orders = ["sample,model,power,mass,sumNorm,residualNorm,exactMismatchIndex"];
    static readonly List<string> Sweep = ["sample,model,epsilon,tensorError,stackMass,expansionDifference"];
    static readonly List<string> Frames = ["rank,id,round,root,rootRound,loss,ratio,peak,maxTwoLeg,minTriple,minMatchedCosine,epsilon2,epsilon3"];
    static readonly List<string> Terms = ["rank,id,term,norm,cosToFinal,mostOpposingTerm,minTriple"];
    static bool Measure(string label, string model, Arc arc, double[] target, Frame end, double tEnd,
        string groups, double? train)
    {
        var (series, mass) = Expand(arc);
        var verifier = new Verifier(arc);
        int p = arc.Pole;
        bool zero = true, match = false;
        for (int i = 0; i <= p; i++)
        {
            int witness = verifier.Witness(i, series[i], i == p ? target : null);
            if (i < p)
                zero &= witness == -1;
            else
                match = witness == -1;
            double residual = i == p ? Error(series[i], target) : Norm(series[i]);
            Orders.Add($"{label},{model},{i - p},{mass[i]},{Norm(series[i])},{residual},{witness}");
        }
        foreach (double t in new[] { 1.5, 1.25, 1, .875, .75, .5, .25, .125, .0625, .015625, .00390625, tEnd }.Distinct())
        {
            double[] f = arc.At(t), direct = Evaluate(f), via = new double[4096];
            for (int j = 0; j < series.Length; j++)
            {
                double w = Pow(t, j - p);
                for (int k = 0; k < 4096; k++)
                    via[k] += w * series[j][k];
            }
            double total = f.Chunk(48).Sum(row => Norm(row[..16]) * Norm(row[16..32]) * Norm(row[32..]));
            double diff = Error(direct, via);
            double bound = Indices(mass.Length).Sum(j => mass[j] * Pow(t, j - p));
            Check(diff < 1e-10 * Max(1, total + bound), $"finite verification {label} {model} {t} {diff} {bound}");
            Sweep.Add($"{label},{model},{t},{Error(direct, target)},{total},{diff}");
        }
        double endpoint = Error(Evaluate(arc.At(tEnd)), target);
        double stack = StackError(arc.At(tEnd), end);
        double constant = Error(series[p], target);
        Results.Add($"{label},{model},{p},{arc.Coeff.Length - 1},{train},{tEnd},{stack},{endpoint},{mass[0]},{Norm(series[0])},{constant},{zero},{match},{groups}");
        if (label[0] != 'r' || (p > 0 && zero) || model.Contains("anchored") && model.EndsWith("d2"))
            Console.WriteLine($"{label} {model} stack {stack:G4} endpoint {endpoint:G5} lead {Norm(series[0]):G5}/{mass[0]:G5} const {constant:G5} zero {zero} exact {match}");
        return zero && match;
    }

    static void Record(Frame x, Frame final)
    {
        int r = x.C.Rank;
        double pair = 0, opp = 1, min = 1;
        for (int i = 0; i < r; i++)
        {
            int j = Indices(r).Where(j => i != j).MinBy(j => Similarity(x, i, x, j));
            double co = Similarity(x, i, x, j);
            double self = Similarity(x, i, final, i);
            min = Min(min, self);
            opp = Min(opp, co);
            for (int b = 0; b < i; b++)
                for (int l = 0; l < 3; l++)
                    pair = Max(pair, Abs(Cos(x.F, i, x.F, b, l) * Cos(x.F, i, x.F, b, (l + 1) % 3)));
            Terms.Add($"{r},{x.Name},{i},{x.Norms[i]},{self},{j},{co}");
        }
        double loss = Pow(Error(Evaluate(x.F), Target), 2);
        Check(x.F.Length == 48 * r && Abs(loss - x.C.Loss) < 1e-9, x.Name);
        Frames.Add($"{r},{x.Name},{x.C.Round},{x.C.Trace.Root.Id},{x.C.Trace.Root.Round},{loss},{x.Ratio},{x.Norms.Max()},{pair},{opp},{min},{Sqrt(final.Ratio / x.Ratio)},{Cbrt(final.Ratio / x.Ratio)}");
    }

    static void Test(string label, Frame[] series)
    {
        var last = series[^1];
        Check(series.All(x => x.C.Trace.Root.Id == last.C.Trace.Root.Id), "mixed roots");
        double min = series.Min(x => Indices(x.C.Rank).Min(i => Similarity(x, i, last, i)));
        Console.WriteLine($"{label} n={series.Length} worst signed cosine {min:G6}");
        if (min < .8)
            return;
        if (!label.Contains('-'))
            AdditionalFits(label, series);
        foreach (int p in new[] { 0, 1, 2, 3 })
        {
            var t = series.Select(x => Pow(last.Ratio / x.Ratio, 1d / Max(1, p))).ToArray();
            foreach (int d in new[] { 1, 2, 3 }.Where(d => d >= p))
                foreach (string kind in new[] { "holdout", "anchored" })
                {
                    bool anchor = kind == "anchored";
                    var data = anchor ? series : series[..^1];
                    var fit = Fit(data, t[..data.Length], p, d, anchor);
                    double train = Sqrt(Indices(data.Length).Average(i => Pow(StackError(fit.At(t[i]), data[i]), 2)));
                    Measure(label, $"{kind}-p{p}-d{d}", fit, Target, last, 1, "", train);
                }
        }
    }

    static void Run(Frame[] series, Frame[] capped)
    {
        var last = series[^1];
        string label = $"r{last.C.Rank}";
        ProductRegression(series);
        Test(label, series);
        Test(label + "-late", series[^13..]);
        Test(label + "-capped", capped);
        // Global magnification of every product at fixed projective coordinates.
        Measure(label, "magnify", new(1, [last.F, new double[last.F.Length]]), Target, last, 1, "", null);
        var (seed, group) = Cluster(last, .99999, true);
        Check(group == "1(8 21 24)", "selected triple changed");
        GroupPath(series, seed);
        var finite = FiniteProjection(last);
        var projected = BorderProjection(last, seed);
        Measure(label, "finite-B", finite, Target, last, 1, "", null);
        Measure(label, "border-B", projected, Target, last, 1, group, null);
        double original = ExactLoss(new(0, [last.F]), 256, "original");
        Check(Abs(original - last.C.Loss) < 1e-10, "saved exact");
        double qr = ExactLoss(finite, 256, "finite-B");
        Check(Abs(qr - Pow(Error(Evaluate(finite.At(1)), Target), 2)) < 1e-10, "finite check");
        Grid(seed, "triple", original);
        Grid(projected, "border-B", original);
        var file = Out + "/" + label + "-curve.json";
        File.WriteAllText(file, System.Text.Json.JsonSerializer.Serialize(projected));
        var reload = System.Text.Json.JsonSerializer.Deserialize<Arc>(File.ReadAllText(file))!;
        Check(reload.Pole == projected.Pole && reload.Coeff.SelectMany(row => row).SequenceEqual(projected.Coeff.SelectMany(row => row)), "curve export");
        HashSet<string> seen = [];
        foreach (double threshold in new[] { .99999, .9999, .999, .995, .99, .98, .95, .9, .8 })
            foreach (bool single in new[] { true, false })
            {
                var (arc, groups) = Cluster(last, threshold, single);
                if (groups.Length == 0 || !seen.Add(groups))
                    continue;
                Measure(label, $"g{threshold}-{(single ? "single" : "multi")}", arc, Target, last, 1, groups, null);
            }
    }
}
