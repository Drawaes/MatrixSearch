using static System.Math;

static partial class Audit
{
    static readonly List<string> TensorFits = ["rank,pole,degree,anchored,leadingMass,leadingNorm,relativeLeadingNorm,constantError,endpointStackError,endpointTargetError,maxLeadingMinor"];

    // Relax the CP constraint. Fit whole rank-one tensors independently,
    // invariant to rescaling each leg. Nonzero 2x2 minors of a leading
    // coefficient contradict rank one for that fitted product.
    static void ProductRegression(Frame[] frames)
    {
        var last = frames[^1];
        foreach (int p in new[] { 1, 2, 3 })
            foreach (bool anchor in new[] { false, true })
            {
                Frame[] train = anchor ? frames : frames[..^1];
                var t = train.Select(x => Pow(last.Ratio / x.Ratio, 1d / p)).ToArray();
                int degree = p + 1;
                double[] lead = new double[4096], constant = new double[4096], end = new double[4096];
                double mass = 0, stack = 0, minor = 0;
                for (int s = 0; s < last.F.Length; s += 48)
                {
                    double[] Product(Frame x) => Evaluate(x.F[s..(s + 48)]);
                    var tensors = train.Select(x =>
                    {
                        var row = Product(x);
                        double w = last.Ratio / x.Ratio;
                        for (int i = 0; i < 4096; i++)
                            row[i] *= w;
                        return row;
                    }).ToArray();
                    var fit = Regress(t, tensors, degree, anchor);
                    var l = fit[0];
                    mass += Norm(l);
                    int pivot = Indices(4096).MaxBy(k => Abs(l[k]));
                    var actual = Product(last);
                    for (int i = 0; i < 4096; i++)
                    {
                        double v = 0;
                        foreach (var row in fit)
                            v += row[i];
                        lead[i] += l[i];
                        constant[i] += fit[p][i];
                        end[i] += v;
                        stack += Pow(v - actual[i], 2);
                        double det = l[i] * l[pivot] - l[i / 256 * 256 + pivot % 256] * l[pivot / 256 * 256 + i % 256];
                        minor = Max(minor, Abs(det) / (l[pivot] * l[pivot]));
                    }
                }
                TensorFits.Add($"{last.C.Rank},{p},{degree},{anchor},{mass},{Norm(lead)},{Norm(lead) / mass},{Error(constant, Target)},{Sqrt(stack) / Norm(last.Norms)},{Error(end, Target)},{minor}");
            }
    }
}
