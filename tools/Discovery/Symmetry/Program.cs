using System.Diagnostics;
using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args is ["collapse"])
{
    foreach (string m in new[] { "two6", "full0", "full1", "full4" })
        new Model(m, 42).Collapse();
    return;
}
if (args is ["mod", var trials, var count])
{
    Console.WriteLine("mode,terms,p,seed,tries,trials,valid,moves,initial,final,verifiedRanks,ms");
    foreach (int p in new[] { 3, 5 })
    {
        foreach (bool split in new[] { false, true })
            new Model("full49", 42).Walk(p, 42, 0, split);
        foreach (string mode in new[] { "full0", "full1", "full4" })
            for (int i = 0; i < int.Parse(count); i++)
                new Model(mode, 42 + i).Walk(p, 42 + i, int.Parse(trials), false);
    }
    return;
}
if (args is ["cross"]) { CrossCheck.Run(); return; }
if (args is ["core"]) { Core.Run(); return; }
if (args.Length == 0) throw new ArgumentException("modes starts steps seed [perturbation]");
string[] modes = args[0].Split(',');
int starts = int.Parse(args[1]), steps = int.Parse(args[2]), first = int.Parse(args[3]);
double noise = args.Length > 4 ? double.Parse(args[4]) : 0;
Console.WriteLine("mode,seed,noise,penalty,parameters,initial,final,steps,evals,ms,kInf,logAbsDet,cutMax,gramGap,tensorRel,gradGap");
foreach (string mode in modes)
    for (int i = 0; i < starts; i++)
    {
        int seed = first + i;
        var model = new Model(mode, seed);
        var x = model.Start;
        double penalty = args.Length > 5 ? double.Parse(args[5]) : 0;
        var rng = new Random(seed + 3000);
        double[] g = new double[x.Length];
        if (i == 0 && (mode.EndsWith("49") || mode == "two7"))
        {
            double f = model.Evaluate(x, g, true);
            if (!(f < 1e-20 && model.TensorError < 1e-11))
                throw new Exception($"bad {mode} control {f} {model.TensorError}");
        }
        if (noise > 0)
            for (int j = 0; j < x.Length; j++)
                x[j] += noise * Normal();
        double f0 = model.Evaluate(x, g, true);
        model.Penalty = penalty;
        double gap = i == 0 ? GradientCheck(model, x, rng) : double.NaN;
        var clock = Stopwatch.StartNew();
        var (it, calls) = args.Length > 6 && args[6] == "alt" ? model.Alternate(x, steps) : args.Length > 6 && args[6] == "lm" ? model.Damped(x, steps) : Optimize(model, x, steps);
        clock.Stop();
        model.Penalty = 0;
        double end = model.Evaluate(x, g, true);
        Console.WriteLine($"{mode},{seed},{noise},{penalty},{x.Length},{f0:g10},{end:g10},{it},{calls},{clock.Elapsed.TotalMilliseconds:F3},{model.Condition:g8},{model.LogDet:g8},{model.IdentityError:g6},{model.GramGap:g6},{model.TensorError:g10},{gap:g5}");
        if (end < 1e-8 && model.TensorError < 1e-5 && mode is not ("gram49" or "red49" or "full49" or "two7"))
            File.WriteAllText($"../../../results/discovery-audit/Symmetry/{mode}-{seed}.json", System.Text.Json.JsonSerializer.Serialize(x));
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(Math.Tau * rng.NextDouble());
    }
static double Dot(double[] a, double[] b)
{
    double r = 0;
    for (int i = 0; i < a.Length; i++)
        r += a[i] * b[i];
    return r;
}
static double GradientCheck(Model m, double[] x, Random rng)
{
    double err = 0;
    var g = new double[x.Length];
    for (int rep = 0; rep < 3; rep++)
    {
        var d = x.Select(_ => 2 * rng.NextDouble() - 1).ToArray();
        var y = x.Select(v => v + 0.002 * (rng.NextDouble() - 0.5)).ToArray();
        m.Evaluate(y, g);
        double z = Dot(d, g), h = 1e-7;
        double a = m.Evaluate(y.Zip(d, (v, w) => v + h * w).ToArray(), g);
        double b = m.Evaluate(y.Zip(d, (v, w) => v - h * w).ToArray(), g);
        err = Math.Max(err, Math.Abs(z - (a - b) / (2 * h)) / (1 + Math.Abs(z)));
    }
    if (!(err < 0.002))
        throw new Exception($"gradient {m.Mode} {err}");
    return err;
}
static (int, int) Optimize(Model m, double[] x, int steps)
{
    int n = x.Length;
    double[] g = new double[n], trial = new double[n], ng = new double[n], d = new double[n], alpha = new double[15];
    List<(double[] s, double[] y, double rho)> hist = [];
    int calls = 1, it = 0;
    double f = m.Evaluate(x, g);
    for (; it < steps && f > 1e-24; it++)
    {
        g.CopyTo(d, 0);
        for (int j = hist.Count - 1; j >= 0; j--)
        {
            var (s, y, rho) = hist[j];
            alpha[j] = Dot(d, s) * rho;
            for (int l = 0; l < n; l++)
                d[l] -= alpha[j] * y[l];
        }
        double scale = hist.Count == 0 ? 1 / Math.Sqrt(Dot(d, d)) : 1 / (hist[^1].rho * Dot(hist[^1].y, hist[^1].y));
        for (int l = 0; l < n; l++)
            d[l] *= scale;
        for (int j = 0; j < hist.Count; j++)
        {
            var (s, y, rho) = hist[j];
            double b = alpha[j] - rho * Dot(y, d);
            for (int l = 0; l < n; l++)
                d[l] += b * s[l];
        }
        double slope = Dot(d, g), step = 1, ft;
        do
        {
            for (int l = 0; l < n; l++)
                trial[l] = x[l] - step * d[l];
            ft = m.Evaluate(trial, ng);
            calls++;
            if (ft <= f - 1e-4 * step * slope)
                break;
            step *= 0.5;
            if (step < 1e-12)
                return (it, calls);
        } while (true);
        var dx = new double[n];
        var dg = new double[n];
        for (int l = 0; l < n; l++)
        { dx[l] = trial[l] - x[l]; dg[l] = ng[l] - g[l]; }
        double curv = Dot(dx, dg);
        if (curv > 1e-30)
        {
            if (hist.Count == alpha.Length)
                hist.RemoveAt(0);
            hist.Add((dx, dg, 1 / curv));
        }
        trial.CopyTo(x, 0);
        (ng, g) = (g, ng);
        f = ft;
    }
    return (it, calls);
}







