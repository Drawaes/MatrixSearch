#:property PublishAot=false
#:project Research/Research.csproj
using MatrixResearch;

var options = new Options(args);
bool independent = options.Flag("independent"), first = options.Flag("first-order"), expanded = options.Flag("expanded");
int iterations = options.Number("iterations", 250);
Random? rng = options.Text("seed") is string seed ? new Random(int.Parse(seed)) : null;
int[] qs = options.Values("q", "1", "2", "3", "4", "5", "6", "7", "8").Select(int.Parse).ToArray();
if (qs.Any(q => q is < 1 or > 8)) throw new ArgumentException("q must lie in 1..8");
options.Finish();
foreach (bool original in new[] { false, true })
{
    var fit = new Fit(original, independent, first, expanded);
    fit.CheckDerivative();
    foreach (int q in qs)
        foreach (int sign in new[] { 1, -1 })
            fit.Solve(original ? "original" : "reduced", q, sign, iterations, rng);
}
