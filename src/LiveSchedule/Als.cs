using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal static partial class LiveSchedule
{
    private readonly record struct Step(double Omega, double Prox = 0, double Ridge = 0);

    // Discovery/Learning, five folds in benchmark/{residual,penalty}-training.jsonl.
    // Each digit selects five balanced sweeps from the original menu.
    private static readonly Step[] Menu =
    [
        new(1), new(1.25), new(1.5), new(1.75),
        new(1.6, .02), new(1.85, .1), new(1.4, 0, .003), new(1.7, 0, .03)
    ];
    private static readonly string[] Uct47 = ["653524", "263605", "654335", "313545", "415352"];
    private static readonly string[] Evolution46 = ["643766", "634716", "224476", "425272", "125776"];
    private static readonly string[] RandomSearch46 = ["623575", "016766", "123371", "261376", "402772"];
    private static readonly double[] Constant46 = [1.5, 1.4, 1.35, 1.45, 1.6];

    // Greedy Q actions by phase, then error bin, then R > 32. Unvisited
    // states use action zero, as in Learner.Choose during held-out replay.
    private static readonly string[] Q47 =
    [
        "00000000205160 00641320500000 56554070400000 04445050600000 25346032200000 22322723000000",
        "00000000267061 00233040500000 53665050200000 23624030000000 45562025000000 43654134000000",
        "00000000310010 21546040300000 42321050400000 43144036300000 04425025000000 13040043000000",
        "00000000205462 00205370500000 06326520700000 51531000000000 03333333000000 54533354000000",
        "00000000310110 00752320500000 33422030500000 22222040500000 33346054600000 34524664000000"
    ];

    private sealed class Als(Search search)
    {
        private readonly int rank = search.Rank;
        private readonly double[] x = new double[48 * search.Rank];
        private readonly double[] lower = new double[search.Rank * search.Rank];
        private readonly double[] rhs = new double[16 * search.Rank];

        // Preserve Learning's reduction order for the trained trajectories.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double Dot(double[] x, int i, double[] y, int j) =>
            Vector512.Sum(Vector512.LoadUnsafe(ref x[i]) * Vector512.LoadUnsafe(ref y[j])
                + Vector512.LoadUnsafe(ref x[i + 8]) * Vector512.LoadUnsafe(ref y[j + 8]));

        internal void Explore(double[] start, int fold)
        {
            if (rank == 47)
            {
                Run(start, Uct47[fold], 10);
                Run(start, Q47[fold], 10);
            }
            else
            {
                Run(start, Evolution46[fold], 1);
                Run(start, RandomSearch46[fold], 10);
                Run(start, null, 10, new Step(Constant46[fold], Ridge: .003));
            }
        }

        private void Run(double[] start, string? policy, int cycles, Step constant = default)
        {
            start.CopyTo(x, 0);
            Balance();
            var metrics = search.Consider(x);
            for (int cycle = 0; cycle < cycles; cycle++)
                for (int phase = 0; phase < 6; phase++)
                {
                    if (search.Expired || !double.IsFinite(metrics.Error + metrics.Ratio))
                        return;
                    Step step = constant;
                    if (policy is { Length: 6 })
                        step = Menu[policy[phase] - '0'];
                    else if (policy != null)
                    {
                        // The Q trial switches to omega 1.5 after the first 30 sweeps.
                        int bin = metrics.Error switch
                        {
                            < .16 => 0,
                            < .21 => 1,
                            < .30 => 2,
                            < .50 => 3,
                            < .9 => 4,
                            < 1.25 => 5,
                            _ => 6
                        };
                        int index = 15 * phase + 2 * bin + (metrics.Ratio > 32 ? 1 : 0);
                        step = cycle == 0 ? Menu[policy[index] - '0'] : Menu[2];
                    }
                    for (int sweep = 0; sweep < 5; sweep++)
                    {
                        for (int m = 0; m < 3; m++)
                            if (!Update(16 * m, 16 * ((m + 1) % 3), 16 * ((m + 2) % 3), step))
                                return;
                        Balance();
                    }
                    metrics = search.Consider(x);
                }
        }

        // Solve the regularized mode equations by Cholesky. For tr(ABC)
        // the right side for A is the transpose of BC, cyclically for B and C.
        private bool Update(int a, int b, int c, Step step)
        {
            for (int i = 0; i < rank; i++)
            {
                int p = i * 48, row = i * rank;
                for (int h = 0; h < 4; h++)
                    for (int k = 0; k < 4; k++)
                    {
                        double v = step.Prox * x[p + a + h * 4 + k];
                        for (int j = 0; j < 4; j++)
                            v += x[p + b + k * 4 + j] * x[p + c + j * 4 + h];
                        rhs[i * 16 + h * 4 + k] = v;
                    }

                for (int j = 0; j <= i; j++)
                {
                    double g = Dot(x, p + b, x, j * 48 + b) * Dot(x, p + c, x, j * 48 + c);
                    if (i == j)
                        g += step.Prox + step.Ridge + 1e-9;
                    for (int k = 0; k < j; k++)
                        g -= lower[row + k] * lower[j * rank + k];
                    if (i == j)
                    {
                        if (!(g > 0) || !double.IsFinite(g))
                            return false;
                        lower[row + i] = 1 / Math.Sqrt(g);
                        for (int d = i * 16; d < i * 16 + 16; d++)
                            rhs[d] *= lower[row + i];
                    }
                    else
                    {
                        lower[row + j] = g * lower[j * rank + j];
                        Add(rhs, i * 16, -lower[row + j], rhs, j * 16);
                    }
                }
            }
            for (int i = rank - 1; i >= 0; i--)
            {
                for (int j = i + 1; j < rank; j++)
                    Add(rhs, i * 16, -lower[j * rank + i], rhs, j * 16);
                for (int d = 0; d < 16; d++)
                {
                    rhs[i * 16 + d] *= lower[i * rank + i];
                    int k = i * 48 + a + d;
                    x[k] += step.Omega * (rhs[i * 16 + d] - x[k]);
                }
            }
            return true;
        }

        private void Balance()
        {
            Span<double> lengths = stackalloc double[3];
            for (int p = 0; p < x.Length; p += 48)
            {
                double product = 1;
                for (int m = 0; m < 3; m++)
                {
                    int i = p + m * 16;
                    lengths[m] = Math.Sqrt(Dot(x, i, x, i));
                    product *= lengths[m];
                }
                if (product < 1e-30)
                    continue;
                double common = Math.Cbrt(product);
                for (int m = 0; m < 3; m++)
                {
                    double scale = common / lengths[m];
                    int i = p + 16 * m;
                    for (int j = i; j < i + 16; j++)
                        x[j] *= scale;
                }
            }
        }
    }
}
