using static System.Math;

static partial class Audit
{
    // Solve 16 least squares problems against the same rank-by-256 row span.
    // Twice reorthogonalized Gram-Schmidt, then back substitution.
    static double[][] ProjectB(double[][] rows)
    {
        int r = rows.Length;
        var q = rows.Select(row => row.ToArray()).ToArray();
        var upper = new double[r, r];
        for (int j = 0; j < r; j++)
        {
            for (int pass = 0; pass < 2; pass++)
                for (int i = 0; i < j; i++)
                {
                    double v = Dot(q[i], q[j]);
                    upper[i, j] += v;
                    for (int k = 0; k < 256; k++)
                        q[j][k] -= v * q[i][k];
                }
            double len = Norm(q[j]);
            Check(len > 1e-12 * Norm(rows[j]), "dependent projection rows");
            upper[j, j] = len;
            for (int k = 0; k < 256; k++)
                q[j][k] /= len;
        }
        var b = Indices(r).Select(_ => new double[16]).ToArray();
        for (int leg = 0; leg < 16; leg++)
            for (int j = r - 1; j >= 0; j--)
            {
                double v = 0;
                for (int i = 0; i < 16; i++)
                    for (int k = 0; k < 16; k++)
                        v += q[j][16 * i + k] * Target[256 * i + 16 * leg + k];
                for (int i = j + 1; i < r; i++)
                    v -= upper[j, i] * b[i][leg];
                b[j][leg] = v / upper[j, j];
            }
        return b;
    }

    static readonly int[] Triple = [8, 21, 24];

    static double[][] Pairs(double[] f) => Indices(f.Length / 48).Select(j =>
        Indices(256).Select(k => f[48 * j + k / 16] * f[48 * j + 32 + k % 16]).ToArray()).ToArray();

    static Arc FiniteProjection(Frame last)
    {
        double[] f = last.F.ToArray();
        var b = ProjectB(Pairs(f));
        for (int j = 0; j < b.Length; j++)
            b[j].CopyTo(f, 48 * j + 16);
        return new(0, [f]);
    }

    // The constant slice span for the triple is the center and two
    // differences of first derivatives. Other products keep their A,C.
    static Arc BorderProjection(Frame last, Arc seed)
    {
        double[] c = seed.Coeff[0].ToArray(), d = seed.Coeff[1].ToArray();
        var rows = Pairs(last.F);
        int pivot = Triple[^1];
        foreach (int j in Triple)
            for (int h = 0; h < 256; h++)
            {
                int i = h / 16, k = 32 + h % 16;
                int a = 48 * j, b = 48 * pivot;
                rows[j][h] = j == pivot ? c[b + i] * c[b + k] :
                    (d[a + i] - d[b + i]) * c[b + k] + c[b + i] * (d[a + k] - d[b + k]);
            }
        var solved = ProjectB(rows);
        for (int j = 0; j < solved.Length; j++)
            if (!Triple.Contains(j))
                solved[j].CopyTo(c, j * 48 + 16);
        for (int k = 0; k < 16; k++)
        {
            long sum = 0;
            foreach (int j in Triple)
            {
                long q = j == pivot ? -sum : checked((long)Round(ScaleB(solved[j][k], 32)));
                Check(Abs(q) < (1L << 53), "projection quantization");
                sum = checked(sum + q);
                c[48 * j + 16 + k] = ScaleB(q, -32);
                d[48 * j + 16 + k] = solved[pivot][k] / 3;
            }
        }
        return new(1, [c, d]);
    }

    // Group-only measurements on each saved snapshot, with the rest fixed.
    static readonly List<string> PathData = ["rank,id,groupMass,groupSumNorm,minACcos,relativeMass,groupEpsilon,actualGroupChange,magnifiedGroupError,constructedGroupError"];
    static void GroupPath(Frame[] series, Arc seed)
    {
        var last = series[^1];
        double[] Sum(Frame x) => Evaluate(Triple.SelectMany(j => x.F[(j * 48)..(j * 48 + 48)]).ToArray());
        double Mass(Frame x) => Triple.Sum(j => x.Norms[j]);
        var saved = Sum(last);
        foreach (var x in series)
        {
            var observed = Sum(x);
            double f = Mass(x) / Mass(last);
            double min = Triple.Min(i => Triple.Min(j => Abs(Cos(x.F, i, x.F, j, 0) * Cos(x.F, i, x.F, j, 2))));
            var constructed = Sum(new Frame("group", last.C with { Factors = seed.At(1 / f) }));
            double mag = Error(observed, saved.Select(v => v * f).ToArray());
            PathData.Add($"{last.C.Rank},{x.Name},{Mass(x)},{Norm(observed)},{min},{f},{1 / f},{Error(observed, saved)},{mag},{Error(observed, constructed)}");
        }
    }
}
