internal static partial class RankGpu
{
    // Look for a single simple matrix extending one pair span to
    // contain the target. A negative answer is inconclusive.
    private static bool ShiftedTruncation(int[] f, int[] error, int p, PivotPoint[]? archive = null)
    {
        static bool Simple(int[] m, int p)
        {
            int h = Array.FindIndex(m, x => x != 0);
            if (h < 0)
                return false;
            for (int j = 0; j < 256; j++)
                if ((m[h] * m[j] - m[(h & 240) + (j & 15)] * m[(j & 240) + (h & 15)]) % p != 0)
                    return false;
            return true;
        }
        for (int a = 0; a < 3; a++)
        {
            var rows = new ModularRows(256, p);
            List<int[]> basis = [];
            for (int i = 0; i < 16 && basis.Count <= 2; i++)
            {
                var m = new int[256];
                for (int j = 0; j < 256; j++)
                    m[j] = error[Index47(a, i, j)];
                if (rows.Add(m.ToArray()))
                    basis.Add(m);
            }
            if (basis.Count is 0 or > 2)
                continue;
            var probe = new int[256];
            if (basis.Count == 1)
            {
                int rank = MatrixRank47(basis[0].ToArray(), p);
                if (rank > 2)
                {
                    var pairs = Enumerable.Range(0, 47).Select(t => ProductMatrix(f, t, a, p)).ToArray();
                    var candidates = (archive ?? []).Where(x => x.P == p && x.Terms.Length == 2304)
                        .SelectMany(x => Enumerable.Range(0, 48).Select(t => ProductMatrix(x.Terms, t, a, p)));
                    if (RankSliceExtension.Extends(pairs, basis[0], p, candidates))
                        return true;
                    continue;
                }
                if (rank != 2)
                    continue;
                for (int t = 0; t < 47; t++)
                {
                    var pair = ProductMatrix(f, t, a, p);
                    for (int u = 1; u < p; u++)
                    {
                        for (int j = 0; j < 256; j++)
                            probe[j] = (basis[0][j] + u * pair[j]) % p;
                        if (Simple(probe, p))
                            return true;
                    }
                }
            }
            else
            {
                ModularRows? span = null;
                for (int u = 0; u <= p; u++)
                {
                    for (int j = 0; j < 256; j++)
                        probe[j] = u == p ? basis[1][j] : (basis[0][j] + u * basis[1][j]) % p;
                    if (!Simple(probe, p))
                        continue;
                    if (span == null)
                    {
                        span = new ModularRows(256, p);
                        for (int t = 0; t < 47; t++)
                            span.Add(ProductMatrix(f, t, a, p));
                    }
                    if (!span.Add(probe.ToArray(), false))
                        continue;
                    span.Add(probe.ToArray());
                    if (!span.Add(basis[0].ToArray(), false) && !span.Add(basis[1].ToArray(), false))
                        return true;
                    break;
                }
            }
        }
        return false;
    }
    private static void TestTruncations(int[] f, int p)
    {
        if (ShiftedTruncation(f[..2256], Formulas.Target(4), p))
            throw new Exception("False truncation on full image");
        int[] Unit(int k)
        {
            int[] x = new int[256];
            x[k] = 1;
            return x;
        }
        var sample = new[] { Unit(0), Unit(17), Unit(34) };
        var shifted = Unit(51);
        shifted[54] = shifted[0] = shifted[17] = shifted[34] = 1;
        if (!RankSliceExtension.Extends(sample, shifted, p, []))
            throw new Exception("Missed row extension");
        shifted[68] = 1;
        if (RankSliceExtension.Extends(sample, shifted, p, []))
            throw new Exception("Corrupt row extension");
        for (int a = 0; a < 3; a++)
        {
            var trial = f[..2256];
            for (int i = 0; i < 16; i++)
                trial[16 * a + i] = (trial[16 * a + i] + f[2256 + 16 * a + i]) % p;
            if (!ShiftedTruncation(trial, FieldResidual(trial, p), p))
                throw new Exception("Missed shifted deletion");
            for (int t = 1; t < 13; t++)
                for (int i = 0; i < 16; i++)
                    trial[t * 48 + 16 * a + i] = (trial[t * 48 + 16 * a + i] + f[2256 + 16 * a + i]) % p;
            var pairs = Enumerable.Range(0, 47).Select(t => ProductMatrix(trial, t, a, p)).ToArray();
            int[] missing = ProductMatrix(f, 47, a, p);
            var m = missing.ToArray();
            for (int t = 0; t < 13; t++)
                for (int j = 0; j < 256; j++)
                    m[j] = Mod(m[j] - pairs[t][j], p);
            if (!RankSliceExtension.Extends(pairs, m, p, [missing]))
                throw new Exception("Missed archived extension");
        }
    }
}
