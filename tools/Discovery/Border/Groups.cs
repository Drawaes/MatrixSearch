using static System.Math;

static partial class Audit
{
    // Share two leading legs in each group. A zero sum on the remaining
    // leg cancels the entire simple pole. At t=1 each original term returns.
    static (Arc Arc, string Groups) Cluster(Frame x, double threshold, bool single)
    {
        int r = x.C.Rank;
        var unused = Indices(r).ToHashSet();
        var start = new double[r * 48];
        var slope = new double[r * 48];
        List<string> groups = [];
        while (unused.Count >= 3)
        {
            int[] best = [];
            double score = 0;
            int free = 0;
            foreach (int i in unused)
                for (int leg = 0; leg < 3; leg++)
                {
                    int[] ids = unused.Where(j => Abs(Cos(x.F, i, x.F, j, (leg + 1) % 3) *
                        Cos(x.F, i, x.F, j, (leg + 2) % 3)) >= threshold).ToArray();
                    if (ids.Length < 3)
                        continue;
                    double w = ids.Sum(j => x.Norms[j]);
                    if (w > score)
                    {
                        best = ids;
                        score = w;
                        free = leg;
                    }
                }
            if (best.Length == 0)
                break;
            groups.Add($"{free}({string.Join(' ', best)})");
            unused.ExceptWith(best);
            var gauged = x.F.ToArray();
            for (int leg = 0; leg < 3; leg++)
            {
                if (leg == free)
                    continue;
                var center = new double[16];
                foreach (int j in best)
                {
                    int b = 48 * j + 16 * leg;
                    double scale = Sign(Cos(x.F, best[0], x.F, j, leg)) / Norm(x.F[b..(b + 16)]);
                    for (int k = 0; k < 16; k++)
                    {
                        gauged[b + k] *= scale;
                        gauged[48 * j + 16 * free + k] /= scale;
                        center[k] += gauged[b + k] / best.Length;
                    }
                }
                foreach (int j in best)
                    center.CopyTo(start, 48 * j + 16 * leg);
            }
            for (int k = 0; k < 16; k++)
            {
                int off = 16 * free + k;
                double mean = best.Average(j => gauged[48 * j + off]);
                long sum = 0;
                foreach (int j in best)
                {
                    int index = 48 * j + off;
                    long q = j == best[^1] ? -sum : checked((long)Round(ScaleB(gauged[index] - mean, 32)));
                    sum = checked(sum + q);
                    Check(Abs(q) < (1L << 53), "dyadic range");
                    start[index] = ScaleB(q, -32);
                }
                Check(sum == 0, "group pole");
            }
            foreach (int j in best)
                for (int k = 48 * j; k < 48 * j + 48; k++)
                    slope[k] = gauged[k] - start[k];
            if (single)
                break;
        }
        foreach (int i in unused)
        {
            Array.Copy(x.F, 48 * i, slope, 48 * i, 16);
            Array.Copy(x.F, 48 * i + 16, start, 48 * i + 16, 32);
        }
        return (new(1, [start, slope]), string.Join('|', groups));
    }
}
