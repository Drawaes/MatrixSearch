internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public long JointSystems { get; set; }
        public long JointConflicts { get; set; }
        public long JointConsistent { get; set; }
        public long JointAssignments { get; set; }
        public long JointExact { get; set; }
        public int JointWidth { get; set; }
    }

    // Choose one complete vector per term. A mixed orientation couples
    // changes in all three legs across terms while preserving linearity.
    private static int[] JointAxes(int[] f, int[] r, int phase)
    {
        int[] axes = new int[f.Length / Width];
        for (int t = 0; t < axes.Length; t++)
        {
            int best = int.MinValue;
            for (int j = 0; j < 3; j++)
            {
                int leg = (phase + t + j) % 3, a = t * Width + (leg + 1) % 3 * 16, b = t * Width + (leg + 2) % 3 * 16;
                int merit = 0;
                for (int u = 0; u < 16; u++)
                    for (int v = 0; v < 16; v++)
                    {
                        int w = f[a + u] * f[b + v];
                        if (w == 0)
                            continue;
                        for (int k = 0; k < 16; k++)
                        {
                            int cell = SliceIndex(leg, k, u, v);
                            if (r[cell] != 0)
                                merit += CellWeight(cell) * (r[cell] % w == 0 ? 4 : 1);
                        }
                    }
                if (merit > best)
                {
                    best = merit;
                    axes[t] = leg;
                }
            }
        }
        return axes;
    }

    private readonly record struct GridEntry(int Id, int Weight);

    // Reduce the complete linear system, including zero-residual equations,
    // over a prime larger than the coefficient range. Test the integer lifts
    // against the original tensor. Only a contradiction excludes this layout.
    private static int[]? JointGrid(int[] f, int d, int[] r, int[] axes, Progress h)
    {
        int rank = axes.Length, n = rank * 16;
        h.JointSystems++;
        h.JointWidth = Math.Max(h.JointWidth, n);
        List<GridEntry>?[] rows = new List<GridEntry>?[4096];
        int[] sites = new int[n];
        for (int t = 0; t < rank; t++)
        {
            int leg = axes[t], a = t * Width + (leg + 1) % 3 * 16, b = t * Width + (leg + 2) % 3 * 16;
            for (int k = 0; k < 16; k++)
                sites[k * rank + t] = t * Width + leg * 16 + k;
            for (int u = 0; u < 16; u++)
                for (int v = 0; v < 16; v++)
                {
                    int w = f[a + u] * f[b + v];
                    if (w == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        (rows[SliceIndex(leg, k, u, v)] ??= []).Add(new(k * rank + t, w));
                }
        }
        for (int i = 0; i < 4096; i++)
            if (r[i] != 0 && rows[i] == null)
            {
                h.CoverageMisses++;
                h.JointConflicts++;
                return null;
            }
        h.CoverageHits++;
        GridEntry[]?[] pivots = new GridEntry[n][];
        int[] line = new int[n + 1];
        foreach (int i in Enumerable.Range(0, 4096).Where(i => rows[i] != null).OrderBy(i => rows[i]!.Count))
        {
            Array.Clear(line);
            int first = n;
            foreach (var (id, w) in rows[i]!)
            {
                line[id] = w;
                first = Math.Min(first, id);
            }
            line[n] = r[i] % Prime;
            for (; first < n; first++)
            {
                long v = line[first];
                if (v == 0)
                    continue;
                if (pivots[first] is { } entries)
                {
                    foreach (var (j, w) in entries)
                        line[j] = (int)((line[j] - v * w) % Prime);
                    continue;
                }
                long inv = Inverse((int)v);
                List<GridEntry> nz = [];
                for (int j = first + 1; j <= n; j++)
                    if (line[j] != 0)
                        nz.Add(new(j, (int)(line[j] * inv % Prime)));
                pivots[first] = nz.ToArray();
                break;
            }
            if (first == n && line[n] != 0)
            {
                h.JointConflicts++;
                return null;
            }
        }
        h.JointConsistent++;
        int[] free = Enumerable.Range(0, n).Where(j => pivots[j] == null).ToArray();
        for (int attempt = 0; attempt <= Math.Min(32, free.Length * 2); attempt++)
        {
            h.JointAssignments++;
            Array.Clear(line);
            if (attempt > 0)
                line[free[(attempt - 1) / 2]] = attempt % 2 == 1 ? 1 : -1;
            bool valid = true;
            for (int i = n - 1; i >= 0; i--)
            {
                if (pivots[i] is { } entries)
                {
                    long x = 0;
                    foreach (var (j, w) in entries)
                        x += j == n ? w : -(long)line[j] * w;
                    int v = Mod(x, Prime);
                    line[i] = v > Prime / 2 ? v - Prime : v;
                }
                if (Math.Abs(f[sites[i]] + line[i]) > GridLimit(sites[i], d))
                {
                    valid = false;
                    break;
                }
            }
            if (!valid)
                continue;
            var trial = (int[])f.Clone();
            for (int i = 0; i < n; i++)
                trial[sites[i]] += line[i];
            if (VerifiedGrid(trial, d) is { } exact)
            {
                h.JointExact++;
                return exact;
            }
        }
        return null;
    }
}
