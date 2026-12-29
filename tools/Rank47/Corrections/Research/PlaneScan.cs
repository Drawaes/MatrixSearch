namespace MatrixResearch;

// Specializing a truncated jet is a diagnostic. Only a full tensor replay
// can certify the point, with or without refitting one of the three legs.
internal sealed class PlaneScan(int prime) : FieldSearch(prime, 0, 48)
{
    private int[] Point(List<Sparse> path, int t)
    {
        int[] x = new int[2304];
        int power = 1;
        foreach (var step in path)
        {
            foreach (var (h, coefficient) in step)
            {
                int j = h % 768 / 16 * 48 + h / 768 * 16 + h % 16;
                x[j] = (x[j] + power * coefficient.Mod(field)) % p;
            }
            power = power * t % p;
        }
        return x;
    }

    private int Rank(int[] x, int[] terms) =>
        field.Pivots(terms.Select(t => x.AsSpan(48 * t, 16).ToArray()).ToArray(), 16).Length;

    public void Scan(Sparse origin, Dictionary<int, List<Sparse>> paths)
    {
        int[] reference = Point([origin], 1);
        Check(Errors(reference) == 0, "Rank-48 residue");
        foreach (int a in Axes)
        {
            int[] damaged = [.. reference];
            for (int t = 0; t < 48; t++)
                Array.Clear(damaged, t * 48 + 16 * a, 16);
            Check(SolveMode(damaged, a) && damaged.SequenceEqual(reference), "Planted refit");
        }
        List<int[]> blocks = [];
        for (int i = 0; i < 48; i++)
            for (int j = 0; j < i; j++)
                for (int k = 0; k < j; k++)
                    if (Rank(reference, [i, j, k]) == 2)
                        blocks.Add([i, j, k]);
        Check(blocks.Count == 16, "Coplanar triples");
        var pairs = (from i in Enumerable.Range(0, 16)
                     from j in Enumerable.Range(0, i)
                     select (i, j, terms: blocks[i].Concat(blocks[j]).ToArray())).ToArray();
        Check(pairs.All(pair => Rank(reference, pair.terms) == 4), "Initial plane pairs");
        int count = 0, intersections = 0, smaller = 0, hits = 0, refits = 0, repairs = 0;
        foreach (var (index, path) in paths)
        {
            if (path.Any(step => step.Values.Any(c => c.Denominator % p == 0)))
                continue;
            for (int t = 1; t < p; t++)
            {
                count++;
                int[] x = Point(path, t);
                int[] ranks = blocks.Select(block => Rank(x, block)).ToArray();
                int before = smaller;
                foreach (var (i, j, terms) in pairs)
                {
                    int r = Rank(x, terms);
                    if (r < ranks[i] + ranks[j])
                        intersections++;
                    if (r < 4)
                        smaller++;
                }
                if (Errors(x) == 0)
                    hits++;
                if (before == smaller)
                    continue;
                foreach (int a in Axes)
                {
                    int[] y = [.. x];
                    refits++;
                    if (!SolveMode(y, a))
                        continue;
                    repairs++;
                    Console.WriteLine($"Exact refit F{p}, direction {index}, t={t}, axis {a} {JsonSerializer.Serialize(y)}");
                }
            }
        }
        Console.WriteLine($"F{p} points {count}, pair tests {count * pairs.Length}, intersections {intersections}, rank<4 {smaller}, exact {hits}, refits {refits}, repairs {repairs}");
    }
}
