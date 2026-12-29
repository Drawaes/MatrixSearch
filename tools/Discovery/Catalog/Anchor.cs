// Build the trace-form square of the usual seven products and identify
// orbits by equality of actual rank-one tensors, including their signs.
internal sealed partial class Group
{
    static List<int[]> Square(bool skew)
    {
        int[] i = [1, 0, 0, 1], e = [1, 0, 0, 0], f = [0, 0, 0, 1];
        int[] a = [0, 0, 1, 1], b = [0, 1, 0, -1], c = [-1, 0, 1, 0], d = [1, 1, 0, 0];
        int[][][] terms = [[i, i, i], [a, e, b], [e, b, a], [b, a, e], [f, c, d], [d, f, c], [c, d, f]];
        List<int[]> square = [];
        foreach (var u in terms)
            foreach (var v in terms)
            {
                int[] w = new int[48];
                for (int l = 0; l < 3; l++)
                    for (int p = 0; p < 4; p++)
                        for (int q = 0; q < 4; q++)
                        {
                            int s = skew && (p == 3 ^ q == 3) ? -1 : 1;
                            w[16 * l + 4 * p + q] = s * u[l][2 * (p / 2) + q / 2] * v[l][2 * (p % 2) + q % 2];
                        }
                square.Add(w);
            }
        if (Fit.Verify(square.SelectMany(x => x).Select(x => (double)x).ToArray()) != 0)
            throw new Exception("Strassen square");
        return square;
    }

    internal List<(Orbit Type, double[] X)> Anchor()
    {
        var square = Square(Name.StartsWith("Skew", StringComparison.Ordinal));
        var pool = square.Select(Tensor).ToList();
        var orbits = new List<(Orbit, double[])>();
        while (pool.Count > 0)
        {
            var v = square[0];
            var images = actions.Select(m => Apply(m, v)).ToList();
            var distinct = new List<long[]>();
            foreach (var w in images)
            {
                var p = Tensor(w);
                if (distinct.Any(q => p.SequenceEqual(q)))
                    continue;
                distinct.Add(p);
                int k = pool.FindIndex(q => q.SequenceEqual(p));
                if (k < 0)
                    throw new Exception($"Anchor action {Name}");
                pool.RemoveAt(k);
                square.RemoveAt(k);
            }
            bool found = false;
            foreach (var type in Types.Where(o => o.Size == distinct.Count))
            {
                foreach (var w in images)
                {
                    var projected = Apply(type.Sum, w);
                    if (!w.Select(t => t * (Order / type.Size)).SequenceEqual(projected))
                        continue;
                    var data = type.Reps.SelectMany(j => Apply(actions[j], w)).ToArray();
                    var x = Bases[type.Id].Select(col => col.Sum(z => z.W * data[z.I])).ToArray();
                    orbits.Add((type, x));
                    found = true;
                    break;
                }
                if (found)
                    break;
            }
            if (!found)
                throw new Exception("Anchor sector");
        }
        return orbits;
    }
}
