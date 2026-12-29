

partial class Search
{
    // Linear combinations of independent matrices that vanish after a linear map.
    // Use row operations on full matrices in tandem with the constraints.
    int[][] Kernel(int[][] matrices, Func<int[], int[]> map)
    {
        if (matrices.Length == 0)
            return [];
        var b = new Basis(this, 256);
        var result = new List<int[]>();
        foreach (var v in matrices)
        {
            int[] row = [.. map(v), .. v];
            if (!b.Add(row))
                result.Add(row[256..]);
        }
        return result.ToArray();
    }
    // Test membership of y tensor z via the quotient by <y> on the left.
    // The kernel is a basis of all such products at this fixed y.
    int[][] Fiber(int[][] m, int[] y)
    {
        int a = Array.FindIndex(y, t => t != 0);
        int[] u = y[a] == 1 ? y : Norm(y);
        return Kernel(m, v =>
        {
            var w = (int[])v.Clone();
            for (int i = 0; i < 16; i++)
                if (u[i] != 0)
                    for (int j = 0; j < 16; j++)
                        w[i * 16 + j] = M(v[i * 16 + j] - u[i] * v[a * 16 + j]);
            return w;
        });
    }
    IEnumerable<int[]> Projective(int n)
    {
        for (int a = n - 1; a >= 0; a--)
        {
            var v = Unit(n, a);
            while (true)
            {
                yield return v;
                int j = n - 1;
                while (j > a && ++v[j] == p)
                    v[j--] = 0;
                if (j == a)
                    break;
            }
        }
    }
    int[] Combine(int[][] rows, int[] coeff)
    {
        var v = new int[rows[0].Length];
        for (int i = 0; i < rows.Length; i++)
            if (coeff[i] != 0)
                Sub(v, rows[i], -coeff[i]);
        return v;
    }

    // Return all non-anchor projective rank-one matrices in the box.
    IEnumerable<int[]> Alternatives(Term[] x, int[] ids)
    {
        int[][] m = ids.Select(i => Pair(x[i])).ToArray();
        var b = new Basis(this, 16);
        foreach (int i in ids)
            b.Add([.. x[i].B]);
        var lines = m.Select(Line).ToHashSet();
        var rows = b.Rows.ToArray();
        foreach (var v in Projective(rows.Length))
        {
            var y = Combine(rows, v);
            var ker = Fiber(m, y);
            foreach (var q in Projective(ker.Length))
            {
                var pair = Combine(ker, q);
                if (!lines.Add(Line(pair)))
                    continue;
                Require(Rank(pair.Chunk(16), 16) == 1);
                yield return pair;
            }
        }
    }
    // Single basis exchange. Change A by the inverse basis transformation.
    Term[] Rewrite(Term[] x, int[] ids, int[] pair, int[][] eval)
    {
        int[] v = Coords(Tagged(ids.Select(i => Pair(x[i])).ToArray()), pair);
        int k = Array.FindIndex(v, t => t != 0);
        var y = (Term[])x.Clone();
        int[] a = Scale(x[ids[k]].A, Inv(v[k]));
        y[ids[k]] = Factor(pair, a);
        for (int j = 0; j < ids.Length; j++)
            if (j != k && v[j] != 0)
            {
                int i = ids[j];
                int[] t = [.. x[i].A];
                Sub(t, a, v[j]);
                y[i] = x[i] with { A = t };
            }
        Require(Diff(Evaluate(y), eval) == 0);
        Require(Rank(y.Select(Pair), 256) == x.Length);
        return y;
    }

    record Closure(int[] K, int Need, long Directions, long Tested, int Fibers, int Gained, bool Hit);
    // S is the retained span, V = S + target. Quotient greedy is exact
    // when d=1 and K is a minimal circuit, since dim V/S = |K|.
    (Closure result, Term[]? solved) End(Term[] x, int[][] target, int[] k, int weight, int[][]? catalog = null)
    {
        var keep = Range(x.Length).Except(k).Select(i => Pair(x[i])).ToList();
        var space = new Basis(this, 256);
        var chosen = new Basis(this, 256);
        foreach (var v in keep)
        { Require(space.Add([.. v])); Require(chosen.Add([.. v])); }
        foreach (var v in target)
            space.Add([.. v]);
        int need = space.Rank - keep.Count;
        Require(need == k.Length);
        int start = keep.Count, fibers = 0;
        long total = 0, tried = 0;
        void Add(int[] v)
        {
            Require(Rank(v.Chunk(16), 16) == 1 && Zero(space.Reduce([.. v])));
            if (chosen.Add([.. v]))
                keep.Add(v);
        }
        if (catalog != null)
        {
            foreach (var v in catalog)
                if (Zero(space.Reduce([.. v])))
                { fibers++; Add(v); }
        }
        else
        {
            // A matrix supported on S has zero coefficients at pivots outside S
            // in a reduced basis. Eliminate remaining entries outside S first.
            for (int i = space.Rank - 1; i >= 0; i--)
                for (int j = 0; j < i; j++)
                {
                    int v = space.Rows[j][space.Piv[i]];
                    if (v != 0)
                        Sub(space.Rows[j], space.Rows[i], v);
                }
            for (int w = 1; w <= weight; w++)
                foreach (ulong mask in Choose(65535, w))
                {
                    long count = 1;
                    for (int z = 1; z < w; z++)
                        count *= p - 1;
                    total += count;
                    var support = Bits(mask).ToArray();
                    var possible = Range(space.Rank).Where(i => (mask >> (space.Piv[i] / 16) & 1) != 0)
                        .Select(i => space.Rows[i]).ToArray();
                    var small = Kernel(possible, v =>
                    {
                        int[] q = [.. v];
                        foreach (int i in support)
                            Array.Clear(q, 16 * i, 16);
                        return q;
                    });
                    if (small.Length == 0 || support.Any(i => small.All(v => v.AsSpan(i * 16, 16).IndexOfAnyExcept(0) < 0)))
                        continue;
                    if (small.Length == 1)
                    {
                        int[] v = small[0];
                        if (support.All(i => v.AsSpan(16 * i, 16).IndexOfAnyExcept(0) >= 0) && Rank(v.Chunk(16), 16) == 1)
                        {
                            fibers++;
                            Add(v);
                        }
                        continue;
                    }
                    if (small.Length <= 2 && count > p + 1)
                    {
                        // Enumerate the smaller projective coefficient space instead.
                        var lines = new HashSet<string>();
                        foreach (var cf in Projective(small.Length))
                        {
                            var v = Combine(small, cf);
                            if (support.Any(i => v.AsSpan(16 * i, 16).IndexOfAnyExcept(0) < 0))
                                continue;
                            if (Rank(v.Chunk(16), 16) != 1)
                                continue;
                            lines.Add(Line(Factor(v, []).B));
                            Add(v);
                        }
                        fibers += lines.Count;
                        continue;
                    }
                    // Impose one row ratio at a time and prune zero fibers.
                    if (count > 1000)
                    {
                        void Extend(int[][] rows, int depth)
                        {
                            if (depth == support.Length)
                            {
                                fibers++;
                                foreach (var v in rows)
                                    Add(v);
                                return;
                            }
                            int anchor = support[0] * 16, r = support[depth] * 16;
                            for (int ratio = 1; ratio < p; ratio++)
                            {
                                if (depth + 1 == support.Length)
                                    tried++;
                                var next = Kernel(rows, v =>
                                {
                                    int[] w = new int[256];
                                    for (int j = 0; j < 16; j++)
                                        w[j] = M(v[r + j] - ratio * v[anchor + j]);
                                    return w;
                                });
                                if (next.Any(v => v.AsSpan(anchor, 16).IndexOfAnyExcept(0) >= 0))
                                    Extend(next, depth + 1);
                            }
                        }
                        Extend(small, 1);
                        continue;
                    }
                    var y = Unit(16, support[0]);
                    for (long t = 0; t < count; t++)
                    {
                        long code = t;
                        for (int j = 1; j < w; j++)
                        { y[support[j]] = 1 + (int)(code % (p - 1)); code /= p - 1; }
                        tried++;
                        var ker = Fiber(small, y);
                        if (ker.Length > 0)
                            fibers++;
                        foreach (var v in ker)
                            Add(v);
                    }
                }
        }
        int gained = keep.Count - start;
        var result = new Closure(k, need, total, tried, fibers, gained, gained == need);
        return (result, result.Hit ? Solve(keep.ToArray(), target) : null);
    }
}

