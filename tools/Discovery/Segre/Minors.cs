using System.Diagnostics;
using System.Numerics;

partial class Search
{
    static int[] Unit(int n, int i) { var x = new int[n]; x[i] = 1; return x; }
    // Rows contain the original basis labels with the same operations applied.
    Basis Tagged(int[][] m)
    {
        var b = new Basis(this, 256);
        for (int i = 0; i < m.Length; i++)
            Require(b.Add([.. m[i], .. Unit(m.Length, i)]));
        return b;
    }
    int[] Coords(Basis b, int[] x)
    {
        var v = b.Reduce([.. x, .. new int[b.Rank]]);
        Require(!v.Take(256).Any(a => a != 0));
        return Scale(v[256..], -1);
    }
    (int[][] span, int[][] coeff) Project(Term[] x, int[][] target)
    {
        var span = x.Select(Pair).ToList();
        var b = Tagged(span.ToArray());
        foreach (var y in target)
        {
            if (b.Add([.. y, .. new int[x.Length]]))
                span.Add(y);
        }
        var full = Tagged(span.ToArray());
        return (span.ToArray(), target.Select(t => Coords(full, t)).ToArray());
    }
    Term[] Solve(int[][] pairs, int[][] target)
    {
        var b = Tagged(pairs);
        var c = target.Select(t => Coords(b, t)).ToArray();
        var x = Range(pairs.Length).Select(i => Factor(pairs[i], c.Select(r => r[i]).ToArray())).ToArray();
        Require(Diff(Evaluate(x), target) == 0);
        return x;
    }
    Term Factor(int[] v, int[] a)
    {
        int i = Array.FindIndex(v, u => u != 0);
        var t = new Term(a, Scale(Range(16).Select(j => v[16 * j + i % 16]).ToArray(), Inv(v[i])), v[(i / 16 * 16)..(i / 16 * 16 + 16)]);
        Require(Pair(t).SequenceEqual(v));
        return t;
    }
    static IEnumerable<(int, int)> Pairs(int n)
    {
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                yield return (i, j);
    }

    // Each 2x2 minor is linear in mixed monomials and squares of non-product generators.
    // Lazy reduction is safe for <=1176 pivots and p<=101.
    int MinorRank(int[][] m, bool extra, out int[]? last)
    {
        int n = m.Length;
        var terms = Pairs(n).ToList();
        if (extra)
            terms.Add((n - 1, n - 1));
        var ij = terms.ToArray();
        int w = ij.Length, step = Vector<int>.Count, size = (w + step - 1) / step * step;
        var piv = new int[w][];
        int rank = 0;
        last = null;
        var row = new int[size];
        foreach (var (i, j) in Pairs(16))
            foreach (var (a, b) in Pairs(16))
            {
                int ia = 16 * i + a, ib = 16 * i + b, ja = 16 * j + a, jb = 16 * j + b;
                for (int k = 0; k < w; k++)
                {
                    var (l, r) = ij[k];
                    var x = m[l];
                    var y = m[r];
                    row[k] = x[ia] * y[jb] - x[ib] * y[ja] + (l == r ? 0 : y[ia] * x[jb] - y[ib] * x[ja]);
                }
                for (int k = 0; k < w; k++)
                {
                    int v = M(row[k]);
                    if (v == 0)
                        continue;
                    if (piv[k] is not { } u)
                    {
                        var h = piv[k] = new int[size];
                        int z = Inv(v);
                        for (int q = k; q < w; q++)
                            h[q] = M(row[q] * z);
                        rank++;
                        break;
                    }
                    var f = new Vector<int>(v);
                    for (int q = k / step * step; q < size; q += step)
                        (new Vector<int>(row, q) - new Vector<int>(u, q) * f).CopyTo(row, q);
                }
                if (rank == w)
                    return rank;
                if (extra && rank == w - 1 && piv[^1] == null)
                {
                    int[] sol = Unit(w, w - 1);
                    for (int k = w - 2; k >= 0; k--)
                    {
                        int sum = 0;
                        for (int q = k + 1; q < w; q++)
                            sum += piv[k][q] * sol[q];
                        sol[k] = M(-sum);
                    }
                    var c = sol.Where((v, k) => ij[k].Item2 == n - 1).ToArray();
                    if (Range(w).All(k => M(c[ij[k].Item1] * c[ij[k].Item2]) == sol[k]))
                    {
                        var v = new int[256];
                        for (int k = 0; k < n; k++)
                            Sub(v, m[k], -c[k]);
                        if (Rank(v.Chunk(16), 16) == 1)
                        { last = v; return rank; }
                    }
                }
            }
        if (p == 2 && !extra && rank == w - 1)
        {
            // In F2 the sole nonzero vector in the kernel must be exactly
            // the edge set of a clique on the nonzero generator coefficients.
            var sol = Unit(w, Array.FindIndex(piv, v => v == null));
            for (int k = w - 1; k >= 0; k--)
                if (piv[k] != null)
                    for (int j = k + 1; j < w; j++)
                        sol[k] ^= piv[k][j] & sol[j];
            var c = new int[n];
            for (int k = 0; k < w; k++)
                if (sol[k] != 0)
                    c[ij[k].Item1] = c[ij[k].Item2] = 1;
            bool clique = Range(w).All(k => (c[ij[k].Item1] & c[ij[k].Item2]) == sol[k]);
            Log("binary-null", new { edges = sol.Sum(), vertices = c.Sum(), clique });
            if (clique)
            {
                last = Combine(m, c);
                Require(Rank(last.Chunk(16), 16) == 1);
            }
        }
        return rank;
    }
    Term[] Classify(Term[] x)
    {
        var (m, c) = Project(x, Target());
        var sw = Stopwatch.StartNew();
        int rank = MinorRank(m, true, out var last);
        Console.WriteLine($"minor rank={rank} last={last != null} ms={sw.Elapsed.TotalMilliseconds:F2}");
        if (last == null || rank != 1128)
            throw new InvalidDataException();
        m[^1] = last;
        var y = Solve(m, Target());
        Console.WriteLine($"missing={string.Join('/', new[] { y[^1].A, y[^1].B, y[^1].C }.Select(Line))}");
        Match(y);
        return y;
    }
}
