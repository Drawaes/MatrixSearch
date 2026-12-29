using System.Diagnostics;

partial class Search
{
    static int[] E(int i) => Unit(16, i);
    int[] V(params int[] a) => [.. a.Select(M), .. new int[16 - a.Length]];
    void BoxControl(int k)
    {
        int[][] s = [E(0), E(1), E(2), V(1, 1), V(1, 0, 1), V(0, 1, 1)];
        if (k == 5)
            s = Range(5).Select(t => V(1, t, t * t)).ToArray();
        if (k == 3)
            s = [E(0), E(1), V(1, 1)];
        var x = Range(k).Select(i => new Term(E(i), s[i], s[i])).ToArray();
        if (k == 4)
            x = [new(E(0),E(0),E(0)),new(E(1),E(1),E(1)),
            new(E(2),V(1,1),E(2)),new(E(3),V(1,2),V(1,1,1))];
        var rng = new Random(420 + k);
        int[] RandomVec() => Range(16).Select(i => rng.Next(p)).ToArray();
        x = [.. x, .. Range(47 - k).Select(_ => new Term(RandomVec(), RandomVec(), RandomVec()))];
        Require(Rank(x.Select(Pair), 256) == 47);
        var eval = Evaluate(x);
        int[][] target = eval.Select(t => t.ToArray()).ToArray();
        target[0][255] = M(target[0][255] + 1);
        Require(Project(x, target).span.Length == 48);
        var sw = Stopwatch.StartNew();
        var ids = Boxes(x).Single(a => a.SequenceEqual(Range(k)));
        double boxMs = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        var alts = Alternatives(x, ids).ToArray();
        double scanMs = sw.Elapsed.TotalMilliseconds;
        Require(alts.Length > 0);
        int full = 0, max = 0;
        sw.Restart();
        foreach (var alt in alts)
        {
            var y = Rewrite(x, ids, alt, eval);
            int changed = ids.Count(i => !y[i].A.SequenceEqual(x[i].A) || !Pair(y[i]).SequenceEqual(Pair(x[i])));
            if (changed == k)
                full++;
            max = Math.Max(max, changed);
        }
        var z = Rewrite(x, ids, alts[0], eval);
        Require(Project(z, target).span.Length == 48);
        Log("box-control", new { k, boxMs, scanMs, alternatives = alts.Length, full, max, verifyMs = sw.Elapsed.TotalMilliseconds });
    }

    // Three retained signed B columns with determinant -3 share C=e15.
    // Their A numerators at coordinate 11 are 1,-1,1. The resulting
    // integral slice is e13 x e15 and is absent from their F3 span.
    void CircuitControls()
    {
        var sw = Stopwatch.StartNew();
        int positives = 0, negatives = 0, thirds = 0, blocked = 0;
        for (int seed = 0; seed < 10; seed++)
        {
            var rng = new Random(1000 + seed);
            int k = 2 + seed % 2;
            var truePairs = new List<Term> { new(E(0), E(0), E(0)), new(E(1), E(1), E(1)) };
            if (k == 3)
                truePairs.Add(new(E(2), V(1, 1), V(1, 1)));
            var cells = Range(81).OrderBy(_ => rng.Next()).Take(44 - k);
            foreach (int q in cells)
            {
                int[] a = new int[16];
                for (int j = 3; j < 11; j++)
                    a[j] = M(rng.Next(-1, 2));
                a[3] = 1;
                truePairs.Add(new(a, E(3 + q / 9), E(3 + q % 9)));
            }
            var t = Evaluate(truePairs.ToArray());
            t[11][16 * 13 + 15] = 1;
            Term[] bad = k == 2 ? [new(E(0), V(1, 1), E(0)), new(E(1), E(1), V(-1, 1))] :
                [new(E(0), E(0), E(1)), new(E(1), E(1), E(0)), new(E(2), V(1, 1), E(1))];
            int[] Tail(int a, int b, int c) => [.. new int[12], a, M(b), c, 0];
            Term[] x = [..bad,..truePairs.Skip(k),new(E(11),Tail(1,1,0),E(15)),
                new(E(11),Tail(1,-1,1),E(15)),new(E(11),Tail(0,1,1),E(15))];
            var (span, c) = Project(x, t);
            Require(span.Length == 48);
            var ids = Circuits(c).Single(v => v.SequenceEqual(Range(k)));
            var (_, y) = End(x, t, ids, 2);
            if (y == null)
                throw new InvalidDataException("control missed");
            positives++;
            if (p == 101)
            {
                // Recover A over thirds and verify the integral identity 3T,
                // independently of the modular linear solver.
                int Center(int a) => a > 50 ? a - 101 : a;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 256; j++)
                    {
                        int value = y.Sum(v => Center(M(3 * v.A[i])) * Center(v.B[j / 16]) * Center(v.C[j % 16]));
                        Require(value == 3 * Center(t[i][j]));
                    }
                thirds++;
                var f = new Search(3);
                int[] Convert3(int[] v) => v.Select(a => f.M(Center(a))).ToArray();
                var fixedPairs = y.Select(v => new Term(v.A, Convert3(v.B), Convert3(v.C))).Select(f.Pair).ToArray();
                Require(f.Rank(fixedPairs, 256) == 46 && f.Rank(fixedPairs.Append(t[11]), 256) == 47);
                blocked++;
            }
            // Couple an isolated additional coordinate to the unsupported slice.
            t[0][254] = 1;
            t[k - 1][254] = k == 2 ? p - 1 : 1;
            var (neg, nc) = Project(x, t);
            Require(neg.Length == 48 && Circuits(nc).Any(a => a.SequenceEqual(ids)));
            Require(!End(x, t, ids, 2).result.Hit);
            negatives++;
        }
        Log("circuits-control", new { positives, negatives, thirds, blocked, ms = sw.Elapsed.TotalMilliseconds });
    }
}
partial class Search
{
    void CycleControl()
    {
        var rng = new Random(4703);
        int[] Draw() => Range(16).Select(i => rng.Next(p)).ToArray();
        var x = Range(47).Select(i => new Term(Draw(), Draw(), Draw())).ToArray();
        for (int a = 0; a < 3; a++, x = Turn(x))
        {
            int[][] points = [E(2 * a), E(2 * a + 1), E(2 * a)];
            points[2][2 * a + 1] = 1;
            for (int j = 0; j < 3; j++)
                x[a * 3 + j] = new(Draw(), points[j], points[j]);
        }
        var start = x;
        var delta = new Term(E(15), E(15), E(15));
        var defects = new int[3];
        for (int a = 0; a < 3; a++, x = Turn(x), delta = delta.Turn())
        {
            var eval = Evaluate(x);
            var target = Evaluate([.. x, delta]);
            var ids = Boxes(x).First(k => k.SequenceEqual(Enumerable.Range(3 * a, 3)));
            var v = Alternatives(x, ids).First();
            defects[a] = Project(x, target).span.Length - 47;
            x = Rewrite(x, ids, v, eval);
            Require(defects[a] == 1 && Project(x, target).span.Length == 48);
        }
        Require(Diff(Evaluate(x), Evaluate(start)) == 0);
        int changed = Range(47).Count(i => !Outer(start[i].A, Pair(start[i])).SequenceEqual(Outer(x[i].A, Pair(x[i]))));
        Require(changed == 9);
        Log("cycle", new { changed, defects });
    }
}
