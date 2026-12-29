using System.Numerics;

namespace MatrixResearch;

public sealed partial class Deformations
{
    private sealed record AffineCurve(int Fixed, int Index, int[] Den, int[][][][] Num);

    private static (int[][][] Base, AffineCurve[] Curves, AffineCurve[] MovingCurves) ReadAffine()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("src/RankAffine.json"));
        var root = doc.RootElement;
        var baseArr = root.GetProperty("Base").Deserialize<int[][][]>()!;
        static AffineCurve Parse(JsonElement e) => new(
            e.TryGetProperty("Fixed", out var f) ? f.GetInt32() : 0,
            e.GetProperty("Index").GetInt32(),
            e.GetProperty("Den").Deserialize<int[]>()!,
            e.GetProperty("Num").Deserialize<int[][][][]>()!);
        var curves = root.GetProperty("Curves").EnumerateArray().Select(Parse).ToArray();
        var moving = root.GetProperty("MovingCurves").EnumerateArray().Select(Parse).ToArray();
        return (baseArr, curves, moving);
    }

    private List<int[]> CoplanarTriples()
    {
        List<int[]> blocks = [];
        for (int i = 0; i < 48; i++)
            for (int j = i + 1; j < 48; j++)
                for (int k = j + 1; k < 48; k++)
                {
                    Elimination e = new();
                    foreach (int t in new[] { i, j, k })
                    {
                        Sparse row = [];
                        for (int h = 0; h < 16; h++)
                            row.Increment(h, origin.GetValueOrDefault(16 * t + h));
                        e.Insert(row);
                    }
                    if (e.Rank == 2)
                        blocks.Add([i, j, k]);
                }
        Check(blocks.Count == 16 && blocks.SelectMany(b => b).Distinct().Count() == 48, "Expected 16 disjoint U-triples");
        return blocks;
    }

    private Sparse CoplanarityDifferential(Sparse d, List<int[]> blocks)
    {
        Sparse outVec = [];
        for (int q = 0; q < blocks.Count; q++)
        {
            int i = blocks[q][0], j = blocks[q][1], k = blocks[q][2];
            int c0 = -1, c1 = -1;
            Rational det = default;
            for (int a = 0; a < 16 && det.IsZero; a++)
                for (int b = a + 1; b < 16 && det.IsZero; b++)
                {
                    var dTest = origin.GetValueOrDefault(16 * i + a) * origin.GetValueOrDefault(16 * j + b) -
                                origin.GetValueOrDefault(16 * i + b) * origin.GetValueOrDefault(16 * j + a);
                    if (!dTest.IsZero)
                    { c0 = a; c1 = b; det = dTest; }
                }
            Check(!det.IsZero, "Degenerate U-triple basis");
            var ui0 = origin.GetValueOrDefault(16 * i + c0);
            var ui1 = origin.GetValueOrDefault(16 * i + c1);
            var uj0 = origin.GetValueOrDefault(16 * j + c0);
            var uj1 = origin.GetValueOrDefault(16 * j + c1);
            var uk0 = origin.GetValueOrDefault(16 * k + c0);
            var uk1 = origin.GetValueOrDefault(16 * k + c1);
            var alpha = (uk0 * uj1 - uk1 * uj0) / det;
            var beta = (ui0 * uk1 - ui1 * uk0) / det;
            Rational[] comb = new Rational[16];
            for (int h = 0; h < 16; h++)
            {
                Check(origin.GetValueOrDefault(16 * k + h) ==
                    alpha * origin.GetValueOrDefault(16 * i + h) + beta * origin.GetValueOrDefault(16 * j + h),
                    "U-triple relation");
                comb[h] = d.GetValueOrDefault(16 * k + h) -
                          alpha * d.GetValueOrDefault(16 * i + h) -
                          beta * d.GetValueOrDefault(16 * j + h);
            }
            var lamI = (comb[c0] * uj1 - comb[c1] * uj0) / det;
            var lamJ = (ui0 * comb[c1] - ui1 * comb[c0]) / det;
            for (int h = 0; h < 16; h++)
                outVec.Increment(16 * q + h,
                    comb[h] - lamI * origin.GetValueOrDefault(16 * i + h) - lamJ * origin.GetValueOrDefault(16 * j + h));
        }
        return outVec;
    }

    /// <summary>Certifies exported tangent coverage, pinned straight-line exclusion, the U-coplanarity-breaking kernel and the 32-product sub-tensor modulus.</summary>
    public void Span()
    {
        var (_, curves, moving) = ReadAffine();
        var allPaths = curves.Concat(moving).ToArray();
        var pathTangents = new List<(int Fixed, int Index, Sparse Row)>();
        foreach (var path in allPaths)
        {
            int q = path.Den[0], r = path.Den[1];
            var a = path.Num[0];
            var b = path.Num[1];
            Sparse row = [];
            int slot = 0;
            foreach (int m in axes.Where(ax => ax != path.Fixed))
            {
                for (int t = 0; t < 48; t++)
                    for (int h = 0; h < 16; h++)
                    {
                        Check(a[slot][t][h] == q * origin.GetValueOrDefault(768 * m + 16 * t + h), "Curve origin mismatch");
                        var val = q * (Rational)b[slot][t][h] - r * (Rational)a[slot][t][h];
                        row.Increment(768 * m + 16 * t + h, val);
                    }
                slot++;
            }
            Sparse jacCheck = [];
            foreach (var (col, coeff) in row)
                jacCheck.Accumulate(jacobian[col], coeff);
            Check(jacCheck.Count == 0, "Curve tangent left Jacobian kernel");
            pathTangents.Add((path.Fixed, path.Index, row));
        }

        static int Dim(IEnumerable<Sparse> rows)
        {
            Elimination e = new();
            foreach (var r in rows)
                e.Insert(r);
            return e.Rank;
        }
        static IEnumerable<Sparse> ProjectedU(IEnumerable<Sparse> rows) =>
            rows.Select(r =>
            {
                Sparse p = [];
                foreach (var (k, v) in r)
                    if (k < 768)
                        p[k] = v;
                return p;
            });

        int gDim = gauges.Rank;
        int gUDim = Dim(ProjectedU(gaugeRows));
        Check(gDim == 141 && gUDim == 78, "Projected gauge dimensions");

        (int[] Axes, int Count, int Total, int Motion)[] expected =
        [
            ([0], 16, 1, 0),
            ([1], 5, 2, 2),
            ([2], 7, 2, 2),
            ([1, 2], 12, 4, 4),
            ([0, 1, 2], 28, 5, 4),
        ];
        foreach (var (set, count, totalExpected, motionExpected) in expected)
        {
            var selected = pathTangents.Where(p => set.Contains(p.Fixed)).Select(p => p.Row).ToArray();
            int total = Dim(gaugeRows.Concat(selected)) - gDim;
            int motion = Dim(ProjectedU(gaugeRows).Concat(ProjectedU(selected))) - gUDim;
            Console.WriteLine($"Fixed [{string.Join(',', set)}]: paths {selected.Length}, intrinsic {total}, U projection {motion}");
            Check(selected.Length == count && total == totalExpected && motion == motionExpected, "Tangent coverage mismatch");
        }

        ReplayMovingSpecializations(moving);

        // Certify that no nonconstant affine straight line exists in the pinned chart.
        var (_, directions) = Tangents(-1, -1, false);
        Check(directions.Count == 10, "Intrinsic dimension");
        List<(int I, int J)> pairs = [];
        Elimination quadElim = new();
        Sparse? kernel = null;
        for (int i = 0; i < directions.Count; i++)
            for (int j = i; j < directions.Count; j++)
            {
                int col = pairs.Count;
                pairs.Add((i, j));
                var q = Quadratic(directions[i], directions[j]);
                if (i != j)
                    q.Accumulate(Quadratic(directions[j], directions[i]), 1);
                if (quadElim.Insert(q, col) is { } dep)
                {
                    Check(kernel is null, "Multiple quadratic kernel vectors");
                    kernel = dep;
                }
            }
        Check(quadElim.Rank == 54 && kernel is not null, "Expected quadratic rank 54 of 55");
        var ker = kernel!;
        Elimination symRank = new();
        for (int i = 0; i < directions.Count; i++)
        {
            Sparse row = [];
            for (int k = 0; k < pairs.Count; k++)
                if (ker.TryGetValue(k, out var val))
                {
                    if (pairs[k].I == i)
                        row[pairs[k].J] = val;
                    if (pairs[k].J == i)
                        row[pairs[k].I] = val;
                }
            symRank.Insert(row);
        }
        Console.WriteLine($"Quadratic coefficient rank {quadElim.Rank}/55, symmetric kernel rank {symRank.Rank}");
        Check(symRank.Rank == 2, "Symmetric kernel rank must be 2");

        // Exact Coplanarity-Breaking Kernel Theorem: ker(Phi) == Fixed-U + Fixed-V + Fixed-W (dim 5).
        var blocks = CoplanarTriples();
        Check(pathTangents.All(p => CoplanarityDifferential(p.Row, blocks).Count == 0),
            "Exported fixed-axis curve broke U-triple coplanarity at first order");
        Elimination phi = new();
        foreach (var dir in directions)
            phi.Insert(CoplanarityDifferential(dir, blocks));
        Console.WriteLine($"First-order U-coplanarity-breaking rank {phi.Rank}/10 (kernel dim {10 - phi.Rank}, exported in kernel 28/28)");
        Check(phi.Rank == 5, "Coplanarity-breaking differential rank");

        // 32-product H32 sub-tensor theorem: Directions 0..2 freeze the entire 16-product H32 orbit.
        HashSet<int> active32 = [];
        for (int idx = 0; idx < 3; idx++)
            for (int a = 0; a < 3; a++)
                for (int t = 0; t < 48; t++)
                    if (Enumerable.Range(0, 16).Any(h => directions[idx].ContainsKey(768 * a + 16 * t + h)))
                        active32.Add(t);
        Check(active32.Count == 32, "Expected 32-term H32 orbit support");
        HashSet<int> cols32 = [];
        foreach (int a in axes)
            foreach (int t in active32)
                for (int h = 0; h < 16; h++)
                    cols32.Add(768 * a + 16 * t + h);

        // Intersect the 141-dimensional gauge space with coordinates supported purely on the 32-product orbit.
        int[] order = Enumerable.Range(0, 2304).Where(c => !cols32.Contains(c)).Concat(cols32.Order()).ToArray();
        int cut = 2304 - cols32.Count;
        int[] toPerm = new int[2304];
        for (int i = 0; i < 2304; i++)
            toPerm[order[i]] = i;
        Elimination permGauge = new();
        List<Sparse> subGauges = [];
        foreach (var g in gaugeRows)
        {
            Sparse mapped = [];
            foreach (var (k, v) in g)
                mapped[toPerm[k]] = v;
            var (rem, _) = permGauge.Reduce(mapped);
            if (rem.Count == 0)
                continue;
            int minKey = rem.Keys.Min();
            permGauge.Insert(rem);
            if (minKey >= cut)
            {
                Sparse restored = [];
                foreach (var (k, v) in rem)
                    restored[order[k]] = v;
                subGauges.Add(restored);
            }
        }
        Elimination subGaugeElim = new();
        foreach (var sg in subGauges)
            subGaugeElim.Insert(sg);
        HashSet<int> pins32 = [.. subGaugeElim.Pins];
        Elimination jac32 = new();
        foreach (int c in cols32.Order())
            if (!pins32.Contains(c))
                jac32.Insert(jacobian[c], c);
        int free32 = cols32.Count - pins32.Count - jac32.Rank;
        Console.WriteLine($"32-product H32 sub-tensor: frozen terms {48 - active32.Count}, restricted gauges {pins32.Count}, Jacobian rank {jac32.Rank}, intrinsic {free32}");
        Check(pins32.Count == 64 && jac32.Rank == 1467 && free32 == 5, "32-product sub-tensor dimensions");
    }

    private void ReplayMovingSpecializations(AffineCurve[] moving)
    {
        var blocks = CoplanarTriples();
        Span<int> leg = stackalloc int[16];
        foreach (int p in new[] { 3, 5, 7, 11, 13 })
        {
            PrimeField field = new(p);
            int[][] refU = Enumerable.Range(0, 48).Select(t =>
                Enumerable.Range(0, 16).Select(h => origin.GetValueOrDefault(16 * t + h).Mod(field)).ToArray()).ToArray();
            int RankRows(IEnumerable<int[]> rows) => field.Pivots(rows.Select(r => (int[])r.Clone()).ToArray(), 16).Length;
            int reg = 0, poles = 0, movedU = 0, movedSpans = 0, broken = 0, drops = 0;
            foreach (var path in moving)
            {
                int fixedAx = path.Fixed, a0 = 0, a1 = fixedAx == 1 ? 2 : 1;
                int n = path.Den.Length;
                for (int val = 0; val <= p; val++)
                {
                    int[,] weights = new int[n, n];
                    if (val == p)
                        for (int k = 0; k < n; k++)
                            weights[k, n - 1 - k] = 1;
                    else
                    {
                        weights[0, 0] = 1;
                        for (int k = 1; k < n; k++)
                            for (int h = 0; h <= k; h++)
                                weights[h, k] = (weights[h, k - 1] * val + (h == 0 ? 0 : weights[h - 1, k - 1])) % p;
                    }
                    int order = 0, den = 0;
                    while (order < n)
                    {
                        int sum = 0;
                        for (int k = 0; k < n; k++)
                            sum += weights[order, k] * path.Den[k];
                        den = field.Reduce(sum);
                        if (den != 0)
                            break;
                        order++;
                    }
                    if (den == 0)
                    { poles++; continue; }
                    int inv = field.Inverse(den);
                    int[] flat = new int[48 * 48];
                    bool pole = false;
                    for (int t = 0; t < 48; t++)
                    {
                        for (int i = 0; i < 16; i++)
                            flat[48 * t + 16 * fixedAx + i] = origin.GetValueOrDefault(768 * fixedAx + 16 * t + i).Mod(field);
                        int valOrd = -2 * order;
                        for (int aa = 0; aa < 2; aa++)
                        {
                            int legAx = aa == 0 ? a0 : a1;
                            int h = 0;
                            for (; h < n; h++)
                            {
                                leg.Clear();
                                for (int k = 0; k < n; k++)
                                {
                                    int w = weights[h, k];
                                    if (w == 0)
                                        continue;
                                    for (int i = 0; i < 16; i++)
                                        leg[i] += w * path.Num[k][aa][t][i];
                                }
                                bool any = false;
                                for (int i = 0; i < 16; i++)
                                { leg[i] = field.Reduce(leg[i]); any |= leg[i] != 0; }
                                if (any)
                                    break;
                            }
                            if (h == n)
                            { valOrd = 1; break; }
                            for (int i = 0; i < 16; i++)
                                flat[48 * t + 16 * legAx + i] = leg[i] * inv % p;
                            valOrd += h;
                        }
                        if (valOrd < 0)
                        { pole = true; break; }
                        if (valOrd > 0)
                            flat.AsSpan(48 * t, 48).Clear();
                    }
                    if (pole)
                    { poles++; continue; }
                    reg++;
                    Check(Tensor.Defect(flat, field).All(v => v == 0), "Moving-U specialization replay");
                    int[][] ptU = Enumerable.Range(0, 48).Select(t => flat.AsSpan(48 * t, 16).ToArray()).ToArray();
                    if (Enumerable.Range(0, 48).Any(t => !ptU[t].SequenceEqual(refU[t])))
                        movedU++;
                    if (blocks.Any(b => RankRows(b.Select(i => ptU[i])) != 2))
                        broken++;
                    if (blocks.Any(b => RankRows(b.Select(i => refU[i]).Concat(b.Select(i => ptU[i]))) > 2))
                        movedSpans++;
                    for (int bi = 0; bi < blocks.Count; bi++)
                        for (int bj = bi + 1; bj < blocks.Count; bj++)
                        {
                            var active = blocks[bi].Concat(blocks[bj]).Select(i => ptU[i]).Where(r => r.Any(v => v != 0)).ToArray();
                            if (active.Length == 6 && RankRows(active) < 4)
                                drops++;
                        }
                }
            }
            Console.WriteLine($"Moving-U F{p}: regular={reg} poles={poles} moved_U={movedU} moved_spans={movedSpans} broken_triples={broken} U_pair_rank<4={drops}");
            Check(broken == 0 && drops == 0, "Unexpected U-triple collapse on single fixed-leg curve");
        }
    }

    private static Rational[] Trim(IReadOnlyList<Rational> poly)
    {
        int n = poly.Count;
        while (n > 0 && poly[n - 1].IsZero)
            n--;
        var res = new Rational[n];
        for (int i = 0; i < n; i++)
            res[i] = poly[i];
        return res;
    }

    private static Rational[] MulPoly(Rational[] x, Rational[] y)
    {
        if (x.Length == 0 || y.Length == 0)
            return [];
        var res = new Rational[x.Length + y.Length - 1];
        for (int i = 0; i < x.Length; i++)
            if (!x[i].IsZero)
                for (int j = 0; j < y.Length; j++)
                    if (!y[j].IsZero)
                        res[i + j] += x[i] * y[j];
        return Trim(res);
    }

    private static (Rational[] Quotient, Rational[] Remainder) DivPoly(Rational[] a, Rational[] b)
    {
        Check(b.Length > 0, "Polynomial division by zero");
        var rem = a.ToList();
        while (rem.Count > 0 && rem[^1].IsZero)
            rem.RemoveAt(rem.Count - 1);
        var outQ = new Rational[Math.Max(0, rem.Count + 1 - b.Length)];
        while (rem.Count >= b.Length)
        {
            int pos = rem.Count - b.Length;
            var factor = rem[^1] / b[^1];
            outQ[pos] = factor;
            for (int j = 0; j < b.Length; j++)
                rem[pos + j] -= factor * b[j];
            while (rem.Count > 0 && rem[^1].IsZero)
                rem.RemoveAt(rem.Count - 1);
        }
        return (Trim(outQ), [.. rem]);
    }

    private static Rational[] GcdPoly(IEnumerable<Rational[]> polys)
    {
        Rational[] g = [];
        foreach (var p in polys)
        {
            var x = Trim(p);
            while (x.Length > 0)
                (g, x) = (x, DivPoly(g, x).Remainder);
            if (g.Length == 1)
                return [1];
        }
        if (g.Length == 0)
            return [];
        var lead = g[^1];
        return g.Select(c => c / lead).ToArray();
    }

    private static Rational[] AwayFrom(Rational[] g, Rational[] den)
    {
        while (g.Length > 1)
        {
            var overlap = GcdPoly([g, den]);
            if (overlap.Length == 1)
                break;
            var (q, r) = DivPoly(g, overlap);
            Check(r.Length == 0, "Exact GCD division");
            g = q;
        }
        return g;
    }

    private static Dictionary<ushort, Rational[]> PrimitiveBlade(Dictionary<ushort, Rational[]> blade)
    {
        var g = GcdPoly(blade.Values);
        Check(g.Length > 0, "Empty exterior blade");
        if (g.Length == 1)
            return blade;
        Dictionary<ushort, Rational[]> reduced = [];
        foreach (var (mask, poly) in blade)
        {
            var (q, r) = DivPoly(poly, g);
            Check(r.Length == 0, "Exact blade reduction");
            reduced[mask] = q;
        }
        var scale = Lcm(reduced.Values.SelectMany(p => p));
        return reduced.ToDictionary(e => e.Key, e => e.Value.Select(x => x * scale).ToArray());
    }

    private static Dictionary<ushort, Rational[]> Wedge(Dictionary<ushort, Rational[]> u, Dictionary<ushort, Rational[]> v)
    {
        Dictionary<ushort, List<Rational>> acc = [];
        foreach (var (mi, a) in u)
            foreach (var (mj, b) in v)
            {
                if ((mi & mj) != 0)
                    continue;
                int inv = 0;
                uint rem = mj;
                while (rem != 0)
                {
                    int bit = BitOperations.TrailingZeroCount(rem);
                    inv += BitOperations.PopCount((uint)(mi >> (bit + 1)));
                    rem &= rem - 1;
                }
                int sign = (inv & 1) == 0 ? 1 : -1;
                ushort key = (ushort)(mi | mj);
                if (!acc.TryGetValue(key, out var row))
                    acc[key] = row = [];
                int need = a.Length + b.Length - 1;
                while (row.Count < need)
                    row.Add(default);
                for (int k = 0; k < a.Length; k++)
                    if (!a[k].IsZero)
                        for (int h = 0; h < b.Length; h++)
                            if (!b[h].IsZero)
                                row[k + h] += sign * a[k] * b[h];
            }
        Dictionary<ushort, Rational[]> result = [];
        foreach (var (key, row) in acc)
        {
            var trimmed = Trim(row);
            if (trimmed.Length > 0)
                result[key] = trimmed;
        }
        return result;
    }

    private static int BladeDegree(Dictionary<ushort, Rational[]> v) => v.Values.Max(p => p.Length) - 1;

    /// <summary>Certifies over the algebraic closure of Q that all 16 U-triples stay coplanar and meet only at product poles across the 12 moving-U curves.</summary>
    public void Planes()
    {
        var (_, _, moving) = ReadAffine();
        Check(moving.Length == 12, "Expected 12 moving-U curves");
        var blocks = CoplanarTriples();
        int totalFinite = 0, totalInf = 0, totalReg = 0, totalTriples = 0;
        foreach (var path in moving)
        {
            var denRaw = Trim(path.Den.Select(x => (Rational)x).ToArray());
            var square = MulPoly(denRaw, denRaw);
            List<Rational[]> numerators = [];
            List<int> orders = [];
            for (int t = 0; t < 48; t++)
            {
                var leg0 = Enumerable.Range(0, 16).Select(j => Trim(path.Num.Select(m => (Rational)m[0][t][j]).ToArray())).ToArray();
                var leg1 = Enumerable.Range(0, 16).Select(j => Trim(path.Num.Select(m => (Rational)m[1][t][j]).ToArray())).ToArray();
                numerators.Add(MulPoly(GcdPoly(leg0), GcdPoly(leg1)));
                int deg0 = leg0.Max(p => p.Length) - 1, deg1 = leg1.Max(p => p.Length) - 1;
                orders.Add(deg0 + deg1 - 2 * (denRaw.Length - 1));
            }
            var divisor = GcdPoly([square, .. numerators]);
            var (pole, remDiv) = DivPoly(square, divisor);
            Check(remDiv.Length == 0, "Squared denominator division");
            foreach (var num in numerators)
            {
                var (extra, remN) = DivPoly(num, divisor);
                Check(remN.Length == 0 && AwayFrom(extra, pole).Length == 1, "Regular zero product");
            }
            int infOrder = orders.Max();
            Check(infOrder > 0 || orders.Min() == 0, "Pole order at infinity");

            var lines = Enumerable.Range(0, 48).Select(t =>
            {
                Dictionary<ushort, Rational[]> line = [];
                for (int j = 0; j < 16; j++)
                {
                    var poly = Trim(path.Num.Select(m => (Rational)m[0][t][j]).ToArray());
                    if (poly.Length > 0)
                        line[(ushort)(1 << j)] = poly;
                }
                return PrimitiveBlade(line);
            }).ToArray();

            List<Dictionary<ushort, Rational[]>> planes = [];
            int lower = 0;
            foreach (var b in blocks)
            {
                var u = lines[b[0]];
                var v = lines[b[1]];
                var w = lines[b[2]];
                var uv = Wedge(u, v);
                Check(uv.Count > 0 && Wedge(uv, w).Count == 0, "U-triple failed polynomial coplanarity");
                planes.Add(PrimitiveBlade(uv));
                var minors = new[] { uv, Wedge(u, w), Wedge(v, w) };
                var g = GcdPoly(minors.SelectMany(m => m.Values));
                if (AwayFrom(g, pole).Length > 1)
                    lower++;
            }

            int finite = 0, away = 0, infinity = 0;
            for (int i = 0; i < planes.Count; i++)
                for (int j = i + 1; j < planes.Count; j++)
                {
                    var minors = Wedge(planes[i], planes[j]);
                    Check(minors.Count > 0, "Identical U-planes");
                    var g = GcdPoly(minors.Values);
                    if (g.Length > 1)
                    {
                        finite++;
                        if (AwayFrom(g, pole).Length > 1)
                            away++;
                    }
                    if (BladeDegree(minors) < BladeDegree(planes[i]) + BladeDegree(planes[j]))
                        infinity++;
                }
            Console.WriteLine($"Fixed {"UVW"[path.Fixed]} index {path.Index}: finite={finite} regular={away} infinity={infinity} pole_inf={infOrder}");
            Check(infOrder > 0 && lower == 0 && away == 0, "Regular U-plane intersection detected");
            totalFinite += finite;
            totalInf += infinity;
            totalReg += away;
            totalTriples += lower;
        }
        Console.WriteLine($"Paths {moving.Length}, block pairs {120 * moving.Length}: finite={totalFinite} infinity={totalInf} regular={totalReg} triples={totalTriples}");
        Check(totalFinite == 176 && totalInf == 132 && totalReg == 0 && totalTriples == 0, "Plane incidence totals");
    }
}
