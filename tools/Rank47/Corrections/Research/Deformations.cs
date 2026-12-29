using System.Numerics;

namespace MatrixResearch;

// Mode-major ordering for the 48-product reference. A sparse vector indexes
// 3*48*16 factor entries, distinct from a tensor's 4096 coefficients.
/// <summary>Exact tangent and rational path computations at the rank-48 reference.</summary>
public sealed partial class Deformations
{
    private static readonly int[] axes = [0, 1, 2];
    private readonly Sparse origin = [];
    private readonly Elimination gauges = new();
    private readonly List<Sparse> gaugeRows = [];
    private readonly Sparse[] jacobian = new Sparse[2304];

    /// <summary>Reads and verifies the reference, then constructs its gauge directions and Jacobian.</summary>
    public Deformations()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
        var terms = doc.RootElement.GetProperty("Terms");
        for (int t = 0; t < 48; t++)
            foreach (int a in axes)
            {
                var leg = terms[t].GetProperty("UVW"[a].ToString());
                for (int i = 0; i < 16; i++)
                    origin.Increment(768 * a + 16 * t + i, Rational.Parse(leg[i].GetString()!));
            }
        Sparse check = [];
        Product(check, origin, origin, origin);
        foreach (int h in Tensor.Target)
            check.Increment(h, -1);
        Check(check.Count == 0, "Reference tensor");
        foreach (int a in axes)
        {
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    Sparse row = [];
                    int b = (a + 2) % 3;
                    for (int t = 0; t < 48; t++)
                        for (int k = 0; k < 4; k++)
                        {
                            row.Increment(a * 768 + t * 16 + 4 * i + k, origin.GetValueOrDefault(a * 768 + t * 16 + 4 * j + k));
                            row.Increment(b * 768 + t * 16 + 4 * k + j, -origin.GetValueOrDefault(b * 768 + t * 16 + 4 * k + i));
                        }
                    gaugeRows.Add(row);
                }
            for (int t = 0; t < 48; t++)
            {
                if (a < 2)
                {
                    Sparse scale = [];
                    foreach (int l in new[] { a, 2 })
                        for (int j = l * 768 + t * 16; j < l * 768 + t * 16 + 16; j++)
                            scale.Increment(j, (l == a ? 1 : -1) * origin.GetValueOrDefault(j));
                    gaugeRows.Add(scale);
                }
                for (int i = 0; i < 16; i++)
                {
                    Sparse col = jacobian[a * 768 + t * 16 + i] = [];
                    for (int j = 0; j < 16; j++)
                        for (int k = 0; k < 16; k++)
                            col.Increment(Tensor.Index(a, i, j, k),
                                origin.GetValueOrDefault((a + 1) % 3 * 768 + t * 16 + j) *
                                origin.GetValueOrDefault((a + 2) % 3 * 768 + t * 16 + k));
                }
            }
        }
        foreach (var row in gaugeRows)
            gauges.Insert(row);
        Check(gauges.Rank == 141, "Gauge dimension");
    }

    private static void Product(Sparse dest, Sparse x, Sparse y, Sparse z)
    {
        if (x.Count == 0 || y.Count == 0 || z.Count == 0)
            return;
        foreach (var (h, u) in x)
        {
            if (h >= 768)
                continue;
            int start = (h / 16) * 16;
            for (int j = 0; j < 16; j++)
            {
                if (!y.TryGetValue(768 + start + j, out var v))
                    continue;
                for (int k = 0; k < 16; k++)
                    if (z.TryGetValue(1536 + start + k, out var w))
                        dest.Increment(256 * (h % 16) + 16 * j + k, u * v * w);
            }
        }
    }

    private (Elimination Matrix, List<Sparse> Kernel) Tangents(int fixedAxis, int pin, bool last)
    {
        HashSet<int> exclude = [];
        if (fixedAxis < 0)
            exclude.UnionWith(gauges.Pins);
        else
        {
            exclude.UnionWith(Enumerable.Range(768 * fixedAxis, 768));
            if (pin >= 0)
                for (int t = 0; t < 48; t++)
                {
                    var columns = Enumerable.Range(pin * 768 + 16 * t, 16);
                    exclude.Add(last ? columns.Last(origin.ContainsKey) : columns.First(origin.ContainsKey));
                }
        }
        Elimination matrix = new();
        List<Sparse> tangent = [];
        for (int i = 0; i < jacobian.Length; i++)
        {
            if (exclude.Contains(i))
                continue;
            if (matrix.Insert(jacobian[i], i) is not { } direction)
                continue;
            Sparse residual = [];
            foreach (var (j, x) in direction)
                residual.Accumulate(jacobian[j], x);
            Check(residual.Count == 0, "Jacobian mismatch");
            tangent.Add(direction);
        }
        return (matrix, tangent);
    }

    private Sparse Quadratic(Sparse a, Sparse b)
    {
        Sparse r = [];
        Product(r, origin, a, b);
        Product(r, b, origin, a);
        Product(r, a, b, origin);
        return r;
    }

    private static int[] Flat(List<Sparse> directions, Func<Sparse, Sparse, Sparse> quadratic)
    {
        // Largest compatible subset in this particular tangent basis.
        int n = directions.Count;
        bool[,] ok = new bool[n, n];
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++)
            {
                var r = quadratic(directions[i], directions[j]);
                r.Accumulate(quadratic(directions[j], directions[i]), 1);
                ok[i, j] = r.Count == 0;
            }
        int[] best = [];
        List<int> chosen = [];
        void Visit(int start)
        {
            if (chosen.Count > best.Length)
                best = [.. chosen];
            for (int j = start; j < n && n - j + chosen.Count > best.Length; j++)
                if (ok[j, j] && chosen.All(i => ok[i, j]))
                {
                    chosen.Add(j);
                    Visit(j + 1);
                    chosen.RemoveAt(chosen.Count - 1);
                }
        }
        Visit(0);
        return best;
    }

    private static BigInteger Lcm(IEnumerable<Rational> values)
    {
        BigInteger n = 1;
        foreach (var x in values)
            n = n / BigInteger.GreatestCommonDivisor(n, x.Denominator) * x.Denominator;
        return n;
    }

    private static int[][][] Integral(Sparse row, int fixedAxis, BigInteger scale) =>
        axes.Where(a => a != fixedAxis).Select(a => Enumerable.Range(0, 48).Select(t =>
            Enumerable.Range(0, 16).Select(i =>
            {
                var x = row.GetValueOrDefault(768 * a + 16 * t + i) * scale;
                Check(x.Denominator.IsOne, "Non-integral coefficient");
                return (int)x.Numerator;
            }).ToArray()).ToArray()).ToArray();

    // Find one denominator for every coordinate, then verify the entire
    // polynomial numerator identity, including degrees beyond the input jet.
    private object? Curve(List<Sparse> seq, int fixedAxis, int index)
    {
        int d = (seq.Count - 1) / 2;
        Elimination equations = new();
        Sparse Column(int shift)
        {
            Sparse row = [];
            for (int k = d + 1; k < seq.Count; k++)
                foreach (var (h, v) in seq[k - shift])
                    if (h / 768 != fixedAxis)
                        row[k * 2304 + h] = v;
            return row;
        }
        for (int j = 1; j <= d; j++)
            equations.Insert(Column(j), j);
        var (rem, q) = equations.Reduce(Column(0));
        if (rem.Count != 0)
            return null;
        q[0] = 1;
        Sparse[] numerator = Enumerable.Range(0, d + 1).Select(_ => new Sparse()).ToArray();
        for (int k = 0; k <= d; k++)
            foreach (var (j, x) in q)
                if (j <= k)
                    numerator[k].Accumulate(seq[k - j], x);
        while (d > 0 && !q.ContainsKey(d) && numerator[d].Count == 0)
            d--;
        for (int n = 0; n <= 3 * d; n++)
        {
            Sparse residual = [];
            Rational expected = 0;
            for (int i = 0; i <= Math.Min(n, d); i++)
                for (int j = Math.Max(0, n - i - d); j <= Math.Min(d, n - i); j++)
                {
                    int k = n - i - j;
                    expected += q.GetValueOrDefault(i) * q.GetValueOrDefault(j) * q.GetValueOrDefault(k);
                    Product(residual, numerator[i], numerator[j], numerator[k]);
                }
            foreach (int h in Tensor.Target)
                residual.Increment(h, -expected);
            if (residual.Count != 0)
                return null;
        }
        BigInteger scale = Lcm(q.Values.Concat(numerator.SelectMany(row => row.Where(e => e.Key / 768 != fixedAxis).Select(e => e.Value))));
        var den = Enumerable.Range(0, d + 1).Select(i => (int)((q.GetValueOrDefault(i) * scale).Numerator)).ToArray();
        var num = numerator.Take(d + 1).Select(v => Integral(v, fixedAxis, scale)).ToArray();
        return fixedAxis > 0 ? new { Fixed = fixedAxis, Index = index, Den = den, Num = num } : new { Den = den, Num = num, Index = index };
    }

    private List<Sparse> Extend(Elimination matrix, Sparse direction, int degree)
    {
        List<Sparse> seq = [origin, direction];
        for (int n = 2; n <= degree; n++)
        {
            Sparse r = [];
            for (int i = 0; i < n; i++)
                for (int j = 0; j <= Math.Min(n - 1, n - i); j++)
                    if (n - i - j < n)
                        Product(r, seq[i], seq[j], seq[n - i - j]);
            var (rem, x) = matrix.Reduce(r);
            if (rem.Count != 0)
                break;
            seq.Add(x);
        }
        return seq;
    }

    /// <summary>Extends fixed-axis jets and exports charts and polynomially verified curves.</summary>
    public void Jets(int degree, int mixed, string? export) => Charts(degree, mixed, export, false);

    private List<object> Charts(int degree, int mixed, string? export, bool movingOnly)
    {
        List<object> charts = [], curves = [], movingCharts = [], movingCurves = [];
        foreach (var (axis, pin, last) in new[] { (0, 2, false), (0, 2, true), (0, 1, false), (0, 1, true), (1, 2, false), (2, 1, false) })
        {
            if (movingOnly && axis == 0)
                continue;
            if (axis > 0 && degree < 14)
                break;
            var (matrix, directions) = Tangents(axis, pin, last);
            var ids = Flat(directions, Quadratic);
            var flat = ids.Select(i => Integral(directions[i], axis, Lcm(directions[i].Values))).ToArray();
            Console.WriteLine($"Fixed {axis}, pin {pin}, last={last}, tangents {directions.Count}, flat [{string.Join(',', ids)}]");
            if (axis == 0)
                charts.Add(flat);
            else
                movingCharts.Add(new { Fixed = axis, Directions = flat });
            if (axis == 0 && charts.Count != 1)
                continue;
            int count = directions.Count;
            if (axis == 0)
            {
                Random rng = new(4816);
                for (int i = 0; i < mixed; i++)
                {
                    Sparse v = [];
                    for (int j = 0; j < count; j++)
                        v.Accumulate(directions[j], rng.Next(-2, 3));
                    if (v.Count > 0)
                        directions.Add(v);
                }
            }
            for (int i = 0; i < directions.Count; i++)
            {
                if (axis > 0 && gauges.Reduce(directions[i]).Residual.Count == 0)
                    continue;
                var seq = Extend(matrix, directions[i], degree);
                if (seq.Count != degree + 1 || Curve(seq, axis, i) is not { } c)
                    continue;
                (axis == 0 ? curves : movingCurves).Add(c);
            }
        }
        Console.WriteLine($"Polynomial identities verified for {curves.Count} fixed-U and {movingCurves.Count} moving-U curves");
        Options.Write(export, new { Base = Integral(origin, -1, 256), Charts = charts, Curves = curves, MovingCharts = movingCharts, MovingCurves = movingCurves });
        return movingCurves;
    }

    /// <summary>Computes the gauge quotient, polarized obstructions and finite-field intersection tests.</summary>
    public void Intrinsic(int degree, string? export)
    {
        Elimination u = new();
        foreach (int axis in axes)
        {
            var projected = axis == 0 ? u : new Elimination();
            foreach (var g in gaugeRows)
            {
                Sparse row = [];
                foreach (var (h, x) in g)
                    if (h / 768 == axis)
                        row[h] = x;
                projected.Insert(row);
            }
            int dim = Tangents(axis, -1, false).Kernel.Count - gauges.Rank + projected.Rank;
            Console.WriteLine($"Fixed {axis}, intrinsic dimension {dim}");
            Check(dim == (axis == 0 ? 1 : 2), "Fixed-axis dimension");
        }
        var (matrix, basis) = Tangents(-1, -1, false);
        int rank = u.Rank;
        foreach (var g in basis)
        {
            Sparse col = [];
            foreach (var (h, x) in g)
                if (h < 768)
                    col[h] = x;
            u.Insert(col);
        }
        Console.WriteLine($"Gauge {gauges.Rank}, rank {matrix.Rank}, intrinsic {basis.Count}, independent U motions {u.Rank - rank}");
        Check(matrix.Rank == 2153 && basis.Count == 10 && u.Rank - rank == 9, "Full tangent dimensions");
        int solved = 0;
        for (int i = 0; i < basis.Count; i++)
            for (int j = i; j < basis.Count; j++)
            {
                var r = Quadratic(basis[i], basis[j]);
                if (i != j)
                    r.Accumulate(Quadratic(basis[j], basis[i]), 1);
                if (matrix.Reduce(r).Residual.Count == 0)
                    solved++;
            }
        Console.WriteLine($"Quadratic pairs solved {solved}/55");
        Check(solved == 55, "Quadratic obstruction");
        List<object> result = [];
        Dictionary<int, List<Sparse>> unresolved = [];
        for (int i = 0; i < basis.Count; i++)
        {
            var seq = Extend(matrix, basis[i], degree);
            Console.WriteLine($"Direction {i} through order {seq.Count - 1}");
            if (seq.Count == degree + 1)
                unresolved.Add(i, seq);
            for (int d = 2; d < seq.Count; d += 2)
                if (Curve(seq.Take(d + 1).ToList(), -1, i) is { } c)
                {
                    result.Add(c);
                    unresolved.Remove(i);
                    break;
                }
        }
        Console.WriteLine($"Full rational paths {result.Count}");
        foreach (int p in new[] { 7, 11, 13 })
            new PlaneScan(p).Scan(origin, unresolved);
        var moving = Charts(degree < 14 ? 16 : degree, 0, null, true);
        Check(moving.Count == 12, "Moving-U curve count");
        result.AddRange(moving);
        Options.Write(export, result);
    }
}
