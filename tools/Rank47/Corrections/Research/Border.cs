namespace MatrixResearch;

// The unknowns are coordinates of the legs, ordered by product, mode, entry.
// All eliminations up to specialization are over Q.
internal sealed class Border
{
    internal readonly Dictionary<char, int[]> Rows;
    internal readonly Elimination Matrix = new();
    internal readonly List<Sparse> Kernel = [];
    internal readonly bool Cyclic;
    internal const int XSize = 33 * 48, VariableSize = 42 * 48;

    internal Border(bool cyclic = false, bool original = false)
    {
        Cyclic = cyclic;
        string path = original ? "ExactBorder/border47.json" : "Corrections/reduced.json";
        var raw = JsonSerializer.Deserialize<Dictionary<string, int[][]>>(
            File.ReadAllBytes(Path.Combine("tools/Rank47", path)))!;
        Rows = raw.ToDictionary(e => e.Key.Single(), e => e.Value.SelectMany(r => r).ToArray());
        foreach (var (c, n) in new[] { ('X', 99), ('Y', 99), ('W', 99), ('M', 27), ('D', 27), ('S', 15) })
            Check(raw[c.ToString()].Length == n && raw[c.ToString()].All(r => r.Length == 16), "Certificate shape");
        foreach (int d in Enumerable.Range(0, 3))
            Check(Residual(Rows, d).Count == 0, "Invalid low-order certificate");
        int[] basis = Join("XM");
        if (cyclic)
            basis = basis.Chunk(144).SelectMany(b => b.Take(48)).ToArray();
        Columns(basis, Matrix, Kernel, cyclic);
        Check(Kernel.Count == (cyclic ? 262 : 786), "Unexpected correction kernel");
    }

    internal int[] Join(string keys) => keys.SelectMany(k => Rows[k]).ToArray();

    private static void Columns(int[] legs, Elimination matrix, List<Sparse>? kernel = null, bool cyclic = false)
    {
        for (int r = 0; r < legs.Length; r += 48)
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 16; i++)
                {
                    Sparse col = [];
                    for (int j = 0; j < 16; j++)
                        for (int k = 0; k < 16; k++)
                        {
                            int v = legs[r + 16 * ((a + 1) % 3) + j] * legs[r + 16 * ((a + 2) % 3) + k];
                            if (v == 0)
                                continue;
                            for (int shift = 0; shift < (cyclic ? 3 : 1); shift++)
                                col.Increment(Tensor.Index((a + shift) % 3, i, j, k), v);
                        }
                    if (matrix.Insert(col, r + 16 * a + i) is { } dep)
                        kernel?.Add(dep);
                }
    }

    internal static Sparse Residual(Dictionary<char, int[]> model, int degree)
    {
        Sparse result = [];
        string[] groups = model.ContainsKey('Z') ? ["XYWZ", "MDE", "SU"] : ["XYW", "MD", "S"];
        for (int offset = 0; offset < 3; offset++)
        {
            var rows = groups[offset].Select(c => model[c]).ToArray();
            for (int i = 0; i < rows.Length; i++)
                for (int j = 0; j < rows.Length; j++)
                {
                    int k = degree - offset - i - j;
                    if (k < 0 || k >= rows.Length)
                        continue;
                    for (int r = 0; r < rows[0].Length; r += 48)
                        for (int a = 0; a < 16; a++)
                        {
                            int u = rows[i][r + a];
                            if (u == 0)
                                continue;
                            for (int b = 0; b < 16; b++)
                            {
                                int uv = u * rows[j][r + 16 + b];
                                if (uv == 0)
                                    continue;
                                for (int c = 0; c < 16; c++)
                                    if (rows[k][r + 32 + c] != 0)
                                        result.Increment(256 * a + 16 * b + c, uv * rows[k][r + 32 + c]);
                            }
                        }
                }
        }
        if (degree == 2)
            foreach (int h in Tensor.Target)
                result.Increment(h, -1);
        return result;
    }

    internal Elimination Cubic()
    {
        Elimination matrix = new();
        Columns(Join("XMS"), matrix);
        for (int mode = 0; mode < 3; mode++)
            for (int dest = 0; dest < 16; dest++)
                for (int src = 0; src < 16; src++)
                {
                    Sparse col = [];
                    int stride = 1 << (8 - 4 * mode);
                    foreach (int h in Tensor.Target)
                        if (h / stride % 16 == src)
                            col.Increment(h + stride * (dest - src), 1);
                    matrix.Insert(col, 2256 + 256 * mode + 16 * dest + src);
                }
        return matrix;
    }

    internal List<Sparse> FirstOrder()
    {
        List<Sparse> kernel = [];
        Columns(Rows['X'], new(), kernel);
        Elimination span = new();
        for (int a = 0; a < 3; a++)
            for (int dest = 0; dest < 16; dest++)
                for (int src = 0; src < 16; src++)
                {
                    Sparse col = [];
                    for (int r = a * 16; r < XSize; r += 48)
                        col.Increment(r + dest, Rows['X'][r + src]);
                    span.Insert(col);
                }
        Check(kernel.Count == 642 && span.Rank == 528, "First-order ranks");
        var extra = kernel.Where(x => span.Insert(x) == null).ToList();
        Check(extra.Count == 114, "First-order complement");
        return extra;
    }

    // Collect the coefficients of the quadratic X*Y*Y, including permutations.
    // Index -1 denotes the original Y. The unchanged constant already cancels.
    internal IEnumerable<(int A, int B, Sparse Rem, Sparse Delta)> Quadratics(List<Sparse> extra)
    {
        var terms = Enumerable.Range(0, 99).Select(_ => new List<(int I, int N, Rational C)>()).ToArray();
        for (int i = 0; i < XSize; i++)
            if (Rows['Y'][i] != 0)
                terms[i / 16].Add((i % 16, -1, Rows['Y'][i]));
        for (int n = 0; n < extra.Count; n++)
            foreach (var (i, c) in extra[n])
                terms[i / 16].Add((i % 16, n, c));
        Dictionary<(int, int), Sparse> polys = [];
        for (int r = 0; r < 99; r += 3)
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 16; i++)
                {
                    int x = Rows['X'][16 * (r + a) + i];
                    if (x == 0)
                        continue;
                    foreach (var (j, u, v) in terms[r + (a + 1) % 3])
                        foreach (var (k, w, y) in terms[r + (a + 2) % 3])
                        {
                            if (u < 0 && w < 0)
                                continue;
                            var key = u <= w ? (u, w) : (w, u);
                            if (!polys.TryGetValue(key, out var poly))
                                polys[key] = poly = [];
                            poly.Increment(Tensor.Index(a, i, j, k), x * v * y);
                        }
                }
        foreach (var ((a, b), poly) in polys)
        {
            var (rem, delta) = Matrix.Reduce(poly);
            if (rem.Count + delta.Count > 0)
                yield return (a, b, rem, delta);
        }
    }

    internal static readonly (int A, int B)[] Pairs = [(8, 77), (41, 99), (13, 71), (33, 101), (14, 74), (35, 97)];
    internal static readonly (int A, int B)[] Common = [(41, 69), (33, 72), (35, 75)];
    internal static readonly int[] Omit = [8, 13, 14, 33, 35, 41, 69, 71, 72, 74, 75, 77, 97, 99, 101];
    internal static readonly int[] Keep = Enumerable.Range(0, 114).Except(Omit).ToArray();

    internal List<Sparse> Compatible(bool expanded)
    {
        var extra = FirstOrder();
        List<Sparse> active = Keep.Select(i => extra[i]).ToList();
        if (expanded)
            foreach (var (a, b) in Common)
            {
                Sparse v = new(extra[a]);
                v.Accumulate(extra[b], 1);
                active.Add(v);
            }
        return active;
    }
}
