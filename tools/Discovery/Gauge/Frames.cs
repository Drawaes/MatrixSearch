using M = MathNet.Numerics.LinearAlgebra.Matrix<double>;
using V = MathNet.Numerics.LinearAlgebra.Vector<double>;

// Matrix leg i maps space i+1 to space i (indices cyclic).
internal sealed class Frames
{
    private readonly M[] matrices;
    private readonly List<(V Line, double Error)>[] lines = [[], [], []];
    private readonly List<(V Line, double Error)>[] dual = [[], [], []];
    private readonly Random random = new(92047);

    public Frames(double[] input, bool products = false)
    {
        matrices = input.Chunk(16).Select(a => M.Build.DenseOfRowMajor(4, 4, a)).ToArray();
        if (products)
        {
            // Adjacent products transform by the two outer bases. Even when
            // both factors have rank > 1, their product can have rank one.
            for (int a = 0; a < matrices.Length; a++)
                for (int b = (a + 1) % 3; b < matrices.Length; b += 3)
                {
                    M ab = matrices[a] * matrices[b];
                    var svd = ab.Svd();
                    if (svd.S[0] < 1e-9 * matrices[a].FrobeniusNorm() * matrices[b].FrobeniusNorm())
                        continue;
                    double error = svd.S[1] / svd.S[0];
                    lines[a % 3].Add((svd.U.Column(0), error));
                    dual[(a + 2) % 3].Add((svd.VT.Row(0), error));
                }
            // Keep distinct directions so one repeated image cannot fill the pool.
            foreach (var set in lines.Concat(dual))
            {
                var ordered = set.OrderBy(p => p.Error).ToArray();
                set.Clear();
                foreach (var p in ordered)
                {
                    if (set.Any(q => Math.Abs(p.Line.DotProduct(q.Line)) > 1 - 1e-9))
                        continue;
                    set.Add(p);
                    if (set.Count == 32)
                        break;
                }
            }
            return;
        }
        for (int k = 0; k < matrices.Length; k++)
        {
            var svd = matrices[k].Svd();
            int i = k % 3, j = (i + 1) % 3;
            if (svd.S[0] == 0)
                throw new ArgumentException("Zero leg");
            double error = svd.S[1] / svd.S[0];
            lines[i].Add((svd.U.Column(0), error));
            dual[j].Add((svd.VT.Row(0), error));
            // A well-separated kernel supplies another projective point.
            if (svd.S[2] > svd.S[0] * 1e-5 && svd.S[3] < svd.S[2] * 1e-5)
                lines[j].Add((svd.VT.Row(3), svd.S[3] / svd.S[2] + 1e-10));
        }
    }

    public string Counts => string.Join("/", lines.Select(set => set.Count(p => p.Error < 1e-7)));

    private M? Basis(int space, int trial)
    {
        // Approximate inputs may have no exact lines. Retain the best directions.
        var pool = lines[space].OrderBy(p => p.Error).ToArray();
        var points = pool.Take(Math.Max(12, pool.Count(p => p.Error < 1e-7))).ToArray();
        var columns = new List<V>();
        var orthogonal = new List<V>();
        for (int i = 0; i < 4; i++)
        {
            double best = 0;
            V? pivot = null, orth = null;
            foreach (var (line, error) in points)
            {
                V v = line;
                foreach (var u in orthogonal)
                    v -= v.DotProduct(u) * u;
                double length = v.L2Norm();
                if (length < 1e-7)
                    continue;
                double score = length / (1 + 1000 * error);
                if (trial != 0)
                    score *= 0.35 + random.NextDouble();
                if (score <= best)
                    continue;
                best = score;
                pivot = line;
                orth = v / length;
            }
            if (pivot == null)
                return null;
            columns.Add(pivot);
            orthogonal.Add(orth!);
        }

        // Each basis column has an unknown real multiplier. For any extra
        // line with coordinates x, scale columns i,j in ratio x_i:x_j.
        // A dual line imposes the reciprocal ratio. Join all four columns.
        M b = M.Build.DenseOfColumnVectors(columns.ToArray());
        M inv = b.Inverse();
        var edges = new List<(int From, int To, double Ratio, double Score)>();
        void Add(V x, double error, bool isDual)
        {
            double norm = x.InfinityNorm();
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    double strength = Math.Min(Math.Abs(x[i]), Math.Abs(x[j])) / norm;
                    if (i == j || !(strength > 1e-7))
                        continue;
                    double score = strength / (1 + 1000 * error);
                    if (trial > 0)
                        score *= 0.55 + random.NextDouble();
                    edges.Add((i, j, isDual ? x[i] / x[j] : x[j] / x[i], score));
                }
        }
        foreach (var (v, error) in points)
            Add(inv * v, error, false);
        double threshold = dual[space].Count(p => p.Error < 1e-9) >= 4 ? 1e-9 : double.PositiveInfinity;
        foreach (var (v, error) in dual[space])
            if (error <= threshold)
                Add(b.TransposeThisAndMultiply(v), error, true);
        double[] scale = [1, 0, 0, 0];
        for (int k = 1; k < 4; k++)
        {
            var edge = edges.Where(e => scale[e.From] != 0 && scale[e.To] == 0).MaxBy(e => e.Score);
            if (edge.Score <= 0)
                return null;
            scale[edge.To] = scale[edge.From] * edge.Ratio;
        }
        for (int k = 0; k < 4; k++)
            b.SetColumn(k, columns[k] * scale[k]);
        return b.ConditionNumber() < 1e7 ? b : null;
    }

    public double[]? Canonical(int trial)
    {
        M[] b = new M[3];
        for (int i = 0; i < 3; i++)
        {
            if (Basis(i, trial) is not { } basis)
                return null;
            b[i] = basis;
        }
        var inv = b.Select(m => m.Inverse()).ToArray();
        return matrices.SelectMany((m, k) => (inv[k % 3] * m * b[(k + 1) % 3]).ToRowMajorArray()).ToArray();
    }
}
