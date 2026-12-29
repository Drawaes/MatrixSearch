internal static partial class LiveGauge
{
    // Columns of 4x4 matrices, or projective directions in one of the three spaces.
    private readonly record struct Vec(double A, double B, double C, double D)
    {
        public double this[int i] => i switch { 0 => A, 1 => B, 2 => C, _ => D };
        public double Dot(Vec x) => A * x.A + B * x.B + C * x.C + D * x.D;
        public double Norm => Math.Sqrt(Dot(this));
        public static Vec operator +(Vec x, Vec y) => new(x.A + y.A, x.B + y.B, x.C + y.C, x.D + y.D);
        public static Vec operator -(Vec x, Vec y) => new(x.A - y.A, x.B - y.B, x.C - y.C, x.D - y.D);
        public static Vec operator *(Vec x, double a) => new(x.A * a, x.B * a, x.C * a, x.D * a);
    }

    private static Vec Multiply(ReadOnlySpan<Vec> columns, Vec v) =>
        columns[0] * v.A + columns[1] * v.B + columns[2] * v.C + columns[3] * v.D;

    private static Vec TransposeMultiply(Vec[] columns, Vec v) =>
        new(columns[0].Dot(v), columns[1].Dot(v), columns[2].Dot(v), columns[3].Dot(v));

    // Column operations reduce B to I while taking I to B^-1.
    private static Vec[]? Inverse(Vec[] columns)
    {
        Vec[] a = [.. columns];
        Vec[] inverse = [new(1, 0, 0, 0), new(0, 1, 0, 0), new(0, 0, 1, 0), new(0, 0, 0, 1)];
        for (int k = 0; k < 4; k++)
        {
            int p = k;
            for (int i = k + 1; i < 4; i++)
                if (Math.Abs(a[i][k]) > Math.Abs(a[p][k]))
                    p = i;
            if (!(Math.Abs(a[p][k]) > 1e-14))
                return null;
            (a[p], a[k]) = (a[k], a[p]);
            (inverse[p], inverse[k]) = (inverse[k], inverse[p]);
            double scale = 1 / a[k][k];
            a[k] *= scale;
            inverse[k] *= scale;
            for (int i = 0; i < 4; i++)
            {
                if (i == k)
                    continue;
                inverse[i] -= inverse[k] * a[i][k];
                a[i] -= a[k] * a[i][k];
            }
        }
        return columns.Max(v => v.Norm) * inverse.Max(v => v.Norm) < 1e7 ? inverse : null;
    }

    private readonly record struct Line(Vec Direction, double Error);

    private sealed class Frames
    {
        private readonly List<Line>[] lines = [[], [], []];
        private readonly List<Line>[] dual = [[], [], []];

        // One-sided Jacobi SVD keeps the small singular values of almost rank-one
        // legs accurate without forming a Gram matrix. Input legs have peak 1.
        private void AddLeg(ReadOnlySpan<Vec> leg, int i, int j)
        {
            Span<Vec> u = stackalloc Vec[4];
            leg.CopyTo(u);
            Span<Vec> v = [new(1, 0, 0, 0), new(0, 1, 0, 0), new(0, 0, 1, 0), new(0, 0, 0, 1)];
            for (int pass = 0; pass < 12; pass++)
            {
                bool changed = false;
                for (int p = 0; p < 3; p++)
                    for (int q = p + 1; q < 4; q++)
                    {
                        double a = u[p].Dot(u[p]), b = u[q].Dot(u[q]), c = u[p].Dot(u[q]);
                        if (Math.Abs(c) <= 1e-15 * Math.Sqrt(a * b) || Math.Min(a, b) < 1e-32)
                            continue;
                        double tau = (a - b) / (2 * c);
                        double t = Math.CopySign(1 / (Math.Abs(tau) + Math.Sqrt(1 + tau * tau)), tau);
                        double cos = 1 / Math.Sqrt(1 + t * t), sin = t * cos;
                        (u[p], u[q]) = (u[p] * cos + u[q] * sin, u[q] * cos - u[p] * sin);
                        (v[p], v[q]) = (v[p] * cos + v[q] * sin, v[q] * cos - v[p] * sin);
                        changed = true;
                    }
                if (!changed)
                    break;
            }
            Span<double> sigma = [u[0].Norm, u[1].Norm, u[2].Norm, u[3].Norm];
            for (int p = 0; p < 3; p++)
                for (int q = p + 1; q < 4; q++)
                {
                    if (sigma[p] >= sigma[q])
                        continue;
                    (sigma[p], sigma[q]) = (sigma[q], sigma[p]);
                    (u[p], u[q]) = (u[q], u[p]);
                    (v[p], v[q]) = (v[q], v[p]);
                }
            double error = sigma[1] / sigma[0];
            lines[i].Add(new(u[0] * (1 / sigma[0]), error));
            dual[j].Add(new(v[0], error));
            if (sigma[2] > sigma[0] * 1e-5 && sigma[3] < sigma[2] * 1e-5)
                lines[j].Add(new(v[3], sigma[3] / sigma[2] + 1e-10));
        }

        // Adjacent legs cancel their shared basis. For a nearly rank-one product
        // its largest column and the projected row supply the two directions.
        private void AddProduct(ReadOnlySpan<Vec> a, ReadOnlySpan<Vec> b, int i, int j)
        {
            Span<Vec> ab = stackalloc Vec[4];
            int pivot = 0;
            for (int k = 0; k < 4; k++)
            {
                ab[k] = Multiply(a, b[k]);
                if (ab[k].Dot(ab[k]) > ab[pivot].Dot(ab[pivot]))
                    pivot = k;
            }
            double peak = ab[pivot].Norm;
            if (peak < 1e-8)
                return;
            Vec left = ab[pivot] * (1 / peak);
            Vec right = new(left.Dot(ab[0]), left.Dot(ab[1]), left.Dot(ab[2]), left.Dot(ab[3]));
            double error = 0;
            for (int k = 0; k < 4; k++)
                error = Math.Max(error, (ab[k] - left * right[k]).Norm / peak);
            if (error > .01)
                return;
            Retain(lines[i], new(left, error));
            Retain(dual[j], new(right * (1 / right.Norm), error));
        }

        private static void Retain(List<Line> pool, Line line)
        {
            int worst = 0;
            for (int k = 0; k < pool.Count; k++)
            {
                if (Math.Abs(pool[k].Direction.Dot(line.Direction)) > 1 - 1e-9)
                {
                    if (line.Error < pool[k].Error)
                        pool[k] = line;
                    return;
                }
                if (pool[k].Error > pool[worst].Error)
                    worst = k;
            }
            if (pool.Count < 32)
                pool.Add(line);
            else if (line.Error < pool[worst].Error)
                pool[worst] = line;
        }

        internal Frames(ReadOnlySpan<Leg> legs, bool products)
        {
            for (int a = 0; a < legs.Length; a++)
            {
                int i = a % 3, j = (i + 1) % 3;
                if (!products)
                    AddLeg(legs[a], i, j);
                else
                    for (int b = j; b < legs.Length; b += 3)
                        AddProduct(legs[a], legs[b], i, (j + 1) % 3);
            }
        }

        private Vec[]? Basis(int space)
        {
            var points = lines[space].OrderBy(p => p.Error)
                .TakeWhile((p, index) => index < 12 || p.Error < 1e-7).ToArray();
            Vec[] columns = new Vec[4], orthogonal = new Vec[4];
            for (int i = 0; i < 4; i++)
            {
                double best = 0;
                foreach (var (line, error) in points)
                {
                    Vec v = line;
                    for (int k = 0; k < i; k++)
                        v -= orthogonal[k] * v.Dot(orthogonal[k]);
                    double length = v.Norm, score = length / (1 + 1000 * error);
                    if (length < 1e-7 || score <= best)
                        continue;
                    best = score;
                    columns[i] = line;
                    orthogonal[i] = v * (1 / length);
                }
                if (best == 0)
                    return null;
            }

            // An extra point fixes ratios of column scales. Dual points supply
            // reciprocal ratios. Join the columns by a maximum spanning tree.
            if (Inverse(columns) is not { } inverse)
                return null;
            var edges = new (double Ratio, double Score)[4, 4];
            void Add(Vec x, double error, bool isDual)
            {
                double norm = Math.Max(Math.Max(Math.Abs(x.A), Math.Abs(x.B)), Math.Max(Math.Abs(x.C), Math.Abs(x.D)));
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        double strength = Math.Min(Math.Abs(x[i]), Math.Abs(x[j])) / norm;
                        double score = strength / (1 + 1000 * error);
                        if (i != j && strength > 1e-7 && score > edges[i, j].Score)
                            edges[i, j] = (isDual ? x[i] / x[j] : x[j] / x[i], score);
                    }
            }
            foreach (var (v, error) in points)
                Add(Multiply(inverse, v), error, false);
            double threshold = dual[space].Count(p => p.Error < 1e-9) >= 4 ? 1e-9 : double.PositiveInfinity;
            foreach (var (v, error) in dual[space])
                if (error <= threshold)
                    Add(TransposeMultiply(columns, v), error, true);
            double[] scale = [1, 0, 0, 0];
            for (int k = 1; k < 4; k++)
            {
                int to = -1;
                double best = 0, value = 0;
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        if (scale[i] == 0 || scale[j] != 0 || edges[i, j].Score <= best)
                            continue;
                        to = j;
                        best = edges[i, j].Score;
                        value = scale[i] * edges[i, j].Ratio;
                    }
                if (to < 0)
                    return null;
                scale[to] = value;
            }
            for (int i = 0; i < 4; i++)
                columns[i] *= scale[i];
            return columns;
        }

        internal bool TryCanonical(ReadOnlySpan<Leg> legs, ReadOnlySpan<double> peaks, Span<double> result)
        {
            Vec[][] basis = new Vec[3][], inverse = new Vec[3][];
            for (int i = 0; i < 3; i++)
            {
                if (Basis(i) is not { } b || Inverse(b) is not { } inv)
                    return false;
                basis[i] = b;
                inverse[i] = inv;
            }
            for (int k = 0; k < legs.Length; k++)
                for (int c = 0; c < 4; c++)
                {
                    Vec v = Multiply(inverse[k % 3], Multiply(legs[k], basis[(k + 1) % 3][c])) * peaks[k];
                    for (int r = 0; r < 4; r++)
                        result[16 * k + 4 * r + c] = v[r];
                }
            return true;
        }
    }
}
