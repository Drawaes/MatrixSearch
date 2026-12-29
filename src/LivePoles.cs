using System.Numerics;

internal static class LivePoles
{
    internal sealed record Result(LiveBorder.Fit Fit, int[] Orders, string? Certificate);

    internal static Result Search(LiveBorder.Fit input, int[] group, int carrier, int seed)
    {
        int d = input.Degree;
        if (d is < 1 or > 3 || carrier is < 0 or > 2)
            throw new ArgumentOutOfRangeException();
        int stride = 48 * (d + 1);
        double[] raw = input.Coefficients;
        int rank = raw.Length / stride;
        if (rank is < 1 or > 64 || raw.Length != rank * stride || !raw.All(double.IsFinite))
            throw new ArgumentException("Invalid polynomial factors", nameof(input));
        var active = new bool[rank];
        foreach (int t in group)
        {
            if ((uint)t >= rank)
                throw new ArgumentOutOfRangeException(nameof(group));
            active[t] = true;
        }

        // An interpolated carrier coefficient can have small leakage below
        // its valuation. Compare the discarded energy with this leg's total.
        int[] Infer(double[] x, double tolerance)
        {
            int[] orders = new int[rank];
            for (int t = 0; t < rank; t++)
            {
                double total = 0;
                int start = t * stride + 16 * carrier;
                for (int h = 0; h <= d; h++)
                    total += Dot(x, start + 48 * h, x, start + 48 * h, 16);
                double allowed = tolerance * (active[t] ? .25 : 1);
                double prefix = 0;
                for (int h = 0; h < d; h++)
                {
                    prefix += Dot(x, start + 48 * h, x, start + 48 * h, 16);
                    if (prefix > allowed * allowed * total)
                    {
                        orders[t] = d - h;
                        break;
                    }
                }
            }
            return orders;
        }

        var initial = LiveBorder.Replay(raw.ToArray(), d);
        if (LiveBorder.Certificate(initial) is string exact)
        {
            // Interpolation roundoff below a pole can reconstruct as zero.
            // Keep the cleaned representation only if it also certifies.
            var clean = Infer(raw, 1e-9);
            var original = Infer(raw, 0);
            if (!clean.SequenceEqual(original) &&
                Certified(Prepare(raw, d, carrier, clean, false)) is { } canonical)
                return canonical;
            return new(initial, original, exact);
        }
        var best = initial.Coefficients;
        double error = Residual(best, d, new double[4096 * (d + 1)]);
        var random = new Random(seed);
        var inferred = Infer(raw, .025);
        var focused = active.Count(a => a) >= 2 ? GroupOrders(raw, d, group, active) : Infer(raw, .35);
        foreach (var orders in new[] { inferred, focused })
        {
            bool fold = orders == focused;
            double[] x = Prepare(raw, d, carrier, orders, fold);
            var system = new Equations(orders, carrier, d);
            double loss = Residual(x, d, system.Tensor);
            if (loss < 1e-6 && Certified(x) is { } planted)
                return planted;
            if (loss < error)
            {
                error = loss;
                best = x.ToArray();
            }
            // Project onto the coupled equations with one free leg at a
            // time. A single-leg defect often admits a rational repair.
            int direction = random.Next(2) == 0 ? 1 : 2;
            int sweeps = Math.Clamp(650 / system.Count, 3, 7);
            for (int sweep = 0; sweep < sweeps; sweep++)
            {
                for (int j = 0; j < 3; j++)
                {
                    int axis = (carrier + direction * j) % 3;
                    system.Build(x, axis);
                    if (!system.Project(x, axis, sweep == 0 ? 1e-9 : 1e-6))
                        break;
                    loss = Residual(x, d, system.Tensor);
                    if (loss < error)
                    {
                        error = loss;
                        best = x.ToArray();
                    }
                    if (loss < 1e-6 && Certified(x) is { } repair)
                        return repair;
                }
                if (!(loss > 1e-24 && double.IsFinite(loss)))
                    break;
            }
            if (!double.IsFinite(loss))
                continue;
            for (int step = 0; step < 3 && loss > 1e-24; step++)
            {
                double improved = system.JointStep(x, loss);
                if (!(improved < loss))
                    break;
                loss = improved;
                if (loss < error)
                {
                    error = loss;
                    best = x.ToArray();
                }
                if (loss < 1e-6 && Certified(x) is { } repair)
                    return repair;
            }
        }
        var fit = LiveBorder.Replay(best, d);
        return new(fit, Infer(best, 0), LiveBorder.Certificate(fit));

        Result? Certified(double[] x)
        {
            var trial = LiveBorder.Replay(x, d);
            return LiveBorder.Certificate(trial) is string cert ? new(trial, Infer(x, 0), cert) : null;
        }
    }

    private static int[] GroupOrders(double[] raw, int d, int[] group, bool[] active)
    {
        int stride = 48 * (d + 1), rank = active.Length;
        var focused = new int[rank];
        // At the reference sample (epsilon=1), estimate -d log ||P||
        // / d log epsilon for the Laurent product, including its pole.
        for (int t = 0; t < rank; t++)
        {
            if (!active[t])
                continue;
            double slope = d;
            for (int axis = 0; axis < 3; axis++)
            {
                double norm = 0, dot = 0;
                for (int j = 0; j < 16; j++)
                {
                    double value = 0, derivative = 0;
                    for (int h = 0; h <= d; h++)
                    {
                        double c = raw[t * stride + axis * 16 + 48 * h + j];
                        value += c;
                        derivative += h * c;
                    }
                    norm += value * value;
                    dot += value * derivative;
                }
                if (norm > 0)
                    slope -= dot / norm;
            }
            focused[t] = Math.Clamp((int)Math.Round(slope), 1, d);
        }
        // A solitary highest pole cannot cancel. Include a second
        // member even when interpolation underestimates its order.
        int top = focused.Max();
        foreach (int t in group.Distinct().OrderByDescending(t => focused[t]).Take(2))
            focused[t] = top;
        return focused;
    }

    private static double[] Prepare(double[] raw, int d, int carrier, int[] orders, bool fold)
    {
        int stride = 48 * (d + 1), rank = orders.Length;
        double[] x = raw.ToArray();
        // Keep only powers that can enter a formal equation. On the
        // group-focused restart preserve each leg's value at epsilon=1.
        for (int t = 0; t < rank; t++)
            for (int axis = 0; axis < 3; axis++)
            {
                int first = axis == carrier ? d - orders[t] : 0;
                int last = first + orders[t];
                for (int h = 0; h <= d; h++)
                {
                    if (h >= first && h <= last)
                        continue;
                    int at = stride * t + 16 * axis + 48 * h;
                    if (fold)
                        Add(x, at + 48 * (Math.Clamp(h, first, last) - h), x, at, 16, 1);
                    Array.Clear(x, at, 16);
                }
                // Large extrapolated coefficients can nearly cancel at
                // the sample. Shrink the variable part about that point
                // before solving for the carrier.
                if (fold && last > first)
                {
                    int start = stride * t + 16 * axis + 48 * first;
                    double energy = 0;
                    for (int h = 1; h <= orders[t]; h++)
                    {
                        int at = start + 48 * h;
                        Add(x, start, x, at, 16, 1);
                        energy += Dot(x, at, x, at, 16);
                    }
                    double scale = energy > 0 ? Math.Min(1, .25 * Math.Sqrt(Dot(x, start, x, start, 16) / energy)) : 1;
                    for (int h = 1; h <= orders[t]; h++)
                    {
                        int at = start + 48 * h;
                        for (int j = 0; j < 16; j++)
                            x[at + j] *= scale;
                        Add(x, start, x, at, 16, -1);
                    }
                }
            }
        return x;
    }

    private static double Dot(double[] x, int a, double[] y, int b, int length)
    {
        var sum = Vector<double>.Zero;
        for (int i = 0; i < length; i += Vector<double>.Count)
            sum += new Vector<double>(x, a + i) * new Vector<double>(y, b + i);
        return Vector.Sum(sum);
    }

    private static void Add(double[] dst, int a, double[] src, int b, int length, double scale)
    {
        if (scale == 0)
            return;
        var factor = new Vector<double>(scale);
        for (int i = 0; i < length; i += Vector<double>.Count)
            (new Vector<double>(dst, a + i) + factor * new Vector<double>(src, b + i)).CopyTo(dst, a + i);
    }

    private static double Residual(double[] x, int d, double[] tensor)
    {
        Array.Clear(tensor);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    tensor[4096 * d + 256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = -1;
        for (int t = 0; t < x.Length; t += 48 * (d + 1))
            for (int a = 0; a <= d; a++)
                for (int b = 0; a + b <= d; b++)
                    for (int i = 0; i < 16; i++)
                    {
                        double u = x[t + 48 * a + i];
                        if (u == 0)
                            continue;
                        for (int j = 0; j < 16; j++)
                        {
                            double uv = u * x[t + 48 * b + 16 + j];
                            if (uv == 0)
                                continue;
                            for (int c = 0; a + b + c <= d; c++)
                                Add(tensor, 4096 * (a + b + c) + 256 * i + 16 * j, x, t + 48 * c + 32, 16, uv);
                        }
                    }
        return Dot(tensor, 0, tensor, 0, tensor.Length);
    }

    // Column h of product t contributes the other two legs' convolution
    // starting at equation d-p[t]+h. All columns share the target at d.
    private sealed class Equations
    {
        private readonly record struct Column(int Offset, int First, int Pair);
        private readonly int d;
        private readonly Column[][] columns = new Column[3][];
        private readonly double[][] pairs = new double[3][];
        private readonly double[] gram, rhs, rotated;
        internal readonly double[] Tensor;
        internal readonly int Count;

        internal Equations(int[] orders, int carrier, int degree)
        {
            d = degree;
            Count = orders.Sum() + orders.Length;
            gram = new double[Count * Count];
            rhs = new double[16 * Count];
            rotated = new double[4096 * (d + 1)];
            Tensor = new double[rotated.Length];
            for (int axis = 0; axis < 3; axis++)
            {
                columns[axis] = new Column[Count];
                pairs[axis] = new double[256 * Count];
                int n = 0;
                for (int t = 0; t < orders.Length; t++)
                {
                    int skip = d - orders[t], start = n * 256;
                    int at = t * 48 * (d + 1) + 16 * axis + (axis == carrier ? skip * 48 : 0);
                    for (int h = 0; h <= orders[t]; h++)
                        columns[axis][n++] = new(at + 48 * h, skip + h, start);
                }
            }
        }

        internal void Build(double[] x, int axis)
        {
            var pair = pairs[axis];
            Array.Clear(pair);
            for (int n = 0; n < Count;)
            {
                int p = d - columns[axis][n].First;
                int b = columns[(axis + 1) % 3][n].Offset, c = columns[(axis + 2) % 3][n].Offset;
                for (int i = 0; i <= p; i++)
                    for (int j = 0; i + j <= p; j++)
                        for (int h = 0; h < 16; h++)
                            Add(pair, (n + i + j) * 256 + 16 * h, x, c + 48 * j, 16, x[b + 48 * i + h]);
                n += p + 1;
            }
        }

        internal bool Project(double[] x, int axis, double ridge)
        {
            var pair = pairs[axis];
            var cols = columns[axis];
            for (int i = 0; i < Count; i++)
            {
                var a = cols[i];
                for (int j = 0; j <= i; j++)
                {
                    var b = cols[j];
                    int k = Math.Max(a.First, b.First);
                    double v = Dot(pair, a.Pair + 256 * (k - a.First), pair, b.Pair + 256 * (k - b.First), 256 * (d + 1 - k));
                    if (i == j)
                    {
                        double damping = ridge * Math.Max(1, v);
                        v += damping;
                        for (int h = 0; h < 16; h++)
                        {
                            double target = damping * x[a.Offset + h];
                            for (int r = 0; r < 4; r++)
                                target += pair[a.Pair + 256 * (d - a.First) + 16 * (4 * (h % 4) + r) + 4 * r + h / 4];
                            rhs[16 * i + h] = target;
                        }
                    }
                    for (int r = 0; r < j; r++)
                        v -= gram[i * Count + r] * gram[j * Count + r];
                    if (i == j && !(v > 0 && double.IsFinite(v)))
                        return false;
                    gram[i * Count + j] = i == j ? Math.Sqrt(v) : v / gram[j * Count + j];
                }
                for (int j = 0; j < i; j++)
                    Add(rhs, 16 * i, rhs, 16 * j, 16, -gram[i * Count + j]);
                for (int h = 0; h < 16; h++)
                    rhs[16 * i + h] /= gram[i * Count + i];
            }
            for (int i = Count - 1; i >= 0; i--)
            {
                for (int j = i + 1; j < Count; j++)
                    Add(rhs, 16 * i, rhs, 16 * j, 16, -gram[j * Count + i]);
                for (int h = 0; h < 16; h++)
                    x[cols[i].Offset + h] = rhs[16 * i + h] /= gram[i * Count + i];
            }
            return true;
        }

        // Apply J or J^T without assembling the dense Jacobian. Rotate the
        // trace indices after each axis so a tensor slice stays contiguous.
        private void Apply(double[] vector, double[] tensor, bool transpose)
        {
            Array.Clear(transpose ? vector : tensor);
            for (int axis = 0; axis < 3; axis++)
            {
                var pair = pairs[axis];
                foreach (var col in columns[axis])
                    for (int k = col.First; k <= d; k++)
                        for (int h = 0; h < 16; h++)
                        {
                            int row = 4096 * k + 256 * h, at = col.Pair + 256 * (k - col.First);
                            if (transpose)
                                vector[col.Offset + h] += Dot(tensor, row, pair, at, 256);
                            else
                                Add(tensor, row, pair, at, 256, vector[col.Offset + h]);
                        }
                for (int i = 0; i < tensor.Length; i += 4096)
                    for (int j = 0; j < 256; j++)
                        for (int h = 0; h < 16; h++)
                            rotated[i + 16 * j + h] = tensor[i + 256 * h + j];
                rotated.CopyTo(tensor, 0);
            }
        }

        // Truncated conjugate gradients on the joint linearized equations.
        // Accept steps against the full cubic convolution.
        internal double JointStep(double[] x, double loss)
        {
            for (int axis = 0; axis < 3; axis++)
                Build(x, axis);
            var delta = new double[x.Length];
            var p = new double[x.Length];
            var g = new double[x.Length];
            var q = new double[Tensor.Length];
            Apply(p, Tensor, true);
            double norm = Dot(p, 0, p, 0, p.Length);
            for (int iter = 0; iter < 8 && norm > 1e-28; iter++)
            {
                Apply(p, q, false);
                double alpha = norm / Dot(q, 0, q, 0, q.Length);
                if (!double.IsFinite(alpha))
                    break;
                Add(delta, 0, p, 0, p.Length, -alpha);
                Add(Tensor, 0, q, 0, q.Length, -alpha);
                Apply(g, Tensor, true);
                double next = Dot(g, 0, g, 0, g.Length);
                Add(g, 0, p, 0, p.Length, next / norm);
                (g, p) = (p, g);
                norm = next;
            }
            for (double scale = 1; scale >= .0625; scale *= .5)
            {
                x.CopyTo(g, 0);
                Add(g, 0, delta, 0, g.Length, scale);
                double trial = Residual(g, d, Tensor);
                if (trial < loss)
                {
                    g.CopyTo(x, 0);
                    return trial;
                }
            }
            return loss;
        }
    }
}
