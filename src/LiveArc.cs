using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal static class LiveArc
{
    public sealed class State
    {
        public double[] Point { get; set; } = [];
        public double[] Tangent { get; set; } = [];
        public long Attempts { get; set; }
        public long Accepted { get; set; }
        public long Turns { get; set; }
        public double Step { get; set; }
        public int Slope { get; set; }
    }

    private static double Dot(double[] x, double[] y)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
            sum += x[i] * y[i];
        return sum;
    }

    private static bool Normalize(double[] v)
    {
        double length = Math.Sqrt(Dot(v, v));
        if (!(length > 1e-12 && double.IsFinite(length)))
            return false;
        for (int i = 0; i < v.Length; i++)
            v[i] /= length;
        return true;
    }

    // Differentiate the equal-leg gauge. The radial rates in a triple
    // must coincide. Their sum determines the derivative of its weight.
    private static int Gauge(double[] x, double[] v)
    {
        double rate = 0;
        Span<double> radial = stackalloc double[3];
        for (int t = 0; t < x.Length; t += 48)
        {
            double length2 = 0;
            radial.Clear();
            for (int i = 0; i < 48; i++)
            {
                radial[i / 16] += x[t + i] * v[t + i];
                if (i < 16)
                    length2 += x[t + i] * x[t + i];
            }
            double sum = radial[0] + radial[1] + radial[2];
            rate += Math.Sqrt(length2) * sum;
            for (int i = 0; i < 48; i++)
                v[t + i] += x[t + i] * ((sum / 3 - radial[i / 16]) / length2);
        }
        return rate > 1e-10 ? 1 : rate < -1e-10 ? -1 : 0;
    }

    private static double[] Start(double[] x, double[]? neighbor, int seed)
    {
        if (neighbor?.Length == x.Length)
        {
            var v = neighbor.ToArray();
            if (RankGaugeFit.Balance(v, 0))
            {
                for (int i = 0; i < x.Length; i++)
                    v[i] = x[i] - v[i];
                if (Dot(v, v) < .25 * Dot(x, x) && Normalize(v))
                {
                    Gauge(x, v);
                    if (Normalize(v))
                        return v;
                }
            }
        }
        var radial = x.ToArray();
        Normalize(radial);
        if ((seed & 1) == 0)
            Reverse(radial);
        return radial;
    }

    private static void Reverse(double[] v)
    {
        for (int i = 0; i < v.Length; i++)
            v[i] = -v[i];
    }

    public static State Advance(State prior, double[] anchor, double[]? neighbor, int seed)
    {
        if (anchor.Length is not (46 * 48 or 47 * 48) || !(LiveFamily.Norm(anchor) is > 0 and <= 4096))
            throw new ArgumentException("Expected bounded real rank 46 or 47 factors.", nameof(anchor));
        bool resume = prior.Point.Length == anchor.Length && prior.Tangent.Length == anchor.Length;
        var x = (resume ? prior.Point : anchor).ToArray();
        if (!resume)
        {
            if (!RankGaugeFit.Balance(x, 0))
                throw new ArgumentException("Degenerate anchor.", nameof(anchor));
            // Roundoff in the equal-length gauge can put a boundary anchor
            // a few ulps above the cap.
            if (LiveFamily.Norm(x) > 4096)
                for (int i = 0; i < x.Length; i++)
                    x[i] *= 1 - 1e-14;
        }
        if (!(LiveFamily.Norm(x) is > 0 and <= 4096))
            throw new ArgumentException("Invalid arc point.");

        var solver = new Solver(x.Length);
        var tangent = resume ? prior.Tangent.ToArray() : solver.Transport(x, Start(x, neighbor, seed))
            ?? throw new ArithmeticException("Degenerate initial tangent.");
        int slope = Gauge(x, tangent);
        if (!Normalize(tangent))
            throw new ArgumentException("Invalid tangent.", nameof(prior));
        double size = Math.Sqrt(Dot(x, x));
        double step = prior.Step > 0 ? Math.Clamp(prior.Step, .00001 * size, .03 * size) : .008 * size;
        State next = new()
        {
            Point = x,
            Tangent = tangent,
            Slope = slope == 0 ? prior.Slope : slope,
            Attempts = prior.Attempts,
            Accepted = prior.Accepted,
            Turns = prior.Turns,
            Step = step
        };
        double limit = Math.Max(1e-11, Math.Min(1.45 * LiveBorder.FamilyError(x), 3 * LiveBorder.FamilyError(anchor)));
        var y = new double[x.Length];
        for (int attempt = 0; attempt < 3; attempt++)
        {
            next.Attempts++;
            for (int i = 0; i < x.Length; i++)
                y[i] = x[i] + step * tangent[i];
            if (!resume && attempt == 0 && slope > 0 && LiveFamily.Norm(y) > 4096)
            {
                Reverse(tangent);
                next.Slope = -slope;
                for (int i = 0; i < x.Length; i++)
                    y[i] = x[i] + step * tangent[i];
            }
            double error = solver.Correct(y, x, tangent, step);
            double distance2 = 0;
            for (int i = 0; i < y.Length; i++)
            {
                double d = y[i] - x[i] - step * tangent[i];
                distance2 += d * d;
            }
            double bend = Math.Sqrt(distance2) / step;
            if (error <= limit && bend <= .65 && LiveFamily.Norm(y) is > 0 and <= 4096 &&
                solver.Transport(y, tangent) is { } updated)
            {
                int direction = Gauge(y, updated);
                if (direction != 0 && next.Slope * direction < 0)
                    next.Turns++;
                if (direction != 0)
                    next.Slope = direction;
                next.Point = y;
                next.Tangent = updated;
                next.Accepted++;
                size = Math.Sqrt(Dot(y, y));
                next.Step = Math.Clamp(step * (bend < .12 ? 1.3 : bend > .35 ? .65 : 1), .00001 * size, .03 * size);
                break;
            }
            next.Step = Math.Max(.00001 * size, step * .4);
            if (step == next.Step)
                break;
            step = next.Step;
        }
        return next;
    }

    // J acts on scaled displacements z. The actual displacement is D z,
    // where each triple's D is the inverse squared balanced leg length.
    private sealed class Solver(int n)
    {
        private readonly double[] unit = new double[n], scale = new double[n], border = new double[n];
        private readonly double[] image = new double[4096], rhs = new double[n], direction = new double[n];
        private readonly double[] normal = new double[n], delta = new double[n], trial = new double[n];

        private bool Prepare(double[] x, double[] tangent)
        {
            for (int t = 0; t < n; t += 48)
            {
                double length2 = 0;
                for (int i = t; i < t + 16; i++)
                    length2 += x[i] * x[i];
                double length = Math.Sqrt(length2);
                for (int i = t; i < t + 48; i++)
                {
                    unit[i] = x[i] / length;
                    scale[i] = 1 / length2;
                    border[i] = tangent[i] * scale[i];
                }
            }
            Gauge(x, border);
            return Normalize(border);
        }

        private void Project(double[] v)
        {
            double a = Dot(v, border);
            for (int i = 0; i < n; i++)
                v[i] -= a * border[i];
        }

        // Eliminate the multiplier in [J'J + mu I, b; b', 0] with b = D tangent.
        // Both the predictor adjustment and the Newton correction have b'z = 0.
        private void Solve(int iterations)
        {
            Adjoint(rhs);
            Project(rhs);
            rhs.CopyTo(direction, 0);
            Array.Clear(delta);
            double rr = Dot(rhs, rhs), stop = Math.Max(1e-26, rr * 1e-22);
            const double damping = 1e-8;
            for (int it = 0; it < iterations && rr > stop; it++)
            {
                Apply(direction);
                Adjoint(normal);
                Project(normal);
                double alpha = rr / (Dot(image, image) + damping * Dot(direction, direction));
                for (int i = 0; i < n; i++)
                {
                    delta[i] += alpha * direction[i];
                    rhs[i] -= alpha * (normal[i] + damping * direction[i]);
                }
                double next = Dot(rhs, rhs);
                for (int i = 0; i < n; i++)
                    direction[i] = rhs[i] + next / rr * direction[i];
                rr = next;
            }
            Project(delta);
            for (int i = 0; i < n; i++)
                delta[i] *= scale[i];
        }

        // Minimize ||J v|| with previous' v fixed, then normalize. Only
        // the signed tangent fixes orientation, even at a zero mass slope.
        public double[]? Transport(double[] x, double[] previous)
        {
            var v = previous.ToArray();
            Gauge(x, v);
            if (!Normalize(v) || !Prepare(x, v))
                return null;
            for (int i = 0; i < n; i++)
                delta[i] = v[i] / scale[i];
            Apply(delta);
            Solve(144);
            for (int i = 0; i < n; i++)
                v[i] -= delta[i];
            Gauge(x, v);
            if (!Normalize(v))
                return null;
            if (Dot(v, previous) < 0)
                Reverse(v);
            return v;
        }

        // Balancing preserves the tensor but can displace the hyperplane.
        // Restore t' (y - x) = h after each retraction, including line search.
        private static bool Retract(double[] y, double[] x, double[] tangent, double step)
        {
            for (int pass = 0; pass < 8; pass++)
            {
                if (!RankGaugeFit.Balance(y, 0))
                    return false;
                double gap = step;
                for (int i = 0; i < x.Length; i++)
                    gap -= tangent[i] * (y[i] - x[i]);
                if (Math.Abs(gap) <= 1e-12 * Math.Max(1, step))
                    return true;
                for (int i = 0; i < x.Length; i++)
                    y[i] += gap * tangent[i];
            }
            return false;
        }

        public double Correct(double[] y, double[] x, double[] tangent, double step)
        {
            if (!Retract(y, x, tangent, step))
                return double.PositiveInfinity;
            double error = LiveBorder.FamilyError(y);
            for (int pass = 0; pass < 3; pass++)
            {
                if (!Prepare(y, tangent))
                    return double.PositiveInfinity;
                Array.Clear(delta);
                for (int t = 0; t < n; t += 48)
                    for (int i = t + 32; i < t + 48; i++)
                        delta[i] = y[i] / scale[i];
                Apply(delta);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 4; k++)
                            image[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= 1;
                Solve(128);
                bool improved = false;
                // Approximate decompositions have a nonzero residual even at
                // the anchor. Keep the correction local to this arc segment.
                double radius = Math.Min(1, .1 * step / Math.Sqrt(Dot(delta, delta)));
                for (double fraction = 1; fraction >= .125; fraction *= .5)
                {
                    for (int i = 0; i < n; i++)
                        trial[i] = y[i] - fraction * radius * delta[i];
                    if (!Retract(trial, x, tangent, step))
                        continue;
                    double candidate = LiveBorder.FamilyError(trial);
                    if (!(candidate < error))
                        continue;
                    trial.CopyTo(y, 0);
                    error = candidate;
                    improved = true;
                    break;
                }
                if (!improved)
                    break;
            }
            return error;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Apply(double[] v)
        {
            Array.Clear(image);
            for (int t = 0; t < n; t += 48)
            {
                var c0 = Vector512.LoadUnsafe(ref unit[t + 32]);
                var c1 = Vector512.LoadUnsafe(ref unit[t + 40]);
                var dc0 = Vector512.LoadUnsafe(ref v[t + 32]);
                var dc1 = Vector512.LoadUnsafe(ref v[t + 40]);
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                    {
                        int a = t + i, b = t + 16 + j, row = 256 * i + 16 * j;
                        double ab = unit[a] * unit[b], dab = v[a] * unit[b] + unit[a] * v[b];
                        (Vector512.LoadUnsafe(ref image[row]) + (dab * c0 + ab * dc0)).StoreUnsafe(ref image[row]);
                        (Vector512.LoadUnsafe(ref image[row + 8]) + (dab * c1 + ab * dc1)).StoreUnsafe(ref image[row + 8]);
                    }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Adjoint(double[] v)
        {
            Array.Clear(v);
            for (int t = 0; t < n; t += 48)
            {
                var c0 = Vector512.LoadUnsafe(ref unit[t + 32]);
                var c1 = Vector512.LoadUnsafe(ref unit[t + 40]);
                var dc0 = Vector512<double>.Zero;
                var dc1 = Vector512<double>.Zero;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                    {
                        int a = t + i, b = t + 16 + j, row = 256 * i + 16 * j;
                        var r0 = Vector512.LoadUnsafe(ref image[row]);
                        var r1 = Vector512.LoadUnsafe(ref image[row + 8]);
                        double ab = unit[a] * unit[b], dot = Vector512.Sum(r0 * c0 + r1 * c1);
                        v[a] += dot * unit[b];
                        v[b] += dot * unit[a];
                        dc0 += ab * r0;
                        dc1 += ab * r1;
                    }
                dc0.StoreUnsafe(ref v[t + 32]);
                dc1.StoreUnsafe(ref v[t + 40]);
            }
        }
    }
}
