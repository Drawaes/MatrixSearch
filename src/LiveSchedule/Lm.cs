using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class LiveSchedule
{
    private enum Path { Polish, Direct, Ramp, Predict }

    // Matrix-free Levenberg-Marquardt from Discovery/Continuation. Keep
    // scratch buffers local to the call and reuse them across all solves.
    private sealed class Lm(Search search)
    {
        private readonly double[] unit = new double[search.Best.Length];
        private readonly double[] scale = new double[3 * search.Rank];
        private readonly Coefficients[] gram = new Coefficients[search.Rank * search.Rank];
        private readonly double[] gradient = new double[search.Best.Length];
        private readonly double[] step = new double[search.Best.Length];
        private readonly double[] r = new double[search.Best.Length];
        private readonly double[] direction = new double[search.Best.Length];
        private readonly double[] product = new double[search.Best.Length];
        private readonly double[] trial = new double[search.Best.Length];
        private readonly double[] residual = new double[4096];
        private readonly double[] cyclic = new double[4096];
        private readonly double[] reverse = new double[4096];
        private double damping = .001;

        internal void Refine(Path path)
        {
            double[] x = [.. search.Best];
            if (path is Path.Polish or Path.Direct)
            {
                int steps = path == Path.Polish ? 64 : 192;
                int cg = path == Path.Polish ? 32 : 64;
                for (int i = 0; i < steps && !search.Expired; i++)
                    if (!Advance(x, Target, null, cg))
                        break;
                return;
            }

            // Eight moving stages, then four more at the full target.
            // The predictor uses the first solve of each moving stage.
            double[] start = new double[4096], delta = new double[4096], goal = new double[4096];
            Map(x, start);
            for (int i = 0; i < delta.Length; i++)
                delta[i] = (Target[i] - start[i]) / 8;
            for (int stage = 1; stage <= 12; stage++)
            {
                if (stage < 8)
                    for (int i = 0; i < goal.Length; i++)
                        goal[i] = start[i] + stage * delta[i];
                for (int j = 0; j < 16; j++)
                {
                    bool predict = path == Path.Predict && stage <= 8 && j == 0;
                    if (search.Expired || !Advance(x, stage < 8 ? goal : Target, predict ? delta : null, 64))
                        return;
                }
            }
        }

        // Scale each leg's step by the inverse product of the other two
        // lengths. Freeze degenerate products to avoid division by zero.
        private void Prepare(double[] x)
        {
            for (int k = 0; k < x.Length; k += 48)
            {
                double w = Weight(x, k);
                if (w < 1e-30)
                {
                    Array.Clear(unit, k, 48);
                    Array.Clear(scale, k / 16, 3);
                    continue;
                }
                for (int a = k; a < k + 48; a += 16)
                {
                    double length = Math.Sqrt(Dot(x, a, x, a));
                    scale[a / 16] = length / w;
                    for (int i = a; i < a + 16; i++)
                        unit[i] = x[i] / length;
                }
            }
            var terms = MemoryMarshal.Cast<double, Term>(unit.AsSpan());
            int q = 0;
            foreach (ref readonly Term left in terms)
                foreach (ref readonly Term right in terms)
                    gram[q++] = new(left.A.Dot(right.A), left.B.Dot(right.B), left.C.Dot(right.C));
        }

        private void Adjoint(double[] tensor, double[] result)
        {
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        cyclic[256 * j + 16 * k + i] = reverse[256 * k + 16 * i + j] = tensor[256 * i + 16 * j + k];
            var units = MemoryMarshal.Cast<double, Leg>(unit.AsSpan());
            for (int k = 0; k < unit.Length; k += 48)
                for (int m = 0; m < 3; m++)
                {
                    double[] t = m == 0 ? tensor : m == 1 ? cyclic : reverse;
                    int b = k + 16 * ((m + 1) % 3);
                    var rows = MemoryMarshal.Cast<double, Leg>(t.AsSpan());
                    ref readonly Leg leg = ref units[k / 16 + (m + 2) % 3];
                    for (int i = 0; i < 16; i++)
                    {
                        double y = 0;
                        for (int j = 0; j < 16; j++)
                            y += unit[b + j] * rows[16 * i + j].Dot(leg);
                        result[k + 16 * m + i] = y;
                    }
                }
        }

        // J'J p by pairwise contractions. Same-mode blocks are scalar
        // identities and cross-mode blocks are outer products.
        private void Normal(double[] p, double[] y)
        {
            var units = MemoryMarshal.Cast<double, Term>(unit.AsSpan());
            var directions = MemoryMarshal.Cast<double, Term>(p.AsSpan());
            var result = MemoryMarshal.Cast<double, Term>(y.AsSpan());
            int q = 0;
            for (int i = 0; i < units.Length; i++)
            {
                ref readonly Term left = ref units[i];
                Term sum = default;
                for (int j = 0; j < units.Length; j++)
                {
                    ref readonly Term d = ref directions[j];
                    ref readonly Term right = ref units[j];
                    var (a, b, c) = gram[q++];
                    double u = left.A.Dot(d.A);
                    double v = left.B.Dot(d.B);
                    double w = left.C.Dot(d.C);
                    // Keep the two additions per leg in order across all terms.
                    sum.A.Add(d.A, b * c);
                    sum.A.Add(right.A, v * c + w * b);
                    sum.B.Add(d.B, c * a);
                    sum.B.Add(right.B, u * c + w * a);
                    sum.C.Add(d.C, a * b);
                    sum.C.Add(right.C, u * b + v * a);
                }
                result[i] = sum;
            }
        }

        private readonly record struct Coefficients(double A, double B, double C);

        // A term overlays 48 consecutive doubles. Each leg occupies four
        // vectors so its dot product has the same reduction order as LiveSchedule.Dot.
        private struct Term
        {
            internal Leg A, B, C;
        }

        private struct Leg
        {
            private Vector256<double> v0, v1, v2, v3;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal readonly double Dot(in Leg other)
            {
                var sum = v0 * other.v0;
                sum += v1 * other.v1;
                sum += v2 * other.v2;
                sum += v3 * other.v3;
                return Vector256.Sum(sum);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal void Add(in Leg x, double factor)
            {
                v0 += factor * x.v0;
                v1 += factor * x.v1;
                v2 += factor * x.v2;
                v3 += factor * x.v3;
            }
        }

        private static double Inner(double[] a, double[] b)
        {
            var left = MemoryMarshal.Cast<double, Leg>(a.AsSpan());
            var right = MemoryMarshal.Cast<double, Leg>(b.AsSpan());
            double s = 0;
            for (int i = 0; i < left.Length; i++)
                s += left[i].Dot(right[i]);
            return s;
        }

        private bool Solve(int cg)
        {
            Array.Clear(step);
            r.CopyTo(direction, 0);
            double rr = Inner(r, r), stop = rr * 1e-14;
            if (!(rr > 0) || !double.IsFinite(rr))
                return false;
            // Each working vector has 48 doubles per term, so every slice is full.
            var residuals = MemoryMarshal.Cast<double, Vector512<double>>(r.AsSpan());
            var directions = MemoryMarshal.Cast<double, Vector512<double>>(direction.AsSpan());
            var products = MemoryMarshal.Cast<double, Vector512<double>>(product.AsSpan());
            var steps = MemoryMarshal.Cast<double, Vector512<double>>(step.AsSpan());
            for (int it = 0; it < cg && rr > stop; it++)
            {
                if (search.Expired)
                    return false;
                Normal(direction, product);
                double alpha = rr / (Inner(direction, product) + damping * Inner(direction, direction));
                for (int i = 0; i < residuals.Length; i++)
                {
                    var d = directions[i];
                    steps[i] += alpha * d;
                    residuals[i] -= alpha * (products[i] + damping * d);
                }
                double next = Inner(r, r);
                double beta = next / rr;
                for (int i = 0; i < residuals.Length; i++)
                    directions[i] = residuals[i] + beta * directions[i];
                rr = next;
            }
            return true;
        }

        private bool Advance(double[] x, double[] goal, double[]? increment, int cg)
        {
            Prepare(x);
            Map(x, residual);
            for (int i = 0; i < residual.Length; i++)
                residual[i] = goal[i] - residual[i];
            Adjoint(residual, gradient);
            if (increment == null)
                gradient.CopyTo(r, 0);
            else
                Adjoint(increment, r);
            if (!Solve(cg))
                return false;
            double loss = Inner(residual, residual);
            Normal(step, product);
            double slope = 2 * Inner(gradient, step), curvature = Inner(step, product);
            for (double f = 1; f >= .03125; f *= .5)
            {
                double expected = f * (slope - f * curvature);
                if (!(expected > 0))
                    continue;
                for (int i = 0; i < x.Length; i++)
                    trial[i] = x[i] + f * scale[i / 16] * step[i];
                double gain = (loss - search.TrialLoss(trial, goal)) / expected;
                if (gain > .01)
                {
                    trial.CopyTo(x, 0);
                    damping = Math.Clamp(damping * (f < 1 || gain < .25 ? 2 : gain > .75 ? .5 : 1), 1e-8, 1);
                    return true;
                }
            }
            damping = Math.Min(1, damping * 4);
            return true;
        }
    }
}
