using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.InteropServices;

internal static partial class LiveSchedule
{
    private enum Path { Polish, Direct, Ramp, Predict }

    // Matrix-free Levenberg-Marquardt from Discovery/Continuation. Keep
    // scratch buffers local to the call and reuse them across all solves.
    private sealed class Lm(Search search)
    {
        private readonly int rank = search.Rank;
        private readonly double[] unit = new double[search.Best.Length];
        private readonly double[] scale = new double[3 * search.Rank];
        private readonly double[] gram = new double[3 * search.Rank * search.Rank];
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
                    if (!Advance(x, Target, null, cg)) break;
                return;
            }

            // Eight moving stages, then four more at the full target.
            // The predictor uses the first solve of each moving stage.
            double[] start = new double[4096], delta = new double[4096], goal = new double[4096];
            Map(x, start);
            for (int i = 0; i < delta.Length; i++) delta[i] = (Target[i] - start[i]) / 8;
            for (int stage = 1; stage <= 12; stage++)
            {
                if (stage < 8)
                    for (int i = 0; i < goal.Length; i++) goal[i] = start[i] + stage * delta[i];
                for (int j = 0; j < 16; j++)
                {
                    bool predict = path == Path.Predict && stage <= 8 && j == 0;
                    if (search.Expired || !Advance(x, stage < 8 ? goal : Target, predict ? delta : null, 64)) return;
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
                    for (int i = a; i < a + 16; i++) unit[i] = x[i] / length;
                }
            }
            for (int i = 0; i < rank; i++)
                for (int j = 0; j < rank; j++)
                    for (int m = 0; m < 3; m++)
                        gram[(i * rank + j) * 3 + m] = Dot(unit, 48 * i + 16 * m, unit, 48 * j + 16 * m);
        }

        private void Adjoint(double[] tensor, double[] result)
        {
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        cyclic[256 * j + 16 * k + i] = reverse[256 * k + 16 * i + j] = tensor[256 * i + 16 * j + k];
            for (int k = 0; k < unit.Length; k += 48)
                for (int m = 0; m < 3; m++)
                {
                    double[] t = m == 0 ? tensor : m == 1 ? cyclic : reverse;
                    int b = k + (16 * m + 16) % 48, c = k + (16 * m + 32) % 48;
                    for (int i = 0; i < 16; i++)
                    {
                        double y = 0;
                        for (int j = 0; j < 16; j++) y += unit[b + j] * Dot(t, 256 * i + 16 * j, unit, c);
                        result[k + 16 * m + i] = y;
                    }
                }
        }

        // J'J p by pairwise contractions. Same-mode blocks are scalar
        // identities and cross-mode blocks are outer products.
        private void Normal(double[] p, double[] y)
        {
            for (int i = 0; i < rank; i++)
            {
                // Each block row has three independent accumulators. Keep them local
                // across j and retain the two additions per leg in their original order.
                int o = 48 * i;
                LegSum aSum = default, bSum = default, cSum = default;
                for (int j = 0; j < rank; j++)
                {
                    int k = 48 * j, q = (i * rank + j) * 3;
                    double a = gram[q], b = gram[q + 1], c = gram[q + 2];
                    double u = Dot(unit, o, p, k);
                    double v = Dot(unit, o + 16, p, k + 16);
                    double w = Dot(unit, o + 32, p, k + 32);
                    aSum.Add(p, k, b * c);
                    aSum.Add(unit, k, v * c + w * b);
                    bSum.Add(p, k + 16, c * a);
                    bSum.Add(unit, k + 16, u * c + w * a);
                    cSum.Add(p, k + 32, a * b);
                    cSum.Add(unit, k + 32, u * b + v * a);
                }
                aSum.Store(y, o);
                bSum.Store(y, o + 16);
                cSum.Store(y, o + 32);
            }
        }

        private struct LegSum
        {
            private Vector512<double> lo, hi;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal void Add(double[] x, int offset, double factor)
            {
                var scale = Vector512.Create(factor);
                lo += scale * Vector512.LoadUnsafe(ref x[offset]);
                hi += scale * Vector512.LoadUnsafe(ref x[offset + 8]);
            }

            internal readonly void Store(double[] y, int offset)
            {
                lo.StoreUnsafe(ref y[offset]);
                hi.StoreUnsafe(ref y[offset + 8]);
            }
        }

        private static double Inner(double[] a, double[] b)
        {
            double s = 0;
            for (int i = 0; i < a.Length; i += 16) s += Dot(a, i, b, i);
            return s;
        }

        private bool Solve(int cg)
        {
            Array.Clear(step);
            r.CopyTo(direction, 0);
            double rr = Inner(r, r), stop = rr * 1e-14;
            if (!(rr > 0) || !double.IsFinite(rr)) return false;
            // Each working vector has 48 doubles per term, so every slice is full.
            var residuals = MemoryMarshal.Cast<double, Vector512<double>>(r.AsSpan());
            var directions = MemoryMarshal.Cast<double, Vector512<double>>(direction.AsSpan());
            var products = MemoryMarshal.Cast<double, Vector512<double>>(product.AsSpan());
            var steps = MemoryMarshal.Cast<double, Vector512<double>>(step.AsSpan());
            for (int it = 0; it < cg && rr > stop; it++)
            {
                if (search.Expired) return false;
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
                for (int i = 0; i < residuals.Length; i++) directions[i] = residuals[i] + beta * directions[i];
                rr = next;
            }
            return true;
        }

        private bool Advance(double[] x, double[] goal, double[]? increment, int cg)
        {
            Prepare(x);
            Map(x, residual);
            for (int i = 0; i < residual.Length; i++) residual[i] = goal[i] - residual[i];
            Adjoint(residual, gradient);
            if (increment == null) gradient.CopyTo(r, 0);
            else Adjoint(increment, r);
            if (!Solve(cg)) return false;
            double loss = Inner(residual, residual);
            Normal(step, product);
            double slope = 2 * Inner(gradient, step), curvature = Inner(step, product);
            for (double f = 1; f >= .03125; f *= .5)
            {
                double expected = f * (slope - f * curvature);
                if (!(expected > 0)) continue;
                for (int i = 0; i < x.Length; i++) trial[i] = x[i] + f * scale[i / 16] * step[i];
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
