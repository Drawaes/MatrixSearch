using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal static class LiveCrossing
{
    private const int TrialDeadlineMs = 355, SolveDeadlineMs = 370;

    internal sealed record Result(double[]? Improved, double Similarity, double TangentCosine, int Trials)
    {
        internal int Exchanges { get; init; }
        internal string? Winner { get; init; }
        // ||Jd|| relative to uniform dilation at the same mass derivative.
        internal double NullRatioA { get; init; }
        internal double NullRatioB { get; init; }
    }

    internal static Result Search(double[] a, double[] b, double target, int seed)
    {
        var timer = Stopwatch.StartNew();
        if (a is null || b is null || a.Length is not (46 * 48 or 47 * 48) || a.Length != b.Length ||
            !(target is >= 1 - 1e-10 and <= 4096))
            return new(null, 0, 0, 0);
        var x = a.ToArray();
        var y = b.ToArray();
        if (!RankGaugeFit.Balance(x, 0) || !RankGaugeFit.Balance(y, 0) ||
            !(LiveFamily.Norm(x) is >= 1 - 1e-10 and <= 4096 + 1e-10) ||
            !(LiveFamily.Norm(y) is >= 1 - 1e-10 and <= 4096 + 1e-10))
            return new(null, 0, 0, 0);

        y = Align(x, y, out double similarity);
        if (similarity < .8 || x.Zip(y).All(p => Math.Abs(p.First - p.Second) < 1e-12))
            return new(null, similarity, 0, 0);

        // Leave enough room for another balance and a different summation order.
        target = Math.Max(1 + 2e-14, target * (1 - 2e-14));
        var solver = new Solver(x.Length, timer);
        var dx = solver.Tangent(x, out double ratioA);
        var dy = solver.Tangent(y, out double ratioB);
        double cosine = Dot(dx, dy) / Math.Sqrt(Dot(dx, dx) * Dot(dy, dy));
        if (!double.IsFinite(cosine + ratioA + ratioB))
            return new(null, similarity, 0, 0);
        cosine = Math.Clamp(cosine, -1, 1);
        var px = Predict(x, dx, target);
        var py = Predict(y, dy, target);
        if (!Retract(px, target) || !Retract(py, target))
            return new(null, similarity, cosine, 0);
        var rng = new Random(seed);
        double[]? best = null;
        // The two endpoint errors may be at different norms. Compare
        // corrected trials only against other trials at the requested norm.
        double low = double.PositiveInfinity;
        string? winner = null;
        int trials = 0, exchanges = 0;
        if (Math.Abs(LiveFamily.Norm(x) - target) > Math.Abs(LiveFamily.Norm(y) - target))
            (px, py, dx, dy) = (py, px, dy, dx);

        Exchange(px, dx, dy, "exchange-near");
        Exchange(py, dy, dx, "exchange-far");
        Mix(.35 + .3 * rng.NextDouble(), "interior");
        // Proximity in norm need not predict which branch corrects better.
        double fraction = .001 * (.5 + rng.NextDouble());
        Mix(fraction, "secant-near");
        Mix(1 - fraction, "secant-far");
        if (best != null && timer.ElapsedMilliseconds < TrialDeadlineMs)
            solver.Correct(best, target, 224);

        return new(best, similarity, cosine, trials)
        { Exchanges = exchanges, Winner = winner, NullRatioA = ratioA, NullRatioB = ratioB };

        void Exchange(double[] start, double[] own, double[] other, string name)
        {
            if (timer.ElapsedMilliseconds >= TrialDeadlineMs)
                return;
            var z = solver.Exchange(start, own, other, rng);
            if (z != null)
                Try(z, name, true);
        }

        void Mix(double fraction, string name)
        {
            var z = new double[x.Length];
            for (int i = 0; i < z.Length; i++)
                z[i] = px[i] + fraction * (py[i] - px[i]);
            Try(z, name);
        }

        void Try(double[] z, string name, bool exchange = false)
        {
            if (timer.ElapsedMilliseconds >= TrialDeadlineMs || !Retract(z, target))
                return;
            if (exchange)
                exchanges++;
            trials++;
            double error = solver.Correct(z, target, 112);
            if (!(error < low))
                return;
            low = error;
            best = z;
            winner = name;
        }
    }

    // Among the four sign choices preserving a product, flip the least
    // correlated leg if the independently preferred signs have odd parity.
    private static double[] Align(double[] x, double[] y, out double similarity)
    {
        var map = LiveFamily.Assign(x, y, out similarity);
        var aligned = new double[y.Length];
        for (int t = 0; t < x.Length; t += 48)
        {
            double parity = 1, weakest = double.PositiveInfinity;
            int flip = t;
            for (int l = t; l < t + 48; l += 16)
            {
                int source = 48 * map[t / 48] + l - t;
                double dot = Dot(x.AsSpan(l, 16), y.AsSpan(source, 16));
                if (Math.Abs(dot) < weakest)
                    (weakest, flip) = (Math.Abs(dot), l);
                double sign = Math.CopySign(1, dot);
                parity *= sign;
                for (int j = 0; j < 16; j++)
                    aligned[l + j] = sign * y[source + j];
            }
            for (int j = flip; j < flip + 16; j++)
                aligned[j] *= parity;
        }
        similarity = Math.Clamp(similarity, 0, 1);
        return aligned;
    }

    private static double Dot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
            sum += x[i] * y[i];
        return sum;
    }

    private static bool Retract(double[] x, double target)
    {
        if (!RankGaugeFit.Balance(x, 0))
            return false;
        double scale = Math.Cbrt(target / LiveFamily.Norm(x));
        for (int i = 0; i < x.Length; i++)
            x[i] *= scale;
        double norm = LiveFamily.Norm(x);
        return norm is >= 1 and <= 4096 && Math.Abs(norm - target) <= 1e-10;
    }

    // d is expressed in tensor units per unit of total mass. Advance term
    // masses linearly and extrapolate unit legs linearly in reciprocal mass.
    private static double[] Predict(double[] x, double[] d, double target)
    {
        var z = new double[x.Length];
        double delta = 8 * (target - LiveFamily.Norm(x));
        for (int t = 0; t < x.Length; t += 48)
        {
            double w = LiveFamily.Weight(x, t), length = Math.Cbrt(w);
            double slope = Dot(x.AsSpan(t, 48), d.AsSpan(t, 48)) / length;
            double next = Math.Max(.05 * w, w + delta * slope);
            for (int l = t; l < t + 48; l += 16)
            {
                double radial = Dot(x.AsSpan(l, 16), d.AsSpan(l, 16)) / length;
                for (int i = l; i < l + 16; i++)
                {
                    double u = x[i] / length;
                    z[i] = u + delta / next * (d[i] - radial * u);
                }
                var leg = z.AsSpan(l, 16);
                double scale = Math.Cbrt(next) / Math.Sqrt(Dot(leg, leg));
                for (int i = l; i < l + 16; i++)
                    z[i] *= scale;
            }
        }
        return z;
    }

    // In unit-column coordinates the gradient of total mass is the stack
    // of unit legs. Use projected CG for both null fitting and correction.
    private sealed class Solver(int n, Stopwatch timer)
    {
        private readonly double[] unit = new double[n], scale = new double[n / 48];
        private readonly double[] image = new double[4096], step = new double[n], trial = new double[n];
        private readonly double[] r = new double[n], p = new double[n], normal = new double[n];

        private void SetPoint(double[] x)
        {
            for (int t = 0; t < n; t += 48)
            {
                double length = Math.Cbrt(LiveFamily.Weight(x, t));
                scale[t / 48] = 1 / (length * length);
                for (int j = t; j < t + 48; j++)
                    unit[j] = x[j] / length;
            }
        }

        private void Project(double[] v)
        {
            double c = Dot(unit, v) / (n / 16);
            for (int i = 0; i < n; i++)
                v[i] -= c * unit[i];
        }

        internal double[] Tangent(double[] x, out double ratio)
        {
            SetPoint(x);
            // Start at uniform dilation (mass derivative one). Subtract
            // the fixed-mass least-squares fit to its tensor derivative.
            var d = new double[n];
            double mass = 8 * LiveFamily.Norm(x);
            for (int i = 0; i < n; i++)
                d[i] = x[i] / (3 * mass * scale[i / 48]);
            Apply(d);
            double initial = Dot(image, image);
            Solve(160);
            for (int i = 0; i < n; i++)
                d[i] -= step[i];
            Apply(d);
            ratio = Math.Sqrt(Dot(image, image) / Math.Max(initial, 1e-30));
            return d;
        }

        internal double[]? Exchange(double[] x, double[] own, double[] other, Random rng)
        {
            SetPoint(x);
            // Cancel the imported mass change with the local tangent. Keep
            // the part of this difference that is nearly null at the receiver.
            double slope = Dot(unit, own);
            if (Math.Abs(slope) < 1e-10)
                return null;
            double c = Dot(unit, other) / slope;
            var d = new double[n];
            for (int i = 0; i < n; i++)
                d[i] = other[i] - c * own[i];
            // Remove reciprocal rescalings of the receiving legs. These
            // exact gauge nulls would otherwise survive every CG iteration.
            for (int t = 0; t < n; t += 48)
            {
                double mean = Dot(unit.AsSpan(t, 48), d.AsSpan(t, 48)) / 3;
                for (int l = t; l < t + 48; l += 16)
                {
                    double excess = Dot(unit.AsSpan(l, 16), d.AsSpan(l, 16)) - mean;
                    for (int i = l; i < l + 16; i++)
                        d[i] -= excess * unit[i];
                }
            }
            Project(d);
            Apply(d);
            Solve(64);
            for (int i = 0; i < n; i++)
                d[i] -= step[i];
            Apply(d);
            double amplitude = (.02 + .18 * rng.NextDouble()) * 8 * LiveBorder.FamilyError(x)
                / Math.Max(1e-20, Math.Sqrt(Dot(image, image)));
            for (int t = 0; t < n; t += 48)
            {
                var term = d.AsSpan(t, 48);
                double length = Math.Sqrt(Dot(term, term));
                if (length > 0)
                    amplitude = Math.Min(amplitude, .05 * LiveFamily.Weight(x, t) / length);
            }
            amplitude *= rng.Next(2) == 0 ? -1 : 1;
            for (int i = 0; i < n; i++)
                d[i] = x[i] + amplitude * scale[i / 48] * d[i];
            return d;
        }

        internal double Correct(double[] x, double target, int iterations)
        {
            double initial = LiveBorder.FamilyError(x), error = initial;
            for (int pass = 0; pass < 2 && timer.ElapsedMilliseconds < SolveDeadlineMs; pass++)
            {
                SetPoint(x);
                // Varying the third leg by itself reproduces the full
                // product, so this application gives F(x) before subtracting T.
                for (int i = 0; i < n; i++)
                    step[i] = i % 48 < 32 ? 0 : x[i] / scale[i / 48];
                Apply(step);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 4; k++)
                            image[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= 1;
                Solve(iterations);
                bool accepted = false;
                for (double a = 1; a >= .125; a *= .5)
                {
                    for (int i = 0; i < n; i++)
                        trial[i] = x[i] - a * scale[i / 48] * step[i];
                    if (!Retract(trial, target))
                        continue;
                    double next = LiveBorder.FamilyError(trial);
                    if (!(next < error))
                        continue;
                    trial.CopyTo(x, 0);
                    error = next;
                    accepted = true;
                    break;
                }
                if (!accepted)
                    break;
            }
            return error < initial || error == 0 ? error : double.PositiveInfinity;
        }

        private void Solve(int iterations)
        {
            Adjoint(r);
            Project(r);
            r.CopyTo(p, 0);
            Array.Clear(step);
            double rr = Dot(r, r);
            const double ridge = 1e-8;
            for (int k = 0; k < iterations && rr > 1e-30 && timer.ElapsedMilliseconds < SolveDeadlineMs; k++)
            {
                Apply(p);
                Adjoint(normal);
                Project(normal);
                double alpha = rr / (Dot(image, image) + ridge * Dot(p, p));
                for (int i = 0; i < n; i++)
                {
                    step[i] += alpha * p[i];
                    r[i] -= alpha * (normal[i] + ridge * p[i]);
                }
                double next = Dot(r, r);
                for (int i = 0; i < n; i++)
                    p[i] = r[i] + next / rr * p[i];
                rr = next;
            }
            Project(step);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Apply(double[] v)
        {
            Array.Clear(image);
            for (int t = 0; t < n; t += 48)
            {
                var c0 = Vector512.LoadUnsafe(ref unit[t + 32]);
                var c1 = Vector512.LoadUnsafe(ref unit[t + 40]);
                var d0 = Vector512.LoadUnsafe(ref v[t + 32]);
                var d1 = Vector512.LoadUnsafe(ref v[t + 40]);
                for (int i = t; i < t + 16; i++)
                    for (int j = t + 16; j < t + 32; j++)
                    {
                        double ab = unit[i] * unit[j], d = v[i] * unit[j] + unit[i] * v[j];
                        int k = 256 * (i - t) + 16 * (j - t - 16);
                        (Vector512.LoadUnsafe(ref image[k]) + d * c0 + ab * d0).StoreUnsafe(ref image[k]);
                        (Vector512.LoadUnsafe(ref image[k + 8]) + d * c1 + ab * d1).StoreUnsafe(ref image[k + 8]);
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
                var d0 = Vector512<double>.Zero;
                var d1 = Vector512<double>.Zero;
                for (int i = t; i < t + 16; i++)
                    for (int j = t + 16; j < t + 32; j++)
                    {
                        int k = 256 * (i - t) + 16 * (j - t - 16);
                        var r0 = Vector512.LoadUnsafe(ref image[k]);
                        var r1 = Vector512.LoadUnsafe(ref image[k + 8]);
                        double dot = Vector512.Sum(r0 * c0 + r1 * c1), ab = unit[i] * unit[j];
                        v[i] += dot * unit[j];
                        v[j] += dot * unit[i];
                        d0 += ab * r0;
                        d1 += ab * r1;
                    }
                d0.StoreUnsafe(ref v[t + 32]);
                d1.StoreUnsafe(ref v[t + 40]);
            }
        }
    }
}
