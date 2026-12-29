internal static class LiveSharedResidual
{
    internal sealed record Result(double[] Factors, int Parent, double Cosine, int Trials, int SecondOrder, int GroupSize);
    private sealed record Leader(int Index, double[] X, int[] Active, double[] Residual, double Error);
    private static readonly double[] Target = Array.ConvertAll(Formulas.Target(4), x => (double)x);

    private static double Dot(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++)
            s += a[i] * b[i];
        return s;
    }

    private static void Accumulate(double[] residual, double[] x, int t, double sign)
    {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                double ab = sign * x[t + i] * x[t + 16 + j];
                int row = i * 256 + j * 16;
                for (int k = 0; k < 16; k++)
                    residual[row + k] += ab * x[t + 32 + k];
            }
    }

    private static double Mass(ReadOnlySpan<double> x)
    {
        double product = 1;
        for (int l = 0; l < 48; l += 16)
            product *= Dot(x.Slice(l, 16), x.Slice(l, 16));
        return Math.Sqrt(product);
    }

    private static bool Feasible(double[] x)
    {
        double sum = 0;
        for (int t = 0; t < x.Length; t += 48)
            sum += Mass(x.AsSpan(t, 48));
        return sum <= 8 * 4096;
    }

    // At most two parents x three groups x (six fit + twelve curvature)
    // attempts. Cosine is the strongest included peer, zero for a solo fit.
    internal static Result? Search(double[][] leaders, int seed)
    {
        // Two ranks, ten live caps each. Keep caller indices through filtering.
        List<Leader> pool = [];
        for (int i = 0; i < leaders.Length && pool.Count < 20; i++)
        {
            var x = leaders[i];
            if (x == null || (x.Length != 47 * 48 && x.Length != 46 * 48) || !Feasible(x) ||
                pool.Any(p => x.AsSpan().SequenceEqual(p.X)))
                continue;
            int[] active = Enumerable.Range(0, x.Length / 48)
                .Where(t => Mass(x.AsSpan(t * 48, 48)) > 1e-12).ToArray();
            if (active.Length < 2)
                continue;
            var r = (double[])Target.Clone();
            for (int t = 0; t < x.Length; t += 48)
                Accumulate(r, x, t, -1);
            double e = Math.Sqrt(Dot(r, r));
            if (e > 0 && double.IsFinite(e))
                pool.Add(new(i, x, active, r, e));
        }

        var rng = new Random(seed);
        Result? best = null;
        double low = double.PositiveInfinity;
        int trials = 0, second = 0;
        var scratch = new double[4096];
        // Include the lowest error and rotate the other tier across calls.
        if (pool.Count == 0)
            return null;
        pool.Sort((a, b) => a.Error.CompareTo(b.Error));
        if (pool.Count > 2)
        {
            int tier = rng.Next(1, pool.Count);
            (pool[1], pool[tier]) = (pool[tier], pool[1]);
        }
        foreach (var parent in pool.Take(2))
        {
            // Give aligned tiers equal weight regardless of residual scale.
            var common = new double[4096];
            double cosine = 0;
            foreach (var peer in pool)
            {
                if (peer == parent || peer.X.Length != parent.X.Length)
                    continue;
                double c = Dot(parent.Residual, peer.Residual) / parent.Error / peer.Error;
                if (!(c >= .9))
                    continue;
                cosine = Math.Max(cosine, Math.Min(1, c));
                for (int h = 0; h < common.Length; h++)
                    common[h] += peer.Residual[h] / peer.Error;
            }
            for (int h = 0; h < common.Length; h++)
                common[h] += parent.Residual[h] / parent.Error;
            var terms = parent.Active.Select(t => new Term(t * 48, parent.X, common)).ToArray();
            var trial = new double[parent.X.Length];
            for (int pass = 0; pass < 3; pass++)
            {
                var group = Group(terms, pass, rng);
                // Cache the target minus the frozen complement. Evaluate all
                // three legs at every trial, including the cubic term.
                var local = (double[])parent.Residual.Clone();
                foreach (var t in group)
                    Accumulate(local, parent.X, t.Offset, 1);
                var lower = Factor(group, pass == 1 ? 1e-5 : 1e-8);
                var fit = Solve(lower, Adjoint(group, parent.Residual));
                var acceleration = Solve(lower, Adjoint(group, Quadratic(group, fit)));
                var bend = Curvature(group, lower, rng);
                var quadratic = Quadratic(group, bend);
                var correction = Solve(lower, Adjoint(group, quadratic));

                void Try(double[] direction, double step, double[]? adjust)
                {
                    parent.X.CopyTo(trial, 0);
                    for (int p = 0; p < group.Length; p++)
                        for (int i = 0; i < 48; i++)
                        {
                            int j = p * 48 + i;
                            double d = step * direction[j];
                            if (adjust != null)
                                d -= step * step * adjust[j];
                            trial[group[p].Offset + i] += d * group[p].Scale[i / 16];
                        }
                    trials++;
                    if (adjust != null)
                        second++;
                    if (!Feasible(trial) || trial.AsSpan().SequenceEqual(parent.X))
                        return;
                    local.CopyTo(scratch, 0);
                    foreach (var t in group)
                        Accumulate(scratch, trial, t.Offset, -1);
                    double error = Dot(scratch, scratch);
                    if (!(error < low))
                        return;
                    low = error;
                    best = new((double[])trial.Clone(), parent.Index, cosine, 0, 0, group.Length);
                }

                for (double step = 1; step >= .0625; step *= .25)
                {
                    Try(fit, step, null);
                    Try(fit, step, acceleration);
                }
                double magnitude = Math.Sqrt(parent.Error / Math.Max(1e-16, Math.Sqrt(Dot(quadratic, quadratic))));
                for (int p = 0; p < group.Length; p++)
                {
                    var d = bend.AsSpan(48 * p, 48);
                    magnitude = Math.Min(magnitude, group[p].Weight / Math.Sqrt(Dot(d, d)));
                }
                for (int k = 0; k < 6; k++, magnitude *= .2)
                {
                    Try(bend, magnitude, correction);
                    Try(bend, -magnitude, correction);
                }
            }
        }
        return best == null ? null : best with { Trials = trials, SecondOrder = second };
    }

    // A unit coordinate step changes one leg by the reciprocal of the other
    // two lengths. J then has unit columns even under extreme leg rescaling.
    private sealed class Term
    {
        internal readonly int Offset;
        internal readonly double Weight, Strength;
        internal readonly double[] Unit = new double[48], Scale = new double[3];
        internal readonly double[] Mixed = new double[3 * 256];

        internal Term(int offset, double[] x, double[] common)
        {
            Offset = offset;
            Weight = Mass(x.AsSpan(offset, 48));
            for (int l = 0; l < 3; l++)
            {
                var v = x.AsSpan(offset + 16 * l, 16);
                double n = Math.Sqrt(Dot(v, v));
                Scale[l] = n / Weight;
                for (int i = 0; i < 16; i++)
                    Unit[l * 16 + i] = v[i] / n;
            }
            // Contract just one leg. Each block measures how a simultaneous
            // change of the other two legs reaches the common residual.
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        double r = common[i * 256 + j * 16 + k];
                        Mixed[i * 16 + j] += r * Unit[32 + k];
                        Mixed[256 + j * 16 + k] += r * Unit[i];
                        Mixed[512 + k * 16 + i] += r * Unit[16 + j];
                    }
            Strength = Math.Sqrt(Dot(Mixed, Mixed));
        }
    }

    private static Term[] Group(Term[] terms, int pass, Random rng)
    {
        double Score(Term t) => t.Strength * (pass == 0 ? 1 : Math.Sqrt(t.Weight) * (.5 + rng.NextDouble()));
        var anchor = terms.MaxBy(Score)!;
        double Coupling(Term t)
        {
            double sum = 0;
            for (int l = 0; l < 48; l += 16)
            {
                double c = Dot(anchor.Unit.AsSpan(l, 16), t.Unit.AsSpan(l, 16));
                sum += c * c;
            }
            return (.05 + sum) * Score(t);
        }
        return [anchor, .. terms.Where(t => t != anchor).OrderByDescending(Coupling).Take(4)];
    }

    // Factor the joint damped J'J. Different products couple through the
    // inner products of their unchanged legs, including off-axis blocks.
    private static double[] Factor(Term[] group, double ridge)
    {
        int n = group.Length * 48;
        var l = new double[n * n];
        Span<double> dots = stackalloc double[3];
        for (int a = 0; a < n; a += 16)
            for (int b = 0; b <= a; b += 16)
            {
                var u = group[a / 48].Unit;
                var v = group[b / 48].Unit;
                int x = a / 16 % 3, y = b / 16 % 3;
                for (int k = 0; k < 3; k++)
                    dots[k] = Dot(u.AsSpan(k * 16, 16), v.AsSpan(k * 16, 16));
                for (int i = 0; i < 16; i++)
                {
                    if (x == y)
                        l[(a + i) * n + b + i] = dots[(x + 1) % 3] * dots[(x + 2) % 3];
                    else
                        for (int j = 0; j < 16; j++)
                            l[(a + i) * n + b + j] = dots[3 - x - y] * v[x * 16 + i] * u[y * 16 + j];
                }
            }
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                double s = l[i * n + j] - Dot(l.AsSpan(i * n, j), l.AsSpan(j * n, j));
                l[i * n + j] = i == j ? Math.Sqrt(s + ridge) : s / l[j * n + j];
            }
        return l;
    }

    private static double[] Solve(double[] l, double[] d)
    {
        int n = d.Length;
        for (int i = 0; i < n; i++)
            d[i] = (d[i] - Dot(l.AsSpan(i * n, i), d.AsSpan(0, i))) / l[i * n + i];
        for (int i = n - 1; i >= 0; i--)
        {
            d[i] /= l[i * n + i];
            for (int j = 0; j < i; j++)
                d[j] -= d[i] * l[i * n + j];
        }
        return d;
    }

    // Seek positive residual curvature relative to first-order tensor motion.
    // Apply (J'J + ridge I)^-1 <common,D²F> and mix with the previous
    // direction to suppress large negative eigenvalues.
    private static double[] Curvature(Term[] group, double[] l, Random rng)
    {
        var d = new double[group.Length * 48];
        var h = new double[d.Length];
        for (int j = 0; j < d.Length; j++)
            d[j] = rng.NextDouble() - .5;
        for (int step = 0; step < 10; step++)
        {
            Array.Clear(h);
            for (int p = 0; p < group.Length; p++)
                for (int axis = 0; axis < 3; axis++)
                    for (int i = 0; i < 16; i++)
                        for (int j = 0; j < 16; j++)
                        {
                            int a = 48 * p + axis * 16 + i, b = 48 * p + (axis + 1) % 3 * 16 + j;
                            double c = group[p].Mixed[axis * 256 + i * 16 + j] / group[p].Weight;
                            h[a] += c * d[b];
                            h[b] += c * d[a];
                        }
            Solve(l, h);
            double norm = Math.Sqrt(Dot(h, h));
            if (!(norm > 0))
                break;
            for (int i = 0; i < d.Length; i++)
                d[i] = h[i] / norm + (step == 0 ? 0 : .75 * d[i]);
            norm = Math.Sqrt(Dot(d, d));
            for (int i = 0; i < d.Length; i++)
                d[i] /= norm;
        }
        return d;
    }

    // Cancel the part of the quadratic tensor in the joint Jacobian range
    // with an O(step²) adjustment of all selected terms.
    private static double[] Quadratic(Term[] group, double[] d)
    {
        var q = new double[4096];
        for (int p = 0; p < group.Length; p++)
        {
            var u = group[p].Unit;
            var v = d.AsSpan(48 * p, 48);
            for (int i = 0; i < 16; i++)
                for (int j = 16; j < 32; j++)
                    for (int k = 32; k < 48; k++)
                        q[i * 256 + (j - 16) * 16 + k - 32] += (v[i] * v[j] * u[k] +
                            (v[i] * u[j] + u[i] * v[j]) * v[k]) / group[p].Weight;
        }
        return q;
    }

    private static double[] Adjoint(Term[] group, double[] r)
    {
        var d = new double[group.Length * 48];
        for (int p = 0; p < group.Length; p++)
        {
            var u = group[p].Unit;
            var v = d.AsSpan(48 * p, 48);
            for (int i = 0; i < 16; i++)
                for (int j = 16; j < 32; j++)
                    for (int k = 32; k < 48; k++)
                    {
                        double e = r[i * 256 + (j - 16) * 16 + k - 32];
                        v[i] += e * u[j] * u[k];
                        v[j] += e * u[k] * u[i];
                        v[k] += e * u[i] * u[j];
                    }
        }
        return d;
    }
}
