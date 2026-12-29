using System.Numerics;

internal static class LiveCollective
{
    // Ratio = ||sum T_i||_F / sqrt(sum ||T_i||_F^2). Smaller is better.
    internal sealed record Result(int[] Group, double Ratio, double[]? Improved);

    internal static Result Search(double[] factors, int seed)
    {
        if (factors.Length is not (46 * 48 or 47 * 48) || !factors.All(double.IsFinite))
            return new([], 1, null);

        var terms = Enumerable.Range(0, factors.Length / 48).Select(i => new Term(factors, i))
            .Where(t => t.Weight > 0 && double.IsFinite(t.Weight)).ToArray();
        if (terms.Length < 8)
            return new([], 1, null);

        var (group, ratio) = Discover(factors, terms, seed);
        if (group.Length == 0)
            return new([], 1, null);
        return new(group, ratio, Refine(factors, group));
    }

    private static double Dot(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double s = 0;
        for (int k = 0; k < a.Length; k++)
            s += a[k] * b[k];
        return s;
    }

    private sealed class Term
    {
        internal readonly int Index;
        internal readonly double Weight;
        internal readonly double[] Unit = new double[48], Scale = new double[3];

        internal Term(double[] x, int index)
        {
            Index = index;
            Weight = 1;
            for (int l = 0; l < 3; l++)
            {
                var leg = x.AsSpan(index * 48 + l * 16, 16);
                double length = Math.Sqrt(Dot(leg, leg));
                if (!(length > 0))
                {
                    Weight = 0;
                    return;
                }
                Weight *= length;
                Scale[l] = length;
                for (int k = 0; k < 16; k++)
                    Unit[16 * l + k] = leg[k] / length;
            }
            // A displacement of one unit has unit tensor derivative on each axis.
            for (int l = 0; l < 3; l++)
                Scale[l] /= Weight;
        }

        internal double Cos(Term other, int l) =>
            Dot(Unit.AsSpan(16 * l, 16), other.Unit.AsSpan(16 * l, 16));
    }

    private static (int[], double) Discover(double[] x, Term[] terms, int seed)
    {
        int n = terms.Length;
        var gram = new double[n, n];
        var weighted = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                double c = 1;
                for (int l = 0; l < 3; l++)
                    c *= terms[i].Cos(terms[j], l);
                gram[i, j] = gram[j, i] = c;
                weighted[i, j] = weighted[j, i] = c * terms[i].Weight * terms[j].Weight;
            }

        var scores = new Dictionary<ulong, double>();
        var projection = new double[n];
        int[] indices = Enumerable.Range(0, n).ToArray();
        // For each anchor, (G + lambda I)^-1 e_i, rescaled to coefficient
        // one at i, minimizes regularized tensor energy at that anchor.
        // Positive coefficients preserve the original signs of the terms.
        foreach (double ridge in new[] { 1e-10, 1e-4, .01 })
        {
            var lower = Cholesky(gram, ridge);
            for (int i = 0; i < n; i++)
            {
                var v = new double[n];
                v[i] = 1;
                Solve(lower, v, 1, 0);
                Grow(indices.OrderByDescending(j => v[j]).ToArray());
                Grow(indices.OrderByDescending(j => v[j] / terms[j].Weight).ToArray());
            }
        }
        // Explore combinations of several weak dependencies, including
        // groups whose coefficients spread across several inverse columns.
        var rng = new Random(seed);
        foreach (int i in indices)
        {
            Grow([i]);
            Grow([i, (i + rng.Next(1, n)) % n]);
        }

        void Grow(int[] order)
        {
            Array.Clear(projection);
            ulong mask = 0;
            double energy = 0, mass = 0;
            for (int k = 0; k < Math.Min(n, 32); k++)
            {
                int p = k < order.Length ? order[k] : -1;
                if (p < 0)
                {
                    double best = double.PositiveInfinity;
                    foreach (int j in indices)
                    {
                        if ((mask & (1UL << j)) != 0)
                            continue;
                        double q = (energy + 2 * projection[j] + weighted[j, j]) / (mass + weighted[j, j]);
                        if (q < best)
                        {
                            best = q;
                            p = j;
                        }
                    }
                    if (p < 0)
                        break;
                }
                mask |= 1UL << p;
                energy += 2 * projection[p] + weighted[p, p];
                mass += weighted[p, p];
                foreach (int j in indices)
                    projection[j] += weighted[p, j];
                if (k >= 7)
                    scores.TryAdd(mask, energy / mass);
            }
        }

        // Improve the lowest-energy supports by exchanging one term
        // at a time. Recompute projections after each accepted exchange.
        foreach (ulong start in scores.OrderBy(p => p.Value).Take(128).Select(p => p.Key).ToArray())
        {
            ulong mask = start;
            for (int pass = 0; pass < 12; pass++)
            {
                Array.Clear(projection);
                double energy = 0, mass = 0;
                foreach (int i in indices)
                {
                    if ((mask & (1UL << i)) == 0)
                        continue;
                    energy += weighted[i, i] + 2 * projection[i];
                    mass += weighted[i, i];
                    foreach (int j in indices)
                        projection[j] += weighted[i, j];
                }
                double best = energy / mass;
                ulong next = mask;
                foreach (int i in indices)
                {
                    if ((mask & (1UL << i)) == 0)
                        continue;
                    double e = energy - 2 * projection[i] + weighted[i, i];
                    double m = mass - weighted[i, i];
                    foreach (int j in indices)
                    {
                        if ((mask & (1UL << j)) != 0)
                            continue;
                        double q = (e + 2 * (projection[j] - weighted[i, j]) + weighted[j, j]) / (m + weighted[j, j]);
                        if (!(q < best))
                            continue;
                        best = q;
                        next = mask ^ (1UL << i) ^ (1UL << j);
                    }
                }
                if (next == mask)
                    break;
                scores.TryAdd(next, best);
                mask = next;
            }
        }

        // Avoid subtractive cancellation in the Gram energy at near-zero.
        int[] bestGroup = [];
        double bestRatio = double.PositiveInfinity;
        var tensor = new double[4096];
        foreach (ulong mask in scores.OrderBy(pair => pair.Value).Take(12).Select(pair => pair.Key))
        {
            Array.Clear(tensor);
            double mass = 0;
            foreach (int i in indices)
            {
                if ((mask & (1UL << i)) == 0)
                    continue;
                Add(tensor, x, terms[i].Index);
                mass += terms[i].Weight * terms[i].Weight;
            }
            double ratio = Math.Sqrt(Dot(tensor, tensor) / mass);
            if (!(ratio < bestRatio))
                continue;
            bestRatio = ratio;
            bestGroup = indices.Where(i => (mask & (1UL << i)) != 0).Select(i => terms[i].Index).ToArray();
        }
        return (bestGroup, bestRatio);
    }

    private static void Add(double[] tensor, double[] x, int term)
    {
        int t = 48 * term;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                var ab = new Vector<double>(x[t + i] * x[t + 16 + j]);
                int row = 256 * i + 16 * j;
                for (int k = 0; k < 16; k += Vector<double>.Count)
                    (new Vector<double>(tensor, row + k) + ab * new Vector<double>(x, t + 32 + k)).CopyTo(tensor, row + k);
            }
    }

    private static double Loss(double[] x, double[] r)
    {
        Array.Clear(r);
        for (int i = 0; i < x.Length / 48; i++)
            Add(r, x, i);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    r[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i]--;
        return Dot(r, r);
    }

    private static double[,] Cholesky(double[,] gram, double ridge)
    {
        int n = gram.GetLength(0);
        var l = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                double v = gram[i, j];
                for (int k = 0; k < j; k++)
                    v -= l[i, k] * l[j, k];
                l[i, j] = i == j ? Math.Sqrt(v + ridge) : v / l[j, j];
            }
        return l;
    }

    // One right hand side for discovery, 16 per axis for preconditioning.
    private static void Solve(double[,] l, double[] b, int width, int start)
    {
        int n = l.GetLength(0);
        for (int i = 0; i < n; i++)
        {
            int p = start + i * width;
            for (int j = 0; j < i; j++)
                for (int k = 0; k < width; k++)
                    b[p + k] -= l[i, j] * b[start + j * width + k];
            for (int k = 0; k < width; k++)
                b[p + k] /= l[i, i];
        }
        for (int i = n - 1; i >= 0; i--)
        {
            int p = start + i * width;
            for (int j = i + 1; j < n; j++)
                for (int k = 0; k < width; k++)
                    b[p + k] -= l[j, i] * b[start + j * width + k];
            for (int k = 0; k < width; k++)
                b[p + k] /= l[i, i];
        }
    }

    private static double[]? Refine(double[] original, int[] group)
    {
        double budget = 8 * 4096;
        for (int i = 0; i < original.Length / 48; i++)
            if (!group.Contains(i))
                budget -= Weight(original, i);
        if (!(budget > 0))
            return null;
        var x = original;
        var r = new double[4096];
        double loss = Loss(x, r);
        double ridge = 1e-7;
        for (int pass = 0; pass < 3 && loss > 0; pass++)
        {
            var terms = group.Select(i => new Term(x, i)).ToArray();
            if (terms.Any(t => !(t.Weight > 0)))
                break;
            var step = Direction(terms, r, ridge, terms.Sum(t => t.Weight) >= budget * .999999);
            var trial = (double[])x.Clone();
            var residual = new double[4096];
            for (double alpha = 1; alpha >= 1.0 / 256; alpha *= .5)
            {
                for (int a = 0; a < 3; a++)
                    for (int i = 0; i < terms.Length; i++)
                    {
                        int t = group[i] * 48 + a * 16;
                        double scale = alpha * terms[i].Scale[a];
                        for (int k = 0; k < 16; k++)
                            trial[t + k] = x[t + k] - scale * step[(a * terms.Length + i) * 16 + k];
                    }
                double mass = 0;
                foreach (int i in group)
                    mass += Weight(trial, i);
                if (!double.IsFinite(mass))
                    continue;
                // Keep a step tangent to the live norm cap feasible by
                // scaling the entire cancelling sum before exact replay.
                if (mass > budget)
                {
                    double scale = budget / mass * (1 - 1e-12);
                    foreach (int i in group)
                        for (int k = 0; k < 16; k++)
                            trial[48 * i + k] *= scale;
                }
                double value = Loss(trial, residual);
                if (!(value < loss * (1 - 1e-12)) || !trial.All(double.IsFinite))
                    continue;
                x = trial;
                r = residual;
                loss = value;
                break;
            }
            ridge *= x == trial ? .05 : 100;
        }
        return x == original ? null : x;
    }

    private static double Weight(double[] x, int index)
    {
        double weight = 1;
        for (int a = 0; a < 3; a++)
        {
            var leg = x.AsSpan(48 * index + 16 * a, 16);
            weight *= Math.Sqrt(Dot(leg, leg));
        }
        return weight;
    }

    // Joint damped Gauss-Newton in axis-major order. The diagonal blocks
    // are Kronecker products of two-leg Grams with I16. Use their exact
    // solves as a preconditioner and retain all cross-axis derivatives.
    private static double[] Direction(Term[] terms, double[] residual, double ridge, bool atCap)
    {
        int n = terms.Length, size = n * 48;
        var g = new double[size];
        var cos = new double[3, n, n];
        for (int i = 0; i < n; i++)
        {
            var u = terms[i].Unit;
            for (int a = 0; a < 3; a++)
                for (int j = 0; j < n; j++)
                    cos[a, i, j] = terms[i].Cos(terms[j], a);
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                    for (int c = 0; c < 16; c++)
                    {
                        double v = residual[256 * a + 16 * b + c];
                        g[i * 16 + a] += v * u[16 + b] * u[32 + c];
                        g[(n + i) * 16 + b] += v * u[a] * u[32 + c];
                        g[(2 * n + i) * 16 + c] += v * u[a] * u[16 + b];
                    }
        }
        var lower = new double[3][,];
        for (int a = 0; a < 3; a++)
        {
            var gram = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    gram[i, j] = cos[(a + 1) % 3, i, j] * cos[(a + 2) % 3, i, j];
            lower[a] = Cholesky(gram, ridge);
        }

        // On the cap, project the preconditioner onto the tangent plane
        // of total term weight. In these coordinates its gradient is Unit.
        var normal = new double[size];
        var inverseNormal = new double[size];
        if (atCap)
        {
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < n; i++)
                    terms[i].Unit.AsSpan(a * 16, 16).CopyTo(normal.AsSpan((a * n + i) * 16));
            normal.CopyTo(inverseNormal, 0);
            for (int a = 0; a < 3; a++)
                Solve(lower[a], inverseNormal, 16, a * n * 16);
        }
        var step = new double[size];
        var p = new double[size];
        var z = new double[size];
        var q = new double[size];
        double previous = 0, initial = 0;
        for (int iter = 0; iter < 48; iter++)
        {
            g.CopyTo(z, 0);
            for (int a = 0; a < 3; a++)
                Solve(lower[a], z, 16, a * n * 16);
            if (atCap)
            {
                double fraction = Dot(normal, z) / Dot(normal, inverseNormal);
                for (int k = 0; k < size; k++)
                    z[k] -= fraction * inverseNormal[k];
            }
            double rho = Dot(g, z);
            if (iter == 0)
                initial = rho;
            if (!(rho > 1e-16 * initial))
                break;
            double beta = iter == 0 ? 0 : rho / previous;
            previous = rho;
            for (int k = 0; k < size; k++)
                p[k] = z[k] + beta * p[k];

            // Apply (J'J + ridge I) without materializing a 1536-square matrix.
            for (int k = 0; k < size; k++)
                q[k] = ridge * p[k];
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                    {
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        double same = cos[b, i, j] * cos[c, i, j];
                        var u = terms[i].Unit;
                        double cross = cos[c, i, j] * Dot(u.AsSpan(16 * b, 16), p.AsSpan((b * n + j) * 16, 16))
                                     + cos[b, i, j] * Dot(u.AsSpan(16 * c, 16), p.AsSpan((c * n + j) * 16, 16));
                        for (int k = 0; k < 16; k++)
                            q[(a * n + i) * 16 + k] += same * p[(a * n + j) * 16 + k] + cross * terms[j].Unit[16 * a + k];
                    }

            double alpha = rho / Dot(p, q);
            if (!(alpha > 0 && double.IsFinite(alpha)))
                break;
            for (int k = 0; k < size; k++)
            {
                step[k] += alpha * p[k];
                g[k] -= alpha * q[k];
            }
        }
        return step;
    }
}
