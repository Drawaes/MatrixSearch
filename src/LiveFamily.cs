// A sample consists of 4x4 factor triples in trace order. The parameter
// epsilon is an estimated inverse scale, not an assertion of convergence.
internal static class LiveFamily
{
    internal sealed record Member(double[] Factors, double Norm, int Index);
    internal sealed record Report(int Degree, int Members, int Carrier, double[] Norms, double NormLow, double NormHigh, double Match,
        double ValidationError, double ProjectedValidation, double ValidationBaseline, double FactorDistance, int[] Growing,
        int[][] Opposing, double[] Equations, double RefinedError, double FiniteError, double FiniteNorm);
    internal sealed record Model(Report Diagnostics, LiveBorder.Fit Fit, LiveBorder.Fit Raw,
        double[] Finite, int Parent, string? Certificate);

    private static double Dot(double[] a, int i, double[] b, int j)
    {
        double s = 0;
        for (int k = 0; k < 16; k++)
            s += a[i + k] * b[j + k];
        return s;
    }

    internal static double Weight(double[] x, int i)
    {
        double p = 1;
        for (int a = i; a < i + 48; a += 16)
            p *= Math.Sqrt(Dot(x, a, x, a));
        return p;
    }

    internal static double Norm(double[] x)
    {
        double sum = 0;
        for (int j = 0; j < x.Length; j += 48)
            sum += Weight(x, j);
        return sum / 8;
    }

    private static double Cos(double[] x, int i, double[] y, int j)
    {
        double a = Dot(x, i, x, i), b = Dot(y, j, y, j);
        return a == 0 || b == 0 ? 0 : Math.Clamp(Dot(x, i, y, j) / Math.Sqrt(a * b), -1, 1);
    }

    // Minimum-cost assignment on all three projective legs. A signed
    // correlation tie-break keeps opposite poles distinguishable.
    internal static int[] Assign(double[] reference, double[] sample, out double similarity)
    {
        if (reference.Length != sample.Length || sample.Length % 48 != 0 || sample.Length == 0 ||
            !reference.All(double.IsFinite) || !sample.All(double.IsFinite))
            throw new ArgumentException("Invalid family member");
        int n = sample.Length / 48;
        var cost = new double[n + 1, n + 1];
        for (int i = 1; i <= n; i++)
            for (int j = 1; j <= n; j++)
            {
                double signed = 1, total = 0;
                for (int a = 0; a < 48; a += 16)
                {
                    double c = Cos(reference, (i - 1) * 48 + a, sample, (j - 1) * 48 + a);
                    signed *= c;
                    total += Math.Abs(c);
                }
                cost[i, j] = 1 - total / 3 + .02 * (Math.Abs(signed) - signed);
                if (!double.IsFinite(cost[i, j]))
                    throw new ArithmeticException("Invalid matching cost");
            }
        var u = new double[n + 1];
        var v = new double[n + 1];
        var p = new int[n + 1];
        var way = new int[n + 1];
        for (int i = 1; i <= n; i++)
        {
            p[0] = i;
            var min = Enumerable.Repeat(double.PositiveInfinity, n + 1).ToArray();
            var used = new bool[n + 1];
            int j = 0;
            do
            {
                used[j] = true;
                int r = p[j], next = 0;
                double delta = double.PositiveInfinity;
                for (int k = 1; k <= n; k++)
                    if (!used[k])
                    {
                        double c = cost[r, k] - u[r] - v[k];
                        if (c < min[k])
                        {
                            min[k] = c;
                            way[k] = j;
                        }
                        if (min[k] < delta)
                        {
                            delta = min[k];
                            next = k;
                        }
                    }
                for (int k = 0; k <= n; k++)
                {
                    if (used[k])
                    {
                        u[p[k]] += delta;
                        v[k] -= delta;
                    }
                    else
                        min[k] -= delta;
                }
                j = next;
            } while (p[j] != 0);
            do
            {
                int k = way[j];
                p[j] = p[k];
                j = k;
            } while (j != 0);
        }
        int[] permutation = new int[n];
        for (int j = 1; j <= n; j++)
            permutation[p[j] - 1] = j - 1;
        similarity = 1 + v[0] / n;
        return permutation;
    }

    // Fix two legs in affine charts determined by the reference term.
    // The remaining leg carries both the sign and the numerator scale.
    internal static double[] Align(double[] reference, double[] sample, double scale, int carrier, out double score)
    {
        var assignment = Assign(reference, sample, out score);
        double[] y = new double[sample.Length];
        for (int i = 0; i < assignment.Length; i++)
        {
            int x = assignment[i] * 48;
            double weight = scale;
            for (int a = 0; a < 3; a++)
            {
                if (a == carrier)
                    continue;
                int src = x + 16 * a, dst = i * 48 + 16 * a;
                int pivot = 0;
                for (int h = 1; h < 16; h++)
                    if (Math.Abs(reference[dst + h]) > Math.Abs(reference[dst + pivot]))
                        pivot = h;
                double q = sample[src + pivot];
                double len = Math.Sqrt(Dot(sample, src, sample, src));
                if (!(len > 0))
                    throw new ArithmeticException("Zero leg");
                if (Math.Abs(q) < .05 * len)
                    q = Math.CopySign(len, Dot(sample, src, reference, dst));
                for (int h = 0; h < 16; h++)
                    y[dst + h] = sample[src + h] / q;
                weight *= q;
            }
            for (int h = 16 * carrier; h < 16 * carrier + 16; h++)
                y[i * 48 + h] = weight * sample[x + h];
        }
        return y;
    }

    // QR on a common Vandermonde matrix, reorthogonalized before applying
    // its triangular factor to every coordinate in the same gauge.
    internal static double[] Interpolate(double[][] aligned, double[] eps, int d)
    {
        int m = eps.Length, n = aligned[0].Length;
        // Scale a local trajectory to [-1,1] for the QR solve. Convert
        // back to the original epsilon before testing any formal order.
        double center = (eps.Max() + eps.Min()) * .5, radius = (eps.Max() - eps.Min()) * .5;
        if (!(radius > 0))
            throw new ArithmeticException("Coincident scales");
        if (m < d + 1 || aligned.Length != m || d is < 1 or > 3)
            throw new ArgumentException();
        var q = new double[d + 1, m];
        var r = new double[d + 1, d + 1];
        for (int j = 0; j <= d; j++)
        {
            for (int i = 0; i < m; i++)
                q[j, i] = Math.Pow((eps[i] - center) / radius, j);
            for (int pass = 0; pass < 2; pass++)
                for (int k = 0; k < j; k++)
                {
                    double a = 0;
                    for (int i = 0; i < m; i++)
                        a += q[k, i] * q[j, i];
                    for (int i = 0; i < m; i++)
                        q[j, i] -= a * q[k, i];
                    r[k, j] += a;
                }
            double sum = 0;
            for (int i = 0; i < m; i++)
                sum += q[j, i] * q[j, i];
            if (!(sum > 1e-18))
                throw new ArithmeticException("Duplicate or ill-conditioned scales");
            r[j, j] = Math.Sqrt(sum);
            for (int i = 0; i < m; i++)
                q[j, i] /= r[j, j];
        }
        var polynomial = new double[n * (d + 1)];
        for (int c = 0; c < n; c++)
        {
            int at = c / 48 * 48 * (d + 1) + c % 48;
            for (int j = d; j >= 0; j--)
            {
                double a = 0;
                for (int i = 0; i < m; i++)
                    a += q[j, i] * aligned[i][c];
                for (int k = j + 1; k <= d; k++)
                    a -= r[j, k] * polynomial[at + 48 * k];
                polynomial[at + 48 * j] = a / r[j, j];
            }
            // In-place translation of sum b_j ((eps-center)/radius)^j.
            for (int j = 1; j <= d; j++)
                polynomial[at + 48 * j] /= Math.Pow(radius, j);
            for (int start = d - 1; start >= 0; start--)
                for (int j = start; j < d; j++)
                    polynomial[at + 48 * j] -= center * polynomial[at + 48 * (j + 1)];
        }
        return polynomial;
    }

    internal static double[] Evaluate(double[] polynomial, int d, double eps, int carrier)
    {
        double[] f = new double[polynomial.Length / (d + 1)];
        double t = Math.Pow(eps, d);
        if (!(t > 0))
            throw new ArgumentOutOfRangeException(nameof(eps));
        for (int c = 0; c < f.Length; c++)
        {
            int at = c / 48 * 48 * (d + 1) + c % 48;
            double z = 0;
            for (int j = d; j >= 0; j--)
                z = z * eps + polynomial[at + 48 * j];
            f[c] = c % 48 / 16 == carrier ? z / t : z;
        }
        return f;
    }

    private static double[] Refit(double[] x, int steps)
    {
        if (x.Length > 48 * 48)
            return x;
        try
        {
            var result = LiveQR.Refine(x, null, steps, 1e-12);
            if (result.Relative < LiveBorder.FamilyError(x) && Norm(result.Real) <= 4096)
                return result.Real;
        }
        catch (ArithmeticException) { /* Degenerate chart. Keep the unprojected evaluation. */ }
        return x;
    }

    private static double Distance(double[] x, double[] y)
    {
        double diff = 0, scale = 0;
        for (int i = 0; i < x.Length; i++)
        {
            diff += (x[i] - y[i]) * (x[i] - y[i]);
            scale += y[i] * y[i];
        }
        return Math.Sqrt(diff / Math.Max(1e-300, scale));
    }

    // Keep scales separate even when one record wins several norm caps.
    // Never fabricate samples by rescaling products of one decomposition.
    internal static Model? Search(double[][] leaders, int seed, int degree, int window, int carrier, bool tracked = false)
    {
        if (degree is < 1 or > 3 || carrier is < 0 or > 2 || window < 0)
            throw new ArgumentOutOfRangeException();
        var sorted = leaders.Select((f, i) => new Member(f, Norm(f), i))
            .Where(x => x.Norm > 0 && x.Norm <= 4096 && x.Factors.All(double.IsFinite))
            .OrderByDescending(x => x.Norm).ToArray();
        List<Member> tiers = [];
        // Continuation samples share an anchor and can be much closer
        // than unrelated cap leaders. Ignore numerical duplicates.
        double spacing = tracked ? 1.0005 : 1.075;
        foreach (var s in sorted)
            if (tiers.Count == 0 || tiers[^1].Norm > spacing * s.Norm)
                tiers.Add(s);
        int count = degree + 2;
        if (tiers.Count < count)
            return null;
        var members = tracked
            ? Enumerable.Range(0, count).Select(i => tiers[i * (tiers.Count - 1) / (count - 1)]).ToArray()
            : tiers.Skip(window % (tiers.Count - count + 1)).Take(count).ToArray();
        double unit = members[0].Norm;
        // A simple pole uses t=unit/norm. Higher orders allow fractional
        // powers. Test on the second tier, strictly inside the fitted range.
        double[] eps = members.Select(m => Math.Pow(unit / m.Norm, 1.0 / degree)).ToArray();
        var reference = members[0].Factors;
        var aligned = new double[count][];
        double score = 0;
        for (int i = 0; i < count; i++)
        {
            aligned[i] = Align(reference, members[i].Factors, Math.Pow(eps[i], degree), carrier, out double match);
            score += match / count;
        }
        var training = Enumerable.Range(0, count).Where(i => i != 1).ToArray();
        var test = Interpolate(training.Select(i => aligned[i]).ToArray(), training.Select(i => eps[i]).ToArray(), degree);
        double[] predicted = Evaluate(test, degree, eps[1], carrier);
        double[] held = Align(reference, members[1].Factors, 1, carrier, out _);
        double error = LiveBorder.FamilyError(predicted), baseline = LiveBorder.FamilyError(held);
        double projected = LiveBorder.FamilyError(Refit(predicted, 0));
        double distance = Distance(predicted, held);
        double[] coefficients = Interpolate(aligned, eps, degree);
        if (!coefficients.All(double.IsFinite) || !double.IsFinite(error + baseline + distance))
            return null;
        var raw = LiveBorder.Replay(coefficients, degree);
        var orders = LiveBorder.FamilyOrders(raw);
        if (!orders.All(double.IsFinite))
            return null;
        // Determine growing products by the slope of log(product norm)
        // against log(overall norm), separately from the polynomial fit.
        double[] scale = members.Select(m => Math.Log(m.Norm)).ToArray();
        double mean = scale.Average(), variance = scale.Sum(v => (v - mean) * (v - mean));
        List<int> growing = [];
        for (int i = 0; i < reference.Length / 48; i++)
        {
            double slope = 0;
            for (int j = 0; j < count; j++)
                slope += (scale[j] - mean) * Math.Log(Math.Max(1e-300, Weight(aligned[j], 48 * i) / Math.Pow(eps[j], degree)));
            if (slope / variance > .6)
                growing.Add(i);
        }
        List<int[]> opposing = [];
        foreach (int i in growing)
            foreach (int j in growing)
            {
                if (j <= i)
                    continue;
                double c = 1;
                for (int leg = 0; leg < 48; leg += 16)
                    c *= Cos(coefficients, i * 48 * (degree + 1) + leg, coefficients, j * 48 * (degree + 1) + leg);
                if (c < -.9)
                    opposing.Add([i, j]);
            }

        // Test the unmodified reconstruction first. Fitting can destroy
        // rational coefficients even when it lowers floating point loss.
        var certificate = LiveBorder.Certificate(raw);
        var refined = LiveBorder.Search(reference, raw, seed, sweeps: 4, degree: degree);
        certificate ??= LiveBorder.Certificate(refined);
        double refinedError = LiveBorder.FamilyOrders(refined).Take(degree + 1).Sum(v => v * v);
        double best = double.PositiveInfinity, finiteNorm = 0;
        double[]? finite = null;
        foreach (var f in new[] { coefficients, refined.Coefficients })
        {
            foreach (double t in new[] { .97, 1.01, 1.05, (1 + eps[1]) * .5, eps[1] })
            {
                var x = Evaluate(f, degree, t, carrier);
                double norm = Norm(x);
                if (!(norm > 0 && norm <= 4096))
                    continue;
                double e = LiveBorder.FamilyError(x);
                if (e >= best || !double.IsFinite(e))
                    continue;
                best = e;
                finiteNorm = norm;
                finite = x;
            }
        }
        if (finite == null || !double.IsFinite(refinedError))
        {
            // A poor finite extrapolation must never hide a formal certificate.
            finite = reference.ToArray();
            best = LiveBorder.FamilyError(finite);
            finiteNorm = unit;
        }
        if (!double.IsFinite(refinedError + best + projected))
            return null;
        // A low formal error need not give a useful finite seed. Probe a
        // short extrapolation in the same chart, re-solve the output leg,
        // and only accept a bounded step checked on the original tensor.
        double[] anchor = Align(reference, reference, 1, carrier, out _);
        var toward = Evaluate(test, degree, .97, carrier);
        foreach (double step in new[] { 1.0, .125, .015625 })
        {
            var proposal = new double[anchor.Length];
            for (int k = 0; k < anchor.Length; k++)
                proposal[k] = anchor[k] + step * (toward[k] - anchor[k]);
            Improve(Refit(proposal, 0));
        }
        Improve(Refit(finite, 6));
        void Improve(double[] trial)
        {
            double norm = Norm(trial);
            if (!(norm > 0 && norm <= 4096))
                return;
            double e = LiveBorder.FamilyError(trial);
            if (e < best)
            {
                finite = trial;
                best = e;
                finiteNorm = norm;
            }
        }
        var report = new Report(degree, count, carrier, members.Select(m => m.Norm).ToArray(), members[^1].Norm, unit, score, error, projected, baseline, distance,
            growing.ToArray(), opposing.ToArray(), orders, Math.Sqrt(refinedError), best, finiteNorm);
        return new(report, refined, raw, finite, members[0].Index, certificate);
    }
}

internal static partial class LiveBorder
{
    internal static double[] FamilyOrders(Fit fit) =>
        Errors(fit.Coefficients, fit.Degree).Select(x => Math.Sqrt(x) / 8).ToArray();

    internal static double FamilyError(double[] factors)
    {
        Span<double> tensor = stackalloc double[4096];
        tensor.Clear();
        for (int j = 0; j < factors.Length; j += 48)
            Outer(factors, j, j + 16, j + 32, tensor);
        SubtractTarget(tensor, 1);
        return Math.Sqrt(Squared(tensor)) / 8;
    }
}
