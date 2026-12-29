using System.Numerics;

internal static class LiveComplexExplore
{
    // All starts use unit A and B. C carries the product weight. Cyclically
    // permuting the legs changes which matrix the next QR session eliminates.
    internal static (double[] Real, double[] Imaginary) Start(
        double[] real, double[]? imaginary, int seed, int variant, double cap)
    {
        ArgumentNullException.ThrowIfNull(real);
        if (real.Length is 0 or > 48 * 48 || real.Length % 48 != 0)
            throw new ArgumentException("Expected 1 to 48 triples of 4x4 matrices.", nameof(real));
        if (imaginary != null && imaginary.Length != real.Length)
            throw new ArgumentException("Factor lengths differ.", nameof(imaginary));
        if (!(cap > 0 && double.IsFinite(cap)))
            throw new ArgumentOutOfRangeException(nameof(cap));

        int mode = (variant % 6 + 6) % 6;
        Random rng = new(seed);
        int cycle = mode < 3 ? 0 : 1 + (mode + rng.Next(2)) % 2;
        var x = new Complex[real.Length];
        for (int t = 0; t < x.Length; t += 48)
            for (int j = 0; j < 48; j++)
            {
                int k = t + (16 * cycle + j) % 48;
                x[t + j] = new(real[k], imaginary?[k] ?? 0);
                if (!Complex.IsFinite(x[t + j]))
                    throw new ArgumentException("Non-finite coefficient.");
            }
        Normalize(x, rng);
        switch (mode % 3)
        {
            case 0:
                // Spread a fixed perturbation budget over products, including
                // small ones that an absolute coefficient step would swamp.
                Perturb(x, rng, mode == 0 ? .002 : .035);
                break;
            case 1:
                Shear(x, rng, mode == 1 ? 1 : 5);
                Perturb(x, rng, .0002);
                break;
            case 2:
                ContinueRidge(x, rng, mode == 2 ? 1e-7 : 1e-5);
                Perturb(x, rng, .0002);
                break;
        }
        Normalize(x, rng);
        return Limit(x, cap);
    }

    private static double Square(Complex z) => z.Real * z.Real + z.Imaginary * z.Imaginary;

    private static double Length(Complex[] x, int a)
    {
        double sum = 0;
        for (int i = a; i < a + 16; i++)
            sum += Square(x[i]);
        return Math.Sqrt(sum);
    }

    private static void Normalize(Complex[] x, Random rng)
    {
        for (int t = 0; t < x.Length; t += 48)
        {
            double weight = 1;
            for (int a = t; a < t + 32; a += 16)
            {
                double norm = Length(x, a);
                weight *= norm;
                if (norm == 0)
                {
                    for (int i = a; i < a + 16; i++)
                        x[i] = new(rng.NextDouble() - .5, rng.NextDouble() - .5);
                    norm = Length(x, a);
                }
                for (int i = a; i < a + 16; i++)
                    x[i] /= norm;
            }
            for (int i = t + 32; i < t + 48; i++)
                x[i] *= weight;
            if (!double.IsFinite(Length(x, t + 32)))
                throw new ArgumentException("Product norm overflow.");
        }
    }

    private static void Perturb(Complex[] x, Random rng, double radius)
    {
        Span<Complex> delta = stackalloc Complex[16];
        for (int t = 0; t < x.Length; t += 48)
        {
            double scale = radius / Math.Max(1, Length(x, t + 32));
            for (int a = t; a < t + 32; a += 16)
            {
                Complex dot = 0;
                for (int j = 0; j < 16; j++)
                {
                    delta[j] = new(.2 * (rng.NextDouble() - .5), rng.NextDouble() - .5);
                    dot += Complex.Conjugate(x[a + j]) * delta[j];
                }
                // Remove both scale and phase directions in projective space.
                for (int j = 0; j < 16; j++)
                    x[a + j] += scale * (delta[j] - x[a + j] * dot);
            }
        }
    }

    private static void Shear(Complex[] x, Random rng, int count)
    {
        int rank = x.Length / 48;
        var pairs = new List<(double Distance, int A, int B, Complex Ratio)>(rank * (rank - 1) / 2);
        for (int a = 0; a < x.Length; a += 48)
            for (int b = 0; b < a; b += 48)
            {
                int p = a, q = b;
                double small = Length(x, p + 32), large = Length(x, q + 32);
                if (small > large)
                {
                    (small, large) = (large, small);
                    (p, q) = (q, p);
                }
                if (small < 1e-12)
                    continue;
                Complex dot = 0;
                for (int j = 32; j < 48; j++)
                    dot += Complex.Conjugate(x[q + j]) * x[p + j];
                Complex ratio = dot / large / large;
                double distance = 0;
                for (int j = 32; j < 48; j++)
                    distance += Square(x[p + j] - ratio * x[q + j]);
                pairs.Add((Math.Sqrt(distance) / small, p, q, ratio));
            }
        pairs.Sort((a, b) => a.Distance.CompareTo(b.Distance));
        ulong used = 0;
        int pool = Math.Min(pairs.Count, 12 * count);
        while (pool > 0 && count > 0)
        {
            int pick = rng.Next(pool);
            var (distance, p, q, ratio) = pairs[pick];
            pairs[pick] = pairs[--pool];
            ulong mask = (1UL << (p / 48)) | (1UL << (q / 48));
            if ((mask & used) != 0)
                continue;
            used |= mask;
            count--;
            // The cross terms leave only z A_q tensor B_p tensor (C_p - ratio C_q).
            double amplitude = .04 / (.1 + distance * Length(x, p + 32));
            Complex z = Complex.FromPolarCoordinates(amplitude, Math.PI * (.25 + rng.NextDouble() * 1.5));
            for (int j = 0; j < 16; j++)
            {
                x[p + j] += z * x[q + j];
                x[q + 16 + j] -= z * ratio * x[p + 16 + j];
            }
        }
    }

    // Hold B,C fixed and solve for A at stronger regularization. Move along
    // the imaginary multiple of this coupled displacement across all terms.
    private static void ContinueRidge(Complex[] x, Random rng, double ridge)
    {
        var re = new double[x.Length];
        var im = new double[x.Length];
        for (int t = 0; t < x.Length; t += 48)
        {
            double weight = Length(x, t + 32);
            if (weight < 1e-12)
                return;
            for (int j = 0; j < 16; j++)
            {
                Complex b = x[t + 16 + j], c = x[t + 32 + j] / weight, a = x[t + j] * weight;
                (re[t + j], im[t + j]) = (b.Real, b.Imaginary);
                (re[t + 16 + j], im[t + 16 + j]) = (c.Real, c.Imaginary);
                (re[t + 32 + j], im[t + 32 + j]) = (a.Real, a.Imaginary);
            }
        }
        var fit = LiveQR.Refine(re, im, 0, ridge);
        Complex step = Complex.ImaginaryOne * ((rng.Next(2) == 0 ? 1 : -1) * (.25 + .5 * rng.NextDouble()));
        for (int t = 0; t < x.Length; t += 48)
        {
            double weight = Length(x, t + 32);
            for (int j = 0; j < 16; j++)
            {
                int k = t + 32 + j;
                Complex solved = new(fit.Real[k], fit.Imaginary[k]);
                x[t + j] += step * (solved / weight - x[t + j]);
            }
        }
    }

    private static double Ratio(double[] re, double[] im)
    {
        double total = 0;
        for (int t = 0; t < re.Length; t += 48)
        {
            double product = 1;
            for (int a = t; a < t + 48; a += 16)
            {
                double norm = 0;
                for (int j = a; j < a + 16; j++)
                    norm += re[j] * re[j] + im[j] * im[j];
                product *= Math.Sqrt(norm);
            }
            total += product;
        }
        return total / 8;
    }

    private static (double[] Real, double[] Imaginary) Limit(Complex[] x, double cap)
    {
        var re = Array.ConvertAll(x, z => z.Real);
        var im = Array.ConvertAll(x, z => z.Imaginary);
        double norm = Ratio(re, im), limit = cap * (1 - 1e-12);
        if (norm <= limit)
            return (re, im);

        // Refit C before resorting to uniform contraction. Keep the best
        // measured feasible solve even if the sum of norms is nonmonotone.
        double lo = -14, hi = 0, best = double.PositiveInfinity;
        var result = (re, im);
        for (int pass = 0; pass < 8; pass++)
        {
            double log = (lo + hi) / 2;
            var fit = LiveQR.Refine(re, im, 0, Math.Pow(10, log));
            if (Ratio(fit.Real, fit.Imaginary) > limit)
            {
                lo = log;
                continue;
            }
            hi = log;
            if (fit.Relative >= best)
                continue;
            best = fit.Relative;
            result = (fit.Real, fit.Imaginary);
        }
        if (double.IsFinite(best))
            return result;
        for (int t = 0; t < re.Length; t += 48)
            for (int j = t + 32; j < t + 48; j++)
            {
                re[j] *= limit / norm;
                im[j] *= limit / norm;
            }
        return (re, im);
    }

    internal static (double[] Real, double[] Imaginary, double Relative, int[]? Proof) Recover(
        double[] real, double[] imaginary, int seed)
    {
        var primary = LiveComplex.Recover(real, imaginary);
        if (imaginary == null || !imaginary.Any(v => v != 0) || Ratio(real, imaginary) > 4096)
            return primary;

        var rng = new Random(seed);
        var proof = primary.Proof;
        // Compare frames on a separately contracted real projection. The complex
        // stream always keeps both components, including after phase refinement.
        double[] re = real, im = imaginary;
        var residual = new double[4096];
        double best = Project(re, residual);
        var work = new double[4096];
        void Consider(double[] r, double[] i)
        {
            double error = Project(r, work);
            if (!(error < best))
                return;
            (re, im, best) = (r, i, error);
            (residual, work) = (work, residual);
        }
        Consider(primary.Real, primary.Imaginary);
        // Prioritize a second exact search near convergence and when the real
        // projection is poor. Sample the other endpoints to bound CPU work.
        int axis = rng.Next(3);
        bool retry = primary.Relative < .005 || best > 256 * primary.Relative * primary.Relative || (seed & 3) == 0;
        if (proof == null && primary.Relative < .05 && retry && real.Length >= 46 * 48)
        {
            // Reversing the cycle and transposing exchanges primal and dual
            // lines. The involution maps any recovered stream back to its chart.
            var dual = LiveComplex.Recover(Reverse(real, axis), Reverse(imaginary, axis));
            proof = dual.Proof;
            Consider(Reverse(dual.Real, axis), Reverse(dual.Imaginary, axis));
        }
        var frame = (Real: re, Imaginary: im);
        re = (double[])frame.Real.Clone();
        im = (double[])frame.Imaginary.Clone();
        if (best > 1e-24)
        {
            int[] order = Enumerable.Range(0, real.Length / 16).ToArray();
            for (int pass = 0; pass < 2; pass++)
            {
                rng.Shuffle(order);
                foreach (int leg in order)
                    Rotate(re, im, residual, leg / 3 * 48, leg % 3);
            }
        }

        // Replay after all updates, independently of the incremental objective.
        // Roundoff in a cancellation-heavy frame must never create a record.
        if (!(Project(re, work) <= best))
        {
            frame.Real.CopyTo(re, 0);
            frame.Imaginary.CopyTo(im, 0);
        }
        if (Ratio(re, im) <= 4096)
        {
            var (relative, drift) = Replay(real, imaginary, re, im);
            double tolerance = 1e-11 * Math.Max(1, primary.Relative);
            if (drift <= tolerance && Math.Abs(relative - primary.Relative) <= tolerance)
                return (re, im, relative, proof);
        }
        return ((double[])real.Clone(), (double[])imaginary.Clone(), Replay(real, imaginary, real, imaginary).Relative, proof);
    }

    private static double[] Reverse(double[] x, int axis)
    {
        var result = new double[x.Length];
        for (int t = 0; t < x.Length; t += 48)
            for (int leg = 0; leg < 3; leg++)
                for (int j = 0; j < 16; j++)
                    result[t + 16 * leg + j] = x[t + 16 * ((axis + 3 - leg) % 3) + 4 * (j % 4) + j / 4];
        return result;
    }

    private static double Project(double[] x, double[] residual)
    {
        Array.Clear(residual);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    residual[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = -1;
        for (int t = 0; t < x.Length; t += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    double ab = x[t + i] * x[t + 16 + j];
                    for (int k = 0; k < 16; k++)
                        residual[256 * i + 16 * j + k] += ab * x[t + 32 + k];
                }
        double loss = 0;
        foreach (double v in residual)
            loss += v * v;
        return loss;
    }

    private static (double Relative, double Drift) Replay(double[] r, double[] i, double[] re, double[] im)
    {
        double loss = 0, drift = 0;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
                for (int c = 0; c < 16; c++)
                {
                    Complex before = 0, after = 0;
                    for (int t = r.Length - 48; t >= 0; t -= 48)
                    {
                        int u = t + a, v = t + 16 + b, w = t + 32 + c;
                        before += new Complex(r[u], i[u]) * (new Complex(r[v], i[v]) * new Complex(r[w], i[w]));
                        after += new Complex(re[u], im[u]) * (new Complex(re[v], im[v]) * new Complex(re[w], im[w]));
                    }
                    drift += Square(after - before);
                    if (a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4)
                        after -= 1;
                    loss += Square(after);
                }
        return (Math.Sqrt(loss) / 8, Math.Sqrt(drift) / 8);
    }

    // Opposite phases on x and y preserve each complex product. For s=sin(t)
    // and c=cos(t), the real projection changes by (s² D + sc E) tensor z.
    // Accumulate its quadratic loss once, then search angles without replaying.
    private static void Rotate(double[] r, double[] im, double[] residual, int t, int leg)
    {
        int x = t + 16 * leg, y = t + 16 * ((leg + 1) % 3), z = t + 16 * ((leg + 2) % 3);
        ReadOnlySpan<int> strides = [256, 16, 1];
        int sx = strides[leg], sy = strides[(leg + 1) % 3], sz = strides[(leg + 2) % 3];
        double rd = 0, re = 0, dd = 0, de = 0, ee = 0, zz = 0;
        for (int k = 0; k < 16; k++)
            zz += r[z + k] * r[z + k];
        if (zz == 0)
            return;
        Span<double> d = stackalloc double[256], e = stackalloc double[256];
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                double a = -r[x + i] * r[y + j] - im[x + i] * im[y + j];
                double b = r[x + i] * im[y + j] - im[x + i] * r[y + j];
                d[16 * i + j] = a;
                e[16 * i + j] = b;
                double dot = 0;
                for (int k = 0; k < 16; k++)
                    dot += residual[sx * i + sy * j + sz * k] * r[z + k];
                rd += dot * a;
                re += dot * b;
                dd += a * a;
                de += a * b;
                ee += b * b;
            }
        double best = 0, angle = 0;
        for (double step = Math.PI / 2; step > 1e-10; step *= .5)
        {
            double center = angle;
            for (int sign = -1; sign <= 1; sign += 2)
            {
                double theta = center + sign * step;
                var (sin, cos) = Math.SinCos(theta);
                double a = sin * sin, b = sin * cos;
                double change = 2 * (a * rd + b * re) + zz * (a * a * dd + 2 * a * b * de + b * b * ee);
                if (change < best)
                    (best, angle) = (change, theta);
            }
        }
        if (angle == 0)
            return;
        var (s, c) = Math.SinCos(angle);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                double diff = s * (s * d[16 * i + j] + c * e[16 * i + j]);
                for (int k = 0; k < 16; k++)
                    residual[sx * i + sy * j + sz * k] += diff * r[z + k];
            }
        for (int j = 0; j < 16; j++)
        {
            int a = x + j, b = y + j;
            (r[a], im[a]) = (c * r[a] - s * im[a], c * im[a] + s * r[a]);
            (r[b], im[b]) = (c * r[b] + s * im[b], c * im[b] - s * r[b]);
        }
    }
}
