sealed class Optimization
{
    public int Accepted, Evaluations, Products;
    public double ProjectedStart;
    public double Lambda;

    public void Minimize(Z[] x, int steps, double? ridge, bool weighted = false)
    {
        Projection? qr = ridge is double r ? new(x.Length / 48, r) : null;
        Balance(x, qr != null);
        if (weighted)
        {
            // Change the units of each pair of free legs. Normalization inside
            // Evaluate turns this into a fixed diagonal preconditioner.
            var seed = x.ToArray();
            if (!qr!.Solve(seed))
                throw new ArithmeticException("Preconditioner QR");
            for (int a = 0; a < x.Length; a += 48)
            {
                double length = Math.Max(1, Norm(seed, a + 32));
                for (int i = a; i < a + 32; i++)
                    x[i] *= length;
            }
        }
        var e = new Z[4096];
        double Cost(Z[] f, Z[] gradient)
        {
            Evaluations++;
            if (qr != null)
                return qr.Evaluate(f, gradient);
            double loss = Residual(f, e);
            Adjoint(f, e, gradient, true);
            return loss;
        }
        int n = x.Length;
        Z[] g = new Z[n], h = new Z[n], p = new Z[n], trial = new Z[n];
        const int memory = 16;
        var s = Enumerable.Range(0, memory).Select(_ => new Z[n]).ToArray();
        var y = Enumerable.Range(0, memory).Select(_ => new Z[n]).ToArray();
        double[] rho = new double[memory], alpha = new double[memory];
        int count = 0;
        double value = Cost(x, g), gamma = 1;
        if (!double.IsFinite(value))
            throw new ArithmeticException("Initial loss");
        if (qr != null && Evaluations == 1)
        {
            Z[] seed = x.ToArray();
            Balance(seed, true);
            if (!qr.Solve(seed))
                throw new ArithmeticException("Initial QR");
            ProjectedStart = Math.Sqrt(2 * Residual(seed, e)) / 8;
        }
        for (int step = 0; step < steps && value > 1e-26; step++)
        {
            g.CopyTo(p, 0);
            int begin = Math.Max(count - memory, 0);
            for (int i = count - 1; i >= begin; i--)
            {
                int j = i % memory;
                alpha[j] = rho[j] * Dot(p, s[j]);
                Axpy(p, y[j], -alpha[j]);
            }
            for (int i = 0; i < n; i++)
                p[i] *= gamma;
            for (int i = begin; i < count; i++)
            {
                int j = i % memory;
                Axpy(p, s[j], alpha[j] - rho[j] * Dot(y[j], p));
            }
            double slope = Dot(p, g);
            if (!(slope > 0))
                break;
            double scale = Math.Min(1, 1 / Math.Sqrt(Dot(p, p)));
            bool accepted = false;
            for (int line = 0; line < 60; line++, scale *= 0.5)
            {
                for (int i = 0; i < n; i++)
                    trial[i] = x[i] - scale * p[i];
                double next = Cost(trial, h);
                if (!(next < value && next <= value - 1e-4 * scale * slope))
                    continue;
                int j = count % memory;
                double sy = 0, yy = 0;
                for (int i = 0; i < n; i++)
                {
                    Z u = trial[i] - x[i], v = h[i] - g[i];
                    sy += u.Real * v.Real + u.Imaginary * v.Imaginary;
                    yy += Sq(v);
                }
                if (sy > 1e-30)
                {
                    for (int i = 0; i < n; i++)
                    {
                        s[j][i] = trial[i] - x[i];
                        y[j][i] = h[i] - g[i];
                    }
                    gamma = sy / yy;
                    rho[j] = 1 / sy;
                    count++;
                }
                value = next;
                trial.CopyTo(x, 0);
                (g, h) = (h, g);
                Accepted++;
                accepted = true;
                break;
            }
            if (!accepted)
                break;
        }
        if (qr != null)
        {
            Balance(x, true);
            if (!qr.Solve(x))
                throw new ArithmeticException("Final QR");
        }
    }

    // Inexact Levenberg-Marquardt on all factors. CG uses J and its adjoint
    // directly with damping on the diagonal of J*J.
    public void LM(Z[] x, int attempts, int inner = 24)
    {
        Balance(x, false);
        int n = x.Length;
        var diag = new double[n];
        Z[] g = new Z[n], p = new Z[n], h = new Z[n], d = new Z[n], trial = new Z[n];
        Z[] e = new Z[4096], jp = new Z[4096];
        double f = Residual(x, e);
        Evaluations++;
        Lambda = 0.01;
        for (int step = 0; step < attempts && f > 1e-26; step++)
        {
            for (int a = 0; a < n; a += 48)
                for (int b = 0; b < 3; b++)
                {
                    double m = Norm(x, a + (b + 1) % 3 * 16) * Norm(x, a + (b + 2) % 3 * 16);
                    Array.Fill(diag, Math.Max(m * m, 1e-18), a + b * 16, 16);
                }
            Adjoint(x, e, g, true);
            Array.Clear(d);
            for (int i = 0; i < n; i++)
                p[i] = g[i] / diag[i];
            double rr = Dot(p, g), initial = rr;
            for (int k = 0; k < inner && rr > 1e-12 * initial; k++)
            {
                Jacobian(x, p, jp);
                Adjoint(x, jp, h, true);
                Products++;
                for (int i = 0; i < n; i++)
                    h[i] += Lambda * diag[i] * p[i];
                double alpha = rr / Dot(p, h);
                Axpy(d, p, alpha);
                Axpy(g, h, -alpha);
                double next = 0;
                for (int i = 0; i < n; i++)
                    next += Sq(g[i]) / diag[i];
                for (int i = 0; i < n; i++)
                    p[i] = g[i] / diag[i] + (next / rr) * p[i];
                rr = next;
            }
            Jacobian(x, d, jp);
            double predicted = Dot(jp, e) - 0.5 * Dot(jp, jp);
            if (!(predicted > 0))
                break;
            for (int i = 0; i < n; i++)
                trial[i] = x[i] - d[i];
            double cost = Residual(trial, jp);
            Evaluations++;
            double ratio = (f - cost) / predicted;
            if (ratio > 0.0001)
            {
                trial.CopyTo(x, 0);
                (jp, e) = (e, jp);
                f = cost;
                Accepted++;
            }
            if (ratio > 0.75)
                Lambda = Math.Max(1e-14, Lambda * 0.4);
            else if (!(ratio > 0.25))
                Lambda *= 4;
        }
    }
}

