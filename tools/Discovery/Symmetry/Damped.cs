partial class Model
{
    // Each independent equation touches at most two generator blocks.
    // Accumulate weighted normal equations from exact reverse derivatives.
    public (int, int) Damped(double[] x, int limit)
    {
        if (!gram)
            throw new ArgumentException("LM requires Gram coordinates");
        int n = x.Length, calls = 1, it = 0;
        double[] h = new double[n * n], l = new double[n * n], g = new double[n], d = new double[n], y = new double[n], j = new double[n];
        int[] indices = new int[n];
        var byRow = entries.GroupBy(e => e.i / dim).OrderBy(z => z.Key).Select(z => z.ToArray()).ToArray();
        double cost = Evaluate(x, g), lambda = 0.01;
        for (; it < limit && cost > 1e-24; it++)
        {
            Array.Clear(h);
            for (int a = 0; a < 60; a++)
            {
                int k = a / dim;
                for (int b = (k ^ shift) * dim; b < (1 + (k ^ shift)) * dim; b++)
                {
                    if (b < a)
                        continue;
                    Array.Clear(adj);
                    foreach (var (i, v, c, s) in byRow[a])
                    {
                        double q = dual[b * dim + i % dim] * s;
                        adj[v] += val[c] * q;
                        adj[c] += val[v] * q;
                    }
                    foreach (var (i, v, c, s) in byRow[b])
                    {
                        double q = dual[a * dim + i % dim] * s;
                        adj[v] += val[c] * q;
                        adj[c] += val[v] * q;
                    }
                    Back(j);
                    int count = 0;
                    for (int u = 0; u < n; u++)
                        if (j[u] != 0)
                            indices[count++] = u;
                    for (int u = 0; u < count; u++)
                    {
                        int r = indices[u];
                        double f = (a == b ? 2 : 4) * j[r];
                        for (int t = 0; t <= u; t++)
                            h[r * n + indices[t]] += f * j[indices[t]];
                    }
                }
            }
            while (true)
            {
                if (lambda > 1e14)
                    return (it, calls);
                bool valid = true;
                for (int a = 0; a < n; a++)
                {
                    double z = -g[a];
                    for (int b = 0; b <= a; b++)
                    {
                        double w = h[a * n + b];
                        if (b == a)
                            w += lambda * (w + 0.001);
                        for (int t = 0; t < b; t++)
                            w -= l[a * n + t] * l[b * n + t];
                        if (b < a)
                        {
                            l[a * n + b] = w / l[b * n + b];
                            z -= l[a * n + b] * d[b];
                        }
                        else
                        {
                            if (!(w > 0))
                                valid = false;
                            d[a] = z / (l[a * n + a] = Math.Sqrt(w));
                        }
                    }
                }
                if (valid)
                {
                    for (int a = n - 1; a >= 0; a--)
                    {
                        for (int b = a + 1; b < n; b++)
                            d[a] -= l[b * n + a] * d[b];
                        d[a] /= l[a * n + a];
                        y[a] = x[a] + d[a];
                    }
                    double trial = Evaluate(y, j);
                    calls++;
                    if (trial < cost)
                    {
                        cost = trial;
                        y.CopyTo(x, 0);
                        j.CopyTo(g, 0);
                        lambda = Math.Max(1e-14, lambda * 0.4);
                        break;
                    }
                }
                lambda *= 5;
            }
        }
        return (it, calls);
    }
}
