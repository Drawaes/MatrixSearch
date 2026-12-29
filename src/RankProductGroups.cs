internal static partial class RankGpu
{
    // For each product orbit, average the inverse images of every member
    // over its full coset, then expand the mean using one representative.
    private sealed class ProductGroup
    {
        private sealed record Action(int Slot, (int To, int From, double Weight)[] Map);
        private readonly List<(Action[] All, Action[] Representatives)> parts = [];
        internal readonly string Name;
        internal readonly int Count;
        internal bool Regularized => Name is "adjointSplit" or "adjointSkew";
        internal ProductGroup(string name, int size, bool reflection, params (int Spatial, int Cycle, int Flip)[] layout)
        {
            Name = name;
            foreach (var (spatial, cycle, flip) in layout)
            {
                var all = new List<Action>();
                for (int s = 0; s < size; s++)
                    for (int r = 0; r < 3; r++)
                        for (int t = 0; t <= (reflection ? 1 : 0); t++)
                        {
                            var g = new double[4, 4];
                            if (size == 1 && t != 0)
                            {
                                for (int i = 0; i < 4; i++)
                                {
                                    bool skew = Name == "adjointSkew";
                                    g[skew ? i ^ 2 : i, i] = skew ? (i >= 2 ? -1 : 1) * (i % 2 == 0 ? 1 : -1) : (i is 0 or 3 ? 1 : -1);
                                }
                            }
                            else if (size == 5)
                            {
                                // Orthogonal Fourier coordinates on the A4 hyperplane.
                                for (int i = 0; i < 4; i += 2)
                                {
                                    double theta = 2 * Math.PI * s * (1 + i / 2) / 5;
                                    g[i, i] = g[i + 1, i + 1] = Math.Cos(theta);
                                    g[i + 1, i] = Math.Sin(theta);
                                    g[i, i + 1] = -g[i + 1, i];
                                }
                            }
                            else
                                for (int i = 0; i < 4; i++)
                                {
                                    bool j = (s & 1) != 0;
                                    int k = j ? i ^ 2 : i;
                                    g[k, i] = (j && i >= 2 ? -1 : 1) * ((s & 2) != 0 && k >= 2 ? -1 : 1);
                                }
                            // Rotate after applying the reflection. Its right cosets
                            // have one label per rotation when flip is one.
                            int index = Count + ((s % spatial * cycle + r % cycle) * flip + t % flip);
                            var entries = new List<(int, int, double)>();
                            for (int a = 0; a < 3; a++)
                                for (int i = 0; i < 4; i++)
                                    for (int j = 0; j < 4; j++)
                                        for (int b = 0; b < 4; b++)
                                            for (int c = 0; c < 4; c++)
                                            {
                                                double w = g[b, i] * g[c, j];
                                                if (Math.Abs(w) < 1e-14)
                                                    continue;
                                                int leg = t == 0 ? a : 2 - a;
                                                entries.Add((((leg + r) % 3) * 16 + (t == 0 ? 4 * b + c : 4 * c + b), a * 16 + 4 * i + j, w));
                                            }
                            all.Add(new(48 * index, entries.ToArray()));
                        }
                var reps = all.DistinctBy(x => x.Slot).ToArray();
                if (reps.Length != spatial * cycle * flip)
                    throw new InvalidDataException("Group partition");
                Count += reps.Length;
                parts.Add((all.ToArray(), reps));
            }
        }
        // On a cyclic orbit the three balance equations coincide. Use
        // their average to avoid favoring one leg during the correction.
        internal static double Moment(double[] x, Span<double> m)
        {
            m.Clear();
            for (int t = 0; t < x.Length; t += 16)
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        for (int c = 0; c < 4; c++)
                            m[4 * a + b] += (x[t + 4 * a + c] * x[t + 4 * b + c] - x[t + 4 * c + a] * x[t + 4 * c + b]) / 3;
            return Inner(m, m);
        }
        internal static double Moment(double[] x) => Moment(x, stackalloc double[16]);
        internal bool Correct(double[] f)
        {
            if (!BalanceLengths(f))
                return false;
            double e = Inner(f, f);
            if (!(e <= 480))
                return false;
            Span<double> m = stackalloc double[16];
            Moment(f, m);
            Span<double> old = stackalloc double[16];
            double step = .75 / Math.Max(e, 1);
            for (int t = 0; t < f.Length; t += 16)
            {
                f.AsSpan(t, 16).CopyTo(old);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 4; k++)
                            f[t + 4 * i + j] -= step * (m[4 * i + k] * old[4 * k + j] - old[4 * i + k] * m[4 * k + j]);
            }
            Project(f);
            return BalanceLengths(f) && Inner(f, f) <= 480;
        }
        internal void Project(double[] x)
        {
            if (x.Length != Count * 48)
                throw new ArgumentException("Group rank");
            Span<double> mean = stackalloc double[48];
            foreach (var (all, reps) in parts)
            {
                mean.Clear();
                foreach (var op in all)
                    foreach (var (i, j, w) in op.Map)
                        mean[j] += w * x[op.Slot + i];
                for (int j = 0; j < 48; j++)
                    mean[j] /= all.Length;
                foreach (var op in reps)
                {
                    x.AsSpan(op.Slot, 48).Clear();
                    foreach (var (i, j, w) in op.Map)
                        x[op.Slot + i] += w * mean[j];
                }
            }
        }
    }
    private static readonly Lazy<ProductGroup[]> GroupPlans = new(() => [
        new("symplectic",2,true,(2,3,2),(2,3,2),(2,3,2),(2,3,1),(2,1,2),(1,1,1)),
        new("pauli",4,true,(4,3,2),(4,3,1),(4,1,2),(1,3,1)),
        new("pentagon30",5,true,(5,3,2),(5,3,1),(1,1,2)),
        new("pentagon15",5,false,(5,3,1),(5,3,1),(5,3,1),(1,1,1),(1,1,1)),
        new("symplecticB",2,true,(2,3,2),(2,3,2),(2,3,2),(2,3,1),(1,3,1),(2,1,1)),
        new("adjointSplit",1,true,(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,1),(1,1,2)),
        new("adjointSkew",1,true,(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,2),(1,3,1),(1,1,2))
    ]);
    private static void TestProductGroups()
    {
        var control = OrbitPlans.Value.First(q => q.Size == 48).Seed.ToArray();
        var shifted = Constrained.Stretch(control, 0, 1, 2, .75);
        if (!RankGaugeFit.Balance(shifted, 12) || Loss(shifted) > 1e-19)
            throw new Exception("Gauge identity");
        shifted[2] += .2;
        if (Loss(shifted) < 1e-8)
            throw new Exception("Gauge negative control");
        var cost = RankGaugeFit.Project(shifted, 1e-13);
        if (!double.IsFinite(cost) || Loss(shifted) > 1e-12)
            throw new Exception("Variable projection recovery");
        foreach (var g in GroupPlans.Value)
        {
            var rng = new Random(1);
            double[] x = Enumerable.Range(0, 2256).Select(_ => rng.NextDouble() - .5).ToArray();
            var y = x.ToArray();
            g.Project(y);
            var z = y.ToArray();
            g.Project(z);
            if (g.Count != 47 || z.Zip(y, (a, b) => Math.Abs(a - b)).Max() > 1e-11 ||
                Math.Abs(Inner(x, y) - Inner(y, y)) > 1e-9 || Math.Abs(Loss(y) - 64) < 1e-9 ||
                y.Chunk(16).Any(v => Inner(v, v) < 1e-16))
                throw new Exception("Group projection " + g.Name);
            // For an orthogonal action preserving the target, an invariant
            // factor triple has invariant full objective gradient.
            var err = new double[4096];
            Loss(y, err);
            var grad = new double[y.Length];
            for (int k = 0; k < y.Length; k += 48)
                for (int i = 0; i < 4096; i++)
                {
                    int a = k + i / 256, b = k + 16 + i / 16 % 16, c = k + 32 + i % 16;
                    grad[a] += err[i] * y[b] * y[c];
                    grad[b] += err[i] * y[c] * y[a];
                    grad[c] += err[i] * y[a] * y[b];
                }
            if (g.Regularized)
            {
                var z0 = y.ToArray();
                if (!BalanceLengths(z0))
                    throw new Exception("Zero gauge term");
                double m = ProductGroup.Moment(z0);
                if (!g.Correct(z0) || ProductGroup.Moment(z0) > m + 1e-8)
                    throw new Exception("Balance correction");
                var z1 = z0.ToArray();
                g.Project(z1);
                if (z0.Zip(z1, (a, b) => Math.Abs(a - b)).Max() > 1e-10)
                    throw new Exception("Correction symmetry");
            }
            var copy = grad.ToArray();
            g.Project(copy);
            if (grad.Zip(copy, (a, b) => Math.Abs(a - b)).Max() > 1e-10)
                throw new Exception("Group action " + g.Name);
            copy[0] += 1;
            g.Project(copy);
            if (Math.Abs(copy[0] - grad[0] - 1) < 1e-8)
                throw new Exception("Missing group constraint");
        }
    }
}
