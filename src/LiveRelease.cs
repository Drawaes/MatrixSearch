internal static partial class RankGpu
{
    internal sealed record ReleaseDecision(ulong FreeMask, int Orbits, int FreeOrbits, int AddedOrbits,
        double BlockedNorm, double? CapturedShare, string? Label = null);
    internal sealed record ReleasePlan(bool[] Free, double Sse, double[] Direction, ReleaseDecision Decision);

    internal sealed partial record LiveTemplate
    {
        // Each catalog basis column comes from one representative and its
        // invertible group images. Products linked by a column move together.
        internal int[][] ProductOrbits()
        {
            var group = Enumerable.Range(0, Rank).ToArray();
            for (int j = 0; j < Dim; j++)
            {
                int start = Offsets[j];
                if (start == Offsets[j + 1])
                    throw new InvalidDataException("Empty orbit basis column");
                int first = Index[start] / 48;
                for (int k = start + 1; k < Offsets[j + 1]; k++)
                {
                    int other = group[Index[k] / 48];
                    if (other == group[first])
                        continue;
                    for (int t = 0; t < Rank; t++)
                        if (group[t] == other)
                            group[t] = group[first];
                }
            }
            return Enumerable.Range(0, Rank).GroupBy(t => group[t]).Select(g => g.ToArray()).ToArray();
        }

        // The first derivative can vanish at a symmetric stationary point.
        // Contract the residual with one unit leg at a time: these matrices
        // couple changes of the other two legs in the second derivative.
        internal static double Sensitivity(ReadOnlySpan<double> term, ReadOnlySpan<double> residual)
        {
            double score = 0;
            for (int leg = 0; leg < 3; leg++)
            {
                var x = term.Slice(leg * 16, 16);
                double square = 0;
                foreach (double v in x)
                    square += v * v;
                if (square == 0)
                    continue;
                int stride = leg == 0 ? 256 : leg == 1 ? 16 : 1;
                double energy = 0;
                for (int j = 0; j < 256; j++)
                {
                    int index = leg == 0 ? j : leg == 1 ? (j / 16) * 256 + j % 16 : j * 16;
                    double value = 0;
                    for (int k = 0; k < 16; k++)
                        value += x[k] * residual[index + k * stride];
                    energy += value * value;
                }
                score += energy / square;
            }
            return score;
        }

        // Loss returns target minus model. J^T residual is therefore the
        // descent direction for half the tensor SSE. QQ^T removes exactly the
        // part that projected L-BFGS can already follow.
        private double[] BlockedGradient(double[] parent, double[] residual)
        {
            var gradient = new double[parent.Length];
            Adjoint(parent, residual, gradient);
            var allowed = new double[parent.Length];
            Project(gradient, allowed);
            for (int i = 0; i < gradient.Length; i++)
                gradient[i] -= allowed[i];
            return gradient;
        }

        // Estimate roundoff in J^T residual from the Jacobian Frobenius norm
        // and the scale of the tensor sum, including cancelling products.
        private static double NoiseFloor(double[] parent)
        {
            double tensor = 8, jacobian = 0;
            Span<double> leg = stackalloc double[3];
            for (int t = 0; t < parent.Length; t += 48)
            {
                for (int l = 0; l < 3; l++)
                {
                    double square = 0;
                    foreach (double x in parent.AsSpan(t + 16 * l, 16))
                        square += x * x;
                    leg[l] = square;
                }
                tensor += Math.Sqrt(leg[0] * leg[1] * leg[2]);
                jacobian += 16 * (leg[0] * leg[1] + leg[0] * leg[2] + leg[1] * leg[2]);
            }
            return 3e-14 * tensor * Math.Sqrt(jacobian);
        }

        internal ReleasePlan SelectRelease(double[] parent, int stage, ulong previous)
        {
            if (stage is < 1 or > 3)
                throw new ArgumentOutOfRangeException(nameof(stage));
            if (parent.Length != 48 * Rank)
                throw new ArgumentException("Orbit parent size", nameof(parent));
            if ((previous >> Rank) != 0)
                throw new InvalidDataException("Invalid release mask");
            var residual = new double[4096];
            double sse = Loss(parent, residual);
            if (!double.IsFinite(sse))
                throw new InvalidDataException("Non-finite release parent");
            var projected = new double[parent.Length];
            Project(parent, projected);
            var blocked = BlockedGradient(parent, residual);
            var groups = ProductOrbits();
            var released = new bool[Rank];
            var candidates = new List<(int[] Terms, double Score)>();
            double energy = 0;
            foreach (var terms in groups)
            {
                // Old checkpoints carry only the factors. A saved mask also
                // preserves released products that happen to remain symmetric.
                bool broken = false;
                double score = 0;
                foreach (int t in terms)
                {
                    if ((previous & (1UL << t)) != 0)
                        broken = true;
                    for (int i = 48 * t; i < 48 * (t + 1); i++)
                    {
                        if (!InSpan(parent[i], projected[i]))
                            broken = true;
                        score += blocked[i] * blocked[i];
                    }
                }
                if (broken)
                {
                    foreach (int t in terms)
                        released[t] = true;
                }
                else
                {
                    candidates.Add((terms, score));
                    energy += score;
                }
            }
            if (!double.IsFinite(energy))
                throw new InvalidDataException("Non-finite release gradient");
            double norm = Math.Sqrt(energy);
            bool curvature = norm <= NoiseFloor(parent);
            if (curvature)
            {
                // An invariant residual at a symmetric point can have exactly
                // zero transverse gradient. Use the mixed second derivatives.
                for (int j = 0; j < candidates.Count; j++)
                {
                    int[] terms = candidates[j].Terms;
                    double score = 0;
                    foreach (int t in terms)
                        score += Sensitivity(parent.AsSpan(t * 48, 48), residual);
                    candidates[j] = (terms, score / terms.Length);
                }
            }
            // A block contributes its full squared transverse gradient when
            // released. Take the above-average contributors, with one winner
            // for ties. Reserve an orbit for each later stage and one for polish.
            int remaining = candidates.Count;
            int limit = remaining - (4 - stage);
            if (limit < 1)
                throw new InvalidDataException("Too few constrained orbits for release stage");
            double mean = remaining == 0 ? 0 : candidates.Sum(c => c.Score) / remaining;
            int take = Math.Min(limit, Math.Max(1, candidates.Count(c => c.Score > mean)));
            // With no reliable first-order signal, probe at most a pair of
            // interacting orbits before measuring the new gradient.
            if (curvature)
                take = Math.Min(take, 2);
            var direction = new double[parent.Length];
            double captured = 0;
            foreach (var (terms, score) in candidates.OrderByDescending(c => c.Score).Take(take))
            {
                captured += score;
                foreach (int t in terms)
                {
                    released[t] = true;
                    if (!curvature)
                        Array.Copy(blocked, 48 * t, direction, 48 * t, 48);
                }
            }
            ulong mask = 0;
            for (int t = 0; t < Rank; t++)
                if (released[t])
                    mask |= 1UL << t;
            var decision = new ReleaseDecision(mask, groups.Length, groups.Length - remaining + take, take,
                norm, curvature ? null : captured / energy);
            return new ReleasePlan(released, sse, direction, decision);
        }

        // Replace the selected orbit blocks by identity columns. The remaining
        // basis columns have disjoint support from those identities, so Q stays
        // orthonormal. The GPU expects Q^T followed by Q in the same CSR arrays.
        internal LiveTemplate Relax(bool[] released)
        {
            int n = Rank * 48;
            var columns = new int[Dim];
            var offsets = new List<int> { 0 };
            var index = new List<int>();
            var weights = new List<double>();
            void Entry(int i, double value)
            {
                index.Add(i);
                weights.Add(value);
            }
            for (int j = 0; j < Dim; j++)
            {
                bool free = released[Index[Offsets[j]] / 48];
                columns[j] = free ? -1 : offsets.Count - 1;
                for (int k = Offsets[j]; k < Offsets[j + 1]; k++)
                {
                    if (released[Index[k] / 48] != free)
                        throw new InvalidDataException("Split product orbit");
                    if (!free)
                        Entry(Index[k], Weights[k]);
                }
                if (!free)
                    offsets.Add(index.Count);
            }
            int identity = offsets.Count - 1;
            for (int i = 0; i < n; i++)
                if (released[i / 48])
                {
                    Entry(i, 1);
                    offsets.Add(index.Count);
                }
            int dim = offsets.Count - 1;
            for (int i = 0; i < n; i++)
            {
                if (released[i / 48])
                    Entry(identity++, 1);
                else
                    for (int k = Offsets[Dim + i]; k < Offsets[Dim + i + 1]; k++)
                    {
                        int column = columns[Index[k]];
                        if (column < 0)
                            throw new InvalidDataException("Inconsistent orbit transpose");
                        Entry(column, Weights[k]);
                    }
                offsets.Add(index.Count);
            }
            return new LiveTemplate(Rank, dim, Seed, offsets.ToArray(), index.ToArray(), weights.ToArray());
        }
    }
}
