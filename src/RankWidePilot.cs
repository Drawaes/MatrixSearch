internal static partial class RankGpu
{
    internal sealed record WidePilot(ulong[]? Keys = null, long Visits = 0, long Checks = 0, long Bounded = 0,
        long Kernel = 0, long ProjectedPairs = 0, long Multi = 0, long Matched = 0, long Better = 0, long Worse = 0,
        long TestExtra = 0, long ControlExtra = 0, double TestMs = 0, double ControlMs = 0, int Coverage = 0,
        long Directions = 0, long Duplicates = 0, long CertifiedSurplus = 0, double PreparationMs = 0)
    {
        public bool Stopped => Coverage < 13 && CertifiedSurplus == 0 && (Checks >= 500 || Visits >= 10000);
        public object Summary() => new
        {
            Visits,
            Checks,
            Bounded,
            Kernel,
            ProjectedPairs,
            Multi,
            Matched,
            Better,
            Worse,
            TestExtra,
            ControlExtra,
            TestMs,
            ControlMs,
            Coverage,
            Directions,
            Duplicates,
            CertifiedSurplus,
            PreparationMs,
            Stopped
        };
    }

    private static partial class Wide
    {
        sealed record Extension(int[] Pair, List<int[]> Siblings);

        // Project along u and preserve row combinations to lift every
        // recovered rank-one matrix to its affine family in the hyperplane.
        static Extension? ProjectedPilot(Problem p, WideParent parent, int[][] split, int[] sibling,
            Random rng, ref WidePilot stats, out int[][] baseline)
        {
            baseline = [];
            var h = new PairSpan(3, 256);
            foreach (var s in p.Slices)
                h.Add(s);
            foreach (var g in split[..30])
                h.Add(Product(g));
            if (h.Rows.Count != 46)
                throw new InvalidOperationException("Invalid wide hyperplane");
            ulong hash = MixGroup(h.Hash() ^ (ulong)p.Axis);
            if ((stats.Keys ?? []).Contains(hash))
            {
                stats = stats with { Duplicates = stats.Duplicates + 1 };
                return null;
            }
            stats = stats with { Checks = stats.Checks + 1, Keys = [.. (stats.Keys ?? []).TakeLast(2047), hash] };
            int[] u = split[30][..16];
            int lead = Array.FindIndex(u, x => x != 0);
            int[] Project(int[] x) => x.Select((z, i) => Mod(z - u[i] * u[lead] * x[lead], 3)).ToArray();
            int[] ProjectMatrix(int[] x) => x.Select((z, i) => Mod(z - u[i / 16] * u[lead] * x[16 * lead + i % 16], 3)).ToArray();
            var lifts = new PairSpan(3, 256);
            var projected = new PairSpan(3, 256);
            for (int i = 0; i < 46; i++)
            {
                var q = ProjectMatrix(h.Rows[i]);
                int[] row = new int[302];
                q.CopyTo(row, 0);
                row[256 + i] = 1;
                lifts.Add(row);
                projected.Add(q);
            }
            // All matrices lost under projection are rank one with left leg u.
            // Scan that entire kernel, even if u was absent from the parent.
            var kernel = Scan(h, [Pack(u)]);
            if (kernel.Count != 46 - projected.Rows.Count)
                throw new InvalidOperationException("Incomplete projection kernel");
            var known = (parent.Known ?? []).Chunk(32).Concat(p.Pairs).Concat(split[..30]).Concat(kernel)
                .Where(g => h.ContainsDirection(Product(g))).ToList();
            uint[] sample = segre.Concat(known.Select(g => Pack(g))).Distinct().ToArray();
            known.AddRange(Scan(h, sample));
            baseline = known.DistinctBy(g => (Pack(g), Pack(g.AsSpan(16)))).ToArray();
            var inside = new PairSpan(3, 256);
            foreach (var g in baseline)
                inside.Add(Product(g));
            var projectedKnown = new PairSpan(3, 256);
            foreach (var x in inside.Rows)
                projectedKnown.Add(ProjectMatrix(x));
            if (projectedKnown.Rows.Count + kernel.Count != inside.Rows.Count)
                throw new InvalidOperationException("Lost projected basis");
            int bound = MinorBound(projected.Rows.ToArray(), projectedKnown.Rows.Count);
            stats = stats with { Kernel = stats.Kernel + kernel.Count, Directions = stats.Directions + 1 + sample.Length };
            var original = new Extension(split[30], [sibling]);
            if (bound <= projectedKnown.Rows.Count + 1)
            {
                stats = stats with { Bounded = stats.Bounded + 1 };
                return original;
            }

            var directions = segre.Select(z => Vector(z)).Concat(p.Pairs.Concat(known).Append(sibling))
                .Select(z => Pack(Project(z[..16]))).Where(z => z != 0).Distinct().ToArray();
            var found = Scan(projected, directions);
            stats = stats with { Directions = stats.Directions + directions.Length, ProjectedPairs = stats.ProjectedPairs + found.Count };
            Dictionary<string, Extension> classes = [];
            foreach (var pair in found)
            {
                var q = Product(pair);
                if (projectedKnown.ContainsDirection(q))
                    continue;
                int[] coeff = new int[302];
                q.CopyTo(coeff, 0);
                if (!lifts.Contains(coeff))
                    throw new InvalidOperationException("Projected lift mismatch");
                int[] w = new int[16];
                for (int i = 0; i < 46; i++)
                    for (int j = 0; j < 16; j++)
                        w[j] = Mod(w[j] - coeff[256 + i] * h.Rows[i][16 * lead + j] * u[lead], 3);
                for (int scale = 0; scale < 3; scale++)
                {
                    int[] v = new int[16], x = new int[16];
                    for (int j = 0; j < 16; j++)
                    {
                        v[j] = (w[j] + scale * pair[16 + j]) % 3;
                        x[j] = Mod(scale * u[j] - pair[j], 3);
                    }
                    int[] extension = [.. u, .. v], other = [.. x, .. pair[16..]];
                    var image = Product(extension);
                    h.Reduce(image);
                    int first = Array.Find(image, z => z != 0);
                    if (first == 0)
                        continue;
                    var test = Product(other);
                    h.Reduce(test);
                    if (!test.SequenceEqual(image))
                        throw new InvalidOperationException("Invalid affine sibling");
                    string key = new(image.Select(z => (char)(z * first % 3)).ToArray());
                    if (!classes.TryGetValue(key, out var group))
                        classes[key] = group = new(extension, []);
                    group.Siblings.Add(other);
                }
            }
            int max = 1;
            var answer = original;
            foreach (var group in classes.Values.Where(x => x.Siblings.Count >= 2).OrderBy(_ => rng.Next()))
            {
                var trial = new PairSpan(3, 256);
                foreach (var x in inside.Rows)
                    trial.Add(x);
                trial.Add(Product(group.Pair));
                foreach (var other in group.Siblings)
                    trial.Add(Product(other));
                int gain = trial.Rows.Count - inside.Rows.Count - 1;
                if (gain <= max)
                    continue;
                max = gain;
                answer = group;
            }
            if (max > 1)
                stats = stats with { Multi = stats.Multi + 1 };
            return answer;
        }
    }
}
