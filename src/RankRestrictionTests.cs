internal static partial class RankGpu
{
    private static partial class Pencils
    {
        static void TestCounts()
        {
            var rng = new Random(7703);
            int[,] sizes = { { 2, 6 }, { 2, 7 }, { 2, 8 }, { 3, 7 }, { 3, 8 }, { 3, 9 }, { 3, 8 } };
            int kernels = 0;
            for (int test = 0; test < 700; test++)
            {
                int k = sizes[test % 7, 0], m = sizes[test % 7, 1];
                int[] f = new int[360];
                for (int t = 0; t < 15; t++)
                    for (int j = 0; j < 24; j++)
                    {
                        if (t >= m && (j < k || test % 2 == 0 && j == k))
                            continue;
                        f[24 * t + j] = rng.Next(3);
                    }
                var target = Tensor(f);
                var scores = Screen(ContractInput(target, k, m), f, k, m, 4);
                if (scores.Any(v => v < 65536))
                    kernels++;
                if (!FitsCode(scores, 8 - k, 15 - m, 4, out _) || !FitsCode(scores, 8 - k, 15 - m, 8 + k - m, out _))
                    throw new Exception($"Planted code rejected {test}");
                if (test < 56 && Joint(target, f, k, m) < 0)
                    throw new Exception($"Planted kernel rejected {test}");
            }
            // Rank-48 control, with deterministic hidden subsets on all three axes.
            int[] masks = [379, 447, 575, 623, 635, 1151, 1515, 2299, 2415, 2421, 2510, 2607, 2798, 2804, 2959, 3247, 875, 894, 1012, 1707, 1726, 1780, 2415, 2907];
            var control = FieldControl(3);
            for (int i = 0; i < masks.Length; i++)
            {
                int axis = i / 8;
                var hidden = Enumerable.Range(0, 16).Where(t => (masks[i] >> t & 1) != 0).ToArray();
                var keep = Enumerable.Range(0, 16).Except(hidden).ToArray();
                var rows = Null(hidden.Select(t => Leg(control, t, axis)).ToArray());
                if (rows.Length != 2)
                    throw new Exception("Invalid control");
                int[][] basis = [Complete(rows), unit, unit];
                var chart = new Pattern(0, axis, basis, basis.Select(Inverse).ToArray(), 0, 0, [], keep.Length);
                int[] mapped = MapTerms(control, chart, false);
                int[] visible = keep.SelectMany(t => mapped[(24 * t)..(24 * t + 24)]).ToArray();
                var target = Tensor(mapped);
                if (!Tensor(visible).AsSpan(0, 128).SequenceEqual(target.AsSpan(0, 128)))
                    throw new Exception("Wrong control slices");
                var scores = Screen(ContractInput(target, 2, keep.Length), visible, 2, keep.Length, 4);
                if (!FitsCode(scores, 6, hidden.Length, 4, out _) || FitsCode(scores, 6, hidden.Length - 1, 4, out _))
                    throw new Exception($"Wrong fixed control decision {i}");
            }
            if (kernels < 350)
                throw new Exception("Missing kernel cases");
            Console.WriteLine($"All 700 CUDA plants retained ({kernels} kernels). 24 fixed controls retained at 16 and excluded at 15.");
        }

        internal static void TestRestrictions()
        {
            TestCounts();
            var rng = new Random(19375);
            int tested = 0;
            foreach (int k in new[] { 2, 3 })
            {
                var cat = ListFor(k);
                foreach (var item in cat.Cases.DistinctBy(x => x.Map.Visible).Concat(cat.Cases.Take(5)))
                {
                    int m = item.Map.Visible;
                    var target = Tensor(MapTerms(FieldControl(3), item.Map, false));
                    var f = item.Seeds[^1].ToArray();
                    ChangeBasis(f, k, m, rng, 8);
                    if (!Tensor(f).AsSpan(0, k * 64).SequenceEqual(target.AsSpan(0, k * 64)))
                        throw new Exception("Lost restriction");
                    var data = ContractInput(target, k, m);
                    int[] scores = Screen(data, f, k, m);
                    int count = (int)Math.Pow(3, m);
                    for (int h = 0; h < 5; h++)
                    {
                        int dir = rng.Next(scores.Length), best = 0x7f7f7f7f;
                        int[] piv = new int[8];
                        for (int code = 0; code < count; code++)
                        {
                            int rank = Reduce(Remainder(data, m, dir, code), piv);
                            if (rank <= 8 + k - m)
                                best = Math.Min(best, (rank << 16) + code);
                        }
                        if (scores[dir] != best)
                            throw new Exception($"Extension minimum mismatch {k}/{m}/{dir}");
                    }
                    // Plant a completion, check the entire masked solve and
                    // verify that every scored candidate still has exact slices.
                    var mask = Freeze(f, k, m);
                    int[] plant = mask.Select(z => z < 0 ? rng.Next(1, 3) : (int)z).ToArray();
                    var exact = Tensor(plant);
                    var sample = ContractInput(exact, k, m);
                    var outScores = Screen(sample, f, k, m);
                    var dirs = contractions[k - 2];
                    var pass = dirs.Where((_, i) => (outScores[i] >> 16) <= 8 + k - m).ToArray();
                    if (!outScores.Any(q => q < 65536) &&
                        (Reduce(pass, new int[8]) < 8 - k || 8 + k - m == 2 && !outScores.Any(q => q < 131072) && Compatible(pass, 8 - k) < 0))
                        throw new Exception("Planted completion rejected");
                    Initialize(sample, outScores, f, m, k);
                    var costs = new float[64];
                    var result = RunMasked(exact, mask, Array.ConvertAll(plant, z => (float)z), costs, 211, 8, 32, m);
                    if (costs[0] != 0)
                        throw new Exception("Planted constrained fit lost");
                    for (int i = 0; i < costs.Length; i++)
                        if (costs[i] <= 512)
                        {
                            var actual = CheckLane(result, i, mask, exact, costs[i], out int diff);
                            if (diff != 0 || !Tensor(actual).AsSpan(0, k * 64).SequenceEqual(exact.AsSpan(0, k * 64)))
                                throw new Exception("Defining slice drift");
                        }
                    int[] zeros = Screen(ContractInput(Tensor(f), k, m), f, k, m);
                    if (zeros.Any(v => v != 0))
                        throw new Exception("Deficient kernel lost");
                    tested++;
                }
            }
            Console.WriteLine($"Exact restrictions passed for {tested} cases with CPU minima, planted CUDA solutions and cancellation controls.");
        }
    }
}
