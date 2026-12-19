internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        // The six pair columns are the signed vertex stars of a six-cycle.
        // Their sum vanishes. No two are proportional.
        private static int[] Circuit(int p, int axis, int shift, bool common)
        {
            int[] f = new int[6 * Width];
            int a = 16 * ((axis + 1) % 3), b = 16 * ((axis + 2) % 3);
            for (int i = 0; i < 3; i++)
            {
                int l = i * Width, r = (3 + i) * Width;
                f[l + a + shift + i] = 1;
                f[r + b + shift + i] = p - 1;
                f[l + b + shift + i] = f[l + b + shift + (i + 1) % 3] = 1;
                f[r + a + shift + i] = f[r + a + shift + (i + 2) % 3] = 1;
            }
            for (int t = 0; t < 6; t++) f[t * Width + axis * 16 + shift + (common ? 0 : t)] = 1;
            return f;
        }

        private static void EqualTensor(int[] x, int[] y, int p)
        {
            int[] a = GridResidual(x, 1), b = GridResidual(y, 1);
            Require(HasProducts(y), "zero product");
            for (int i = 0; i < 4096; i++) Require((a[i] - b[i]) % p == 0, "tensor mismatch");
        }

        private static void DependencyControl()
        {
            PlanControl();
            GridControl();
            foreach (int p in new[] { 2, 3, 5, 7 })
            {
                var search = new DependencySearch(p);
                for (int axis = 0; axis < 3; axis++)
                {
                    var f = Circuit(p, axis, 0, false);
                    var relation = search.Analyze(f, false).Relations.Single();
                    Require(relation.Axis == axis && relation.Weight == 6, "global relation");
                    for (int i = 0; i < 6; i++)
                    {
                        var reduced = search.Collapse(f, relation, i);
                        Require(reduced.Length == 5 * Width, "circuit reduction");
                        EqualTensor(f, reduced, p);
                    }
                }

                int[] seed = p == 2 ? Binary.Value[0] : FieldPoint(ExpansionControl.Value, 16, p, out _)!;
                int[] augmented = [.. seed, .. Circuit(p, 0, 0, true), .. Circuit(p, 1, 8, true)];
                Verify(augmented, p, 1);
                var job = new Descent(p);
                job.Run(augmented);
                Require(job.Stats.MaxDepth >= 2 && job.Stats.MultiTerm > 0, "multi-step reduction");
                if (p == 2) Require(job.Ends.Any(x => x.Factors.Length == seed.Length), "missing replayed endpoint");
                else
                {
                    Require(job.Best!.Factors.Length <= seed.Length, "missing reduced parent");
                    var state = new LiveWalk();
                    Require(state.Offer(p, seed[..^Width]), "rank-one residual offer");
                    Verify(state.Offers.Single().Factors, p, 1);
                    Require(!state.Offer(p, seed[..^Width]), "repeated completion");
                }

                // d=e0 tensor sum(e_i), with c_last=sum(c_i). Adding
                // one coordinate to d changes the certified residual to 1.
                int k = p == 2 ? 3 : 2;
                for (int miss = 0; miss <= 1; miss++)
                {
                    int[] f = new int[(k + 1) * Width];
                    for (int i = 0; i < k; i++)
                    {
                        f[i * Width + i] = f[i * Width + 16] = f[i * Width + 32 + i] = 1;
                        f[k * Width + i] = f[k * Width + 32 + i] = 1;
                    }
                    f[k * Width + 17] = 1;
                    f[k * Width + 32 + k] = miss;
                    var move = search.Analyze(f, true).Move!;
                    Require(move.Weight == k + 1 && move.Score == miss, "syzygy score");
                    var g = search.Apply(f, move);
                    EqualTensor(f, g, p);
                    var next = search.Analyze(g, false);
                    Require(next.Distance == miss, "targeted residual");
                    if (miss == 0)
                    {
                        var relation = next.Relations.First(r => r.Axis == 0);
                        EqualTensor(f, search.Collapse(g, relation, 0), p);
                    }
                    else
                    {
                        var near = next.OneAway!;
                        for (int i = 0; i < near.Coefficients.Length; i++)
                            if (near.Coefficients[i] != 0) EqualTensor(f, search.Collapse(g, near, i), p);
                    }
                }
                Console.WriteLine($"p={p} six-cycle orientations=3 drops=18 depth={job.Stats.MaxDepth} targeted=0,1");
            }
        }

        private static void GridControl()
        {
            var search = new DependencySearch(251);
            int[] circuit = Circuit(251, 0, 0, false);
            var relation = search.Analyze(circuit, false).Relations.Single();
            int[] signed = Array.ConvertAll(circuit, v => v == 250 ? -1 : v);
            for (int i = 0; i < 6; i++)
            {
                var g = search.GridCollapse(signed, relation, i)!;
                Require(GridResidual(signed, 1).SequenceEqual(GridResidual(g, 1)), "signed grid collapse");
            }
            var f = new int[2 * Width];
            f[49] = f[16] = f[32] = f[64] = 1;
            f[0] = f[80] = 2;
            var half = search.Analyze(f, false).Relations.Single();
            var reduced = search.GridCollapse(f, half, 0)!;
            Require(GridResidual(f, 1).SequenceEqual(GridResidual(reduced, 1)), "grid ratio one half");
            f[0] = 1;
            Require(search.GridCollapse(f, half, 0) == null, "nonintegral grid recode");
            f[64] = 126;
            var alias = search.Analyze(f, false).Relations.Single();
            Require(search.GridCollapse(f, alias, 0) == null, "modular alias on grid");
        }

        private static void PlanControl()
        {
            const int count = 192;
            var input = Pack(Binary.Value.SelectMany(x => x).ToArray());
            var output = new sbyte[(count + 32) * 64 * Width];
            var stats = new Stats[count];
            var index = new int[count + 35];
            int SecondSegment(int descent)
            {
                int matches = 0;
                for (int offset = 0; offset <= 1024; offset += 1024)
                {
                    fixed (sbyte* x = input, y = output)
                    fixed (Stats* z = stats)
                    fixed (int* slots = index)
                    fixed (ulong* known = DeviceKnown.Value)
                        Require(DiscoverPlan(2, 47, 54, 1024, offset == 0 ? 1 : 2, count, 48, (uint)(430 + offset),
                            x, y, z, out _, slots, known, 48, offset, descent) == 0, "planned launch");
                    matches = int.PopCount(index[count + 33]) + int.PopCount(index[count + 34]);
                    Require(matches > 1, "lost distinct catalogue transitions");
                }
                Console.WriteLine($"descent={descent} matched={matches} splits={stats.Sum(s => s.Splits)} meanRank={stats.Average(s => s.Rank):F3}");
                return stats.Sum(s => s.Rank);
            }
            int ascent = SecondSegment(3072), descent = SecondSegment(1024);
            Require(ascent > descent, "global ascent reset at segment boundary");
        }
    }
}
