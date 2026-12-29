using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "core_wide")]
    private static unsafe partial int WideKernel(int* input, uint* directions, uint* output, int count);

    internal sealed record WideStats(long Directions = 0, long Repeats = 0, long Hits = 0, long Lifts = 0,
        int Best = 0, int BestOutside = 0, ulong[]? Recent = null, WideParent[]? Pool = null,
        long Splits = 0, long Controls = 0, long Additional = 0, int BestExtra = 0, long Certified = 0, long Exhausted = 0,
        long SplitGains = 0, long ControlGains = 0, long Constructed = 0, int BestCoverage = 0, long Paired = 0, long Matched = 0,
        long SplitBetter = 0, long ControlBetter = 0, double SplitMs = 0, double ControlMs = 0);
    internal sealed record WideParent(int Axis, int Rank, int Outside, int[] Pairs, int Baseline = 0, int Bound = 0, int Extra = 0, int[]? Known = null, int Coverage = -1);
    private static partial class Wide
    {
        static uint Pack(ReadOnlySpan<int> x)
        {
            uint z = 0;
            for (int i = 0; i < 16; i++)
                if (x[i] != 0)
                    z |= 1u << (i + 16 * (x[i] - 1));
            return z;
        }

        static int[] Vector(uint x) => Enumerable.Range(0, 16).Select(i => (int)((x >> i & 1) + 2 * (x >> (16 + i) & 1))).ToArray();

        // 40 projective vectors on each side of a rank-one 4x4 matrix.
        static uint[] Directions()
        {
            int[][] lines = Enumerable.Range(1, 80).Select(x => new[] { x % 3, x / 3 % 3, x / 9 % 3, x / 27 })
                .Where(v => v.First(z => z != 0) == 1).ToArray();
            return (from a in lines
                    from b in lines
                    select Pack(a.SelectMany(x => b.Select(y => x * y % 3)).ToArray())).ToArray();
        }
        static readonly uint[] segre = Directions();
        static int[] Product(int[] pair, int tail = 0)
        {
            int[] x = new int[256 + tail];
            for (int i = 0; i < 256; i++)
                x[i] = pair[i / 16] * pair[16 + i % 16] % 3;
            return x;
        }

        sealed record Problem(int Axis, int[][] Slices, int[][] Pairs, PairSpan Control);

        static Problem Create(int axis)
        {
            var target = Formulas.Target(4);
            var slices = Enumerable.Range(0, 16).Select(_ => new int[256]).ToArray();
            for (int i = 0; i < 4096; i++)
            {
                int a = i / 256, b = i / 16 % 16, c = i % 16;
                slices[axis == 0 ? a : axis == 1 ? b : c][axis == 0 ? b * 16 + c : axis == 1 ? c * 16 + a : a * 16 + b] = Mod(target[i], 3);
            }
            var pairs = CoreFixture.Value.Full.Chunk(48).Select(t => Enumerable.Range(0, 32)
                .Select(i => Mod(t[(16 * (axis + 1) + i) % 48], 3)).ToArray()).ToArray();
            var span = new PairSpan(3, 256);
            foreach (var p in pairs)
                span.Add(Product(p));
            if (span.Rows.Count != 48 || slices.Any(x => !span.ContainsDirection(x)))
                throw new InvalidDataException("Invalid full-space control");
            return new(axis, slices, pairs, span);
        }
        static readonly Lazy<Problem[]> problems = new(() => Enumerable.Range(0, 3).Select(Create).ToArray());

        // Split pairs f,g into (f0,f1-u*g1), (g0+v*f0,g1) and
        // (f0,g1). These span both original products plus a cross term.
        static int[][] Proposals(Problem p, WideParent? parent, Random rng)
        {
            List<int[]> pool = [.. p.Pairs];
            int steps = rng.Next(2, 13);
            for (int i = 0; i < steps; i++)
            {
                int a = rng.Next(pool.Count), b = (a + rng.Next(1, pool.Count)) % pool.Count;
                var x = pool[a].ToArray();
                var y = pool[b].ToArray();
                int u = rng.Next(1, 3), v = rng.Next(1, 3);
                for (int j = 0; j < 16; j++)
                {
                    x[16 + j] = Mod(x[16 + j] - u * y[16 + j], 3);
                    y[j] = (y[j] + v * x[j]) % 3;
                }
                if (!x.AsSpan(16).ContainsAnyExcept(0) || !y.AsSpan(0, 16).ContainsAnyExcept(0))
                    continue;
                pool[a] = x;
                pool[b] = y;
                pool.Add([.. x[..16], .. y[16..]]);
            }
            int[][] all = pool.ToArray();
            rng.Shuffle(all);
            if (parent == null)
                return all;
            var genes = parent.Pairs.Chunk(32).ToArray();
            rng.Shuffle(genes);
            return [.. genes.Take(rng.Next(8, 30)), .. all];
        }

        static unsafe List<int[]> Scan(PairSpan space, uint[] dirs)
        {
            int[] packed = new int[49 + 256 * 48];
            packed[0] = space.Keys.Count;
            for (int i = 0; i < space.Keys.Count; i++)
            {
                packed[1 + i] = space.Keys[i];
                for (int j = 0; j < 256; j++)
                    packed[49 + j * 48 + i] = space.Rows[i][j];
            }
            uint[] result = new uint[dirs.Length * 16];
            fixed (int* input = packed)
            fixed (uint* v = dirs, w = result)
            {
                int rc = WideKernel(input, v, w, dirs.Length);
                if (rc != 0)
                    throw new InvalidOperationException($"CUDA wide solve failed ({rc})");
            }
            List<int[]> pairs = [];
            for (int i = 0; i < result.Length; i++)
                if (result[i] != 0)
                {
                    int[] pair = [.. Vector(dirs[i / 16]), .. Vector(result[i])];
                    if (!space.ContainsDirection(Product(pair)))
                        throw new InvalidOperationException("CUDA pair outside space");
                    pairs.Add(pair);
                }
            return pairs;
        }

        static int[]? Solve(Problem p, List<int[]> pairs, out int rank, out int outside, out int coverage)
        {
            var span = new PairSpan(3, 256);
            var novel = new PairSpan(3, 256);
            List<int[]> independent = [];
            foreach (var pair in pairs)
            {
                var z = Product(pair, 48);
                z[256 + independent.Count] = 1;
                if (!span.Add(z))
                    continue;
                independent.Add(pair);
                var q = z[..256];
                p.Control.Reduce(q);
                novel.Add(q);
                if (independent.Count == 48)
                    break;
            }
            rank = independent.Count;
            outside = novel.Rows.Count;
            var missing = new PairSpan(3, 256);
            foreach (var slice in p.Slices)
            {
                int[] residual = slice.ToArray();
                span.Reduce(residual);
                missing.Add(residual);
            }
            coverage = 16 - missing.Rows.Count;
            if (coverage < 16)
                return null;
            int[] f = new int[48 * rank];
            for (int i = 0; i < 16; i++)
            {
                int[] x = new int[304];
                p.Slices[i].CopyTo(x, 0);
                if (!span.Contains(x))
                    return null;
                for (int j = 0; j < rank; j++)
                    f[48 * j + p.Axis * 16 + i] = Mod(-x[256 + j], 3);
            }
            for (int j = 0; j < rank; j++)
                for (int k = 0; k < 32; k++)
                    f[48 * j + (16 * (p.Axis + 1) + k) % 48] = independent[j][k];
            f = f.Chunk(48).Where(t => t.AsSpan(16 * p.Axis, 16).ContainsAnyExcept(0)).SelectMany(t => t).ToArray();
            if (!HasProducts(f) || FieldResidual(f, 3).Any(z => z != 0))
                throw new InvalidOperationException("Full-space identity mismatch");
            return f;
        }

        internal static int[]? Round(ref CorePlan plan, ref CoreArm arm, Random rng)
        {
            var stats = plan.Wide ?? new();
            var p = problems.Value[arm.Visits % 3];
            var pool = stats.Pool ?? [];
            var parents = pool.Where(x => x.Axis == p.Axis).ToArray();
            var parent = parents.Length == 0 ? null : parents[rng.Next(parents.Length)];
            var pilot = plan.Pilot ?? new();
            pilot = pilot with { Visits = pilot.Visits + 1 };
            var prep = System.Diagnostics.Stopwatch.StartNew();
            int[]? sibling = null;
            var split = parent == null ? null : Split(p, parent, rng, out sibling);
            int[][] baseline = [];
            var extension = split == null ? null : ProjectedPilot(p, parent!, split, sibling!, rng, ref pilot, out baseline);
            pilot = pilot with { PreparationMs = pilot.PreparationMs + prep.Elapsed.TotalMilliseconds };
            plan = plan with { Pilot = pilot };
            if (extension == null)
                return Inspect(ref plan, ref arm, rng, p, parent, Proposals(p, rng.Next(2) == 0 ? parent : null, rng), null, false, out _);

            // Both arms use the same hyperplane, baseline and GPU scan.
            // Shear a rank-two decomposition to obtain another forced sibling.
            var left = split![30].ToArray();
            var right = sibling!.ToArray();
            int t = rng.Next(1, 3);
            for (int j = 0; j < 16; j++)
            {
                left[16 + j] = Mod(left[16 + j] + t * right[16 + j], 3);
                right[j] = Mod(right[j] - t * left[j], 3);
            }
            int[][] treatment = [.. split[..30], extension.Pair], control = [.. split[..30], left];
            Trial? a, b;
            int[]? proof;
            if (rng.Next(2) == 0)
            {
                proof = Inspect(ref plan, ref arm, rng, p, parent, treatment, extension.Siblings, false, out a, baseline);
                if (proof != null)
                    return proof;
                proof = Inspect(ref plan, ref arm, rng, p, parent, control, [right], true, out b, baseline);
            }
            else
            {
                proof = Inspect(ref plan, ref arm, rng, p, parent, control, [right], true, out b, baseline);
                if (proof != null)
                    return proof;
                proof = Inspect(ref plan, ref arm, rng, p, parent, treatment, extension.Siblings, false, out a, baseline);
            }
            if (a != null && b != null)
            {
                stats = plan.Wide!;
                bool matched = a.Baseline == b.Baseline && a.Outside == b.Outside && a.Forced >= 1 && b.Forced == 1;
                pilot = plan.Pilot!;
                if (matched)
                    pilot = pilot with
                    {
                        Matched = pilot.Matched + 1,
                        Better = pilot.Better + (a.Extra > b.Extra ? 1 : 0),
                        Worse = pilot.Worse + (a.Extra < b.Extra ? 1 : 0),
                        TestExtra = pilot.TestExtra + a.Extra,
                        ControlExtra = pilot.ControlExtra + b.Extra,
                        TestMs = pilot.TestMs + a.Ms,
                        ControlMs = pilot.ControlMs + b.Ms
                    };
                plan = plan with
                {
                    Pilot = pilot,
                    Wide = stats with
                    {
                        Paired = stats.Paired + 1,
                        Matched = stats.Matched + (matched ? 1 : 0),
                        SplitMs = stats.SplitMs + (matched ? a.Ms : 0),
                        ControlMs = stats.ControlMs + (matched ? b.Ms : 0),
                        SplitBetter = stats.SplitBetter + (matched && a.Coverage > b.Coverage ? 1 : 0),
                        ControlBetter = stats.ControlBetter + (matched && b.Coverage > a.Coverage ? 1 : 0)
                    }
                };
            }
            return proof;
        }

        sealed record Trial(int Baseline, int Outside, int Coverage, double Ms, int Extra, int Forced);

        static int[]? Inspect(ref CorePlan plan, ref CoreArm arm, Random rng, Problem p, WideParent? parent,
            int[][] proposals, List<int[]>? siblings, bool control, out Trial? trial, int[][]? common = null)
        {
            trial = null;
            var timer = System.Diagnostics.Stopwatch.StartNew();
            var stats = plan.Wide ?? new();
            var pool = stats.Pool ?? [];
            var parents = pool.Where(x => x.Axis == p.Axis).ToArray();
            var space = new PairSpan(3, 256);
            foreach (var s in p.Slices)
                space.Add(s);
            var genes = new List<int[]>();
            foreach (var g in proposals.OrderBy(g => p.Control.ContainsDirection(Product(g)) ? 1 : 0))
            {
                if (space.Add(Product(g)))
                    genes.Add(g);
                if (space.Rows.Count == 47)
                    break;
            }
            ulong key = MixGroup(space.Hash() ^ (ulong)p.Axis);
            if (space.Rows.Count != 47 || genes.All(g => p.Control.ContainsDirection(Product(g))) ||
                (stats.Recent ?? []).Contains(key))
            {
                plan = plan with { Wide = stats with { Repeats = stats.Repeats + 1 } };
                return null;
            }
            var inherited = (parent?.Known ?? []).Chunk(32).Where(g => space.ContainsDirection(Product(g))).ToArray();
            var initial = genes.Concat(inherited).Concat(common ?? []);
            int baseline = Baseline(p, space, initial);
            var seeds = initial.Concat(siblings ?? []);
            int constructed = siblings == null ? baseline : Baseline(p, space, seeds);
            uint[] dirs = segre.Concat(p.Pairs.Concat(proposals).Concat(seeds).Select(g => Pack(g))).Distinct().ToArray();
            var pairs = Scan(space, dirs);
            var f = Solve(p, pairs, out int rank, out int outside, out int coverage);

            if (rank < constructed)
                throw new InvalidOperationException("CUDA lost independent generators");
            int[]? solution = null;
            if (f != null)
            {
                // Preserve the 47-slot promotion contract for shorter identities.
                while (f.Length < 47 * 48)
                {
                    f = [.. f, .. f[..48]];
                    for (int i = 0; i < 16; i++)
                        f[i] = f[f.Length - 48 + i] = 2 * f[i] % 3;
                }
                solution = LiftField(f, 3, out _);
            }
            int extra = rank - constructed;
            // Separate parents by dimension outside the control span.
            var incumbent = parents.FirstOrDefault(q => (q.Outside <= 3) == (outside <= 3));
            if (incumbent == null || coverage > incumbent.Coverage || coverage == incumbent.Coverage &&
                (rank > incumbent.Rank || rank == incumbent.Rank && extra > incumbent.Extra))
            {
                int bound = 0;
                if (incumbent == null || coverage > incumbent.Coverage || rank > incumbent.Rank)
                {
                    bound = MinorBound(space.Rows.ToArray(), rank);
                    stats = stats with { Certified = stats.Certified + 1, Exhausted = stats.Exhausted + (bound == rank ? 1 : 0) };
                }
                pool = [.. pool.Where(q => q != incumbent), new(p.Axis, rank, outside, genes.SelectMany(x => x).ToArray(), baseline, bound, extra, pairs.SelectMany(x => x).ToArray(), coverage)];
            }
            var pilot = plan.Pilot!;
            bool surplus = siblings != null && constructed > baseline && extra > 0;
            if (surplus)
            {
                var witness = new PairSpan(3, 256);
                foreach (var pair in pairs)
                {
                    var product = Product(pair);
                    if (!space.ContainsDirection(product))
                        throw new InvalidOperationException("Wide witness outside space");
                    witness.Add(product);
                }
                if (witness.Rows.Count != rank)
                    throw new InvalidOperationException("Wide surplus mismatch");
            }
            trial = new(baseline, outside, coverage, timer.Elapsed.TotalMilliseconds, extra, constructed - baseline);
            plan = plan with
            {
                Pilot = pilot with
                {
                    Coverage = Math.Max(coverage, pilot.Coverage),
                    CertifiedSurplus = pilot.CertifiedSurplus + (surplus ? 1 : 0)
                }
            };
            bool gain = coverage > stats.BestCoverage || extra > stats.BestExtra || f != null;
            arm = arm with
            {
                Starts = arm.Starts + 1,
                Records = arm.Records + (gain ? 1 : 0),
                LastRecord = gain ? arm.Visits + 1 : arm.LastRecord
            };
            plan = plan with
            {
                Wide = stats with
                {
                    Directions = stats.Directions + dirs.Length,
                    Pool = pool,
                    Best = Math.Max(rank, stats.Best),
                    BestCoverage = Math.Max(coverage, stats.BestCoverage),
                    BestExtra = Math.Max(stats.BestExtra, extra),
                    Additional = stats.Additional + extra,
                    Splits = stats.Splits + (siblings != null && !control ? 1 : 0),
                    Controls = stats.Controls + (control ? 1 : 0),
                    Constructed = stats.Constructed + constructed - baseline,
                    SplitGains = stats.SplitGains + (siblings != null && !control && extra > 0 ? 1 : 0),
                    ControlGains = stats.ControlGains + (control && extra > 0 ? 1 : 0),
                    BestOutside = Math.Max(outside, stats.BestOutside),
                    Hits = stats.Hits + (f == null ? 0 : 1),
                    Lifts = stats.Lifts + (solution == null ? 0 : 1),
                    Recent = [.. (stats.Recent ?? []).TakeLast(2047), key]
                }
            };
            return solution;
        }

        internal static void Test()
        {
            foreach (var p in problems.Value)
            {
                var simple = Scan(p.Control, segre);
                if (segre.Length != 1600 || simple.Count != 32)
                    throw new InvalidOperationException("Segre control mismatch");
                var all = Scan(p.Control, segre.Concat(p.Pairs.Select(g => Pack(g))).Distinct().ToArray());
                if (Solve(p, all, out int rank, out int outside, out int coverage)?.Length != 48 * 48 || rank != 48 || outside != 0 || coverage != 16)
                    throw new InvalidOperationException("Lost full rank-48 control");
            }
            Console.WriteLine("All cyclic orientations recovered 32 simple pairs and the complete 48-product control.");
        }
    }
}
