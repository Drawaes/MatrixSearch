internal static partial class RankGpu
{
    internal sealed record ContinuousArm(string Name, long Visits = 0, long Pairs = 0, long Better = 0, long Worse = 0,
        long ReleasedBetter = 0, long ReleasedWorse = 0, long Reconstructions = 0, double? Symmetric = null,
        double? Free = null, double? Followup = null, double? Control = null, double[]? Seed = null, double GpuMs = 0,
        long BalancedWins = 0, long BalancedLosses = 0, double? Balanced = null, double? BalancedControl = null);
    internal sealed record ContinuousTrial(ContinuousArm[] Routes)
    {
        public object Summary() => Routes.Select(q => new
        {
            q.Name,
            q.Visits,
            q.Pairs,
            q.Better,
            q.Worse,
            q.ReleasedBetter,
            q.ReleasedWorse,
            q.Reconstructions,
            q.GpuMs,
            q.BalancedWins,
            q.BalancedLosses,
            balancedError = Relative(q.Balanced),
            balancedControl = Relative(q.BalancedControl),
            projected = Relative(q.Symmetric),
            free = Relative(q.Free),
            released = Relative(q.Followup),
            control = Relative(q.Control)
        });
        static double? Relative(double? loss) => loss is { } v ? Math.Sqrt(v) / 8 : null;
    }

    // Formulas.Target uses trace coordinates. Transposition acts by
    // (A,B,C) -> (B^T,A^T,C^T) and the cyclic action rotates all legs.
    private static OrbitPlan ContinuousPlan(bool cyclic)
    {
        var action = Enumerable.Range(0, Width).Select(i => cyclic ? (i + 16) % Width + 1 :
            ((i / 16) switch { 0 => 16, 1 => 0, _ => 32 }) + 4 * (i % 4) + i / 4 % 4 + 1).ToArray();
        return new(-1, cyclic ? 3 : 2, action, new double[47 * Width], cyclic ? 15 : 23);
    }
    // Q = J tensor J, optionally composed with the factor swap. Both
    // involutions permute the recursive products up to reciprocal signs.
    private static readonly Lazy<OrbitPlan[]> SplitPlans = new(() => [SplitPlan(false), SplitPlan(true)]);
    private static OrbitPlan SplitPlan(bool swap)
    {
        int Image(int i) => 3 - (swap ? 2 * (i % 2) + i / 2 : i);
        int Sign(int i) => i is 0 or 3 ? 1 : -1;
        int[] action = Enumerable.Range(0, 48).Select(h =>
        {
            int i = h / 4 % 4, j = h % 4, a = h / 16;
            return Sign(i) * Sign(j) * ((a == 2 ? a : 1 - a) * 16 + 4 * Image(j) + Image(i) + 1);
        }).ToArray();
        var src = RecursiveSeed.Chunk(48).ToArray();
        string Key(double[] x)
        {
            int sign = 1;
            var key = new char[49];
            for (int a = 0; a < 48; a += 16)
            {
                int s = Math.Sign(x.AsSpan(a, 16).ToArray().First(t => t != 0));
                sign *= s;
                for (int j = a; j < a + 16; j++)
                    key[j] = (char)(2 + s * (int)x[j]);
            }
            key[48] = (char)(2 + sign);
            return new string(key);
        }
        var lookup = src.Select((x, i) => (Key(x), i)).ToDictionary(t => t.Item1, t => t.i);
        List<double> pairs = [], fixedTerms = [];
        for (int i = 0; i < 49; i++)
        {
            var x = src[i];
            var y = Array.ConvertAll(action, j => Math.Sign(j) * x[Math.Abs(j) - 1]);
            int j = lookup[Key(y)];
            if (j < i)
                continue;
            if (i != j)
            {
                pairs.AddRange(x);
                pairs.AddRange(y);
                continue;
            }
            if (!x.SequenceEqual(y))
                for (int k = 16; k < 48; k++)
                    x[k] = -x[k];
            fixedTerms.AddRange(x);
        }
        var plan = new OrbitPlan(-1, 2, action, [.. pairs, .. fixedTerms], pairs.Count / 96);
        var copy = plan.Seed.ToArray();
        plan.Project(copy, plan.Projection(49));
        if (plan.Size != 49 || plan.Singletons != (swap ? 7 : 1) || !copy.SequenceEqual(plan.Seed) || Loss(copy) != 0)
            throw new InvalidDataException("Invalid split-signature control");
        return plan;
    }

    private static void ValidateContinuous(CorePlan state)
    {
        var arm = state.Arms[14];
        if (state.Continuous == null)
        {
            if (arm.Visits != 0)
                throw new InvalidDataException("Lost continuous trial");
            return;
        }
        var a = state.Continuous.Routes;
        if (a.Length is not (2 or 4 or 9 or 11) || !a.Skip(4).Select(x => x.Name).SequenceEqual(GroupPlans.Value.Take(Math.Max(0, a.Length - 4)).Select(x => x.Name)) || a.Sum(x => x.Visits) != arm.Visits || a.Sum(x => x.Pairs) * 2 != arm.Starts ||
            a.Any(x => x.BalancedWins + x.BalancedLosses > x.Pairs || !double.IsFinite((x.Balanced ?? 0) + (x.BalancedControl ?? 0)) ||
                x.Pairs != x.Visits * 8 || x.Better + x.Worse > x.Pairs || x.ReleasedBetter + x.ReleasedWorse > x.Pairs ||
                !double.IsFinite(x.GpuMs) || x.GpuMs < 0 || x.Seed is { } f && (f.Length != 47 * Width || x.Symmetric == null ||
                    !double.IsFinite(Loss(f)) || Math.Abs(Loss(f) - x.Symmetric.Value) > 1e-8 * Math.Max(1, x.Symmetric.Value))))
            throw new InvalidDataException("Invalid continuous trial state");
    }

    private static int[]? ContinuousRound(ref CorePlan plan, ref CoreArm arm, Random rng, int round)
    {
        var routes = plan.Continuous?.Routes.ToArray() ?? [new("cyclic"), new("transpose")];
        if (routes.Length == 2)
            routes = [.. routes, new("split22"), new("split31")];
        if (routes.Length < 4 + GroupPlans.Value.Length)
            routes = [.. routes, .. GroupPlans.Value.Skip(routes.Length - 4).Select(q => new ContinuousArm(q.Name))];
        int slot = 9 + (int)((routes[9].Visits + routes[10].Visits) % 2);
        var group = GroupPlans.Value[slot - 4];
        var old = routes[slot];
        var orbit = ContinuousPlan(false);
        var map = orbit.Projection(47);
        var batch = new Candidate[16];
        for (int i = 0; i < 8; i++)
        {
            double[] initial;
            if (i < 3 && old.Seed != null)
                initial = old.Seed.ToArray();
            else
                initial = Enumerable.Range(0, 47 * Width).Select(_ => rng.NextDouble() * 1.2 - .6).ToArray();
            group.Project(initial);
            if (i >= 3 || old.Seed == null)
            {
                for (int k = 0; k < initial.Length; k += 16)
                {
                    double scale = 1.2 / Math.Sqrt(Inner(initial.AsSpan(k, 16), initial.AsSpan(k, 16)));
                    for (int j = k; j < k + 16; j++)
                        initial[j] *= scale;
                }
            }
            var baseFit = BalanceOrbit(initial);
            group.Project(baseFit);
            if (i == 0 && old.Seed != null)
                baseFit = old.Seed.ToArray();
            double noise = i == 0 && old.Seed != null ? 0 : i % 2 == 0 ? .1 : .35;
            var draw = OrbitNoise(baseFit, rng, noise, null, map);
            var sym = draw.ToArray();
            group.Project(sym);
            if (noise > 0)
            {
                double len = 0;
                for (int j = 0; j < sym.Length; j++)
                    len += Math.Pow(sym[j] - baseFit[j], 2);
                double scale = noise * Math.Sqrt(Inner(baseFit, baseFit) / Math.Max(len, 1e-30));
                for (int j = 0; j < sym.Length; j++)
                    sym[j] = baseFit[j] + scale * (sym[j] - baseFit[j]);
            }
            if (group.Regularized)
            {
                if (!BalanceLengths(sym))
                    throw new InvalidDataException("Zero moment start");
                double energy = Inner(sym, sym);
                if (energy > 450)
                    for (int j = 0; j < sym.Length; j++)
                        sym[j] *= Math.Sqrt(450 / energy);
                draw = sym.ToArray();
            }
            batch[2 * i] = new(47, round, 2 * i, 0, 0, "orbit-fit", Loss(draw), draw);
            batch[2 * i + 1] = new(47, round, 2 * i + 1, 0, 0, "orbit-fit", Loss(sym), sym);
        }
        // Both arms of the adjoint test start in the same symmetry
        // subspace. Only odd lanes include the moment correction.
        double ms = OrbitPolish(batch, orbit, map, 16, round, allProjected: group.Regularized, group: group);
        var audit = new double[batch.Length];
        for (int j = 0; j < batch.Length; j++)
        {
            var z = batch[j].Factors.ToArray();
            audit[j] = RankGaugeFit.Balance(z, 12) ? Loss(z) : double.MaxValue;
            if (!double.IsFinite(audit[j]))
                audit[j] = double.MaxValue;
        }
        int BalancedWins(int lane) => Enumerable.Range(0, 8).Count(i => audit[2 * i + lane] < audit[2 * i + 1 - lane] * .99);
        var fixedBest = batch.Where((_, i) => i % 2 == 1).MinBy(q => q.Loss)!;
        double free = batch.Where((_, i) => i % 2 == 0).Min(q => q.Loss);
        int Wins(int lane) => Enumerable.Range(0, 8).Count(i => batch[2 * i + lane].Loss < batch[2 * i + 1 - lane].Loss * .99);
        int better = Wins(1), worse = Wins(0);
        var projected = batch.ToArray();
        ms += OrbitPolish(batch, orbit, map, 4, round, unrestricted: true);
        var best = batch.MinBy(x => x.Loss)!;
        double follow = batch.Where((_, i) => i % 2 == 1).Min(q => q.Loss);
        double controlLoss = batch.Where((_, i) => i % 2 == 0).Min(q => q.Loss);
        int[]? proof = null;
        long trials = 0;
        foreach (var fit in projected.Concat(batch).Where(x => x.Loss < .01).DistinctBy(x => x.Factors))
        {
            trials++;
            proof = CheckCoreIdentity(fit.Factors) ?? SnapOrbit(fit.Factors);
            if (proof != null)
                break;
        }
        bool replace = fixedBest.Loss < (old.Symmetric ?? double.MaxValue);
        routes[slot] = old with
        {
            Visits = old.Visits + 1,
            Pairs = old.Pairs + 8,
            Better = old.Better + better,
            Worse = old.Worse + worse,
            ReleasedBetter = old.ReleasedBetter + Wins(1),
            ReleasedWorse = old.ReleasedWorse + Wins(0),
            BalancedWins = old.BalancedWins + BalancedWins(1),
            BalancedLosses = old.BalancedLosses + BalancedWins(0),
            Balanced = Math.Min(old.Balanced ?? double.MaxValue, audit.Where((_, i) => i % 2 == 1).Min()),
            BalancedControl = Math.Min(old.BalancedControl ?? double.MaxValue, audit.Where((_, i) => i % 2 == 0).Min()),
            GpuMs = old.GpuMs + ms,
            Reconstructions = old.Reconstructions + trials,
            Seed = replace ? fixedBest.Factors : old.Seed,
            Symmetric = replace ? fixedBest.Loss : old.Symmetric,
            Free = Math.Min(free, old.Free ?? double.MaxValue),
            Followup = Math.Min(follow, old.Followup ?? double.MaxValue),
            Control = Math.Min(controlLoss, old.Control ?? double.MaxValue)
        };
        bool record = best.Loss < (arm.ReleasedLoss ?? double.MaxValue);
        arm = arm with
        {
            Starts = arm.Starts + batch.Length,
            Released = record ? best.Factors : arm.Released,
            ReleasedLoss = record ? best.Loss : arm.ReleasedLoss,
            Records = arm.Records + (record ? 1 : 0),
            LastRecord = record ? arm.Visits + 1 : arm.LastRecord,
            Releases = arm.Releases + batch.Length,
            NearFits = arm.NearFits + batch.Count(c => c.Loss < .01)
        };
        plan = plan with { Continuous = new(routes) };
        return proof;
    }

    private static void TestContinuous()
    {
        TestCoverageSeeds();
        foreach (bool cyclic in new[] { true, false })
        {
            var plan = ContinuousPlan(cyclic);
            var map = plan.Projection(47);
            double[] f = Enumerable.Range(0, 47 * Width).Select(i => Math.Sin(i + 3)).ToArray();
            plan.Project(f, map);
            var copy = f.ToArray();
            plan.Project(copy, map);
            if (f.Zip(copy, (x, y) => Math.Abs(x - y)).Max() > 1e-12)
                throw new Exception("Orbit projection drift");
            for (int i = 0; i < 47; i++)
                for (int j = 0; j < 48; j++)
                {
                    int dest = i >= plan.Groups * plan.Order ? i : i / plan.Order * plan.Order + (i + 1) % plan.Order;
                    if (Math.Abs(f[dest * 48 + j] - f[i * 48 + plan.Action[j] - 1]) > 1e-12)
                        throw new Exception("Wrong rank-47 orbit");
                }
        }
        foreach (var control in SplitPlans.Value)
            foreach (double level in new[] { .5, .65, .8 })
            {
                var map = control.Projection(49);
                var data = new Candidate[8];
                var rng = new Random(5144);
                for (int j = 0; j < data.Length; j++)
                {
                    double[] f = OrbitNoise(control.Seed, rng, level, control, map);
                    control.Project(f, map);
                    data[j] = new(49, 0, j, 0, 0, "split-control", Loss(f), f);
                }
                if (data.Any(x => x.Loss < 1e-8))
                    throw new Exception("Trivial split perturbation");
                int before = data.Count(x => SnapOrbit(x.Factors) != null);
                OrbitPolish(data, control, map, 18, 0, true);
                int exact = data.Count(x => SnapOrbit(x.Factors) != null);
                if (level == .5 && (before != 0 || exact < 4))
                    throw new Exception("Split control recovery");
                var small = control with { Seed = new double[47 * Width], Groups = control.Groups - 1 };
                var probe = control.Delete(0);
                var unchanged = probe.ToArray();
                small.Project(probe, small.Projection(47));
                if (!probe.SequenceEqual(unchanged) || Loss(probe) == 0)
                    throw new Exception("Split deletion test");
                Console.WriteLine($"Split control {control.Groups} pairs, noise {level}, exact {before}/8 then {exact}/8, loss below 1e-14 {data.Count(x => x.Loss < 1e-14)}/8, best {data.Min(x => x.Loss):G6}.");
            }
        TestProductGroups();
        var p = new CorePlan();
        var arm = p.Arms[14];
        for (int i = 0; i < GroupPlans.Value.Length; i++)
        {
            ContinuousRound(ref p, ref arm, new Random(313 + i), i);
            arm = arm with { Visits = arm.Visits + 1 };
            p.Arms[14] = arm;
            ValidateContinuous(p);
        }
        Console.WriteLine("Cyclic, transpose and split-signature rank-47 controls passed.");
    }
}
