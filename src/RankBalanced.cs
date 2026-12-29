internal static partial class RankGpu
{
    internal sealed record BalanceSeed(string Kind, long Starts = 0, long Fresh = 0, double? Best = null, int Wrong = 4097);
    internal sealed record VarStudy(long Pairs = 0, long Wins = 0, long Losses = 0, long Taken = 0, double Ms = 0,
        double? Energy = null, double? BalancedEnergy = null, double? BalancedError = null);
    internal sealed record BalanceCell(int Cap, long Starts = 0, long Fresh = 0, long Gauges = 0, long Records = 0,
        int Wrong = 4097, double Ms = 0, Candidate? Parent = null, Candidate? Leader = null, int Dry = 0, double Mu = 0, int Kind = 0, BalanceSeed[]? Sources = null, CommStats? Commutator = null, VarStudy? Projection = null, SmoothStudy? Smooth = null);
    internal sealed record SmoothStudy(long Pairs = 0, long Wins = 0, long Losses = 0, long Taken = 0, double Gain = 0, double GpuMs = 0,
        long RawWins = 0, long RawLosses = 0, double Ms = 0, long RefitWins = 0, long RefitLosses = 0, long ControlTaken = 0);

    // For the cubic tensor map F, Jx=3F. Translate the regularized step
    // by mu*x/(lambda+mu) to solve with the ordinary CUDA normal operator.
    private static double[] ShiftedResidual(double[] r, double ratio)
    {
        var t = Formulas.Target(4);
        var y = new double[4096];
        for (int i = 0; i < y.Length; i++)
            y[i] = r[i] + 3 * ratio * (t[i] - r[i]);
        return y;
    }

    private static unsafe double[] SmoothStep(double[] x, int cap, double mu, ref double gpu)
    {
        double[] r = new double[4096];
        double best = Loss(x, r) + mu * Inner(x, x);
        double[] rules = [mu + .0001, mu + .003, mu + .03];
        var inputs = new double[3 * x.Length];
        var rhs = new double[3 * r.Length];
        var steps = new double[inputs.Length];
        for (int j = 0; j < 3; j++)
        {
            x.CopyTo(inputs, j * x.Length);
            ShiftedResidual(r, mu / rules[j]).CopyTo(rhs, j * r.Length);
        }
        float time = 0;
        fixed (double* a = inputs, b = rhs, c = rules, d = steps)
        {
            int rc = SolveJacobian(a, b, c, d, 47, 3, 48, &time);
            if (rc != 0)
                throw new InvalidOperationException("Smooth CUDA solve failed " + rc);
        }
        gpu += time;
        var winner = x;
        for (int j = 0; j < 3; j++)
        {
            var trial = new double[x.Length];
            for (double alpha = 1; alpha >= 1 / 4096d; alpha *= .5)
            {
                for (int i = 0; i < x.Length; i++)
                    trial[i] = x[i] + alpha * (steps[j * x.Length + i] - mu / rules[j] * x[i]);
                if (!BalanceLengths(trial) || NormRatio(trial) > cap || !FitsScale(trial))
                    continue;
                double score = Loss(trial) + mu * Inner(trial, trial);
                if (score < best)
                {
                    best = score;
                    winner = trial;
                    break;
                }
            }
        }
        return winner;
    }

    // Minimize squared leg lengths at fixed product. This also removes
    // reciprocal rescalings before comparing the regularized objectives.
    internal static bool BalanceLengths(double[] f)
    {
        Span<double> norms = stackalloc double[3];
        for (int i = 0; i < f.Length; i += Width)
        {
            for (int j = 0; j < 3; j++)
            {
                var part = f.AsSpan(i + 16 * j, 16);
                norms[j] = Math.Sqrt(Inner(part, part));
                if (!double.IsFinite(norms[j]) || norms[j] < 1e-10)
                    return false;
            }
            double size = Math.Cbrt(norms[0] * norms[1] * norms[2]);
            for (int j = 0; j < 48; j++)
                f[i + j] *= size / norms[j / 16];
        }
        return true;
    }

    private static double[] LowNormStart(Random rng, int cap, Candidate[] pool)
    {
        var suitable = pool.Where(c => c.Rank == 47 && FitsScale(c.Factors) && NormRatio(c.Factors) <= cap).Take(8).ToArray();
        if (suitable.Length != 0 && rng.Next(2) == 0)
            return suitable[rng.Next(suitable.Length)].Factors.ToArray();
        // Random partial schoolbook support avoids reliance on a single rank-48 orbit.
        var f = new double[47 * Width];
        int[] order = Enumerable.Range(0, 64).ToArray();
        rng.Shuffle(order);
        for (int t = 0; t < 47; t++)
        {
            int a = order[t] / 16, b = order[t] / 4 % 4, c = order[t] % 4;
            f[48 * t + 4 * a + b] = f[48 * t + 16 + 4 * b + c] = f[48 * t + 32 + 4 * c + a] = 1;
        }
        for (int i = 0; i < f.Length; i++)
            f[i] += .08 * (rng.NextDouble() - .5);
        return f;
    }

    private static double[] BalancedSeed(Random rng, int cap, int kind, Candidate? warm, Candidate[] pool)
    {
        if (kind == 0)
            return LowNormStart(rng, cap, pool);
        var f = new double[47 * Width];
        if (kind == 1)
        {
            // Dense factors can move off disconnected schoolbook support.
            for (int i = 0; i < f.Length; i++)
                f[i] = .75 * (rng.NextDouble() - .5);
        }
        else if (kind == 2 && warm != null)
            warm.Factors.CopyTo(f, 0);
        else
        {
            var full = CoreFixture.Value.Full;
            int drop = rng.Next(48);
            for (int i = 0; i < f.Length; i++)
                f[i] = full[i + (i >= drop * Width ? Width : 0)] / 4d;
        }
        if (!BalanceLengths(f))
            throw new InvalidDataException("Invalid low-norm source");
        double shrink = Math.Cbrt(Math.Min(1, .96 * cap / NormRatio(f)));
        for (int i = 0; i < f.Length; i++)
            f[i] *= shrink;
        return f;
    }

    private static int[]? RefineBalanced(ref CorePlan plan, ref CoreArm arm, Candidate[] pool, Random rng, int round, ref double gpu)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var p = plan.Projection;
        var cells = p.Balanced.ToArray();
        int j = (int)(p.BalanceStarts % cells.Length);
        var cell = cells[j];
        bool fresh = cell.Parent == null || cell.Dry >= 5 || cell.Starts % 24 == 0;
        var source = fresh ? null : cell.Parent;
        var sources = cell.Sources?.ToArray() ?? [new BalanceSeed("ordinary"), new("dense"), new("tighten"), new("delete48")];
        Candidate? warm = j + 1 < cells.Length ? cells[j + 1].Leader : pool.FirstOrDefault(c => c.Rank == 47 && FitsScale(c.Factors));
        int kind = fresh ? (int)(cell.Fresh % 4) : cell.Kind;
        if (kind == 2 && warm == null)
            kind = 3;
        var x = source?.Factors.ToArray() ?? BalancedSeed(rng, cell.Cap, kind, warm, pool);
        if (!BalanceLengths(x) || !FitsScale(x) || NormRatio(x) > cell.Cap)
        {
            kind = 0;
            fresh = true;
            source = null;
            x = LowNormStart(rng, cell.Cap, []);
            if (!BalanceLengths(x) || !FitsScale(x) || NormRatio(x) > cell.Cap)
                throw new InvalidDataException("Low-norm fallback");
        }
        double mu = fresh ? .002 : Math.Max(1e-9, cell.Mu * .55);
        double Cost(double[] z) => Loss(z) + mu * Inner(z, z);
        double before = Cost(x);
        for (int mode = 0; mode < 3; mode++)
        {
            var y = ModeRidge(x, (mode + (int)(cell.Starts % 3)) % 3, mu);
            if (ReferenceEquals(x, y))
                continue;
            double target = Cost(x);
            for (int t = 0; t < 9; t++)
            {
                var trial = y.ToArray();
                if (BalanceLengths(trial) && NormRatio(trial) <= cell.Cap && FitsScale(trial) && Cost(trial) < target)
                {
                    x = trial;
                    break;
                }
                for (int k = 0; k < y.Length; k++)
                    y[k] = (y[k] + x[k]) * .5;
            }
        }
        var vp = cell.Projection ?? new VarStudy();
        if (cell.Starts % (vp.Pairs >= 32 && vp.Wins <= vp.Losses ? 16 : 3) == 0)
        {
            var begin = timer.Elapsed.TotalMilliseconds;
            var plain = x.ToArray();
            RankGaugeFit.Project(plain, 1e-13);
            var trial = RankGaugeFit.Trial(x, 1e-13);
            double Score(double[] v) => BalanceLengths(v) && FitsScale(v) && NormRatio(v) <= cell.Cap ? Cost(v) : double.PositiveInfinity;
            double baseCost = Cost(x), a = Math.Min(Score(plain), baseCost), b = Math.Min(Score(trial), baseCost);
            bool take = Math.Min(a, b) < baseCost - 1e-12;
            if (take)
                x = b < a ? trial : plain;
            vp = vp with
            {
                Pairs = vp.Pairs + 1,
                Wins = vp.Wins + (b < a - 1e-9 ? 1 : 0),
                Losses = vp.Losses + (a < b - 1e-9 ? 1 : 0),
                Taken = vp.Taken + (take ? 1 : 0),
                Ms = vp.Ms + timer.Elapsed.TotalMilliseconds - begin
            };
        }
        var comm = cell.Commutator ?? new CommStats();
        if (cell.Starts % (comm.Trials >= 16 && comm.Accepted == 0 ? 32 : 4) == 1)
            x = CommStep(x, cell.Cap, mu, rng, ref comm);
        int gauges = 0;
        if (cell.Starts % 4 == 0)
        {
            // Paired volume-preserving diagonal maps and elementary shears.
            // Each proposal is checked against both bounds and the full objective.
            for (int a = 0; a < 3; a++)
            {
                int i = rng.Next(4), k = (i + rng.Next(1, 4)) % 4;
                foreach (double v in new[] { .02, -.02, .002, -.002 })
                {
                    var y = Constrained.Stretch(Constrained.Stretch(x, a, i, i, v), a, k, k, -v);
                    if (BalanceLengths(y) && FitsScale(y) && NormRatio(y) <= cell.Cap && Cost(y) < Cost(x))
                    {
                        x = y;
                        gauges++;
                    }
                    y = Constrained.Stretch(x, a, i, k, v);
                    if (BalanceLengths(y) && FitsScale(y) && NormRatio(y) <= cell.Cap && Cost(y) < Cost(x))
                    {
                        x = y;
                        gauges++;
                    }
                }
            }
        }
        var smooth = cell.Smooth ?? new SmoothStudy();
        var anchor = x;
        var polish = Constrained.Tangent(x, cell.Cap, ref gpu, 48);
        if (!ReferenceEquals(polish, x) && BalanceLengths(polish) && FitsScale(polish) && NormRatio(polish) <= cell.Cap && Cost(polish) < Cost(x))
            x = polish;
        if (cell.Starts % (smooth.Pairs >= 32 && (smooth.Taken == 0 || smooth.RefitWins <= smooth.RefitLosses) ? 32 : 4) == 0 || smooth.Pairs < 12)
        {
            var begin = timer.Elapsed.TotalMilliseconds;
            double elapsed = 0;
            var trial = SmoothStep(anchor, cell.Cap, mu, ref elapsed);
            gpu += elapsed;
            double delta = Cost(x) - Cost(trial), raw = Loss(x) - Loss(trial);
            // Use the same unpenalized three-mode refit on each trajectory.
            double[] Refit(double[] z)
            {
                for (int k = 0; k < 3; k++)
                {
                    var next = ModeCorrection(z, (k + (int)(cell.Starts % 3)) % 3);
                    if (!ReferenceEquals(z, next) && BalanceLengths(next) && FitsScale(next) && NormRatio(next) <= cell.Cap && Loss(next) < Loss(z) && Cost(next) < Cost(z))
                        z = next;
                }
                return z;
            }
            var left = Refit(x);
            var right = Refit(trial);
            double gain = Loss(left) - Loss(right);
            bool take = gain > 1e-10 && Cost(right) < Cost(left);
            bool improved = !ReferenceEquals(left, x) && !take;
            x = take ? right : left;
            smooth = smooth with
            {
                Pairs = smooth.Pairs + 1,
                Wins = smooth.Wins + (delta > 1e-10 ? 1 : 0),
                Losses = smooth.Losses + (delta < -1e-10 ? 1 : 0),
                Taken = smooth.Taken + (take ? 1 : 0),
                Gain = smooth.Gain + (take ? gain : 0),
                GpuMs = smooth.GpuMs + elapsed,
                RefitWins = smooth.RefitWins + (gain > 1e-10 ? 1 : 0),
                RefitLosses = smooth.RefitLosses + (gain < -1e-10 ? 1 : 0),
                ControlTaken = smooth.ControlTaken + (improved ? 1 : 0),
                RawWins = smooth.RawWins + (raw > 1e-10 ? 1 : 0),
                RawLosses = smooth.RawLosses + (raw < -1e-10 ? 1 : 0),
                Ms = smooth.Ms + timer.Elapsed.TotalMilliseconds - begin
            };
        }
        var frac = FractionProbe(x);
        double loss = Loss(x);
        var child = Link(new(47, round, -1, 0, 0, "rebuild", loss, x), source, "balanced-annealing");
        bool better = loss < (cell.Leader?.Loss ?? double.MaxValue);
        if (better || vp.Energy == null)
        {
            var z = (better ? x : cell.Leader!.Factors).ToArray();
            double energy = Inner(z, z);
            if (RankGaugeFit.Balance(z, 12))
            {
                double norm = Inner(z, z), error = Math.Sqrt(Loss(z)) / 8;
                if (double.IsFinite(norm + error))
                    vp = vp with { Energy = energy, BalancedEnergy = norm, BalancedError = error };
            }
        }
        int[]? proof = frac.Proof;
        if (proof == null && (loss < 1e-9 || cell.Starts % 32 == 0))
            proof = CheckCoreIdentity(x);
        var stats = sources[kind];
        sources[kind] = stats with
        {
            Starts = stats.Starts + 1,
            Fresh = stats.Fresh + (fresh ? 1 : 0),
            Best = Math.Min(stats.Best ?? double.MaxValue, loss),
            Wrong = Math.Min(stats.Wrong, frac.Wrong)
        };
        cells[j] = cell with
        {
            Kind = kind,
            Sources = sources,
            Commutator = comm,
            Projection = vp,
            Smooth = smooth,
            Starts = cell.Starts + 1,
            Fresh = cell.Fresh + (fresh ? 1 : 0),
            Gauges = cell.Gauges + gauges,
            Mu = mu,
            Parent = child,
            Leader = better ? child : cell.Leader,
            Records = cell.Records + (better ? 1 : 0),
            Wrong = Math.Min(cell.Wrong, frac.Wrong),
            Dry = Cost(x) < before - 1e-10 ? 0 : cell.Dry + 1,
            Ms = cell.Ms + timer.Elapsed.TotalMilliseconds
        };
        plan = plan with { Projection = p with { Balanced = cells, Identities = p.Identities + (proof != null ? 1 : 0) } };
        arm = arm with { Starts = arm.Starts + 1, Polished = arm.Polished + 1, NearFits = arm.NearFits + (loss < .01 ? 1 : 0) };
        if (loss < (arm.ReleasedLoss ?? double.MaxValue))
            arm = arm with { ReleasedLoss = loss, Released = x, Records = arm.Records + 1, LastRecord = arm.Visits + 1 };
        return proof;
    }
}
