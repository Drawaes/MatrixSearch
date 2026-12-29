internal static partial class RankGpu
{
    private static void TestExploration(double[] source)
    {
        TestJacobian(source);
        TestVariableProjection(source);
        TestBasis(source);
        TestFields(source);
        TestSecondLeg();
        TestNearPair();
        TestPencilTail(source);
        TestSparseGrid(source);
        TestIslands();
        TestAdaptiveSearch(source);
        TestContinuation(source);
        TestPropagation(source);
    }

    private static void TestSparseGrid(double[] source)
    {
        var rng = new Random(9751);
        foreach (int p in new[] { 3, 5 })
        {
            int inv = Enumerable.Range(1, p).Single(v => 16 * v % p == 1);
            var anchor = source.Select(x => Mod((int)Math.Round(16 * x) * inv, p)).ToArray();
            var exact = Array.ConvertAll(anchor, x => (byte)x);
            if (!EntrySupport(exact))
                throw new InvalidOperationException("Reference support");
            for (int i = 0; i < 48; i++)
            {
                var deficient = exact.ToArray();
                for (int t = 0; t < 48; t++)
                    deficient[48 * t + i] = (byte)(t < 3 ? 1 : 0);
                if (EntrySupport(deficient))
                    throw new InvalidOperationException("Missed three-product row");
                deficient[47 * 48 + i] = 1;
                if (!EntrySupport(deficient))
                    throw new InvalidOperationException("Rejected four-product row");
            }
            if (!BackOffPolish(1000, 9, 0, 0, 4, 4, false) || BackOffPolish(1000, 10, 0, 0, 4, 4, false) ||
                BackOffPolish(511, 0, 0, 0, 5, 4, false) || BackOffPolish(512, 0, 0, 0, 3, 4, false) ||
                BackOffPolish(512, 0, 0, 0, 4, 4, true) || BackOffPolish(512, 1, 1, 0, 4, 4, false) ||
                BackOffPolish(512, 1, 0, 1, 4, 4, false))
                throw new InvalidOperationException("Polish exploration policy");
            int tested = 0;
            for (int drop = 0; drop < 48 && tested < 64; drop++)
            {
                var head = anchor.Where((_, i) => i / 48 != drop).ToArray();
                var state = Array.ConvertAll(head, x => (byte)x);
                var error = FieldResidual(head, p);
                var wrong = Enumerable.Range(0, 4096).Where(i => error[i] != 0).ToArray();
                var menu = RankSparseBatch.Build(state, p, 12, rng);
                int last = int.MinValue;
                foreach (var m in RankSparseGrid.Best(menu, p, error, wrong, rng, 64))
                {
                    var trial = state.ToArray();
                    int delta = RankSparseBatch.Apply(trial, menu[m.Id], p, m.X, m.Y, m.U, m.V, error);
                    var e = FieldResidual(Array.ConvertAll(trial, b => (int)b), p);
                    if (delta != m.Cost || delta < last || wrong.Length + delta != e.Count(x => x != 0))
                        throw new InvalidDataException("Sparse grid residual mismatch");
                    last = delta;
                    tested++;
                }
            }
            if (tested < 64)
                throw new InvalidDataException("Insufficient sparse grid controls");
        }
    }

    private static void TestPencilTail(double[] source)
    {
        var rng = new Random(81153);
        int[] identity = new int[16];
        for (int k = 0; k < 16; k += 5)
            identity[k] = 1;
        foreach (int p in new[] { 3, 5, 7 })
        {
            int inv = Enumerable.Range(1, p).Single(v => 16 * v % p == 1);
            var anchor = source.Select(x => Mod((int)Math.Round(16 * x) * inv, p)).ToArray();
            if (FieldResidual(anchor, p).Any(x => x != 0))
                throw new InvalidDataException("Invalid pencil control");
            foreach (int n in new[] { 15, 16 })
            {
                var pick = RankPencilTail.SelectMinor(anchor, p, identity, rng)
                    ?? throw new InvalidDataException("Missing full minor");
                int[] head = Enumerable.Range(0, 48).Except(pick.Take(n))
                    .SelectMany(t => anchor[(48 * t)..(48 * t + 48)]).ToArray();
                var e = FieldResidual(head, p);
                var tail = RankPencilTail.Recover(e, p, n, identity, out int stage);
                if (tail == null || stage != 5 || FieldResidual([.. head, .. tail], p).Any(x => x != 0))
                    throw new InvalidDataException("Missing pencil tail");
                var bad = new int[4096];
                for (int t = 0; t < n; t++)
                    bad[272 * t] = 1;
                bad[17] = 1;
                if (RankPencilTail.Recover(bad, p, n, identity, out stage) != null || stage != 2)
                    throw new InvalidDataException("Defective commuting slice");
                if (RankPencilTail.Recover(e, p, n, new int[16], out stage) != null || stage != 0)
                    throw new InvalidDataException("Deficient pencil reference");
            }
        }
    }

    private static void TestNearPair()
    {
        foreach (int p in new[] { 3, 5 })
            foreach (bool crossOnly in new[] { false, true })
            {
                byte[] state = new byte[2256];
                if (!crossOnly)
                    state[0] = state[16] = 1;
                state[32] = 1;
                byte[] original = state.ToArray();
                byte[] desired = state.ToArray();
                desired[1] = 1;
                desired[18] = (byte)(p - 1);
                int[] Error(byte[] terms) => FieldResidual(Array.ConvertAll(terms, b => (int)b), p);
                var target = Error(desired);
                var residual = Error(state).Zip(target, (x, y) => (x + p - y) % p).ToArray();
                var edits = RankNearPair.Choices(state, residual, p);
                if (!state.SequenceEqual(original) || !edits.Any(m => m.Score == 0))
                    throw new InvalidDataException("Missing pair repair");
                foreach (var edit in edits)
                {
                    byte[] probe = state.ToArray();
                    edit.Apply(probe, p);
                    if (Error(probe).Zip(target, (x, y) => x != y).Count(different => different) != edit.Score)
                        throw new InvalidDataException("Incorrect pair score");
                }
                residual[4095] = 1;
                if (RankNearPair.Choices(state, residual, p).Any(m => m.Score == 0) ||
                    RankNearPair.Choices(state, new int[4096], p).Count != 0)
                    throw new InvalidDataException("Incorrect pair control");
            }
    }

    private static void TestVariableProjection(double[] source)
    {
        var error = new double[4096];
        Loss(source, error);
        if (!ReferenceEquals(source, RankVariableProjection.Reframe(source, error, 8)))
            throw new InvalidOperationException("Exact basis control");
        var rng = new Random(1057);
        int accepted = 0;
        for (int axis = 0; axis < 3; axis++)
        {
            var seed = source.ToArray();
            for (int i = 0; i < seed.Length; i++)
                if ((i / 16) % 3 == axis)
                    seed[i] += .001 * (rng.NextDouble() - .5);
            double cap = RankVariableProjection.Peak(source) * 1.05;
            double oldLoss = Loss(seed, error);
            var copy = seed.ToArray();
            var reframed = RankVariableProjection.Reframe(seed, error, 26);
            if (!seed.SequenceEqual(copy) || !(Loss(reframed) > 0 && Loss(reframed) <= oldLoss &&
                RankVariableProjection.Peak(reframed) <= RankVariableProjection.Peak(seed) &&
                RankVariableProjection.Energy(reframed) <= RankVariableProjection.Energy(seed)))
                throw new InvalidOperationException("Constrained basis control");
            if (Loss(reframed) < oldLoss)
                accepted++;
            var fit = RankVariableProjection.Refine(seed, axis, 4, 0, cap);
            if (!(Loss(seed) > 1e-10 && Loss(fit) < 1e-14 && RankVariableProjection.Peak(fit) <= cap))
                throw new InvalidOperationException("Variable projection control");
            var restricted = RankVariableProjection.Refine(seed, axis, 2, 0, cap / 1.15);
            if (!(RankVariableProjection.Peak(restricted) <= cap / 1.15 && Loss(restricted) > 1e-12))
                throw new InvalidOperationException("Variable projection active bounds");
        }
        if (accepted == 0)
            throw new InvalidOperationException("Constrained basis control had no improvements");
    }

    private static void TestSparseBatch()
    {
        foreach (int p in new[] { 3, 5 })
        {
            var random = new Random(492);
            var seed = new byte[2256];
            for (int t = 0; t < 47; t++)
                for (int a = 0; a < 3; a++)
                {
                    seed[t * 48 + a * 16 + (a == 0 ? t % 16 : a == 1 ? t / 16 : t % 4 * 4 + t / 16)] = 1;
                }
            var other = new byte[2256];
            for (int t = 0; t < 47; t++)
            {
                Array.Copy(seed, 48 * t, other, 48 * (46 - t), 48);
                for (int i = 0; i < 32; i++)
                    other[48 * (46 - t) + i] = (byte)(other[48 * (46 - t) + i] * (p - 1));
            }
            if (RankSparseBatch.Far(seed, other, p))
                throw new Exception("Reciprocal scaling or permutation");
            for (int t = 0; t < 12; t++)
                other[48 * t + 47] = 1;
            if (!RankSparseBatch.Far(seed, other, p))
                throw new Exception("Weighted product count");
            for (int a = 0; a < 3; a++)
            {
                RankSparseBatch.Shift Shift(int axis)
                {
                    int[] coeff = new int[47], word = new int[256];
                    // Opposite factors are equal on a run of twelve terms.
                    for (int t = 0; t < 12; t++)
                    {
                        coeff[t] = random.Next(1, p);
                        for (int k = 0; k < 3; k++)
                        {
                            Array.Clear(seed, 48 * t + k * 16, 16);
                            seed[48 * t + k * 16 + k] = 1;
                        }
                    }
                    int index = 16 * ((axis + 1) % 3) + (axis + 2) % 3;
                    word[index] = coeff.Sum() % p;
                    return new(axis, coeff, word, [index], Enumerable.Range(0, 12).ToArray());
                }
                var l = Shift(a);
                var r = Shift((a + 1) % 3);
                var cross = new int[16];
                cross[(a + 2) % 3] = l.Vector.Zip(r.Vector, (x, y) => x * y).Sum() % p;
                RankSparseBatch.Pair move = new(l, r, cross, 3);
                int[] error = FieldResidual(Array.ConvertAll(seed, x => (int)x), p);
                int count = error.Count(x => x != 0);
                for (int k = 0; k < 24; k++)
                {
                    var lane = seed.ToArray();
                    int delta = RankSparseBatch.Apply(lane, move, p, k % 2 == 0 ? a : random.Next(16),
                        k % 3 == 0 ? (a + 1) % 3 : random.Next(16), random.Next(1, p), random.Next(1, p), error);
                    if (RankSpanProjection.Wrong(Array.ConvertAll(lane, x => (int)x), p) != count + delta)
                        throw new Exception("Two-leg interaction");
                }
            }
        }
    }

    private static void TestSecondLeg()
    {
        TestSparseBatch();
        var rng = new Random(149);
        var first = new RankCrossChange.Move(0, 48, 0, 1, 1, 0);
        var second = new RankCrossChange.Move(96, 144, 2, 1, 2, 0);
        var x = new byte[2256];
        for (int i = 0; i < 141; i++)
            x[i * 16 + i / 3 % 16] = 1;
        byte[] locks = new byte[x.Length];
        int[] wrong = [0xaaa, 0xbbb];
        var pair = x.ToArray();
        RankCrossChange.Apply(pair, first, 3);
        RankCrossChange.Apply(pair, second, 3);
        if (RankSecondLeg.ChangedTwice(x, pair, 3))
            throw new InvalidOperationException("Single-leg control");
        for (int i = 0; i < 64; i++)
        {
            var trial = pair.ToArray();
            Array.Fill(locks, (byte)1, 0, 48);
            if (!RankSecondLeg.Apply(trial, first, second, wrong, locks, 3, rng) ||
                !RankSecondLeg.ChangedTwice(x, trial, 3) || !trial.AsSpan(0, 48).SequenceEqual(pair.AsSpan(0, 48)) ||
                trial.Where((b, k) => b != pair[k]).Count() != 2)
                throw new InvalidOperationException("Second-leg sampling");
        }
        var scaled = pair.Select(b => (byte)(2 * b % 3)).ToArray();
        scaled[10] = 1;
        Array.Fill(locks, (byte)1, 0, 144);
        var copy = pair.ToArray();
        if (RankSecondLeg.ChangedTwice(x, scaled, 3) ||
            RankSecondLeg.Apply(copy, first, second, wrong, locks, 3, rng) || !copy.SequenceEqual(pair))
            throw new InvalidOperationException("Second-leg negative control");
    }

    private static void TestBasis(double[] source)
    {
        double[] rotated = source[..(47 * Width)];
        double original = Loss(rotated), ratio = NormRatio(rotated);
        for (int leg = 0; leg < 3; leg++)
        {
            RotateBasis(rotated, leg, 0, leg + 1, .37);
            if (Math.Abs(Loss(rotated) - original) > 1e-9 || Math.Abs(NormRatio(rotated) - ratio) > 1e-10)
                throw new InvalidOperationException("Orthogonal basis change broke the trace convention");
        }
        double[] spike = new double[Width];
        spike[0] = spike[16] = spike[32] = 4;
        double[] relaxed = RelaxPeaks(spike);
        if (LargestPeak(spike) != 64 || LargestPeak(relaxed) >= 64 || Math.Abs(Loss(spike) - Loss(relaxed)) > 1e-9)
            throw new InvalidOperationException("Peak relaxation failed");

        double[] tilted = spike.ToArray();
        tilted[1] = 1;
        double[] joint = JointPeakRotation(tilted);
        if (LargestPeak(tilted) != 64 || LargestPeak(joint) >= 64 ||
            Math.Abs(Loss(tilted) - Loss(joint)) > 1e-9 ||
            Math.Abs(NormRatio(tilted) - NormRatio(joint)) > 1e-10)
            throw new InvalidOperationException("Joint peak rotation failed");

        spike[0] = 4.25;
        Candidate high = new(1, 0, 0, 0, 0, "random", Loss(spike), spike);
        Candidate? adjusted = OptimizeBasis(high, 1, 2);
        if (adjusted == null || !FitsScale(adjusted.Factors) || LargestPeak(spike) != 68 ||
            Math.Abs(adjusted.Loss - high.Loss) > 1e-9 || Math.Abs(NormRatio(adjusted.Factors) - NormRatio(spike)) > 1e-10)
            throw new InvalidOperationException("Failed to move an out-of-bounds product inside the coefficient limit");

        Batch input = Batch.Create(2, 47), endpoint = Batch.Create(2, 47);
        rotated.CopyTo(input.Factors, 0);
        rotated.CopyTo(input.Factors, rotated.Length);
        input.Policies[0] = 16 | BoundaryPolicy;
        input.Policies[1] = 16 | 32 | BoundaryPolicy;
        Solve(input, 47, 32, endpoint: endpoint);
        for (int lane = 0; lane < 2; lane++)
            if (!FitsScale(Inspect(endpoint, lane, 47, 0).Factors))
                throw new InvalidOperationException("Boundary fit failed");
    }

    private static double ScalarLoss(ReadOnlySpan<double> values, Span<double> residual = default)
    {
        double result = 0;
        int[] target = Formulas.Target(4);
        for (int index = 0; index < 4096; index++)
        {
            double error = -target[index];
            for (int offset = 0; offset < values.Length; offset += Width)
                error += values[offset + index / 256] * values[offset + 16 + index / 16 % 16] * values[offset + 32 + index % 16];
            if (!residual.IsEmpty)
                residual[index] = -error;
            result += error * error;
        }
        return result;
    }

    private static void TestJacobian(double[] source)
    {
        Random random = new(149);
        double[] f = Enumerable.Range(0, 4 * Width).Select(_ => random.NextDouble() - .5).ToArray();
        double[] unit = new double[f.Length], scale = new double[f.Length / 16];
        if (!NormalizeLegs(f, unit, scale))
            throw new InvalidOperationException("Normalization failed");
        double[] step = f.Select(_ => random.NextDouble() - .5).ToArray();
        double[] y = Enumerable.Range(0, 4096).Select(_ => random.NextDouble() - .5).ToArray();
        double[] product = new double[4096], transpose = new double[f.Length];
        Differential(unit, step, product);
        Adjoint(unit, y, transpose);
        if (Math.Abs(Inner(y, product) - Inner(step, transpose)) > 1e-10)
            throw new InvalidOperationException("Jacobian adjoint identity failed");
        const double epsilon = 1e-5;
        double[] minus = new double[4096], plus = new double[4096];
        Loss(f.Select((value, i) => value - epsilon * step[i] * scale[i / 16]).ToArray(), minus);
        Loss(f.Select((value, i) => value + epsilon * step[i] * scale[i / 16]).ToArray(), plus);
        for (int i = 0; i < product.Length; i++)
            if (Math.Abs((minus[i] - plus[i]) / (2 * epsilon) - product[i]) > 1e-8)
                throw new InvalidOperationException("Jacobian finite difference failed");

        var rhs = new double[4096];
        Loss(f, rhs);
        var shifted = ShiftedResidual(rhs, .25);
        Differential(f, f, product);
        for (int i = 0; i < 4096; i++)
            if (Math.Abs(shifted[i] - rhs[i] - .25 * product[i]) > 1e-9)
                throw new InvalidOperationException("Incorrect regularized Jacobian shift");
        ProjectTangent(unit, step);
        if (Math.Abs(Inner(unit, step)) > 1e-10 || RelationNorm(unit) < .1)
            throw new InvalidOperationException("Bad tangent or spurious dependence");
        unit.AsSpan(0, Width).CopyTo(unit.AsSpan(Width));
        if (RelationNorm(unit) > 1e-12)
            throw new InvalidOperationException("Missed duplicate product");
        double[] perturbed = source.Select(x => x + .001 * random.NextDouble()).ToArray();
        Candidate seed = new(48, 0, 0, 0, 0, "random", Loss(perturbed), perturbed);
        foreach (double[] point in new[] { source, perturbed, f, perturbed[..^Width], perturbed.Select(v => v * 1e4).ToArray() })
        {
            double[] expected = new double[4096], actual = new double[4096];
            if (Loss(point, actual) != ScalarLoss(point, expected) || !actual.SequenceEqual(expected))
                throw new InvalidOperationException("Vectorized residual mismatch");
        }
        Candidate Scaled(double factor)
        {
            double[] point = (double[])source.Clone();
            for (int t = 0; t < point.Length; t += Width)
                for (int i = 0; i < 16; i++)
                    point[t + i] *= factor;
            return new(48, 0, 0, 0, 0, "random", Loss(point), point);
        }
        Candidate left = Scaled(.75), middle = Scaled(.875);
        Job secant = new(left, new(), 1000000);
        Prepare(secant);
        secant.Current = middle;
        ExtendStep(secant, 1);
        if (secant.Stats.SecantAccepted != 1 || secant.Current.Loss > 1e-18 ||
            !ValidRefinement(secant.Stats) || !ValidCandidate(secant.Current, 48))
            throw new InvalidOperationException("Secant recovery failed");
        Job limited = new(left, new(), null);
        Prepare(limited);
        limited.Current = middle;
        ExtendStep(limited, 1);
        if (NormRatio(limited.Current.Factors) > NormRatio(middle.Factors))
            throw new InvalidOperationException("Secant exceeded norm budget");
        Job backwards = new(middle, new(), 1000000);
        Prepare(backwards);
        backwards.Current = left;
        ExtendStep(backwards, 1);
        if (backwards.Current != left || backwards.Stats.SecantAccepted != 0)
            throw new InvalidOperationException("Accepted uphill secant");
        Job projected = new(seed, new(), null), interior = new(seed, new(), 512);
        Prepare(projected);
        Prepare(interior);
        SolveJobs([projected, interior], 8);
        foreach (Job job in new[] { projected, interior })
        {
            double[] reference = ReferenceStep(job, 8);
            if (!job.Step.Zip(reference).All(pair => Math.Abs(pair.First - pair.Second) < 1e-8))
                throw new InvalidOperationException("CUDA/CPU conjugate-gradient mismatch");
        }
        // Check both pair contractions and the larger-batch image path.
        foreach (int count in new[] { 5, 8, 9 })
        {
            Job[] batch = Enumerable.Range(0, count).Select(i =>
                new Job(seed, new(), i % 2 == 0 ? null : 512)).ToArray();
            foreach (var job in batch)
                Prepare(job);
            SolveJobs(batch, 8);
            foreach (int index in new[] { 0, 1, count - 1 })
            {
                var job = batch[index];
                double[] reference = ReferenceStep(job, 8);
                if (!job.Step.Zip(reference).All(pair => Math.Abs(pair.First - pair.Second) < 1e-8))
                    throw new InvalidOperationException($"CUDA Jacobian mismatch in batch {count} at {index}");
            }
        }
        SolveJobs([projected], 48);
        Candidate? refined = AcceptStep(projected, 1);
        if (refined == null || !(refined.Loss < seed.Loss) || NormRatio(refined.Factors) > NormRatio(perturbed) ||
            !ValidCandidate(refined, 48))
            throw new InvalidOperationException("Jacobian acceptance failed");
    }

    private static void TestFields(double[] source)
    {
        Random random = new(987);
        foreach (int p in FieldPrimes)
        {
            TestFieldPairs(p, random);
            int[] sample = new int[34 * Width];
            for (int i = 0; i < sample.Length; i += 16)
                RandomLeg(sample, i, p, random);
            int initial = FieldResidual(sample, p).Count(v => v != 0);
            FieldState stats = new() { Modulus = p };
            for (int trial = 0; trial < 8; trial++)
            {
                int updated = FieldBlock(sample, p, random, stats);
                if (updated > initial || updated != FieldResidual(sample, p).Count(v => v != 0) || !HasProducts(sample))
                    throw new InvalidOperationException("Invalid modular block update");
                initial = updated;
            }
            if (stats.Blocks == 0 || stats.BlockGain == 0)
                throw new InvalidOperationException("No modular block progress");
            int after = FieldSweep(sample, p, random);
            after = ReplaceFieldProduct(sample, p, after, random);
            if (after > initial || after != FieldResidual(sample, p).Count(v => v != 0) || !HasProducts(sample))
                throw new InvalidOperationException("Finite field coordinate descent failed");
            if (LiftField(sample, p, out _) != null)
                throw new InvalidOperationException("Lifted invalid field solution");
        }

        int[]? known = FieldSeed(source, 17);
        if (known == null || FieldResidual(known, 17).Any(v => v != 0) || LiftField(known, 17, out _) == null)
            throw new InvalidOperationException("Failed rational control modulo 17");

        // Four copies of the first elementary product count as one modulo 3 only.
        // Lifting needs a nonzero correction to produce a rational identity.
        int[] control = new int[67 * Width];
        int term = 0;
        int[] target = Formulas.Target(4);
        foreach (int entry in Enumerable.Range(0, 4096).Where(i => target[i] == 1))
        {
            control[term * Width + entry / 256] = 1;
            control[term * Width + 16 + entry / 16 % 16] = 1;
            control[term * Width + 32 + entry % 16] = 1;
            term++;
        }
        TestConstraints(control[..(64 * Width)]);
        for (int i = 64; i < 67; i++)
            control.AsSpan(0, Width).CopyTo(control.AsSpan(i * Width));
        if (RationalResidues(control, 3, 3) != null || FieldResidual(control, 3).Any(v => v != 0))
            throw new InvalidOperationException("Bad modular-only control");
        int[]? lifted = LiftField(control, 3, out int power);
        if (power < 2 || lifted == null || !HasProducts(lifted) || !Exact(lifted))
            throw new InvalidOperationException("Nontrivial Hensel correction failed");
        int[][]? branches = LiftCorrections(control, 3, 3);
        if (branches == null || branches.Length != 3 || branches[0].SequenceEqual(branches[1]) ||
            branches[1].SequenceEqual(branches[2]))
            throw new InvalidOperationException("Missing alternative lifts");
        foreach (int[] delta in branches)
        {
            int[] next = control.Zip(delta, (x, d) => x + 3 * d).ToArray();
            if (FieldResidual(next, 9).Any(v => v != 0))
                throw new InvalidOperationException("Invalid alternative lift");
        }
        control[0] = 2;
        if (LiftField(control, 3, out _) != null)
            throw new InvalidOperationException("Lifted corrupted control");
    }

    private static void TestConstraints(int[] control)
    {
        foreach (int p in FieldPrimes)
        {
            for (int leg = 0; leg < 3; leg++)
            {
                int[] broken = (int[])control.Clone();
                broken[leg * 16 + 15] = p - 1;
                broken[Width + leg * 16 + 14] = 1;
                int[] partial = (int[])broken.Clone();
                if (SolveSlices(partial, p, leg, [0]) == 0 ||
                    !partial.AsSpan(Width).SequenceEqual(broken.AsSpan(Width)))
                    throw new InvalidOperationException("Constraint search altered frozen products");
                if (SolveSlices(broken, p, leg, [0, 1]) != 0 || !control.SequenceEqual(broken))
                    throw new InvalidOperationException("Joint modular repair failed");
            }
            int[] seed = (int[])control.Clone();
            seed[15] = p - 1;
            FieldState state = new() { Modulus = p, Best = seed, Errors = 1 };
            int[]? exact = RepairField(state, new(12));
            if (exact == null || !control.SequenceEqual(exact) || LiftField(exact, p, out _) == null ||
                state.Repair.Matches != 1 || seed[15] != p - 1)
                throw new InvalidOperationException("Constraint search failed to recover and lift control");
            // The stray V coordinate cannot be removed by changing U alone.
            int[] nonlinear = (int[])control.Clone();
            nonlinear[17] = 1;
            if (SolveSlices((int[])nonlinear.Clone(), p, 0, Enumerable.Range(0, 64).ToArray()) == 0)
                throw new InvalidOperationException("Invalid nonlinear constraint control");
            bool restored = false;
            for (int trial = 0; trial < 12 && !restored; trial++)
            {
                FieldState branch = new() { Modulus = p, Best = nonlinear, Errors = 1 };
                int[]? solved = RepairField(branch, new(trial));
                restored = solved != null && branch.Repair.Branches > 1 && solved.SequenceEqual(control);
            }
            if (!restored)
                throw new InvalidOperationException("Finite-domain branch failed");
            int[] truncated = control[..(47 * Width)];
            int[] residual = FieldResidual(truncated, p);
            int[] terms = [0, 1, 2, 3, 4, 5];
            int[] group = RebuildField(truncated, p, terms, residual, false, new(880))!;
            ConstraintPool repair = new();
            int propagated = PropagateField(group, p, terms, 1, new(917), repair);
            if (!HasProducts(group) || !group.AsSpan(6 * Width).SequenceEqual(truncated.AsSpan(6 * Width)) ||
                propagated != FieldResidual(group, p).Count(x => x != 0) || repair.Propagations == 0)
                throw new InvalidOperationException("Modular propagation changed frozen terms or miscounted errors");
            int[] oneMissing = control[..(63 * Width)];
            FieldState stuck = new() { Modulus = p, Best = oneMissing, Errors = 1 };
            stuck.Repair.Stale = 12;
            RepairField(stuck, new(73));
            if (stuck.Repair.SingleTraps != 1 || stuck.Repair.Replacements != 1 ||
                stuck.Repair.Unlocked != 63 || !oneMissing.SequenceEqual(control[..oneMissing.Length]))
                throw new InvalidOperationException("Missing-product repair failed");
        }
    }

    private static void TestFieldPairs(int p, Random random)
    {
        // The two remaining legs span the desired slice only in combination.
        for (int leg = 0; leg < 3; leg++)
        {
            int a = leg * 16, b = (leg + 1) % 3 * 16, c = (leg + 2) % 3 * 16;
            int[] values = new int[2 * Width];
            values[a + 1] = values[b] = values[c] = values[c + 1] = 1;
            values[Width + a + 1] = values[Width + b] = values[Width + c + 1] = 1;
            int[] residual = new int[4096];
            residual[0] = p - 1;
            int[] before = FieldResidual(values, p);
            if (!SingleFieldProduct(residual, p) || !FieldPair(values, residual, p, random) || !HasProducts(values))
                throw new InvalidOperationException("Pair move unavailable");
            int[] after = FieldResidual(values, p);
            for (int i = 0; i < before.Length; i++)
                if (Mod(before[i] - after[i], p) != residual[i])
                    throw new InvalidOperationException("Pair move mismatch");
            int[] cross = new int[Width];
            cross[a + 1] = cross[b + 1] = cross[c] = 1;
            if (!FieldPair(cross, residual, p, random) || cross[a] * cross[b] % p != p - 1 || !HasProducts(cross))
                throw new InvalidOperationException("Missing cross term");
            residual[4095] = 1;
            if (SingleFieldProduct(residual, p))
                throw new InvalidOperationException("False missing product");
        }
    }

    private static void TestIslands()
    {
        foreach (int rank in new[] { 45, 46, 47 })
        {
            Options options = new(1, 64, 16, [rank], null, Explore: true);
            Progress state = new();
            Batch starts = Initialize(options, 0, rank, null, [], state, [], 64);
            if (starts.IslandWidth != 8 || state.Cyclic.Starts != 8 || state.Sparse.Starts != 8)
                throw new InvalidOperationException("Missing independent starts");
            Batch end = Batch.Create(64, rank);
            Solve(starts, rank, 16, endpoint: end);
            List<Candidate> candidates = InspectBatch(starts, end, rank, 0, state);
            double held = end.Losses[63];
            end.Losses[63] = double.NaN;
            List<Candidate> checkedResults = InspectBatch(starts, end, rank, 0, state);
            if (state.RejectedEndpoints != 1 || checkedResults.Count == 0 || checkedResults.Any(c => !double.IsFinite(c.Loss)))
                throw new InvalidOperationException("Invalid endpoint handling");
            end.Losses[63] = held;
            RetainIslands(starts, candidates, state);
            if (!ValidIsland(state.Sparse, rank, SparseMode) || !ValidIsland(state.Cyclic, rank, CyclicMode) ||
                state.Sparse.Leaders.Length == 0 || state.Cyclic.Leaders.Length == 0)
                throw new InvalidOperationException("Failed to retain independent candidates");
            for (int lane = 56; lane < 64; lane++)
            {
                Candidate child = Inspect(end, lane, rank, 0);
                double[] expected = (double[])child.Factors.Clone();
                CyclicSeed(expected);
                if (!expected.SequenceEqual(child.Factors))
                    throw new InvalidOperationException("Cyclic projection failed");
            }
            Batch isolated = Initialize(options, 1, rank, null, [], state, [], 64);
            Batch seeded = Initialize(options, 1, rank, null, state.Sparse.Leaders, state, [], 64);
            if (state.Sparse.Crossovers == 0 || state.Cyclic.Crossovers == 0)
                throw new InvalidOperationException("No independent crossover");
            if (!isolated.Factors.AsSpan(48 * rank * Width).SequenceEqual(seeded.Factors.AsSpan(48 * rank * Width)))
                throw new InvalidOperationException("Independent starts depend on main population");
            state.Sparse.Stale = state.Cyclic.Stale = 12;
            double previous = state.Cyclic.Leaders[0].Loss;
            RetainIslands(starts, candidates, state);
            if (state.Sparse.Restarts != 1 || state.Cyclic.Restarts != 1 || state.Cyclic.Leaders[0].Loss > previous)
                throw new InvalidOperationException("Stalled population lost its leader");
        }
    }

    private static void TestAdaptiveSearch(double[] source)
    {
        Candidate Prefix(int rank)
        {
            double[] f = source[..(rank * Width)];
            return new(rank, 0, 0, 0, 0, "random", Loss(f), f);
        }
        Candidate seed = Prefix(39);
        Progress state = new() { Visits = 20, Starts = 300 };
        Options settings = new(317, 128, 16, [39], null, Explore: true);
        Batch input = Initialize(settings, 1, 39, source, [seed], state, [Prefix(40)], 128, lower: [Prefix(38)]);
        if (state.AugmentedStarts == 0 || state.DownStarts == 0 || state.Exchanges == 0 ||
            input.Transfers.Count != 2 || !input.Transfers.All(c => ValidCandidate(c, 39)) ||
            !input.Arms.Contains(3))
            throw new InvalidOperationException("Missing adjacent-rank or adaptive starts");
        Batch endpoint = Batch.Create(128, 39);
        Solve(input, 39, 16, endpoint: endpoint);
        var candidates = InspectBatch(input, endpoint, 39, 1, state);
        RewardArms(input, [seed], candidates, state);
        if (state.Arms.Any(a => a.Starts == 0))
            throw new InvalidOperationException("Unvisited strategy");
        int lane = Array.IndexOf(input.Arms, 3);
        Candidate saved = Inspect(endpoint, lane, 39, 1);
        if ((saved.Policy & SavedLimit) == 0 || !FitsScale(saved.Factors))
            throw new InvalidOperationException("Invalid saved-limit fit");
        Arm[] arms = [new(), new(), new() { Reward = .8 }];
        int[] assigned = new int[3];
        for (int i = 0; i < 40; i++)
            assigned[ChooseArm(arms, assigned, true)]++;
        if (assigned.Any(n => n == 0) || assigned[2] <= assigned[0])
            throw new InvalidOperationException("No adaptive reward");

        Candidate[][] pool = [[seed]];
        Inject(pool, [state], 0, [saved]);
        if (state.Visits != 20 || state.Starts != 300 || state.Injected != 1 || pool[0][0].Loss > seed.Loss)
            throw new InvalidOperationException("Invalid injection");
        Batch copy = Batch.Create(1, 39);
        copy.Repeatable[0] = true;
        seed.Factors.CopyTo(copy.Factors, 0);
        Diversify(copy, 39, 1, settings, state);
        state.Recent = [];
        Diversify(copy, 39, 2, settings, state);
        if (state.ArchiveHits != 1 || copy.Factors.SequenceEqual(seed.Factors))
            throw new InvalidOperationException("Archived start repeated");
    }

    private static void TestPropagation(double[] source)
    {
        Progress legacy = new() { Tiers = [new(), new(), new(), new() { Starts = 17 }], WarmNormLoss = [1, 2, 3, 4] };
        UpgradeTiers(legacy);
        if (legacy.Tiers.Length != 9 || legacy.Tiers[3].Starts != 17 || legacy.Tiers[4].Starts != 0 ||
            legacy.WarmNormLoss.Length != 9 || legacy.WarmNormLoss[4] != null)
            throw new InvalidOperationException("Invalid migration of cancellation tiers");
        for (int i = 0; i < NormLimits.Length; i++)
        {
            int policy = TierPolicy(i);
            int limit = (policy & SavedLimit) == 0 ? 64 << ((policy >> 6) & 3) : policy >> 16;
            if (limit != NormLimits[i] || IsStaged(policy) || (policy & (CyclicPolicy | 256)) != 0)
                throw new InvalidOperationException("Overlapping CUDA policy bits");
        }

        int[] ranks = [48, 47, 46, 45, 44];
        Progress[] h = ranks.Select(_ => new Progress()).ToArray();
        double[] factors = source[..(46 * Width)];
        Candidate seed = new(46, 2, 1, 0, 0, "deletion", Loss(factors), factors);
        Candidate child = Link(seed with { Round = 3 }, seed, "cancellation", 3);
        for (int i = 4; i < 12; i++)
            child = Link(child with { Round = i }, child, "jacobian");
        RecordGains(h, ranks, 2, [seed with { Loss = seed.Loss * 1.1 }], [child], 11);
        if (child.Trace?.Recent.Length != 6 || child.Trace.Root.Id != Id(seed) || h[2].Arms[2].DescendantWins != 1 ||
            h[2].Breakthroughs != 1 || WaveSlot(h, 12) != 1 || h[0].PendingWave != null || h[4].PendingWave != null)
            throw new InvalidOperationException("Propagation or delayed attribution failed");
        for (int i = 1; i <= 3; i++)
        {
            int rank = ranks[i];
            if (h[i].PendingWave is not Wave wave || !ValidCandidate(wave.Seed, rank))
                throw new InvalidOperationException("Missing adjacent-rank candidate");
            for (int j = 0; j < 3; j++)
                Initialize(new(42, 1024, 8, ranks, null, Explore: true), 12 + j, rank, source, [wave.Seed], h[i], [], 1024);
            if (h[i].PendingWave != null || h[i].WaveStarts != 288)
                throw new InvalidOperationException("Invalid propagation lifetime");
        }
    }

    private static void TestContinuation(double[] source)
    {
        Progress h = new() { DryBatches = 12 };
        h.Tiers[0].RefinementRate = .1;
        h.Tiers[3].Jacobian.Attempts = 1000;
        int[] picks = new int[4];
        for (int i = 0; i < 8; i++)
            foreach (int index in PickTiers(h, [true, true, true, true]))
                picks[index]++;
        if (picks.Min() < 2 || picks[0] != 8 || PickTiers(h, [false, false, false, false]).Length != 0)
            throw new InvalidOperationException("Unfair refinement allocation");
        Progress[] groups = PortfolioRanks.Select(_ => new Progress()).ToArray();
        groups[2].YieldRate = .001;
        Budget schedule = new();
        int[] weights = Budget.AdaptiveWeights(groups, true), visits = new int[14];
        for (int i = 0; i < 120; i++)
            visits[schedule.AdaptiveSlot(2, groups, -1)]++;
        if (weights.Sum() != 100 || weights[2] <= 22 || visits[2] <= visits[3] || visits[4] == 0)
            throw new InvalidOperationException("Incorrect adaptive GPU allocation");
        Candidate full = new(48, 0, 0, 0, 0, "random", 0, source);
        Candidate lowered = Bridge(full, 45, 0) ?? throw new InvalidOperationException("Downward transfer failed");
        Candidate raised = Bridge(lowered, 47, 0) ?? throw new InvalidOperationException("Upward transfer failed");
        if (!ValidCandidate(lowered, 45) || !ValidCandidate(raised, 47) || raised.Loss > lowered.Loss)
            throw new InvalidOperationException("Invalid rank transfer");
        Options options = new(31, 128, 32, [47], null, Explore: true);
        Batch batch = Initialize(options, 0, 47, source, [raised], h, [], 128, bridges: [raised]);
        if (h.Recoveries != 1 || h.Correlated == 0 || h.MultiStarts == 0 || h.FractionStarts == 0)
            throw new InvalidOperationException("Continuation strategies not exercised");
        Batch end = Batch.Create(128, 47);
        Solve(batch, 47, 32, endpoint: end);
        foreach (int i in Enumerable.Range(0, 128).Where(i => IsStaged(batch.Policies[i])))
            if (!FitsScale(Inspect(end, i, 47, 0).Factors))
                throw new InvalidOperationException("Staged fractions escaped bound");
        Progress copy = h.Snapshot();
        h.Tested.Add(42);
        h.Fields[0].Repair.Searches++;
        h.Tiers[0].Jacobian.Attempts++;
        if (copy.Tested.Contains(42) || copy.Fields[0].Repair.Searches != 0 ||
            copy.Tiers[0].Jacobian.Attempts == h.Tiers[0].Jacobian.Attempts)
            throw new InvalidOperationException("Checkpoint snapshot shares mutable state");
    }
}
