internal static partial class RankGpu
{
    // One representative per free orbit. Fixed singletons never participate
    // in pair flips. Only publish new arrays so in-flight snapshots are stable.
    internal sealed record OrbitWalk(int Plan, int Prime, int[][] Reps, ulong[] Seen,
        long Visits = 0, long Flips = 0, long Plus = 0, long Reductions = 0, long Repeats = 0, long Hits = 0,
        long Blocked4 = 0, long Lifts = 0, int Depth = 0, int Minimum = 100, int Age = 0, int[]? Best = null);
    internal sealed partial class Progress
    {
        public OrbitWalk[] OrbitFields { get; set; } = [];
        public long OrbitTurns { get; set; }
    }
    private static object OrbitFieldSummary(Progress h) => h.OrbitFields.Select(w => new
    {
        plan = OrbitPlans.Value[w.Plan].Name,
        w.Prime,
        w.Visits,
        w.Flips,
        w.Plus,
        w.Reductions,
        w.Repeats,
        w.Hits,
        w.Blocked4,
        w.Lifts,
        w.Depth,
        w.Minimum
    }).ToArray();

    private static OrbitWalk OpenOrbit(OrbitPlan plan, int p)
    {
        if (p == 2 && plan.Size == 48)
            throw new InvalidOperationException("Dyadic seed cannot reduce modulo 2");
        int[] seed = Array.ConvertAll(plan.Seed, x => p == 2 ? Mod((int)x, p) :
            Mod((int)(16 * x) * Reciprocal(16 % p, p), p));
        if (!HasProducts(seed) || FieldResidual(seed, p).Any(v => v != 0))
            throw new InvalidDataException("Bad orbit reduction");
        var reps = Enumerable.Range(0, plan.Groups).Select(i =>
            seed.AsSpan(i * Width * plan.Order, Width).ToArray()).ToArray();
        return new(plan.Id, p, reps, [], Minimum: plan.Size);
    }

    private static int[] ExpandOrbit(OrbitPlan plan, IEnumerable<int[]> reps, int p)
    {
        List<int> all = [];
        foreach (var rep in reps)
        {
            int[] term = rep;
            all.AddRange(term);
            for (int j = 1; j < plan.Order; j++)
            {
                term = plan.Move(term, p);
                all.AddRange(term);
            }
        }
        if (plan.Singletons == 1)
            foreach (double x in plan.Seed.AsSpan(plan.Seed.Length - Width))
                all.Add(Mod((int)x, p));
        return all.ToArray();
    }

    private static void ValidateOrbitWalk(OrbitWalk w)
    {
        if (w.Plan is < 0 or >= 19 || w.Prime is not (2 or 3 or 5) || w.Plan >= 2 && w.Prime == 2 ||
           w.Seen.Length > 256 || w.Reps.Length is < 1 or > 28 || w.Visits < 0 ||
           w.Reps.Any(t => t.Length != Width || !HasProducts(t) || t.Any(v => v < 0 || v >= w.Prime)))
            throw new InvalidDataException("Damaged modular orbit");
        var expanded = ExpandOrbit(OrbitPlans.Value[w.Plan], w.Reps, w.Prime);
        if (expanded.Length > 56 * Width || FieldResidual(expanded, w.Prime).Any(x => x != 0) ||
           w.Best != null && (w.Best.Length != Width * w.Minimum || !HasProducts(w.Best) ||
                FieldResidual(w.Best, w.Prime).Any(x => x != 0)))
            throw new InvalidDataException("Wrong modular orbit identity");
    }

    private static int Multiple(int[] x, int[] y, int start, int p)
    {
        int scale = 0;
        for (int i = start; i < start + 16; i++)
        {
            if (scale == 0 && x[i] != 0)
            {
                if (y[i] == 0)
                    return 0;
                scale = Reciprocal(x[i], p) * y[i] % p;
            }
            if (scale * x[i] % p != y[i])
                return 0;
        }
        return scale;
    }

    private static (int[] Left, int[] Right) FlipOrbitPair(int[] x, int[] y, int leg, int scale, int lambda, int p)
    {
        int[] a = (int[])x.Clone(), b = (int[])y.Clone();
        int v = 16 * ((leg + 1) % 3), w = 16 * ((leg + 2) % 3);
        for (int j = 0; j < 16; j++)
        {
            a[w + j] = Mod(a[w + j] + lambda * scale * b[w + j], p);
            b[v + j] = Mod(b[v + j] - lambda * a[v + j], p);
        }
        return (a, b);
    }

    // Projective directions and signed product weight, independent of leg
    // scales. A collision only suppresses a proposed walk, never a proof.
    private static ulong OrbitTermKey(int[] f, int p)
    {
        ulong key = 17;
        int weight = 1;
        for (int start = 0; start < Width; start += 16)
        {
            int first = start;
            while (f[first] == 0)
                first++;
            weight = weight * f[first] % p;
            int inv = Reciprocal(f[first], p);
            for (int j = start; j < start + 16; j++)
                key = unchecked(key * 7 + (uint)(inv * f[j] % p));
        }
        return MixGroup(key ^ (ulong)weight);
    }
    private static ulong OrbitKey(OrbitPlan plan, int[] f, int p)
    {
        ulong sum = OrbitTermKey(f, p);
        for (int k = 1; k < plan.Order; k++)
        {
            f = plan.Move(f, p);
            sum = unchecked(sum + OrbitTermKey(f, p));
        }
        return sum;
    }

    private static int[]? LiftOrbit(int[] f, int p, out int depth, out bool blocked)
    {
        depth = 1;
        blocked = false;
        if (p == 2)
        {
            if (LiftCorrections(f, 2, 2) == null)
            {
                blocked = true;
                return null;
            }
            depth = 2;
            if (SignLift(f) is { } signed)
                return signed;
        }
        var lifted = LiftField(f, p, out int reached);
        depth = Math.Max(depth, reached);
        return lifted;
    }

    private static OrbitWalk WalkOrbit(OrbitWalk state, int seed, int steps, out int[]? proof)
    {
        proof = null;
        var plan = OrbitPlans.Value[state.Plan];
        int p = state.Prime;
        var rng = new Random(unchecked(seed + 997 * state.Plan + 73 * p + 78157 * (int)state.Visits));
        var reps = ((state.Age >= 12 ? OpenOrbit(plan, p) : state).Reps).ToList();
        var keys = reps.Select(f => OrbitKey(plan, f, p)).ToList();
        var recent = state.Seen.ToHashSet();
        var order = state.Seen.ToList();
        ulong hash = 0;
        foreach (ulong key in keys)
            hash = unchecked(hash + key);
        long flips = 0, plus = 0, reduced = 0, repeats = 0;
        int age = state.Age >= 12 ? 0 : state.Age;
        int stalled = 0;
        for (int step = 0; step < steps; step++)
        {
            int a = rng.Next(reps.Count), b = rng.Next(reps.Count - 1);
            if (b >= a)
                b++;
            int[] x = reps[a], y = reps[b];
            int shift = rng.Next(plan.Order);
            for (int i = 0; i < shift; i++)
                y = plan.Move(y, p);
            int leg = rng.Next(3);
            bool splitting = (stalled >= 24 || rng.Next(64) == 0) &&
                (reps.Count + 1) * plan.Order + plan.Singletons <= 56;
            int[] left, right;
            if (splitting)
            {
                // Split one factor along an existing direction so another
                // orbit can interact with the new branch.
                left = (int[])x.Clone();
                right = (int[])x.Clone();
                int scale = rng.Next(1, p);
                for (int i = 16 * leg; i < 16 * leg + 16; i++)
                {
                    right[i] = y[i] * scale % p;
                    left[i] = Mod(x[i] - right[i], p);
                }
                if (!HasProducts(left))
                    continue;
            }
            else
            {
                int ratio = 0;
                for (int k = 0; k < 3; k++)
                {
                    ratio = Multiple(x, y, leg * 16, p);
                    if (ratio != 0)
                        break;
                    leg = (leg + 1) % 3;
                }
                if (ratio == 0)
                {
                    stalled++;
                    continue;
                }
                int lambda = Multiple(x, y, ((leg + 1) % 3) * 16, p);
                if (lambda == 0)
                {
                    int c = Multiple(y, x, ((leg + 2) % 3) * 16, p);
                    lambda = c == 0 ? rng.Next(1, p) : Mod(-c * Reciprocal(ratio, p), p);
                }
                (left, right) = FlipOrbitPair(x, y, leg, ratio, lambda, p);
            }
            bool l = HasProducts(left), r = HasProducts(right);
            ulong lk = l ? OrbitKey(plan, left, p) : 0, rk = r ? OrbitKey(plan, right, p) : 0;
            ulong next = unchecked(hash - keys[a] - (splitting ? 0 : keys[b]) + lk + rk);
            if (l && r && (next == hash || recent.Contains(next)))
            {
                repeats++;
                stalled++;
                continue;
            }
            if (splitting)
            {
                reps.Add(right);
                keys.Add(rk);
                plus++;
            }
            else
            {
                reps[b] = right;
                keys[b] = rk;
                flips++;
            }
            reps[a] = left;
            keys[a] = lk;
            hash = next;
            if (recent.Add(next))
                order.Add(next);
            stalled = 0;
            if (l && r)
                continue;
            if (!l)
            {
                reps.RemoveAt(a);
                keys.RemoveAt(a);
                if (b > a)
                    b--;
            }
            if (!r)
            {
                reps.RemoveAt(b);
                keys.RemoveAt(b);
            }
            reduced++;
            int n = reps.Count * plan.Order + plan.Singletons;
            if (n >= 48)
                continue;
            var exact = ExpandOrbit(plan, reps, p);
            if (FieldResidual(exact, p).Any(x => x != 0))
                throw new InvalidOperationException("Bad finite-field reduction");
            proof = LiftOrbit(exact, p, out int depth, out bool blocked);
            state = state with
            {
                Hits = state.Hits + 1,
                Blocked4 = state.Blocked4 + (blocked ? 1 : 0),
                Depth = Math.Max(depth, state.Depth),
                Lifts = state.Lifts + (proof != null ? 1 : 0),
                Minimum = Math.Min(n, state.Minimum),
                Best = n <= state.Minimum ? exact : state.Best
            };
            // Preserve the modular hit, diversify from a fresh seed next time.
            age = 12;
            break;
        }
        var result = state with
        {
            Visits = state.Visits + 1,
            Reps = reps.ToArray(),
            Seen = order.TakeLast(256).ToArray(),
            Flips = state.Flips + flips,
            Plus = state.Plus + plus,
            Reductions = state.Reductions + reduced,
            Repeats = state.Repeats + repeats,
            Age = age + 1
        };
        ValidateOrbitWalk(result);
        return result;
    }

    private static int[]? OrbitFieldTrial(Progress h, int seed)
    {
        long k = h.OrbitTurns++;
        int plan = (k % 3) switch { 0 => 0, 1 => 1, _ => 2 + (int)(k / 3 % 17) };
        int p = plan < 2 ? FieldPrimes[k / 3 % 3] : FieldPrimes[1 + k / 51 % 2];
        var saved = h.OrbitFields.FirstOrDefault(x => x.Plan == plan && x.Prime == p) ?? OpenOrbit(OrbitPlans.Value[plan], p);
        var next = WalkOrbit(saved, seed, 2048, out var proof);
        h.OrbitFields = [.. h.OrbitFields.Where(x => x != saved), next];
        return proof;
    }
}
