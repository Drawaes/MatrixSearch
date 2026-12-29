internal static partial class RankGpu
{
    // An exact contraction needs at least as many nonzero summands as its
    // matrix rank. This condition applies only over the current field.
    private static int[]? FailedCoreDirection(int[] f, int p = 3)
    {
        var d = CoreFixture.Value;
        var ranks = p == 3 ? d.Ranks : FiveRanks.Value;
        for (int i = 0; i < d.Directions.Length; i++)
        {
            int active = 0;
            var v = d.Directions[i];
            for (int t = 0; t < f.Length && active < ranks[i]; t += 24)
            {
                int dot = 0;
                for (int j = 0; j < 8; j++)
                    dot += v[j] * f[t + j];
                if (dot % p != 0)
                    active++;
            }
            if (active < ranks[i])
                return v;
        }
        return null;
    }

    // For a deficient contraction, activate a term orthogonal to the
    // witness. Change only one coordinate, then check all directions again.
    private static int[] RepairCoreRanks(int[] source, Random rng)
    {
        int[] proposal = (int[])source.Clone();
        for (int move = 0; move < 5; move++)
        {
            var v = FailedCoreDirection(proposal);
            if (v == null)
                break;
            int start = rng.Next(15);
            for (int i = 0; i < 15; i++)
            {
                int off = ((start + i) % 15) * 24, dot = 0;
                for (int j = 0; j < 8; j++)
                    dot += proposal[off + j] * v[j];
                if (dot % 3 != 0)
                    continue;
                int k = rng.Next(8);
                while (v[k] == 0)
                    k = (k + 1) % 8;
                proposal[off + k] = (proposal[off + k] + rng.Next(1, 3)) % 3;
                break;
            }
        }
        return proposal;
    }

    private static int CoreErrors(int[] f, int p)
    {
        int[] target = CoreFixture.Value.Target;
        int errors = 0;
        for (int n = 0; n < 512; n++)
        {
            int sum = 0;
            for (int t = 0; t < f.Length; t += 24)
                sum += f[t + n / 64] * f[t + 8 + n / 8 % 8] * f[t + 16 + n % 8];
            if ((sum * 64 - target[n]) % p != 0)
                errors++;
        }
        return errors;
    }

    private static int[]? FieldCore(ref CorePlan plan, Random rng, int count, ref CoreArm arm, ref double ms)
    {
        int slot = (int)(arm.Visits % 2);
        var field = plan.Fields[slot];
        int p = field.P;
        var d = CoreFixture.Value;
        int inv = Reciprocal(4 % p, p), den = Reciprocal(64 % p, p);
        float[] target = Array.ConvertAll(d.Target, x => (float)Mod(x * den, p));
        const int stride = 24 * 15;
        float[] seeds = GC.AllocateUninitializedArray<float>(count * stride), costs = new float[count];
        var active = field.Leader;
        if (active != null && (KeepsOriginal(active, p) || FailedCoreDirection(active, p) != null ||
            ConfinedPairs(active, p)))
            active = null;
        var diverse = (plan.Blocks?.Pool ?? []).Where(x => x.P == p && x.Novel > 0 && !KeepsOriginal(x.Values, p) && !ConfinedPairs(x.Values, p)).ToArray();
        int[][] guided = active != null && diverse.Length != 0 ?
            Enumerable.Range(0, 6).Select(i => p == 3 ? RepairCoreRanks(diverse[i % diverse.Length].Values, rng) :
                diverse[i % diverse.Length].Values).ToArray() : [];
        float[] parents = new float[384 + 7 * stride];
        for (int i = 0; i < 384; i++)
            parents[i] = Mod(d.Control[i] * inv, p);
        if (active != null)
            for (int i = 0; i < stride; i++)
                parents[384 + i] = active[i];
        for (int j = 0; j < guided.Length; j++)
            for (int i = 0; i < stride; i++)
                parents[384 + (j + 1) * stride + i] = guided[j][i];
        int rotation = field.Visits == 0 ? 0 : 16 + (int)(field.Visits % 16);
        ms += ProjectedCore(ref field, field.Visits, seeds, target, costs, 12, (uint)rng.Next(1, int.MaxValue), parents, rotation,
            active != null, guided.Length != 0);
        int[]? solution = null;
        int old = field.Errors;
        var top = LocalLeaders(costs, 8);
        if (top.Length == 0)
            throw new InvalidOperationException("Nonfinite modular scores");
        foreach (int lane in Enumerable.Range(0, count).Where(i => costs[i] == 0).Union(top))
        {
            var factors = Array.ConvertAll(seeds[(lane * stride)..((lane + 1) * stride)], v => (int)v);
            int errors = CoreErrors(factors, p);
            if (errors != costs[lane])
                throw new InvalidOperationException("CPU/CUDA modular score mismatch");
            if (errors == 0)
            {
                var full = ModularCore(factors, p);
                if (!HasProducts(full) || FieldResidual(full, p).Any(x => x != 0))
                    throw new InvalidOperationException("Invalid modular core embedding");
                solution = LiftField(full, p, out int depth);
                field = field with
                {
                    Hits = field.Hits + 1,
                    Depth = Math.Max(depth, field.Depth),
                    Lifts = field.Lifts + (solution == null ? 0 : 1)
                };
            }
            if (errors < field.Errors)
                field = field with { Errors = errors };
            if (solution != null)
                break;
            if (active != null && errors >= CoreErrors(active, p))
                continue;
            if (KeepsOriginal(factors, p))
            {
                plan = plan with { OriginalRejected = plan.OriginalRejected + 1 };
                continue;
            }
            if (FailedCoreDirection(factors, p) != null)
            {
                field = field with { RankRejections = field.RankRejections + 1 };
                continue;
            }
            if (ConfinedPairs(factors, p))
                continue;
            active = factors;
            field = field with { Leader = factors };
        }
        var fields = (CoreField[])plan.Fields.Clone();
        fields[slot] = field with { Visits = field.Visits + 1 };
        plan = plan with { Fields = fields };
        arm = arm with
        {
            Starts = arm.Starts + count,
            Records = arm.Records + (field.Errors < old ? 1 : 0),
            LastRecord = field.Errors < old ? arm.Visits + 1 : arm.LastRecord
        };
        return solution;
    }
}
