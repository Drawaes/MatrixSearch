internal static partial class RankGpu
{
    internal sealed record CoreArm(string Name, long Visits = 0, long Starts = 0, double Ms = 0, double TargetMs = 0,
        double? Best = null, long Records = 0, long NearFits = 0, double? BestMasked = null,
        double[]? Leader = null, float[]? Parent = null, ulong BestMask = 0, long LastRecord = 0, long Polished = 0,
        double[]? Released = null, double? ReleasedLoss = null, long Releases = 0, long ReleaseGains = 0);
    internal sealed record CoreFamily(ulong Mask, double Loss, int Volume, int Shape = 0);
    internal sealed record CoreField(int P, long Visits = 0, int Errors = 513, int[]? Leader = null, long Hits = 0,
        long Lifts = 0, int Depth = 0, long RankRejections = 0, DirectionTrial? FreeTrial = null, DirectionTrial? BlockTrial = null);
    internal sealed record CorePlan
    {
        public SkewTrial[] Skew { get; init; } = [new(1), new(2)];
        public int AllocationVersion { get; init; }
        public long[] GeneralWins { get; init; } = new long[48];
        public string[] ResidualKeys { get; init; } = [];
        public long ResidualRepeats { get; init; }
        public long ResidualAdmissions { get; init; }
        public long OriginalRejected { get; init; }
        public CoreArm[] Arms { get; init; } = [new("direct"),new("slice"),new("evolve"),new("modular"),new("general"),
            new("space"),new("endpoints"),new("blocks"),new("pencil"),new("wide"),new("target14"),new("deficient"),
            new("exact2"),new("exact3"),new("continuous"),new("nine"),new("compactFreeze"),new("randomFreeze"),
            new("groupSums"),new("boundedProjection"),new("extensions"),new("pairRepair"),new("free47"),new("pivotIdentity")];
        public BorderRun Border { get; init; } = new();
        public SectionRun Sections { get; init; } = new();
        public CoupledRun Coupled { get; init; } = new();
        public PivotRun Pivots { get; init; } = new();
        public FullRun Full { get; init; } = new();
        public RepairSearch Repair { get; init; } = new();
        public ExtensionRun Extensions { get; init; } = new();
        public SumSearch Sums { get; init; } = new();
        public ProjectionStudy Projection { get; init; } = new();
        public ReleaseStudy Plateau { get; init; } = new();
        public NineRun? Nine { get; init; }
        public FreezeStats[] FreezeRoutes { get; init; } = [new(), new()];
        public ExactRun? Two { get; init; }
        public ExactRun? Three { get; init; }
        public ContinuousTrial? Continuous { get; init; }
        public TargetFit[] Targets { get; init; } = Enumerable.Range(0, 24).Select(_ => new TargetFit()).ToArray();
        public double[] Credit { get; init; } = new double[24];
        public DeficientStats? Deficient { get; init; }
        public PencilStats? Pencil { get; init; }
        public WidePilot? Pilot { get; init; }
        public WideStats? Wide { get; init; }
        public SpaceStats? Spaces { get; init; }
        public CoreBlockStats? Blocks { get; init; }
        public EndpointStats? Endpoints { get; init; }
        public long WideMutations { get; init; }
        public double[] Baseline { get; init; } = new double[24];
        public long IndependentMasks { get; init; }
        public long Crossovers { get; init; }
        public ulong[] Excluded { get; init; } = [];
        public long ExcludedHits { get; init; }
        public CoreField[] Fields { get; init; } = [new(3), new(5)];
        public CoreFamily[] Families { get; init; } = [];
        public ulong[] Recent { get; init; } = [];
        public long Pruned { get; init; }
        public int Rounds { get; init; }
    }
    internal sealed partial class Progress
    {
        public CorePlan? Core { get; set; }
    }
    private static int[] CoreSlots(ulong mask) => Enumerable.Range(0, 48).Where(i => (mask & (1UL << i)) != 0).ToArray();


    private static CoreChart? AlternateChart(ref CorePlan plan, Random rng)
    {
        var full = CoreFixture.Value.Full;
        // Swap terms across the 32/16 partition. Recompute both the fixed
        // complement and all three fiber bases for the new exact residual.
        List<(ulong Mask, int Volume, int[] Tensor, double[][][] Basis)> choices = [];
        var seen = plan.Recent.ToHashSet();
        int pruned = 0, cache = 0;
        var excluded = plan.Excluded.ToHashSet();
        int kind = plan.Families.Length < 2 ? 0 : rng.Next(4);
        for (int i = 0; i < 24 && choices.Count < 5; i++)
        {
            var mask = MutateCore(plan, rng, kind);
            if (excluded.Contains(mask))
            {
                cache++;
                continue;
            }
            if (mask == OriginalCore || !seen.Add(mask))
                continue;
            var tensor = LocalTensor(full, new int[4096], CoreSlots(mask));
            if (CompletionBound(tensor, 15, 3) > 15)
            {
                pruned++;
                excluded.Add(mask);
                continue;
            }
            var q = Enumerable.Range(0, 3).Select(a => FiberBasis(tensor, a)).ToArray();
            int volume = q[0].Length * q[1].Length * q[2].Length;
            if (volume > 0)
                choices.Add((mask, volume, tensor, q));
        }
        plan = plan with
        {
            Pruned = plan.Pruned + pruned,
            ExcludedHits = plan.ExcludedHits + cache,
            Excluded = pruned == 0 ? plan.Excluded : excluded.TakeLast(8192).ToArray()
        };
        if (choices.Count == 0)
            return null;
        var winner = rng.Next(5) == 0 ? choices[rng.Next(choices.Count)] : choices.MinBy(c => c.Volume);
        string digest = ResidualKey(full, winner.Mask);
        while (plan.ResidualKeys.Contains(digest))
        {
            plan = plan with { ResidualRepeats = plan.ResidualRepeats + 1 };
            choices.Remove(winner);
            if (choices.Count == 0)
                return null;
            winner = choices.MinBy(c => c.Volume);
            digest = ResidualKey(full, winner.Mask);
        }
        RememberResidual(ref plan, digest);
        ulong key = winner.Mask;
        int[] frozen = CoreSlots(~key).SelectMany(i => full[(i * Width)..((i + 1) * Width)]).ToArray();
        var target = CompressTarget(winner.Tensor, 4, winner.Basis);
        var parent = LocalStarts(full, 4, CoreSlots(key), winner.Basis, 1, rng);
        plan = plan with
        {
            Recent = [.. plan.Recent.TakeLast(1023), key],
            WideMutations = plan.WideMutations + (kind == 1 ? 1 : 0),
            IndependentMasks = plan.IndependentMasks + (kind == 0 ? 1 : 0),
            Crossovers = plan.Crossovers + (kind == 2 ? 1 : 0)
        };
        return new(frozen, winner.Basis, target, parent, key);
    }

    private static float[] CorePopulation(CoreChart chart, CoreArm arm, Random source, int count, TargetFit? fit)
    {
        int terms = chart.Control.Length / Width - 1, stride = terms * Width;
        float[] f = new float[stride * count];
        int seed = source.Next();
        int batches = Math.Min(8, Math.Max(1, count / 256));
        Parallel.For(0, batches, batch =>
        {
            var rng = new Random(unchecked(seed + batch * 270031));
            for (int n = batch * count / batches; n < (batch + 1) * count / batches; n++)
                Fill(n, rng);
        });
        return f;

        void Fill(int n, Random rng)
        {
            int skip = (int)((n + (fit?.Visits ?? arm.Visits)) % (terms + 1));
            var priorFit = fit != null ? fit.Parent : chart.Mask == OriginalCore ? arm.Parent : null;
            bool revisit = priorFit != null && n % 4 == 1;
            bool random = arm.Name == "skew" || n % 4 == 3;
            float noise = n == 0 && (arm.Visits < 16 || chart.Mask != OriginalCore) ? 0 :
                (n % 7) switch { 0 => .003f, 1 => .03f, 2 => .4f, _ => .12f };
            for (int t = 0; t < terms; t++)
            {
                int off = n * stride + t * Width;
                int src = (t < skip ? t : t + 1) * Width;
                bool fresh = random || n > 0 && !revisit && rng.Next(14) == 0;
                for (int a = 0; a < 3; a++)
                    for (int i = 0; i < chart.Basis[a].Length; i++)
                    {
                        int k = 16 * a + i;
                        float delta = 2 * rng.NextSingle() - 1;
                        float prior = revisit ? priorFit![t * Width + k] : chart.Control[src + k];
                        f[off + k] = fresh ? delta : prior + delta * noise;
                    }
            }
        }
    }

    private static readonly int[] CoreFree = Enumerable.Range(32, 15).ToArray();
    private static readonly int[] CoreAll = Enumerable.Range(0, 47).ToArray();

    private static int[]? CheckCoreIdentity(double[] full)
    {
        var normalized = CanonicalGridInput(full) ?? full;
        return Reconstruct(normalized) ?? Complete(normalized);
    }

    private static int[]? NumericalCore(ref CorePlan plan, int route, Random rng, int count, ref CoreArm arm, ref double ms,
        CoreChart? external, TargetFit? fit, out TargetFit? updated)
    {
        updated = fit;
        var chart = external ?? (route == 2 ? AlternateChart(ref plan, rng) : OrthoCore.Value);
        if (chart == null)
            return null;
        int x = chart.Basis[0].Length, y = chart.Basis[1].Length, z = chart.Basis[2].Length;
        float[] starts;
        if (route == 1)
        {
            ms += SliceStarts(arm.Visits, rng, count, out starts, out double masked);
            ProjectSlices(starts, chart);
            arm = arm with { BestMasked = Math.Min(masked, arm.BestMasked ?? double.MaxValue) };
        }
        else
            starts = CorePopulation(chart, arm, rng, count, fit);
        arm = arm with { Starts = arm.Starts + count };
        int terms = chart.Control.Length / Width - 1, stride = terms * Width;
        // Preserve the slice winner before unrestricted refinement.
        float[]? constrained = route == 1 ? starts[..stride] : null;
        for (int pass = 0; pass < 3; pass++)
        {
            float[] costs = new float[starts.Length / stride];
            ms += RunLocal(starts, chart.Target, costs, terms, x, y, z, pass == 0 ? 32 : 96);
            int[] top = LocalLeaders(costs, pass == 0 ? 64 : pass == 1 ? 12 : 4);
            if (top.Length == 0)
                throw new InvalidOperationException("Nonfinite core batch");
            var next = new float[top.Length * stride];
            for (int i = 0; i < top.Length; i++)
                Array.Copy(starts, top[i] * stride, next, i * stride, stride);
            starts = next;
        }
        double best = double.MaxValue;
        double[]? full = null;
        float[]? parent = null;
        if (constrained != null)
            starts = [.. starts, .. constrained];
        for (int i = 0; i < starts.Length; i += stride)
        {
            var trial = ExpandCore(chart, starts.AsSpan(i, stride));
            double loss = Loss(trial);
            if (loss >= best || !double.IsFinite(loss))
                continue;
            best = loss;
            full = trial;
            parent = starts[i..(i + stride)];
        }
        if (full == null)
            return null;
        for (int j = 0; j < (best < .01 ? 10 : 2); j++)
        {
            var next = LocalNewton(full, terms == 15 ? CoreFree : Enumerable.Range(47 - terms, terms).ToArray(), null, ref ms, false);
            if (next == full)
                break;
            full = next;
        }
        best = Loss(full);
        if (!double.IsFinite(best))
            throw new InvalidOperationException("Invalid expanded core error");
        arm = arm with { Polished = arm.Polished + 1, NearFits = arm.NearFits + (best < .01 ? 1 : 0) };
        if (fit != null && (fit.Loss == null || best < fit.Loss))
            updated = fit with { Loss = best, Parent = parent };
        if (arm.Best == null || best < arm.Best)
        {
            bool record = arm.Best == null || best < arm.Best * .999;
            arm = arm with
            {
                Best = best,
                Leader = full,
                BestMask = chart.Mask,
                Parent = route == 0 ? parent : null,
                Records = arm.Records + (record ? 1 : 0),
                LastRecord = record ? arm.Visits + 1 : arm.LastRecord
            };
        }
        if (route == 2)
        {
            plan = plan with { Families = DiverseFamilies(plan.Families.Append(new(chart.Mask, best, x * y * z, (x * 17 + y) * 17 + z))) };
        }
        if (best < .01 && CheckCoreIdentity(full) is { } exact)
            return exact;
        // A separate unrestricted trial lets all surrounding products
        // change. Never score this as shortening the frozen residual.
        if (arm.LastRecord == arm.Visits + 1 || arm.Visits % 5 == 0)
        {
            double[] released = full;
            bool control = false;
            for (int pass = 0; pass < 6; pass++)
            {
                var next = LocalNewton(released, CoreAll, null, ref ms, true);
                if (next == released)
                    break;
                released = next;
                if (arm.Name != "skew" && pass == 3 && SkipPlateau(ref plan, released, rng, out control))
                    break;
            }
            double loss = Loss(released);
            if (arm.Name != "skew")
                TrackRelease(ref plan, released, loss, control);
            arm = arm with { Releases = arm.Releases + 1, ReleaseGains = arm.ReleaseGains + (loss < best ? 1 : 0) };
            if (arm.ReleasedLoss == null || loss < arm.ReleasedLoss)
                arm = arm with { Released = released, ReleasedLoss = loss };
            if (loss < .01)
                return CheckCoreIdentity(released);
        }
        return null;
    }
}
