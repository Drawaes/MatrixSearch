internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        // Independent CPU sessions try continuations of the complex fits and
        // structured perturbations of real leaders under the same norm limits.
        private readonly Task<Exploration>?[] explore = new Task<Exploration>?[2];
        private sealed record Exploration(Stream Value, int Variant, int Cap, Candidate? Parent, int[]? Proof);
        private static readonly int[] ExploreCaps = [768, 256, 1024, 768, 3072, 512, 4096, 1536];
        public long[] ExploreStarts { get; set; } = new long[2];
        public long[] ExploreFinished { get; set; } = new long[12];
        public long[] ExploreWins { get; set; } = new long[12];
        public long[] ExploreRejected { get; set; } = new long[2];
        public long[] FocusedStarts { get; set; } = new long[2];
        public Stream?[] ComplexBest { get; set; } = new Stream?[2];
        public double?[] ProjectedBest { get; set; } = new double?[2];
        public Candidate?[] ExploreParents { get; set; } = new Candidate?[2];

        private object ComplexSummary() => new
        {
            ExploreStarts,
            ExploreFinished,
            ExploreWins,
            ExploreRejected,
            ProjectedBest,
            FocusedStarts,
            GpuFits,
            RealFits,
            GpuRelative,
            GpuRejected,
            GpuReplayed,
            caps = GpuCapBest.Select((s, i) => s == null ? null : new
            {
                rank = 47 - i / Caps.Length,
                cap = Caps[i % Caps.Length],
                s.Relative,
                norm = CombinedNorm(s)
            }),
            wide = WideFits.Select(s => s == null ? null : new { s.Relative, s.Ridge, norm = CombinedNorm(s) }),
            best = ComplexBest.Select(s => s == null ? null : new { s.Relative, s.Ridge, norm = CombinedNorm(s) })
        };

        private void StartExploration(int slot, int seed, Candidate[] parents)
        {
            if (explore[slot] != null || parents.Length == 0)
                return;
            long visit = ExploreStarts[slot]++;
            bool focused = visit % 2 == 0;
            int variant = focused ? 4 : (int)(visit / 2 % 6);
            int cap = focused ? ExploreCaps[(visit / 2 % 4) switch { 2 => 2, 3 => 7, _ => 0 }] : ExploreCaps[(visit / 2) % ExploreCaps.Length];
            Candidate? parent = Leaders[slot * Caps.Length + Array.IndexOf(Caps, cap)] ??
                parents.MinBy(c => Math.Abs(NormRatio(c.Factors) - cap))!;
            var continuation = ComplexBest[slot];
            if (!focused && visit % 4 == 3 && continuation != null && CombinedNorm(continuation) <= cap)
                parent = null;
            double ridge = (visit / 6 % 3) switch { 0 => 1e-8, 1 => 1e-7, _ => 1e-9 };
            if (focused)
            {
                ridge = slot == 0 ? 6.4e-9 : 1.56e-8;
                if (FocusedStarts[slot]++ == 0)
                    seed = 22447 - slot;
            }
            explore[slot] = Task.Run(() =>
            {
                var start = LiveComplexExplore.Start(parent?.Factors ?? continuation!.Real,
                    parent == null ? continuation!.Imaginary : null, seed, variant, cap);
                var qr = new LiveQR.Session(start.Real, start.Imaginary, ridge);
                var v = qr.Advance(focused ? 2 * Steps : Steps);
                var result = LiveComplexExplore.Recover(v.Real, v.Imaginary, seed);
                return new Exploration(new(result.Real, result.Imaginary, ridge, result.Relative),
                    variant, cap, parent, result.Proof);
            });
        }

        private int[]? CollectExploration(int slot, int round, List<Candidate> fresh, bool finish)
        {
            if (explore[slot] is not { } task || !finish && !task.IsCompleted)
                return null;
            explore[slot] = null;
            try
            {
                var item = task.GetAwaiter().GetResult();
                int lane = slot * 6 + item.Variant;
                ExploreFinished[lane]++;
                var s = item.Value;
                if (item.Proof != null)
                {
                    if (!Exact(item.Proof))
                        throw new InvalidDataException("Invalid complex exploration proof");
                    return item.Proof;
                }
                if (!double.IsFinite(s.Relative) || s.Relative < 0 || !(CombinedNorm(s) <= 4096))
                {
                    ExploreRejected[slot]++;
                    return null;
                }
                if (s.Relative < (ComplexBest[slot]?.Relative ?? double.MaxValue))
                    ComplexBest[slot] = s;
                var projected = Make(s.Real, round, item.Parent, $"complex start {item.Variant} cap {item.Cap}");
                if (!double.IsFinite(projected.Loss))
                    throw new ArithmeticException("Invalid real projection");
                double relative = Math.Sqrt(projected.Loss) / 8;
                if (relative < (ProjectedBest[slot] ?? double.MaxValue))
                    ProjectedBest[slot] = relative;
                double norm = NormRatio(s.Real);
                bool better = Enumerable.Range(0, Caps.Length).Any(i => norm <= Caps[i] &&
                    projected.Loss < (Leaders[slot * Caps.Length + i]?.Loss ?? double.MaxValue));
                if (better)
                    ExploreWins[lane]++;
                if (better || projected.Loss < (ExploreParents[slot]?.Loss ?? double.MaxValue))
                {
                    ExploreParents[slot] = projected;
                    fresh.Add(projected);
                }
            }
            catch (ArithmeticException e)
            {
                NumericalFailures++;
                Failure(e);
            }
            return null;
        }
    }
}
