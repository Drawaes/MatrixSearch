internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        public sealed class FamilyProgress
        {
            public long Dispatches { get; set; }
            public long Models { get; set; }
            public long FormalChecks { get; set; }
            public long FiniteChecks { get; set; }
            public long SharedSearches { get; set; }
            public long ResidualTrials { get; set; }
            public long SecondOrder { get; set; }
            public int LastGroup { get; set; }
            public double LastCosine { get; set; }
            public long FamilySeeds { get; set; }
            public long ResidualSeeds { get; set; }
            public long GpuParents { get; set; }
            public long ImprovedParents { get; set; }
            public long Skipped { get; set; }
            public long NextVisit { get; set; }
            public LiveFamily.Report?[] Best { get; set; } = new LiveFamily.Report?[3];
        }

        private sealed record Work(Candidate[] Parents, LiveFamily.Model? Model, ExpansionWork Expansion,
            LiveSharedResidual.Result? Shared, string? FiniteCertificate, PathPlan? Plan, LiveBranch.Result? Branch, PathResult? Path);

        public FamilyProgress[] Analysis { get; set; } = [new(), new()];
        public LiveBorder.Fit?[] FamilyFits { get; set; } = new LiveBorder.Fit?[6];
        public LiveBorder.Fit?[] FamilyRaw { get; set; } = new LiveBorder.Fit?[6];
        public Candidate?[] AnalysisStarts { get; set; } = new Candidate?[4];
        private readonly Task<Work>?[] analysisJobs = new Task<Work>?[2];

        internal void StartAnalysis(int slot, int seed, Candidate[] leaders)
        {
            var stats = Analysis[slot];
            if (analysisJobs[slot] != null || Visits[slot] < stats.NextVisit || leaders.Length < 3)
                return;
            long turn = stats.Dispatches++;
            stats.NextVisit = Visits[slot] + 384;
            int degree = 1 + (int)(turn % 3);
            // Rotate each horizon across every contiguous scale window.
            int window = (int)(turn / 3 % int.MaxValue), carrier = (int)((2 + turn / 21) % 3);
            var plan = PlanTrajectory(slot, leaders);
            var input = CaptureExpansion(slot, leaders, turn);
            analysisJobs[slot] = Task.Run(() =>
            {
                var expansion = AnalyzeExpansion(input, seed);
                var samples = leaders.Select(c => c.Factors.ToArray()).ToArray();
                var model = LiveFamily.Search(samples, seed, degree, window, carrier);
                var shared = LiveSharedResidual.Search(samples, seed);
                string? exact = null;
                if (expansion.Model?.Finite is { } bounded)
                    exact = LiveReconstruction.Recover(bounded, null);
                if (exact == null && expansion.Pair is { } pair)
                    exact = LiveReconstruction.Recover(pair.Factors, null);
                if (exact == null && model != null)
                    exact = LiveReconstruction.Recover(model.Finite, null);
                if (exact == null && shared != null)
                    exact = LiveReconstruction.Recover(shared.Factors, null);
                LiveBranch.Result? branch = null;
                PathResult? path = null;
                if (plan != null)
                {
                    var entry = plan.Path;
                    branch = LiveBranch.Advance(entry.Track, entry.Parent.Factors, entry.Root, seed, degree, carrier);
                    path = Follow(plan, branch, seed);
                    if (exact == null && path.Arc.Accepted > entry.Arc.Accepted)
                        exact = LiveReconstruction.Recover(path.Arc.Point, null);
                    if (exact == null && path.Cross?.Improved is { } transition)
                        exact = LiveReconstruction.Recover(transition, null);
                    foreach (var (_, f) in Proposals(branch))
                        if (exact == null)
                            exact = LiveReconstruction.Recover(f, null);
                }
                return new Work(leaders, model, expansion, shared, exact, plan, branch, path);
            });
        }

        internal void CollectAnalysis(int slot, int round, List<Candidate> candidates, bool finish)
        {
            var task = analysisJobs[slot];
            if (task == null || (!finish && !task.IsCompleted))
                return;
            analysisJobs[slot] = null;
            var stats = Analysis[slot];
            Work job;
            try
            { job = task.GetAwaiter().GetResult(); }
            catch (ArithmeticException e)
            {
                stats.Skipped++;
                Failure(e);
                return;
            }
            if (job.FiniteCertificate != null)
                Publish(job.FiniteCertificate);
            RecordExpansion(slot, round, job.Expansion, candidates);
            if (job.Branch != null)
            {
                RecordBranch(slot, round, job.Plan!.Path.Parent, job.Branch, candidates);
                RecordPath(slot, round, job.Plan, job.Branch, job.Path!, candidates);
            }
            if (job.Model is { } model)
            {
                stats.Models++;
                stats.FormalChecks++;
                var d = model.Diagnostics;
                int index = 2 * (d.Degree - 1) + slot;
                if (model.Certificate != null)
                    PublishBorder(model.Certificate, $"family-{47 - slot}-{d.Degree}");
                if (stats.Best[d.Degree - 1] is not { } prior || d.RefinedError < prior.RefinedError)
                {
                    stats.Best[d.Degree - 1] = d;
                    FamilyRaw[index] = model.Raw;
                    FamilyFits[index] = model.Fit;
                }
                if (model.Fit.Loss < (Border[index]?.Loss ?? double.PositiveInfinity))
                    Border[index] = model.Fit;
                Offer(model.Finite, model.Parent, 0);
            }
            if (job.Shared is { } result)
            {
                stats.SharedSearches++;
                stats.ResidualTrials += result.Trials;
                stats.SecondOrder += result.SecondOrder;
                stats.LastGroup = result.GroupSize;
                stats.LastCosine = result.Cosine;
                Offer(result.Factors, result.Parent, 1);
            }

            void Offer(double[] f, int parent, int kind)
            {
                var source = job.Parents[parent];
                stats.FiniteChecks++;
                var x = f.ToArray();
                if (!BalanceLengths(x) || !(NormRatio(x) <= 4096))
                    return;
                var candidate = Make(x, round, source, kind == 0 ? "Laurent continuation" : "shared residual");
                if (!double.IsFinite(candidate.Loss))
                    return;
                if (candidate.Loss < source.Loss)
                    stats.ImprovedParents++;
                // Do not let an unstable extrapolation displace a useful
                // parent. Exact reconstruction ran before this quality gate.
                if (candidate.Loss > 16 * source.Loss || Fingerprint(x) == Fingerprint(source.Factors))
                    return;
                if (kind == 0)
                    stats.FamilySeeds++;
                else
                    stats.ResidualSeeds++;
                candidates.Add(candidate);
                AnalysisStarts[2 * slot + kind] = candidate;
            }
        }

        internal Candidate[] PolishParents(int slot, Candidate[] ordinary)
        {
            var added = ExpansionStarts.Skip(2 * slot).Take(2).Concat(AnalysisStarts.Skip(2 * slot).Take(2))
                .OfType<Candidate>().ToArray();
            var branch = BranchStarts.Skip(5 * slot).Take(5).OfType<Candidate>().ToArray();
            var paths = Portfolios[slot].Pending.OfType<Candidate>().ToArray();
            Array.Clear(Portfolios[slot].Pending);
            if (added.Length == 0 && branch.Length == 0 && paths.Length == 0)
                return ordinary;
            Analysis[slot].GpuParents += added.Length;
            Array.Clear(AnalysisStarts, 2 * slot, 2);
            Array.Clear(ExpansionStarts, 2 * slot, 2);
            return branch.Concat(paths).Concat(added).Concat(ordinary).DistinctBy(c => Fingerprint(c.Factors)).ToArray();
        }
    }
}
