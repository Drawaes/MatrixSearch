internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        // Keep the original mixed-cap controls separate from fits constructed
        // entirely from continuation samples. Only the latter seed pole solves.
        public sealed class BranchStats
        {
            public long Calls { get; set; }
            public long Skipped { get; set; }
            public double CpuWallMs { get; set; }
            public long Models { get; set; }
            public long PredictedWithinTwice { get; set; }
            public long Groups { get; set; }
            public int[] LastGroup { get; set; } = [];
            public double LastRatio { get; set; }
            public long NullTrials { get; set; }
            public long JointWins { get; set; }
            public long PoleTrials { get; set; }
            public long PoleGains { get; set; }
            public double?[] BestFormal { get; set; } = new double?[3];
            public int[][] Orders { get; set; } = [[], [], []];
            public int[] Carriers { get; set; } = new int[3];
            public LiveFamily.Report?[] BestPrediction { get; set; } = new LiveFamily.Report?[3];
            public Dictionary<string, long> Accepted { get; set; } = [];
            public Dictionary<string, long> GpuStarts { get; set; } = [];
            public Dictionary<string, long> GpuGains { get; set; } = [];
        }

        public BranchStats[] Branches { get; set; } = [new(), new()];
        public LiveContinuation.State[] Tracks { get; set; } = [new(), new()];
        public Candidate?[] TrackParents { get; set; } = new Candidate?[2];
        public Candidate?[] BranchStarts { get; set; } = new Candidate?[10];
        public LiveBorder.Fit?[] PredictionFits { get; set; } = new LiveBorder.Fit?[6];
        public LiveBorder.Fit?[] PoleFits { get; set; } = new LiveBorder.Fit?[6];

        private object BranchSummary() => Tracks.Select((t, slot) => new
        {
            rank = 47 - slot,
            t.Lineage,
            t.Dispatches,
            t.Attempts,
            t.Accepted,
            t.Reanchors,
            lower = t.Lower.Points.Length,
            upper = t.Upper.Points.Length,
            anchorNorm = t.Anchor.Length == 0 ? (double?)null : LiveFamily.Norm(t.Anchor),
            stats = Branches[slot]
        });

        private static readonly string[] BranchNames = [
            "branch continuation","branch interpolation","collective cancellation","Jacobian null escape","Laurent evaluation"];

        private static IEnumerable<(int Kind, double[] Factors)> Proposals(LiveBranch.Result branch)
        {
            if (branch.Track.Latest is { } step)
                yield return (0, step);
            if (branch.Model is { } model)
                yield return (1, model.Finite);
            if (branch.Collective.Improved is { } group)
                yield return (2, group);
            if (branch.Escape.Improved is { } escape)
                yield return (3, escape);
            if (branch.Evaluation is { } finite)
                yield return (4, finite);
        }

        private void RecordBranch(int slot, int round, Candidate parent, LiveBranch.Result branch, List<Candidate> candidates)
        {
            var stats = Branches[slot];
            Tracks[slot] = branch.Track;
            TrackParents[slot] = parent;
            stats.Calls++;
            stats.CpuWallMs += branch.Milliseconds;
            stats.Skipped += branch.Skipped;
            if (branch.Collective.Group.Length > 0)
            {
                stats.Groups++;
                stats.LastGroup = branch.Collective.Group;
                stats.LastRatio = branch.Collective.Ratio;
            }
            stats.NullTrials += branch.Escape.Trials;
            if (branch.Model is { } model)
            {
                var m = model.Diagnostics;
                int d = m.Degree - 1, index = d * 2 + slot;
                stats.Models++;
                if (m.ProjectedValidation <= 2 * m.ValidationBaseline)
                    stats.PredictedWithinTwice++;
                if (model.Certificate != null)
                    PublishBorder(model.Certificate, $"track-{47 - slot}-{m.Degree}");
                if (stats.BestPrediction[d] is not { } old ||
                    m.ProjectedValidation * old.ValidationBaseline < old.ProjectedValidation * m.ValidationBaseline)
                {
                    stats.BestPrediction[d] = m;
                    PredictionFits[index] = model.Raw;
                }
                if (model.Fit.Loss < (Border[index]?.Loss ?? double.PositiveInfinity))
                    Border[index] = model.Fit;
                if (branch.Poles is { } poles)
                {
                    stats.PoleTrials++;
                    if (poles.Certificate != null)
                        PublishBorder(poles.Certificate, $"poles-{47 - slot}-{m.Degree}");
                    double error = LiveBranch.FormalError(poles.Fit);
                    if (error < m.RefinedError)
                        stats.PoleGains++;
                    if (error < (stats.BestFormal[d] ?? double.PositiveInfinity))
                    {
                        stats.BestFormal[d] = error;
                        stats.Orders[d] = poles.Orders;
                        stats.Carriers[d] = m.Carrier;
                        PoleFits[index] = poles.Fit;
                    }
                    if (poles.Fit.Loss < (Border[index]?.Loss ?? double.PositiveInfinity))
                        Border[index] = poles.Fit;
                }
            }
            var seen = new HashSet<ulong> { Fingerprint(parent.Factors) };
            foreach (var (kind, factors) in Proposals(branch))
            {
                var f = factors.ToArray();
                if (!BalanceLengths(f) || !(NormRatio(f) <= 4096) || !seen.Add(Fingerprint(f)))
                    continue;
                string operation = BranchNames[kind];
                var candidate = Make(f, round, parent, operation);
                if (!double.IsFinite(candidate.Loss) || candidate.Loss > 16 * parent.Loss)
                    continue;
                if (kind == 3)
                {
                    if (!(candidate.Loss < parent.Loss && NormRatio(f) < NormRatio(parent.Factors)))
                        continue;
                    stats.JointWins++;
                }
                stats.Accepted[operation] = stats.Accepted.GetValueOrDefault(operation) + 1;
                candidates.Add(candidate);
                BranchStarts[5 * slot + kind] = candidate;
            }
        }

        // The first unperturbed CUDA lane for each queued parent isolates
        // its contribution from ordinary random restarts and noisy copies.
        internal void MeasureBranchPolish(int slot, Candidate[] parents, double[] losses, double[] data, int stride)
        {
            var stats = Branches[slot];
            for (int k = 0; k < BranchNames.Length; k++)
            {
                if (BranchStarts[5 * slot + k] is not { } parent)
                    continue;
                int i = Array.FindIndex(parents, p => ReferenceEquals(p, parent));
                if (i < 0 || i >= losses.Length)
                    continue;
                var name = BranchNames[k];
                stats.GpuStarts[name] = stats.GpuStarts.GetValueOrDefault(name) + 1;
                if (losses[i] < parent.Loss && NormRatio(data.AsSpan(i * stride, stride)) <= 4096)
                    stats.GpuGains[name] = stats.GpuGains.GetValueOrDefault(name) + 1;
            }
            Array.Clear(BranchStarts, 5 * slot, 5);
        }
    }
}
