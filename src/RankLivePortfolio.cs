internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        // These records supplement the standard caps without changing the
        // rank-major layout used by the checkpoint and complex QR engines.
        internal static readonly int[] CrossingCaps = [3300, 3450, 3600, 3750, 3900];
        internal const int PoolSize = 24;

        public sealed class Trajectory
        {
            private double[]? residual;
            internal double[] Residual => residual ??= Direction(Parent);
            public required Candidate Parent { get; init; }
            public required string Key { get; init; }
            public required string Root { get; init; }
            public double Norm { get; init; }
            public long Visits { get; set; }
            public long Last { get; set; }
            public LiveContinuation.State Track { get; set; } = new();
            public LiveArc.State Arc { get; set; } = new();
            public ulong GroupMask { get; set; }
            public double?[] Best { get; set; } = new double?[CrossingCaps.Length];
            public Candidate? BestPoint { get; set; }
        }

        public sealed partial class Portfolio
        {
            public List<Trajectory> Entries { get; set; } = [];
            public Candidate?[] Champions { get; set; } = new Candidate?[CrossingCaps.Length];
            public Candidate?[] Pending { get; set; } = new Candidate?[2];
            public long Selected { get; set; }
            public long Admitted { get; set; }
            public long Evicted { get; set; }
            public long ArcSteps { get; set; }
            public long ArcAccepted { get; set; }
            public string?[] ActivePaths { get; set; } = new string?[2];
            public long RepeatedSteps { get; set; }
            public long DeepestArc { get; set; }
            public long Turns { get; set; }
            public long Crossings { get; set; }
            public long CrossTrials { get; set; }
            public long TangentExchanges { get; set; }
            public Dictionary<string, long> CrossingChoices { get; set; } = [];
            public long CrossWins { get; set; }
            public long CrossRecords { get; set; }
            public double Similarity { get; set; }
            public double TangentCosine { get; set; }
            public long Rejected { get; set; }
            public TrajectoryStats Device { get; set; } = new();

            public bool RememberPoint(Candidate c, Trajectory? owner = null)
            {
                double norm = NormRatio(c.Factors);
                if (!(norm > 0 && norm <= CrossingCaps[^1]) || !double.IsFinite(c.Loss))
                    return false;
                bool improved = false;
                for (int k = 0; k < CrossingCaps.Length; k++)
                {
                    if (norm > CrossingCaps[k])
                        continue;
                    if (owner != null && c.Loss < (owner.Best[k] ?? double.PositiveInfinity))
                        owner.Best[k] = c.Loss;
                    if (c.Loss >= (Champions[k]?.Loss ?? double.PositiveInfinity))
                        continue;
                    Champions[k] = c;
                    improved = true;
                }
                return improved;
            }

            public void Admit(Candidate c, HashSet<string> protect)
            {
                if (!double.IsFinite(c.Loss) || c.Loss >= 64)
                    return;
                double norm = LiveFamily.Norm(c.Factors);
                if (!(norm >= 1 && norm <= 4096))
                    return;
                for (int i = 0; i < c.Factors.Length; i += Width)
                    if (!(LiveFamily.Weight(c.Factors, i) > 1e-16))
                        return;
                string id = Id(c);
                if (Entries.Any(e => e.Key == id))
                    return;
                string root = RootOf(c);
                var same = Entries.Where(e => e.Root == root).ToArray();
                // Adjacent generations of the same solution must not
                // continually replace a trajectory before it has moved.
                bool leader = protect.Contains(id);
                bool adjacent = !leader && same.Any(e => Math.Abs(Math.Log(norm / e.Norm)) < .04);
                if (adjacent && Entries.Count < PoolSize)
                    return;
                if (Entries.Count >= PoolSize)
                {
                    var victim = Entries.Where(e => !protect.Contains(e.Key) && !ActivePaths.Contains(e.Key) &&
                            Selected - e.Last >= 6 && (e.Visits > 0 || leader && Entries.Count(t => t.Root == e.Root) > 1))
                        .OrderByDescending(e => Entries.Count(t => t.Root == e.Root) > 1)
                        .ThenBy(e => e.Last).ThenByDescending(e => e.Parent.Loss).FirstOrDefault();
                    if (victim == null)
                        return;
                    if (!leader && (adjacent || Selected - victim.Last < PoolSize ||
                        same.Length >= 3 || c.Loss >= victim.Parent.Loss))
                    {
                        if (same.Length >= 3)
                            return;
                        victim = DiversityVictim(c, protect);
                        if (victim == null)
                            return;
                        Diversity.Replacements++;
                    }
                    Entries.Remove(victim);
                    Evicted++;
                }
                var added = new Trajectory { Key = id, Root = root, Norm = norm, Parent = c, Last = Selected };
                Entries.Add(added);
                RememberPoint(c, added);
                Admitted++;
            }

            // Interleave two six-visit continuations with fresh starts. Keep
            // the selected anchors stable as the numerical leaders change.
            public Trajectory Choose()
            {
                probesLeft = 4;
                long turn = Selected++;
                int phase = (int)(turn % 5);
                int lane = phase % 2;
                var least = Entries.OrderBy(e => e.Visits).ThenBy(e => e.Last).ThenBy(e => e.Parent.Loss);
                Trajectory? path = null;
                if (phase == 4)
                    path = least.FirstOrDefault(e => !ActivePaths.Contains(e.Key)) ?? least.First();
                else
                {
                    if (turn % 15 >= 2)
                        path = Entries.FirstOrDefault(e => e.Key == ActivePaths[lane]);
                    if (path == null)
                    {
                        var other = Entries.FirstOrDefault(e => e.Key == ActivePaths[1 - lane]);
                        var pool = Entries.Where(e => e != other);
                        path = lane == 0 ? pool.MinBy(e => e.Parent.Loss) :
                            pool.OrderByDescending(e => e.Norm >= 2000)
                                .ThenByDescending(e => e.Root != other?.Root)
                                .ThenBy(e => e.Visits).ThenBy(e => e.Last).ThenBy(e => e.Parent.Loss).FirstOrDefault();
                        path ??= least.First();
                        if (lane == 1 && other != null && path != other)
                        {
                            var baseline = path;
                            path = pool.Where(e => (e.Norm >= 2000) == (baseline.Norm >= 2000) &&
                                    e.Parent.Loss <= 1.25 * baseline.Parent.Loss &&
                                    Alignment(e.Residual, other.Residual) <= DistinctLimit)
                                .OrderByDescending(e => e.Root != other.Root)
                                .ThenBy(e => e.Visits).ThenBy(e => e.Last).ThenBy(e => e.Parent.Loss)
                                .FirstOrDefault() ?? baseline;
                            if (path != baseline)
                                Diversity.SecondPaths++;
                        }
                        ActivePaths[lane] = path.Key;
                        Diversity.PathCosine = other == null || other == path ? null : Alignment(path.Residual, other.Residual);
                    }
                }
                path.Last = Selected;
                path.Visits++;
                return path;
            }
        }

        public Portfolio[] Portfolios { get; set; } = [new(), new()];

        private object TrajectorySummary() => Portfolios.Select((p, slot) => new
        {
            rank = 47 - slot,
            count = p.Entries.Count,
            origins = p.Entries.Select(e => e.Root).Distinct().Count(),
            p.Selected,
            p.Admitted,
            p.Evicted,
            p.ArcSteps,
            p.ArcAccepted,
            p.RepeatedSteps,
            p.DeepestArc,
            p.ActivePaths,
            p.Turns,
            p.Crossings,
            p.CrossTrials,
            p.TangentExchanges,
            p.CrossingChoices,
            p.CrossWins,
            p.CrossRecords,
            p.Similarity,
            p.TangentCosine,
            p.Rejected,
            p.Device,
            p.Diversity,
            leaders = p.Champions.Select((c, i) => new
            {
                cap = CrossingCaps[i],
                relative = c == null ? (double?)null : Math.Sqrt(c.Loss) / 8,
                norm = c == null ? (double?)null : NormRatio(c.Factors),
                origin = c == null ? null : RootOf(c)
            }),
            paths = p.Entries.Select(e => new
            {
                e.Root,
                e.Key,
                e.Norm,
                e.Visits,
                e.Last,
                steps = e.Track.Accepted,
                arc = e.Arc.Accepted,
                turns = e.Arc.Turns,
                relative = e.Best.Select(b => b is double x ? (double?)(Math.Sqrt(x) / 8) : null)
            })
        });

        private sealed record PathPlan(Trajectory Path, Candidate Left, Candidate Right, int Target);
        private sealed record PathResult(LiveArc.State Arc, LiveCrossing.Result? Cross, int Skipped);

        private PathPlan? PlanTrajectory(int slot, Candidate[] leaders)
        {
            var p = Portfolios[slot];
            var protect = leaders.Select(Id).ToHashSet();
            if (p.Entries.Count == 0 && TrackParents[slot] is { } old)
            {
                p.Admit(old, protect);
                if (p.Entries.Count == 1)
                    p.Entries[0].Track = Tracks[slot];
            }
            var ordered = leaders.OrderBy(c => c.Loss).ToArray();
            foreach (var c in ordered.Concat(p.Champions.OfType<Candidate>()).Concat(Recent[slot])
                .Concat(StreamParents.Values.Where(c => c.Rank == 47 - slot)))
                p.Admit(c, protect);
            if (p.Entries.Count == 0)
                return null;
            long turn = p.Selected;
            var path = p.Choose();

            int target = CrossingCaps[(int)(turn % CrossingCaps.Length)];
            var pool = ordered.Concat(p.Champions.OfType<Candidate>()).Concat(p.Entries
                .Select(e => e.BestPoint).OfType<Candidate>()).DistinctBy(Id).ToArray();
            var left = pool.Where(c => NormRatio(c.Factors) <= target).MinBy(c => c.Loss) ?? pool[0];
            var right = pool.Where(c => RootOf(c) != RootOf(left) && NormRatio(c.Factors) > target).MinBy(c => c.Loss)
                ?? pool.Where(c => RootOf(c) != RootOf(left)).MinBy(c => c.Loss)
                ?? pool.FirstOrDefault(c => Id(c) != Id(left)) ?? left;
            return new(path, left, right, target);
        }

        private static PathResult Follow(PathPlan plan, LiveBranch.Result branch, int seed)
        {
            var entry = plan.Path;
            var neighbor = branch.Track.Lower.Points.FirstOrDefault() ?? branch.Track.Upper.Points.FirstOrDefault();
            int skipped = 0;
            var arc = entry.Arc;
            try
            { arc = LiveArc.Advance(arc, entry.Parent.Factors, neighbor, seed); }
            catch (ArithmeticException) { skipped++; }
            LiveCrossing.Result? cross = null;
            if (plan.Left != plan.Right)
            {
                try
                { cross = LiveCrossing.Search(plan.Left.Factors, plan.Right.Factors, plan.Target, seed); }
                catch (ArithmeticException) { skipped++; }
            }
            return new(arc, cross, skipped);
        }

        private void RecordPath(int slot, int round, PathPlan plan, LiveBranch.Result branch,
            PathResult result, List<Candidate> fresh)
        {
            var p = Portfolios[slot];
            var entry = plan.Path;
            p.Rejected += result.Skipped;
            entry.Track = branch.Track;
            foreach (var sample in entry.Track.Samples)
            {
                var norm = LiveFamily.Norm(sample);
                if (norm > CrossingCaps[^1])
                    continue;
                var loss = Loss(sample);
                for (int k = 0; k < CrossingCaps.Length; k++)
                    if (norm <= CrossingCaps[k] && loss < (entry.Best[k] ?? double.PositiveInfinity))
                        entry.Best[k] = loss;
            }
            entry.GroupMask = branch.Collective.Group.Aggregate(0UL, (m, i) => m | (1UL << i));
            var arc = result.Arc;
            p.ArcSteps += arc.Attempts - entry.Arc.Attempts;
            p.ArcAccepted += arc.Accepted - entry.Arc.Accepted;
            if (arc.Accepted > entry.Arc.Accepted && entry.Arc.Accepted > 0)
                p.RepeatedSteps++;
            p.DeepestArc = Math.Max(p.DeepestArc, arc.Accepted);
            p.Turns += arc.Turns - entry.Arc.Turns;
            if (arc.Accepted > entry.Arc.Accepted)
                Submit(arc.Point, entry.Parent, "pseudo-arclength", 0, null);
            entry.Arc = arc;
            if (result.Cross is { } cross)
            {
                p.Crossings++;
                p.CrossTrials += cross.Trials;
                p.TangentExchanges += cross.Exchanges;
                if (cross.Winner is { } winner)
                    p.CrossingChoices[winner] = p.CrossingChoices.GetValueOrDefault(winner) + 1;
                p.Similarity = cross.Similarity;
                p.TangentCosine = cross.TangentCosine;
                if (cross.Improved is { } f)
                    Submit(f, plan.Left, "trajectory crossing", 1, plan.Right);
            }

            void Submit(double[] factors, Candidate parent, string op, int index, Candidate? donor)
            {
                var f = factors.ToArray();
                if (!BalanceLengths(f) || !(NormRatio(f) <= 4096) || Fingerprint(f) == Fingerprint(parent.Factors))
                    return;
                var c = Link(new(parent.Rank, round, -1, 0, 0, "jacobian", Loss(f), f), parent, op, donor: donor);
                if (!double.IsFinite(c.Loss))
                    return;
                if (index == 1 && c.Loss < parent.Loss)
                    p.CrossWins++;
                if (p.RememberPoint(c, index == 0 ? entry : null) && index == 1)
                    p.CrossRecords++;
                if (c.Loss > 16 * parent.Loss)
                    return;
                if (index == 0 && c.Loss < (entry.BestPoint?.Loss ?? entry.Parent.Loss))
                    entry.BestPoint = c;
                p.Pending[index] = c;
                fresh.Add(c);
            }
        }
    }
}
