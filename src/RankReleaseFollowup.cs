internal static partial class RankGpu
{
    // Compare unrestricted refinement on identical triples. The rotating
    // sample is selected before observing loss. Keep targeted draws separate.
    internal sealed record ReleaseScore(long Trials = 0, long ImmediateBetter = 0, long ImmediateWorse = 0,
        long SmoothBetter = 0, long SmoothWorse = 0, long ImmediateBeatsSmooth = 0, long SmoothBeatsImmediate = 0,
        double? Fixed = null, double? Smooth = null, double? Immediate = null);
    internal sealed record ReleaseFollowup(ReleaseScore Sample, ReleaseScore Selected, Candidate? Leader = null,
        long Records = 0, long BoundedRecords = 0, Candidate? Bounded = null, double Ms = 0,
        Candidate? Immediate = null, ReleaseScore? BeforeSample = null, ReleaseScore? BeforeSelected = null);

    private static ReleaseScore ScoreRelease(ReleaseScore score, Candidate[] triple, int lane)
    {
        double a = Math.Sqrt(triple[lane].Loss) / 8, b = Math.Sqrt(triple[lane + 1].Loss) / 8, c = Math.Sqrt(triple[lane + 2].Loss) / 8;
        static int Win(double x, double y) => x < y && x <= .99 * y ? 1 : 0;
        static double Min(double? x, double y) => Math.Min(x ?? double.MaxValue, y);
        return new(score.Trials + 1, score.ImmediateBetter + Win(c, a), score.ImmediateWorse + Win(a, c),
            score.SmoothBetter + Win(b, a), score.SmoothWorse + Win(a, b), score.ImmediateBeatsSmooth + Win(c, b),
            score.SmoothBeatsImmediate + Win(b, c), Min(score.Fixed, a), Min(score.Smooth, b), Min(score.Immediate, c));
    }

    private static ReleaseFollowup FollowRelease(OrbitPlan plan, int[] map, Batch final, int round, long visit,
        ReleaseFollowup? prior, List<Candidate> output)
    {
        var history = prior ?? new(new(), new());
        // Balance retained/fresh and both noise levels in the prospective sample.
        var lanes = new List<int>();
        for (int half = 0; half < 2; half++)
            for (int level = 0; level < 2; level++)
            {
                int draw = half * (OrbitSamples / 2) + (int)((visit * 13 + level * 7 + half * 5) % (OrbitSamples / 2));
                lanes.Add(draw * 6 + level * 3);
            }
        var all = Enumerable.Range(0, 2 * OrbitSamples).Select(i => 3 * i).ToArray();
        // Include the absolute leaders and the largest immediate-release gain.
        foreach (int arm in new[] { 2, 1, 0 })
            lanes.Add(all.Where(i => !lanes.Contains(i)).MinBy(i => final.Losses[i + arm]));
        lanes.Add(all.Where(i => !lanes.Contains(i)).MinBy(i => final.Losses[i + 2] / Math.Max(1e-30, final.Losses[i])));
        var finalists = lanes.SelectMany(i => Enumerable.Range(i, 3))
            .Select(i => Inspect(final, i, plan.Target, round)).ToArray();
        var beforeSample = history.BeforeSample ?? new ReleaseScore();
        var beforeSelected = history.BeforeSelected ?? new ReleaseScore();
        for (int i = 0; i < lanes.Count; i++)
        {
            if (i < 4)
                beforeSample = ScoreRelease(beforeSample, finalists, 3 * i);
            else
                beforeSelected = ScoreRelease(beforeSelected, finalists, 3 * i);
        }
        double ms = OrbitPolish(finalists, plan, map, 4, round, unrestricted: true);
        var immediate = finalists.Where((_, i) => i % 3 == 2).MinBy(c => c.Loss)!;
        if (history.Immediate is { } priorImmediate && priorImmediate.Loss < immediate.Loss)
            immediate = priorImmediate;
        var sample = history.Sample;
        var selected = history.Selected;
        for (int i = 0; i < lanes.Count; i++)
        {
            if (i < 4)
                sample = ScoreRelease(sample, finalists, 3 * i);
            else
                selected = ScoreRelease(selected, finalists, 3 * i);
        }
        var best = history.Leader;
        var bounded = history.Bounded;
        foreach (var c in finalists)
        {
            if (best == null || c.Loss < best.Loss)
                best = c;
            if ((bounded == null || c.Loss < bounded.Loss) && FitsScale(c.Factors))
                bounded = c;
            if (c.Loss <= Near)
                output.Add(c);
        }
        if (best != history.Leader)
            output.Add(best!);
        if (bounded != history.Bounded && bounded != best)
            output.Add(bounded!);
        return new(sample, selected, best, history.Records + (best != history.Leader ? 1 : 0),
            history.BoundedRecords + (bounded != history.Bounded ? 1 : 0), bounded, history.Ms + ms,
            immediate, beforeSample, beforeSelected);
    }

    private static object? FollowupSummary(ReleaseFollowup? follow) => follow == null ? null : new
    {
        follow.Sample,
        follow.Selected,
        follow.BeforeSample,
        follow.BeforeSelected,
        follow.Records,
        follow.BoundedRecords,
        follow.Ms,
        winner = follow.Leader?.Trace?.Root.Operation,
        best = follow.Leader == null ? (double?)null : Math.Sqrt(follow.Leader.Loss) / 8,
        bounded = follow.Bounded == null ? (double?)null : Math.Sqrt(follow.Bounded.Loss) / 8
    };

    private static int SelectOrbitPlan(int rank, long visit)
    {
        if (rank == 47)
            return 1;
        // One cyclic control per four paired actions. Rotate all 17 pairs.
        return visit % 5 == 0 ? 0 : 2 + (int)((visit - visit / 5 - 1) % 17);
    }
}
