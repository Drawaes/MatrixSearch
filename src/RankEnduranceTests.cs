internal static partial class RankGpu
{
    private static void TestEndurance(double[] source, string controlPath)
    {
        var control = LiveReconstruction.ReadIdentity(File.ReadAllBytes(controlPath), 48);
        Candidate[][] groups = PortfolioRanks.Select(_ => Array.Empty<Candidate>()).ToArray();
        Progress[] h = PortfolioRanks.Take(OrdinarySlots).Select(_ => new Progress()).ToArray();
        var parent = Promote(control, 1, groups, h, true);
        if (parent == null || h[0].PendingWave?.Seed.Rank != 47 || Loss(parent) > 1e-12)
            throw new InvalidOperationException("Exact seed did not propagate down");
        foreach (int solved in PortfolioRanks.Where(rank => rank > OrdinaryFloor))
            foreach (bool uneven in new[] { false, true })
            {
                Budget schedule = new();
                int[] visits = new int[h.Length];
                int focus = 48 - solved;
                for (int slotIndex = 0; slotIndex < h.Length; slotIndex++)
                {
                    h[slotIndex].Credit = 0;
                    h[slotIndex].YieldRate = h[slotIndex].LongYield = uneven && slotIndex % 2 == 0 ? 1 : 0;
                }
                for (int i = 0; i < 500; i++)
                {
                    var (track, slot, weights) = PromotedPlan(solved, h, schedule, -1, -1);
                    if (slot < focus || weights.Sum() != 100 || track == 5)
                        throw new InvalidOperationException("Promotion scheduled a solved rank");
                    schedule.Record(track, weights, 1);
                    visits[slot]++;
                }
                if (visits[focus] < 300 || visits.Skip(focus).Any(v => v == 0))
                    throw new InvalidOperationException("Promotion focus or exploration missing");
            }

        Progress near = new();
        int[]? exact = Escalate(source, near);
        if (near.Escalations != 1 || near.ReconstructionTrials < 1 || exact == null || !Exact(exact))
            throw new InvalidOperationException("Escalation control failed");

        double[] sample = source[..(47 * Width)];
        Candidate baseline = new(47, 0, -1, 0, 0, "deletion", Loss(sample), sample);
        Candidate improved = Link(baseline with { Round = 2, Loss = baseline.Loss * .999 }, baseline, "wave");
        Progress wave = new();
        RecordGains([wave], [47], 0, [baseline], [improved], 2);
        if (wave.Extensions != 1 || wave.PendingWave?.Remaining != 3 || wave.Breakthroughs != 0)
            throw new InvalidOperationException("Small wave gain did not extend refinement");
        CreditProgress(wave, [baseline], [improved], 100);
        if (wave.LongYield <= 0)
            throw new InvalidOperationException("Long-term gain missing");
        Arm[] arms = [new() { LongReward = 1 }, new(), new()];
        if (ChooseArm(arms, [1, 1, 1], true) != 0)
            throw new InvalidOperationException("Long-term arm credit ignored");

        Options options = new(2441, 256, 8, [47], null, Explore: true);
        Progress islands = new();
        Batch starts = Initialize(options, 0, 47, null, [], islands, [], 256);
        Batch endpoint = Batch.Create(256, 47);
        Solve(starts, 47, 8, endpoint: endpoint);
        RetainIslands(starts, InspectBatch(starts, endpoint, 47, 0, islands), islands);
        if (starts.MainCount != 192 || islands.Dense.Leaders.Length == 0 || islands.Dyadic.Leaders.Length == 0 ||
            !ValidIsland(islands.Dense, 47, DenseMode) || !ValidIsland(islands.Dyadic, 47, DyadicMode))
            throw new InvalidOperationException("Invalid colony retention");
        islands.Dense.Visits = islands.Dyadic.Visits = 31;
        Batch exchanged = Initialize(options, 1, 47, null, [], islands, [], 256);
        if (islands.Dense.Migrations != 1 || islands.Dyadic.Migrations != 1 ||
            exchanged.Parents[193] != islands.Dyadic.Leaders[0] || exchanged.Parents[201] != islands.Dense.Leaders[0])
            throw new InvalidOperationException("Missing colony exchange");
        TestStartIndex();
    }

    private static void TestStartIndex()
    {
        string path = Directory.CreateTempSubdirectory("rank-index-").FullName;
        try
        {
            Progress legacy = new() { Tested = [1, ulong.MaxValue] };
            ArchiveMark saved;
            using (StartIndex db = new(path, null, [46], [legacy]))
            {
                saved = db.Mark;
                if (saved.Rows != 2 || legacy.Tested.Count != 0 || db.Insert(46, ulong.MaxValue) || !db.Insert(47, 1))
                    throw new InvalidOperationException("Index migration or rank partition failed");
                db.Commit();
            }
            using (StartIndex db = new(path, saved, [46], [new() { Archived = 2 }]))
            {
                if (db.Insert(46, 1) || !db.Insert(47, 1))
                    throw new InvalidOperationException("Index did not roll back the unsaved round");
            }
            string target = Directory.CreateDirectory(Path.Combine(path, "warm")).FullName;
            Progress warm = new();
            warm.Imports.Add((Path.Combine(path, StartIndex.FileName), saved));
            using (StartIndex db = new(target, null, [46], [warm]))
                if (db.Mark.Rows != 2 || db.Insert(46, 1))
                    throw new InvalidOperationException("Index import failed");
        }
        finally { Directory.Delete(path, true); }
    }
}
