internal static partial class RankGpu
{
    internal static Checkpoint OpenRunCheckpoint(RunArguments request, string path, string sourceCopy, out bool fallback)
    {
        if (request.Resume)
        {
            Checkpoint checkpoint = LoadCheckpoint(path, out fallback);
            Options saved = checkpoint.Options;
            if (saved.Blind != request.InitialSettings.Blind || saved.Blind &&
                (saved.Explore || saved.Source != null || saved.WarmStarts is { Length: > 0 } || saved.Ranks is not [48]))
                throw new InvalidDataException("Benchmark and search checkpoints are separate");
            if (saved.Portfolio && !saved.Ranks.SequenceEqual(PortfolioRanks))
                throw new InvalidDataException("Unexpected portfolio ranks");
            // LoadCheckpoint has already validated every candidate against its slot.
            if (!ValidRunSettings(saved))
                throw new InvalidDataException("Invalid rank checkpoint");
            if (checkpoint.Elites.Any(group => group.Length > PopulationLimit))
                throw new InvalidDataException("Invalid rank population");
            if (!saved.Portfolio && Directory.EnumerateFiles(request.Directory, "improvement-*.json").Any())
                throw new InvalidOperationException("This run already saved an exact candidate");
            return ApplyLiveSettings(checkpoint, request);
        }

        fallback = false;
        Options settings = request.InitialSettings;
        if (settings.Source != null)
            File.Copy(settings.Source, sourceCopy);
        int[] ranks = settings.Ranks;
        Progress[] initial = ranks.Select(_ => new Progress()).ToArray();
        foreach (string parent in request.Parents)
            ImportParents(parent, ranks, initial);
        Candidate[][] imported = ImportWarmStarts(settings.WarmStarts ?? [], ranks, initial,
            settings.Explore, settings.Sweeps, settings.Penalty);
        return ApplyLiveSettings(new(settings, 0, imported, 0, initial), request);
    }

    // The initial checkpoint is published before the scheduler runs its first batch.
    private static Checkpoint ApplyLiveSettings(Checkpoint checkpoint, RunArguments request)
    {
        if (!request.Live && checkpoint.Live == null)
        {
            if (request.Skip47)
                throw new ArgumentException("--skip-47 requires a live campaign");
            return checkpoint;
        }
        Options settings = checkpoint.Options;
        if (request.Core || request.SymmetrySeconds > 0 || !settings.Portfolio || !settings.Explore || settings.Blind)
            throw new ArgumentException("--live requires an exploratory portfolio without --core or a symmetry trial");
        LiveState live = checkpoint.Live ?? new LiveState();
        if (request.Skip47)
            live.Allocation.Exclude47();
        return checkpoint with { Live = live };
    }

    private static Progress[] RestoreRunHistory(Checkpoint checkpoint, string directory, bool useCore)
    {
        Options settings = checkpoint.Options;
        Progress[] history = checkpoint.History ?? settings.Ranks.Select(_ => new Progress
        {
            Starts = (long)checkpoint.Rounds * settings.Walks,
            Deletions = (long)checkpoint.Rounds * ((settings.Walks + 3) / 4),
            Probes = (long)checkpoint.Rounds * (settings.Walks / 4)
        }).ToArray();
        if (history.Length != checkpoint.Elites.Length || history.Any(item => !(item.Gain >= 0 && item.Gain <= 1) ||
            item.Starts < 0 || item.Deletions < 0 || item.Reductions < 0 || item.Probes < 0 || (item.LearnedMask & ~0xeee) != 0))
            throw new InvalidDataException("Invalid rank allocation history");
        if (useCore)
            history[0].Core ??= new();
        if (history[0].Core is { } corePlan)
        {
            if (!settings.Portfolio || !settings.Explore || settings.Ranks[0] != 47)
                throw new InvalidOperationException("Core search requires the exploratory rank portfolio");
            history[0].Core = UpgradeCore(corePlan);
            ValidateCore(history[0].Core!);
            history[0].Core = Wide.CertifyParents(RefreshSpacePool(history[0].Core!));
        }
        for (int slot = 0; slot < history.Length; slot++)
        {
            if (history[slot].PairOrder is { } savedOrder && !savedOrder.Order().SequenceEqual(Enumerable.Range(0, settings.Ranks[slot])))
                throw new InvalidDataException("Invalid pairing order");
            Progress item = history[slot];
            if (!(item.StructuralCredit is >= 0 and <= 1) || item.WindowFits < 0 || item.WindowVisits < item.WindowFits)
                throw new InvalidDataException("Invalid structural allocation history");
            UpgradeTiers(item);
            if (item.LastWave < -1 || item.LastWave > item.Visits || item.PeakAttempts < 0 ||
                item.PeakConversions < 0 || item.PeakConversions > item.PeakAttempts ||
                item.LastPeakVisit < 0 || item.LastPeakVisit > item.Visits || item.Breakthroughs < 0 ||
                item.WaveStarts < 0 || item.WaveWins < 0 || item.JacobianBatches < 0 ||
                !(item.JacobianMs >= 0 && double.IsFinite(item.JacobianMs)) ||
                !ValidRefinement(item.Jacobian) || !ValidRefinement(item.Secondary))
                throw new InvalidDataException("Invalid saved refinement state");
            if (item.PendingWave is Wave w && (w.Remaining is < 1 or > 3 || !(w.Gain > 0 && w.Gain <= 1) ||
                !ValidCandidate(w.Seed, settings.Ranks[slot])))
                throw new InvalidDataException("Invalid saved propagation seed");
            if (item.TierCursor < 0 || item.TierCursor >= NormLimits.Length || item.DryBatches < 0 ||
                !double.IsFinite(item.Credit) || !(item.YieldRate >= 0 && item.YieldRate <= 1) ||
                !(item.LongYield >= 0 && item.LongYield <= 1) || item.Extensions < 0 || item.Archived < 0 ||
                item.Arms.Length != 3 || item.Arms.Any(a => a == null || a.Starts < 0 || a.Wins < 0 ||
                a.Wins > a.Starts || a.DescendantWins < 0 || a.DryStarts < 0 || a.DryStarts > a.Starts ||
                !(a.Reward >= 0 && a.Reward <= 1) ||
                !(a.LongReward >= 0 && a.LongReward <= 1)))
                throw new InvalidDataException("Invalid adaptive allocation");
            if (!ValidFields(item.Fields, settings.Ranks[slot]))
                throw new InvalidDataException("Invalid modular population");
            ValidateResearch(item, settings.Ranks[slot]);
            ValidateOrbitFits(item, settings.Ranks[slot]);
            if (item.OrbitFields.Length > 40 || item.OrbitTurns < 0 ||
               item.OrbitFields.DistinctBy(w => (w.Prime, w.Plan)).Count() != item.OrbitFields.Length)
                throw new InvalidDataException("Bad orbit field history");
            foreach (var walk in item.OrbitFields)
                ValidateOrbitWalk(walk);
            RestoreLocal(item);
            RestoreObjectives(item);
            RestoreFrontier(item);
            if (settings.Ranks[slot] == 47 && item.Audits.Length == 0)
                ImportReleaseProgress(item, Path.Combine(directory, "release-progress-47.json"));
            RestoreAudits(item, settings.Ranks[slot]);
            if (settings.Ranks[slot] == 47)
                ImportTenProgress(item, Path.Combine(directory, "release-progress-10.json"));
            if (!ValidIsland(item.Sparse, settings.Ranks[slot], SparseMode) || !ValidIsland(item.Cyclic, settings.Ranks[slot], CyclicMode) ||
                !ValidIsland(item.Dense, settings.Ranks[slot], DenseMode) || !ValidIsland(item.Dyadic, settings.Ranks[slot], DyadicMode))
                throw new InvalidDataException("Invalid independent population");
            if (item.Visits < 0 || item.Stale < 0 || item.ConsecutiveTraps < 0 || item.Parents.Count > ParentLimit ||
                item.Tiers.Length != NormLimits.Length || item.Tiers.Any(tier => tier == null || tier.Starts < 0 ||
                    tier.Stale < 0 || !ValidRefinement(tier.Jacobian) || !double.IsFinite(tier.RefinementRate) || tier.RefinementRate < 0 ||
                    !double.IsFinite(tier.Gain) || tier.Gain is < 0 or > 1) ||
                item.Parents.Any(entry => !ValidParent(entry, settings.Ranks[slot])))
                throw new InvalidDataException("Invalid saved compression state");
        }
        return history;
    }
}
