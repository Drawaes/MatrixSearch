internal static partial class RankGpu
{
    private sealed partial class SearchRun
    {
        private readonly bool fallback;
        private int deferredReports;
        private bool reported;

        private void Status(CheckpointWriter writer, StartIndex? archive, string phase, string? error = null)
        {
            double seconds = initialSeconds + timer.Elapsed.TotalSeconds;
            double deviceMs = Math.Max(1e-9, budget.Milliseconds.Sum());
            bool published = Program.SaveStatus(Path.Combine(directory, "status.json"), new
            {
                deferredReports,
                phase,
                pid = Environment.ProcessId,
                updatedUtc = DateTime.UtcNow,
                startedUtc = started,
                deadlineUtc = started.AddMinutes(minutes),
                settings,
                completedRounds = completed,
                savedRounds = writer.Saved,
                seconds,
                totalStarts = history.Sum(item => item.Starts) + (history[0].Core?.Arms.Where((_, i) => i != 4).Sum(a => a.Starts) ?? 0),
                coreSearch = CoreSummary(history[0].Core),
                live = live?.Summary(),
                symmetryTrial = trial,
                gpuBudget = settings.Portfolio ? Tracks.Select((name, track) => new
                {
                    name,
                    targetPercent = 100 * budget.Targets[track] / deviceMs,
                    milliseconds = budget.Milliseconds[track],
                    batches = budget.Batches[track],
                    actualPercent = 100 * budget.Milliseconds[track] / deviceMs
                }) : null,
                allocation = order.Select(slot => new
                {
                    rank = settings.Ranks[slot],
                    history = Summary(history[slot]),
                    populationSize = population[slot].Length
                }),
                blindBenchmark = settings.Blind ? (verifiedControl ? "passed" : phase == "running" ? "running" : "unsolved") : null,
                verifiedRank,
                verifiedControl,
                scheduledRanks = skip47 ? scheduledRanks.Where(r => r < 47).ToArray() : scheduledRanks,
                focusRank = settings.Portfolio && verifiedRank > OrdinaryFloor ? verifiedRank - 1 : null,
                indexedStarts = archive?.Mark.Rows,
                recoveredPreviousCheckpoint = fallback,
                records = records?.Summary(),
                normLimits = NormLimits,
                normCandidates = population.SelectMany(NormSummary),
                boundedCandidates = population.Select(group => group.FirstOrDefault(item => FitsScale(item.Factors)))
                    .OfType<Candidate>().Select(item => new
                    {
                        item.Rank,
                        item.Mode,
                        item.Round,
                        item.Loss,
                        item.Policy,
                        item.Trace,
                        relativeError = Math.Sqrt(item.Loss) / 8,
                        peakTermNorm = PeakTermNorm(item.Factors),
                        normRatio = NormRatio(item.Factors),
                        geometry = item.Rank >= 45 ? Geometry(item.Factors) : (ProductGeometry?)null
                    }),
                compactCandidates = population.Where(group => group.Length > 0).Select(group =>
                    group.MinBy(item => CompactScore(item.Factors, item.Loss))!).Select(item => new
                    {
                        item.Rank,
                        item.Mode,
                        item.Round,
                        item.Loss,
                        item.Policy,
                        peakTermNorm = PeakTermNorm(item.Factors),
                        fitsNormalizedMagnitude = FitsScale(item.Factors)
                    }),
                byStrategy = population.SelectMany(group => group.DistinctBy(item => item.Mode))
                    .Select(item => new { item.Rank, item.Mode, item.Loss, peakTermNorm = PeakTermNorm(item.Factors) }),
                bestNumerical = Enumerable.Range(0, population.Length).Select(Best).Select(item => item == null ? null : new
                {
                    item.Rank,
                    item.Round,
                    item.Lane,
                    item.Mode,
                    item.Mask,
                    item.Sweep,
                    item.Policy,
                    item.ParentRound,
                    item.DeletedTerm,
                    item.Trace,
                    squaredError = item.Loss,
                    normRatio = NormRatio(item.Factors),
                    relativeError = Math.Sqrt(item.Loss) / 8,
                    peakTermNorm = PeakTermNorm(item.Factors),
                    geometry = item.Rank >= 45 ? Geometry(item.Factors) : (ProductGeometry?)null
                }),
                error,
                scope = "Checkpoint factors are numerical approximations. Only independently verified identities count as discoveries."
            }, intermediate: reported && phase == "running");
            if (published)
                reported = true;
            else if (++deferredReports == 1)
                Console.Error.WriteLine("Status replacement blocked. Continuing with the last published report until the next update.");
        }
    }
}
