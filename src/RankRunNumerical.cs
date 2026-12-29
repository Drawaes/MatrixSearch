internal static partial class RankGpu
{
    private sealed partial class SearchRun
    {
        private readonly record struct NumericalPlan(bool Focused, int Track, int[] Weights, int[] Active, int[]? Sizes);
        private readonly record struct Discovery(Candidate Origin, int[] Proof);

        private NumericalPlan PlanNumericalRound(bool focused)
        {
            int pending = settings.Portfolio ? budget.Pending(scheduledHistory, verifiedRank ?? 48) : -1;
            int[] weights = !settings.Portfolio ? Shares : settings.Explore
                ? Budget.AdaptiveWeights(scheduledHistory, pending >= 0) : Budget.Weights(scheduledHistory, pending >= 0);
            int prioritySlot = settings.Portfolio && settings.Explore ? WaveSlot(scheduledHistory, completed) : -1;
            int track = prioritySlot >= 0 ? GroupOf(prioritySlot) : settings.Portfolio ? budget.Next(weights) : -1;
            if (focused)
            {
                prioritySlot = Array.IndexOf(settings.Ranks, OrbitPlans.Value[trial!.NextPlan].Target);
                track = GroupOf(prioritySlot);
                // Charge the dedicated trial to its own targets, preserving normal scheduling deficits.
                weights = new int[Shares.Length];
                weights[track] = 100;
            }
            if (settings.Portfolio && verifiedRank is int solved)
                (track, prioritySlot, weights) = PromotedPlan(solved, scheduledHistory, budget, pending, prioritySlot);
            int[]? sizes = settings.Portfolio ? null : Allocate(settings.Walks, history);
            int[] active = prioritySlot >= 0 ? [prioritySlot]
                : !settings.Portfolio ? order
                : [settings.Explore ? budget.AdaptiveSlot(track, scheduledHistory, pending) : budget.Slot(track, pending)];
            return new(focused, track, weights, active, sizes);
        }

        private void RunNumericalRound(bool focused, double? coreStarted, StartIndex? archive)
        {
            var plan = PlanNumericalRound(focused);
            foreach (int slot in plan.Active)
            {
                SearchSlot(slot, plan, coreStarted);
                if (Finished)
                    break;
            }

            archive?.Commit();
            foreach (int slot in plan.Active)
                if (!focused && population[slot].Length != 0 && settings.Ranks[slot] < (verifiedRank ?? 49))
                    Capture(settings, history, slot, population[slot]);
        }

        private void SearchSlot(int slot, NumericalPlan plan, double? coreStarted)
        {
            int rank = settings.Ranks[slot];
            Candidate[] elites = population[slot];
            Progress progress = history[slot];
            double[]? repair = !plan.Focused && elites.Length > 0 ? MissingProducts(elites[0]) : null;
            if (!plan.Focused)
                progress.ConsecutiveTraps = repair == null ? 0 : progress.ConsecutiveTraps + 1;
            if (repair != null)
                progress.Traps++;
            bool compress = plan.Track == 5 || !settings.Portfolio && progress.Parents.Any(entry => entry.ChildLoss == null) &&
                (progress.Visits % (progress.Stalled ? 8 : 32) == 0);
            var (milliseconds, starts, candidates) = FitSlot(slot, plan, compress, repair);
            bool orbit = settings.Explore && settings.Portfolio && verifiedRank == null &&
                source?.Length == 48 * Width && rank is 46 or 47 && !compress;
            if (!plan.Focused && orbit && (progress.SymmetricVisits == 0 || progress.Visits % 6 == 0))
            {
                milliseconds += OrbitTrial(progress, rank, settings.Seed, completed, candidates);
                starts += 4 * OrbitSamples;
            }
            progress.LastBatch = starts;
            progress.Starts += starts;
            if (!plan.Focused)
                progress.Visits++;

            Discovery? discovery = null;
            if (!plan.Focused && settings.Explore && rank < 48 && !compress && plan.Track != 4)
                discovery = ExploreSlot(slot, candidates, ref milliseconds);
            if (orbit && discovery == null && rank == 47 && OrbitFieldTrial(progress, settings.Seed) is { } symmetric)
                discovery = ExactDiscovery(symmetric.Length / Width, "symmetric modular lift", symmetric);

            if (settings.Portfolio)
                budget.Record(plan.Track, plan.Weights, milliseconds);
            if (coreStarted is double start)
                ChargeGeneralSearch(slot, candidates, starts, start);

            List<Candidate> pool = [.. elites, .. candidates];
            discovery ??= ReconstructBatch(slot, candidates, compress);
            Candidate[] survivors = population[slot] = SelectPopulation(pool, progress);
            records?.CaptureRank(rank, completed, survivors, progress);
            if (plan.Focused && discovery == null)
                return;
            if (settings.Explore && rank < 48)
                RecordGains(scheduledHistory, scheduledRanks, slot, elites, survivors, completed, verifiedRank ?? 48);
            if (settings.Explore && rank < 48 && !compress && plan.Track != 4)
                CreditProgress(progress, elites, survivors, settings.Portfolio ? milliseconds : 1);
            if (!compress && plan.Track != 4 && rank is >= 42 and <= 47)
                UpdateTiers(progress, elites, survivors);
            double previous = elites.Length == 0 ? 64 : elites[0].Loss;
            double gain = (previous - survivors[0].Loss) / Math.Max(1e-15, previous);
            progress.Gain = .6 * progress.Gain + .4 * Math.Clamp(gain, 0, 1);
            progress.Stale = gain > 1e-4 ? 0 : progress.Stale + 1;
            if (gain > 1e-4)
                progress.ConsecutiveTraps = 0;
            if (progress.LearnedMask == 0 || survivors[0].Loss < previous)
                (progress.LearnedMask, progress.SymmetryScore, progress.PairOrder) = InferSymmetry(survivors[0].Factors);
            if (discovery is { } found)
            {
                SaveSolution(directory, found.Origin, found.Proof);
                verifiedRank = found.Origin.Rank;
                if (settings.Portfolio)
                    source = Promote(found.Proof, completed, population, history, true);
                Console.WriteLine($"Verified rank {found.Origin.Rank} at round {completed}");
            }
        }

        private (double Milliseconds, int Starts, List<Candidate> Candidates) FitSlot(
            int slot, NumericalPlan plan, bool compress, double[]? repair)
        {
            int rank = settings.Ranks[slot];
            Progress progress = history[slot];
            if (plan.Focused)
            {
                List<Candidate> trialCandidates = [];
                double cost = OrbitTrial(progress, rank, settings.Seed, completed, trialCandidates, trial);
                return (cost, 4 * OrbitSamples, trialCandidates);
            }
            if (compress)
                return Compress(progress, rank, completed);

            Candidate[] elites = population[slot];
            Candidate[] parents = order.Where(other => settings.Ranks[other] > rank && population[other].Length > 0)
                .Select(other => population[other]).LastOrDefault() ?? [];
            Candidate[] proven = ProvenParents(progress);
            if (proven.Length > 0)
                parents = [.. proven, .. parents];
            int starts = plan.Sizes?[slot] ?? settings.Walks;
            int lower = Array.IndexOf(settings.Ranks, rank - 1);
            Candidate[] bridges = settings.Explore && rank < 48 && plan.Track != 4
                ? BridgeSeeds(rank, population, progress.Visits - progress.CompressionBatches, completed) : [];
            Batch batch = Initialize(settings, completed, rank, source, elites, progress, parents, starts, plan.Track == 4,
                repair != null, lower < 0 ? null : population[lower], bridges);
            double milliseconds = Expand(batch, settings, rank, completed, progress, repair);
            milliseconds += FitShears(batch, settings, rank, completed, progress);
            Diversify(batch, rank, completed, settings, progress);
            Batch endpoint = Batch.Create(starts, rank);
            milliseconds += Solve(batch, rank, settings.Sweeps, settings.Penalty, endpoint);
            var candidates = InspectBatch(batch, endpoint, rank, completed, progress);
            RetainIslands(batch, candidates, progress);
            if (settings.Explore && rank < 48 && plan.Track != 4)
            {
                RewardArms(batch, elites, candidates, progress);
                candidates.AddRange(batch.Transfers);
            }
            return (milliseconds, starts, candidates);
        }

        private Discovery ExactDiscovery(int rank, string mode, int[] proof) =>
            new(new Candidate(rank, completed, -1, 0, 0, mode, 0, Array.ConvertAll(proof, x => x / (double)Scale)), proof);

        private Discovery? ExploreSlot(int slot, List<Candidate> candidates, ref double milliseconds)
        {
            int rank = settings.Ranks[slot];
            Progress progress = history[slot];
            Candidate[] elites = population[slot];
            Candidate[] all = elites.Concat(candidates).OrderBy(item => item.Loss).ToArray();
            bool structural = source?.Length == 48 * Width && verifiedRank == null &&
                progress.Throttled && all[0].Loss > Near && progress.Visits % 5 == 2;
            if (structural)
                progress.DriftRoutes++;
            else
                milliseconds += RefineBatch(all, progress, completed, settings.Portfolio, candidates);

            FieldState field = progress.Fields.MinBy(f => f.Starts)!;
            if (SearchField(field, rank, settings.Seed, source) is { } lifted)
                return ExactDiscovery(rank, "modular lift", lifted);

            var repaired = RepairNeighborhood(source, rank, progress, settings.Seed, completed, out double cost,
                history, settings.Ranks, elites, verifiedRank ?? 48, structural);
            milliseconds += cost;
            if (repaired != null)
                return ExactDiscovery(repaired.Length / Width, "integer neighborhood", repaired);

            var exact = ExploreExact(all, progress, completed, candidates);
            return exact == null ? null : ExactDiscovery(rank, "discrete reconstruction", exact);
        }

        private void ChargeGeneralSearch(int slot, List<Candidate> candidates, int starts, double coreStarted)
        {
            if (history[0].Core is not { } plan)
                return;
            int rank = settings.Ranks[slot];
            Candidate[] elites = population[slot];
            var arm = plan.Arms[4];
            bool improved = rank is > 0 and < 48 && elites.Length > 0 &&
                candidates.Any(item => item.Loss < elites[0].Loss);
            if (improved)
            {
                var wins = (long[])plan.GeneralWins.Clone();
                wins[rank]++;
                plan = plan with { GeneralWins = wins };
                arm = arm with { Records = arm.Records + 1, LastRecord = arm.Visits + 1 };
            }
            history[0].Core = ChargeCore(plan, 4, arm with { Starts = arm.Starts + starts }, timer.Elapsed.TotalMilliseconds - coreStarted);
        }

        private Discovery? ReconstructBatch(int slot, List<Candidate> candidates, bool compress)
        {
            int rank = settings.Ranks[slot];
            if (rank == 48 && verifiedControl)
                return null;
            Progress progress = history[slot];
            Candidate best = candidates.MinBy(item => item.Loss)!;
            Candidate compact = candidates.MinBy(item => CompactScore(item.Factors, item.Loss))!;
            Candidate? bounded = candidates.Where(item => FitsScale(item.Factors)).MinBy(item => item.Loss);
            HashSet<Candidate> limited = NormLeaders(candidates).OfType<Candidate>().ToHashSet();
            HashSet<string> families = [];
            int escalated = 0;
            foreach (Candidate candidate in candidates.OrderBy(item => item.Loss))
            {
                bool near = candidate.Loss <= Near;
                bool priority = near || candidate == best || candidate == compact || candidate == bounded ||
                    limited.Contains(candidate) || IsStaged(candidate.Policy);
                if (!families.Add(candidate.Mode) && !priority && !compress)
                    continue;
                int[]? exact = Reconstruct(candidate.Factors);
                if (exact == null && priority)
                    exact = Complete(candidate.Factors);
                if (exact == null && near && candidate.Mode == "orbit-fit")
                    exact = SnapOrbit(candidate.Factors);
                if (exact == null && near && settings.Explore && rank < 48 && escalated++ < 2)
                    exact = Escalate(candidate.Factors, progress);
                if (exact == null)
                    continue;
                if (rank != 48)
                    return new(candidate, exact);

                SaveSolution(directory, candidate, exact);
                verifiedControl = true;
                if (settings.Ranks.Length == 1)
                    verifiedRank = rank;
                break;
            }
            return null;
        }
    }
}
