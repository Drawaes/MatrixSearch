using System.Text.Json;
using static RankGpu;

internal static unsafe partial class PipelineChecks
{
    private static void CheckOrdinarySchedule()
    {
        var stored = PortfolioRanks.Select(_ => new Progress()).ToArray();
        var scheduled = stored[..OrdinarySlots];
        CheckPipeline(stored.Length == 14 && PortfolioRanks[OrdinarySlots - 1] == 40, "legacy slots");
        foreach (bool adaptive in new[] { false, true })
        {
            var budget = new Budget();
            var seen = new HashSet<int>();
            for (int i = 0; i < 500; i++)
            {
                var weights = adaptive ? Budget.AdaptiveWeights(scheduled, false) : Shares;
                int track = budget.Next(weights);
                int slot = adaptive ? budget.AdaptiveSlot(track, scheduled, -1) : budget.Slot(track);
                seen.Add(PortfolioRanks[slot]);
                budget.Record(track, weights, 1);
            }
            CheckPipeline(seen.SetEquals(Enumerable.Range(40, 8)), "ordinary dispatch range");
        }
        foreach (int solved in Enumerable.Range(41, 7))
        {
            var budget = new Budget();
            var seen = new HashSet<int>();
            for (int i = 0; i < 500; i++)
            {
                var (track, slot, weights) = PromotedPlan(solved, scheduled, budget, -1, -1);
                seen.Add(PortfolioRanks[slot]);
                budget.Record(track, weights, 1);
            }
            CheckPipeline(seen.SetEquals(Enumerable.Range(40, solved - 40)), "promoted dispatch range");
        }
    }

    // Read only the saved populations. Never initialize a worker or open its database.
    private static void ReplayLowerRanks(string path)
    {
        using var file = File.OpenRead(path);
        using var doc = JsonDocument.Parse(file);
        var saved = doc.RootElement;
        var ranks = saved.GetProperty("Options").GetProperty("Ranks").Deserialize<int[]>()!;
        CheckPipeline(ranks.SequenceEqual(PortfolioRanks), "expected full portfolio");
        foreach (int rank in Enumerable.Range(40, 4))
        {
            var group = saved.GetProperty("Elites")[47 - rank].Deserialize<Candidate?[]>()!;
            var best = group.OfType<Candidate>().MinBy(c => c.Loss)!;
            CheckPipeline(ValidCandidate(best, rank), "invalid saved leader");
            var error = new double[4096];
            double loss = Loss(best.Factors, error);
            double share = error.Select(x => x * x).OrderDescending().Take(8).Sum() / loss;
            var stats = new Refinement();
            List<Candidate> trials = [];
            for (int i = 0; i < 6; i++)
                ProjectLeg(best, stats, best.Round, trials);
            CheckPipeline(stats.ProjectionTrials == 6 && stats.ReframeTrials == 6 &&
                trials.All(c => ValidCandidate(c, rank) && c.Loss < loss), "lower rank refinement");
            Console.WriteLine($"r{rank} round {best.Round} loss {loss:G12} top 8 {share:P2} " +
                $"projection wins {stats.ProjectionWins}/6 reframe wins {stats.ReframeWins}/6 " +
                $"best {trials.Select(c => c.Loss).DefaultIfEmpty(loss).Min():G12}");
        }
    }
}
