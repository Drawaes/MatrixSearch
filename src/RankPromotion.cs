internal static partial class RankGpu
{
    internal static string ResearchPath(string directory, int rank) =>
        Path.Combine(directory, "certificates", "rational", rank.ToString(), $"improvement-{rank}.json");

    private static double[] ImportResearchIdentity(string directory, int rank)
    {
        var bytes = File.ReadAllBytes(ResearchPath(directory, rank));
        var factors = LiveReconstruction.ReadIdentity(bytes, rank);
        string path = Path.Combine(directory, $"improvement-{rank}.json");
        File.WriteAllBytes(path + ".tmp", bytes);
        File.Move(path + ".tmp", path);
        DyadicGpuSearch.Verify(directory);
        return factors;
    }

    internal static double[]? RestoreIdentity(string directory, int? saved, int highestRank = 47)
    {
        double[]? best = null;
        bool found = !saved.HasValue;
        foreach (string path in Directory.EnumerateFiles(directory, "improvement-*.json"))
        {
            int rank = int.Parse(Path.GetFileNameWithoutExtension(path)["improvement-".Length..]);
            if (rank < 34 || rank > highestRank)
                throw new InvalidDataException("Invalid discovery rank");
            var factors = LiveReconstruction.ReadIdentity(File.ReadAllBytes(path), rank);
            found |= saved == rank;
            if (best == null || factors.Length < best.Length)
                best = factors;
        }
        // Include older live runs and a stop between publication and promotion.
        for (int rank = 34; rank < (best?.Length / Width ?? highestRank + 1); rank++)
            if (File.Exists(ResearchPath(directory, rank)) && (!saved.HasValue || rank <= saved))
                return ImportResearchIdentity(directory, rank);
        if (!found)
            throw new InvalidDataException("Missing verified identity for this checkpoint");
        if (best != null)
            DyadicGpuSearch.Verify(directory);
        return best;
    }

    private static double[]? Promote(int[] exact, int round, Candidate[][] population, Progress[] history, bool fresh) =>
        Promote(Array.ConvertAll(exact, x => x / (double)Scale), round, population, history, fresh);

    private static double[]? Promote(double[] source, int round, Candidate[][] population, Progress[] history, bool fresh)
    {
        int rank = source.Length / Width, slot = 47 - rank;
        for (int i = 0; i <= slot; i++)
            history[i].PendingWave = null;
        // A correct identity can be unusable in floating point.
        double loss = Loss(source);
        if (!source.All(double.IsFinite) || !(loss <= 1e-9))
            return null;
        Candidate winner = Link(new(rank, round, -1, 0, 0, Modes[0], loss, source), null, "verified");
        if (slot >= 0 && fresh)
            population[slot] = SelectPopulation(population[slot].Append(winner));

        if (!fresh || rank <= OrdinaryFloor)
            return source;
        Progress next = history[slot + 1];
        if (rank - 1 is >= 42 and <= 46)
        {
            // Give the new verified parent a slot even if all other parents are pending.
            if (next.Parents.Count == ParentLimit)
                next.Parents.RemoveAt(next.Parents.Count - 1);
            Remember(next, winner);
        }
        if (Bridge(winner, rank - 1, round) is Candidate bridge)
            next.PendingWave = new(bridge, round, 1);
        return source;
    }

    private static int GroupOf(int slot) => slot switch { 0 or 1 => slot, < 5 => 2, _ => 3 };

    // Spend most ordinary CUDA time on the next unsolved rank, retaining
    // a weighted rotation below it. Charge structural and compression work separately.
    internal static (int Track, int Slot, int[] Weights) PromotedPlan(int solved, Progress[] history,
        Budget budget, int pending, int priority)
    {
        int focus = 48 - solved;
        int[] weights = [0, 0, 0, 0, 10, pending >= 0 ? 10 : 0];
        int share = 100 - weights.Sum();
        int[] allocations = new int[history.Length];
        allocations[focus] = focus == history.Length - 1 ? share : share - 20;
        // Keep every lower rank eligible even when the leading ranks have saturated their merit scores.
        Array.Fill(allocations, 1, focus + 1, history.Length - focus - 1);
        for (int point = allocations.Sum(); point < share; point++)
        {
            int index = Enumerable.Range(focus + 1, history.Length - focus - 1)
                .MaxBy(i => Budget.Merit(history[i]) / (1 + allocations[i]));
            allocations[index]++;
        }
        for (int i = focus; i < history.Length; i++)
            weights[GroupOf(i)] += allocations[i];
        if (priority >= focus)
            return (GroupOf(priority), priority, weights);
        int track = budget.Next(weights);
        if (track == 4)
            return (track, focus, weights);
        if (track == 5)
            return (track, pending, weights);
        int pick = -1;
        for (int i = focus; i < history.Length; i++)
        {
            if (GroupOf(i) != track || allocations[i] == 0)
                continue;
            history[i].Credit += allocations[i];
            if (pick < 0 || history[i].Credit > history[pick].Credit)
                pick = i;
        }
        history[pick].Credit -= weights[track];
        return (track, pick, weights);
    }
}
