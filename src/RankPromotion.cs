using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static int[] ReadIdentity(string path, int rank)
    {
        using var file = JsonDocument.Parse(File.ReadAllBytes(path));
        var terms = file.RootElement.GetProperty("Terms");
        if (file.RootElement.GetProperty("Side").GetInt32() != 4 || terms.GetArrayLength() != rank)
            throw new InvalidDataException("Formula size does not match its rank");
        int[] result = new int[rank * Width];
        int pos = 0;
        foreach (var term in terms.EnumerateArray())
        foreach (string name in new[] { "U", "V", "W" })
        {
            var vector = term.GetProperty(name);
            if (vector.GetArrayLength() != 16) throw new InvalidDataException("Invalid formula vector");
            foreach (var entry in vector.EnumerateArray())
            {
                string[] parts = entry.GetString()!.Split('/');
                int d = parts.Length == 1 ? 1 : int.Parse(parts[1]);
                int n = int.Parse(parts[0]);
                if (parts.Length > 2 || d is < 1 or > 16 || Scale % d != 0 || Math.Abs((long)n) > 64L * d)
                    throw new InvalidDataException("Invalid rational coefficient");
                result[pos++] = n * (Scale / d);
            }
        }
        if (!HasProducts(result) || !Exact(result)) throw new InvalidDataException("Invalid exact identity");
        return result;
    }

    private static int[]? RestoreIdentity(string directory, int? saved)
    {
        int[]? best = null;
        bool found = !saved.HasValue;
        foreach (string path in Directory.EnumerateFiles(directory, "improvement-*.json"))
        {
            int rank = int.Parse(Path.GetFileNameWithoutExtension(path)["improvement-".Length..]);
            if (rank is < 34 or > 47) throw new InvalidDataException("Invalid discovery rank");
            int[] factors = ReadIdentity(path, rank);
            found |= saved == rank;
            if (best == null || factors.Length < best.Length) best = factors;
        }
        if (!found) throw new InvalidDataException("Missing verified identity for this checkpoint");
        if (best != null) DyadicGpuSearch.Verify(directory);
        return best;
    }

    private static double[] Promote(int[] exact, int round, Candidate[][] population, Progress[] history, bool fresh)
    {
        int rank = exact.Length / Width, slot = 47 - rank;
        double[] source = Array.ConvertAll(exact, x => x / (double)Scale);
        Candidate winner = Link(new(rank, round, -1, 0, 0, Modes[0], Loss(source), source), null, "verified");
        if (slot >= 0 && fresh) population[slot] = SelectPopulation(population[slot].Append(winner));
        for (int i = 0; i <= slot; i++) history[i].PendingWave = null;
        if (!fresh || rank == 34) return source;
        Progress next = history[slot + 1];
        if (rank - 1 is >= 42 and <= 46)
        {
            // Give the new verified parent a slot even if all other parents are pending.
            if (next.Parents.Count == ParentLimit) next.Parents.RemoveAt(next.Parents.Count - 1);
            Remember(next, winner);
        }
        if (Bridge(winner, rank - 1, round) is Candidate bridge) next.PendingWave = new(bridge, round, 1);
        return source;
    }

    private static int GroupOf(int slot) => slot switch { 0 or 1 => slot, < 5 => 2, _ => 3 };

    // Spend most ordinary CUDA time on the next unsolved rank, retaining
    // a weighted rotation below it. Charge structural and compression work separately.
    private static (int Track, int Slot, int[] Weights) PromotedPlan(int solved, Progress[] history,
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
        for (int i = focus; i < history.Length; i++) weights[GroupOf(i)] += allocations[i];
        if (priority >= focus) return (GroupOf(priority), priority, weights);
        int track = budget.Next(weights);
        if (track == 4) return (track, focus, weights);
        if (track == 5) return (track, pending, weights);
        int pick = -1;
        for (int i = focus; i < history.Length; i++)
        {
            if (GroupOf(i) != track || allocations[i] == 0) continue;
            history[i].Credit += allocations[i];
            if (pick < 0 || history[i].Credit > history[pick].Credit) pick = i;
        }
        history[pick].Credit -= weights[track];
        return (track, pick, weights);
    }
}
