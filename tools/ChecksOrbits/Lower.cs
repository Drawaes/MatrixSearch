using System.Text.Json;

internal static unsafe partial class RankGpu
{
    internal static void CheckLowerOrbits(string path, int trials) => LiveModularOrbit.Lower(path, trials);

    private sealed partial class LiveModularOrbit
    {
        // Use the same free-orbit prefix in the two arms of each trial.
        // Replace the last free orbit by smaller orbits in the second arm.
        private static Block[] DrawLayout(Field field, int rank, int fewer, Random rng)
        {
            List<Block> result = [];
            int left = rank;
            foreach (int size in field.Types.Select(x => x.Size).Distinct().OrderDescending())
            {
                int[] ids = Enumerable.Range(0, field.Types.Length).Where(i => field.Types[i].Size == size).ToArray();
                int count = left / size - (size == field.Types[0].Size ? fewer : 0);
                for (int i = 0; i < count; i++) result.Add(field.Draw(ids[rng.Next(ids.Length)], rng));
                left -= count * size;
            }
            Require(left == 0, "Incomplete orbit layout");
            return [.. result];
        }

        internal static void Lower(string path, int trials)
        {
            if (trials < 1) throw new ArgumentOutOfRangeException(nameof(trials));
            using var output = new FileStream(path, FileMode.CreateNew);
            using var writer = new Utf8JsonWriter(output);
            writer.WriteStartArray();
            var work = new Workspace();
            foreach (int p in new[] { 7, 11, 13 })
            foreach (string name in Actions)
            {
                var field = new Field(name, p);
                for (int rank = 40; rank <= 47; rank++)
                for (int fewer = 0; fewer <= 1; fewer++)
                {
                    int best = int.MaxValue;
                    int[]? leader = null;
                    int[] sizes = [];
                    var scores = new int[trials];
                    var initial = new int[trials];
                    int bestTrial = -1;
                    for (int t = 0; t < trials; t++)
                    {
                        int seed = unchecked(20261227 + t * 1000000007 + rank * 7919 + p * 997
                            + Array.IndexOf(Actions, name) * 103);
                        var blocks = DrawLayout(field, rank, fewer, new Random(seed));
                        var search = new Search(field, blocks, new Random(seed ^ 0x2631), work);
                        search.Start();
                        initial[t] = search.Errors;
                        search.Run(null);
                        var x = search.Verify(rank);
                        Require(Replay(x, p) == search.Errors, "Lower rank replay");
                        scores[t] = search.Errors;
                        if (search.Errors >= best) continue;
                        best = search.Errors;
                        bestTrial = t;
                        leader = x;
                        sizes = blocks.Select(b => b.Factors.Length / 48).ToArray();
                    }
                    JsonSerializer.Serialize(writer, new
                    {
                        P = p, Rank = rank, Origin = name, fewer, sizes, initial, scores, bestTrial,
                        Errors = best, Factors = Array.ConvertAll(leader!, x => checked((byte)x))
                    });
                }
                writer.Flush();
                Console.WriteLine($"F{p} {name} verified {16 * trials} direct starts at ranks 40 through 47");
            }
            writer.WriteEndArray();
        }
    }
}
