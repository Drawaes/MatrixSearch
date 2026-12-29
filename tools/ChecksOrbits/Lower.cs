using System.Text.Json;
using static RankGpu;
using static RankGpu.LiveModularOrbit;

internal static partial class OrbitChecks
{
    internal static void CheckDrops()
    {
        for (int slot = 0; slot < 2; slot++)
        {
            var routes = Enumerable.Range(0, 144).Select(i => LiveState.ModularRoute(slot, i)).ToArray();
            Require(routes.Count(x => x.Rank == 47 - slot) == 126 &&
                routes.Where(x => x.Rank < 46).Distinct().Count() == 18, "Lower rank schedule");
        }
        var worker = new LiveModularOrbit();
        foreach (int p in new[] { 5, 7, 11, 13, 101 })
        {
            var field = new Field("Cycle", p);
            var rng = new Random(123);
            var work = new Workspace();
            var school = new List<Block>();
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        int id = 16 * i + 4 * j + k;
                        if (id > 16 * j + 4 * k + i || id > 16 * k + 4 * i + j)
                            continue;
                        int type = i == j && j == k ? 1 : 0;
                        int[] v = new int[48];
                        v[4 * i + j] = v[16 + 4 * j + k] = v[32 + 4 * k + i] = 1;
                        school.Add(new(type, field.Images(field.Types[type], v), 1));
                    }
            // The three extra off-target entries force a unique zero weight.
            int[] extra = new int[48];
            extra[0] = extra[16] = extra[33] = 1;
            var noise = new Block(0, field.Images(field.Types[0], extra), 1);
            void CheckShort(Search search, int original)
            {
                int[] x = search.Verify(original);
                Require(search.Errors == 0 && x.Length == 64 * 48 && Replay(x, p) == 0, "Exact orbit drop");
            }
            foreach (bool solve in new[] { true, false })
            {
                var search = new Search(field, [.. school, noise], rng, work);
                search.Start();
                Require(search.Errors == 3, "Missing planted errors");
                if (solve)
                    search.Solve();
                else
                    search.Move(school.Count, -1);
                CheckShort(search, 67);
            }
            // A repeated orbit with cancelling weights leaves the original sum.
            var pair = new Search(field, [.. school, noise, noise with { Weight = p - 1 }], rng, work);
            pair.Start();
            CheckShort(pair, 70);
            for (int r = 40; r <= 45; r++)
            {
                int[] x = worker.Step(r, p, r * 17 + p);
                Require(Replay(x, p) == worker.Lanes.Single(l => l.Rank == r && l.P == p && l.Name == "Split").LastErrors,
                    "Live lower-rank replay");
            }
        }
        Console.WriteLine("Schedule, 30 direct jobs, 10 exact deletions and 5 cancellations passed.");
    }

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
            for (int i = 0; i < count; i++)
                result.Add(field.Draw(ids[rng.Next(ids.Length)], rng));
            left -= count * size;
        }
        Require(left == 0, "Incomplete orbit layout");
        return [.. result];
    }

    internal static void Lower(string path, int trials)
    {
        if (trials < 1)
            throw new ArgumentOutOfRangeException(nameof(trials));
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
                            if (search.Errors >= best)
                                continue;
                            best = search.Errors;
                            bestTrial = t;
                            leader = x;
                            sizes = blocks.Select(b => b.Factors.Length / 48).ToArray();
                        }
                        JsonSerializer.Serialize(writer, new
                        {
                            P = p,
                            Rank = rank,
                            Origin = name,
                            fewer,
                            sizes,
                            initial,
                            scores,
                            bestTrial,
                            Errors = best,
                            Factors = Array.ConvertAll(leader!, x => checked((byte)x))
                        });
                    }
                writer.Flush();
                Console.WriteLine($"F{p} {name} verified {16 * trials} direct starts at ranks 40 through 47");
            }
        writer.WriteEndArray();
    }
}
