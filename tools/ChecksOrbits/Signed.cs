using System.Text.Json;
using static RankGpu;
using static RankGpu.LiveModularOrbit;

internal static partial class OrbitChecks
{
    internal static void Signed(string path, int trials)
    {
        if (trials < 1)
            throw new ArgumentOutOfRangeException(nameof(trials));
        var library = JsonSerializer.Deserialize<OrbitLibrary>(File.ReadAllBytes("src/RankOrbitSeeds.json"))!;
        // Check every stabilizer projection, including masks that did
        // not occur in the original seed. Keep the free-orbit trials
        // below comparable to the archived CPU experiment.
        foreach (int p in new[] { 7, 11, 13 })
            foreach (string name in new[] { "H4", "H8", "H16" })
            {
                var field = SignedField(name, p, library);
                int order = int.Parse(name[1..]);
                Require(field.Types.Length == (order == 4 ? 5 : 9), "Signed sector count");
                var rng = new Random(100 * p + order);
                for (int id = 1; id < field.Types.Length; id++)
                {
                    Require(2 * field.Types[id].Size == order, "Signed orbit size");
                    field.Check(field.Draw(id, rng));
                }
            }
        using var output = new FileStream(path, FileMode.CreateNew);
        using var writer = new Utf8JsonWriter(output);
        writer.WriteStartArray();
        var small = new Workspace();
        var joint = new Workspace(23);
        foreach (int p in new[] { 7, 11, 13 })
            foreach (var (name, r) in new[] { ("H2", 46), ("H4", 44), ("H8", 40),
                ("A4", 45), ("Cycle", 45), ("SkewS3", 42) })
            {
                Field field = SignedField(name, p, library);
                int[] ids = name == "A4" ? [0, 0, 0, 1, 1, 1] : new int[r / field.Types[0].Size];
                int[] scores = new int[trials], before = new int[trials];
                int best = int.MaxValue;
                int[]? winner = null;
                for (int t = 0; t < trials; t++)
                {
                    var rng = new Random(unchecked(491 * p + r * 71 + t * 1000000007));
                    Block[] blocks = ids.Select(i => field.Draw(i, rng)).ToArray();
                    var search = new Search(field, blocks, rng, small);
                    search.Start();
                    search.Run(null);
                    search.Verify(r);
                    before[t] = search.Errors;
                    // Hold two legs per representative fixed. Solve all
                    // remaining representative legs in one field system.
                    var solve = new Search(field, blocks, rng, joint);
                    solve.Start();
                    for (int i = 0; i < 6 && solve.Errors > 0; i++)
                        solve.Batch();
                    int[] x = solve.Verify(r);
                    Require(Replay(x, p) == solve.Errors && solve.Errors <= before[t], "Joint orbit replay");
                    scores[t] = solve.Errors;
                    if (solve.Errors >= best)
                        continue;
                    winner = x;
                    best = solve.Errors;
                }
                JsonSerializer.Serialize(writer, new
                {
                    P = p,
                    Rank = winner!.Length / 48,
                    Origin = name,
                    requested = r,
                    before,
                    scores,
                    Errors = best,
                    Factors = Array.ConvertAll(winner, v => checked((byte)v))
                });
                writer.Flush();
                Console.WriteLine($"F{p} {name} rank {r}, minimum {before.Min()} to {best}");
            }
        writer.WriteEndArray();
    }
}
