using System.Text.Json;

internal static unsafe partial class RankGpu
{
    internal static void CheckSignedOrbits(string path, int trials) => LiveModularOrbit.Signed(path, trials);

    private sealed partial class LiveModularOrbit
    {
        // Signed one-based coordinate permutations, as in RankOrbitPlan.
        private static int[] Action(int[][] g) => Enumerable.Range(0, 48).Select(j =>
        {
            int a = j / 16, i = g[a][j / 4 % 4], k = g[(a + 1) % 3][j % 4];
            return Math.Sign(i * k) * (16 * a + 4 * (Math.Abs(i) - 1) + Math.Abs(k));
        }).ToArray();

        private static int[] ComposeActions(int[] a, int[] b) =>
            Array.ConvertAll(b, i => Math.Sign(i) * a[Math.Abs(i) - 1]);

        private static Field SignedField(string name, int p, OrbitLibrary library)
        {
            if (name is "SkewS3" or "Cycle") return new Field(name, p);
            List<int[]> group = [Enumerable.Range(1, 48).ToArray()];
            if (name == "A4")
            {
                // Four double transpositions including the identity, followed
                // by the other two cosets of this normal subgroup.
                foreach (int i in Enumerable.Range(1, 3))
                {
                    var v = Enumerable.Range(0, 4).Select(j => (i ^ j) + 1).ToArray();
                    group.Add(Action([v, v, v]));
                }
                int[] c = [2, 3, 1, 4];
                var cycle = Action([c, c, c]);
                foreach (int[] g in new[] { cycle, ComposeActions(cycle, cycle) })
                    group.AddRange(group.Take(4).Select(b => ComposeActions(g, b)).ToArray());
            }
            else
            {
                // Maps 17, 18 and 16 generate nested projective subgroups.
                // Leg signs with product one disappear on simple tensors.
                int count = name switch { "H2" => 1, "H4" => 2, "H8" => 3, _ => throw new ArgumentException(name) };
                foreach (int id in new[] { 17, 18, 16 }.Take(count))
                {
                    int[] g = Action(library.Maps[id].Parameters);
                    group.AddRange(group.Select(b => ComposeActions(g, b)).ToArray());
                }
            }
            int n = group.Count;
            var free = new Sector(Enumerable.Range(0, n).ToArray(),
                Enumerable.Range(0, n).Select(i => i == 0 ? 0 : -1).ToArray());
            Sector[] types = name == "A4"
                ? [free, new([0, 4, 8], Enumerable.Range(0, n).Select(i => i < 4 ? 0 : -1).ToArray())]
                : [free];
            return new Field(name, p, [.. group], types);
        }

        internal static void Signed(string path, int trials)
        {
            if (trials < 1) throw new ArgumentOutOfRangeException(nameof(trials));
            var library = JsonSerializer.Deserialize<OrbitLibrary>(File.ReadAllBytes("src/RankOrbitSeeds.json"))!;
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
                    for (int i = 0; i < 6 && solve.Errors > 0; i++) solve.Batch();
                    int[] x = solve.Verify(r);
                    Require(Replay(x, p) == solve.Errors && solve.Errors <= before[t], "Joint orbit replay");
                    scores[t] = solve.Errors;
                    if (solve.Errors >= best) continue;
                    winner = x;
                    best = solve.Errors;
                }
                JsonSerializer.Serialize(writer, new
                {
                    P = p, Rank = winner!.Length / 48, Origin = name, requested = r, before, scores,
                    Errors = best, Factors = Array.ConvertAll(winner, v => checked((byte)v))
                });
                writer.Flush();
                Console.WriteLine($"F{p} {name} rank {r}, minimum {before.Min()} to {best}");
            }
            writer.WriteEndArray();
        }
    }
}
