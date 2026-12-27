using System.Text.Json;

internal static unsafe partial class RankGpu
{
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


        private static readonly Lazy<OrbitLibrary> Library = new(() =>
        {
            using var stream = typeof(RankGpu).Assembly.GetManifestResourceStream("RankOrbitSeeds.json")!;
            return JsonSerializer.Deserialize<OrbitLibrary>(stream)!;
        });

        // Column images give one tied variable per coordinate of the
        // representative. These subgroups preserve the three tensor modes.
        internal static int[][] SignedColumns(string name, int p) =>
            SignedField(name, p, Library.Value).Maps[0];
    }
}
